"""Tests for per-item (per-prim) USD layer caching, Delete pruning/reactivation, and upstream pinning."""

import os
import tempfile
import unittest

import numpy as np
from pxr import Gf, Usd, UsdGeom, Vt

import cache_edit as ce
import prim_item_cache as pic
import usd_graph


def _write_two_mesh_stage(path: str, dress_y: float = 0.0, sword_x: float = 2.0):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())

    dress = UsdGeom.Mesh.Define(stage, "/Asset/Dress")
    dress.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(0.0, dress_y, 0.0),
            Gf.Vec3f(1.0, dress_y, 0.0),
            Gf.Vec3f(1.0, dress_y, 1.0),
            Gf.Vec3f(0.0, dress_y, 1.0),
        ])
    )
    dress.CreateFaceVertexCountsAttr([4])
    dress.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

    sword = UsdGeom.Mesh.Define(stage, "/Asset/Sword")
    sword.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(sword_x, 0.0, 0.0),
            Gf.Vec3f(sword_x + 0.2, 0.0, 0.0),
            Gf.Vec3f(sword_x + 0.1, 1.0, 0.0),
        ])
    )
    sword.CreateFaceVertexCountsAttr([3])
    sword.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()


def _make_delta_layer(prim_path: str, dy: float):
    delta = np.array([[0.0, dy, 0.0]] * 4, dtype=np.float32)
    return {
        "id": f"layer_{dy}",
        "name": f"Lift {dy}",
        "enabled": True,
        "weight": 1.0,
        "mode": "allFrames",
        "deltas": {prim_path: ce.encode_mesh_delta(delta)},
    }


class TestPrimItemCache(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._old_cache_dir = os.environ.get("ORCHFLOW_SHARED_CACHE_DIR")
        os.environ["ORCHFLOW_SHARED_CACHE_DIR"] = os.path.join(self._tmpdir.name, "shared_cache")
        usd_graph.clear_graph_caches()
        pic.clear_item_cache()
        pic.reset_stats()

    def tearDown(self):
        if self._old_cache_dir is None:
            os.environ.pop("ORCHFLOW_SHARED_CACHE_DIR", None)
        else:
            os.environ["ORCHFLOW_SHARED_CACHE_DIR"] = self._old_cache_dir
        usd_graph.clear_graph_caches()
        pic.clear_item_cache()
        self._tmpdir.cleanup()

    def test_unrelated_sibling_edit_reuses_cached_item_layer(self):
        usd_a = os.path.join(self._tmpdir.name, "scene_a.usda")
        usd_b = os.path.join(self._tmpdir.name, "scene_b.usda")
        _write_two_mesh_stage(usd_a, dress_y=0.0, sword_x=2.0)
        # Move ONLY Sword; Dress is untouched
        _write_two_mesh_stage(usd_b, dress_y=0.0, sword_x=9.5)

        ce_cfg = {
            "targetQuery": "Dress",
            "simEnabled": False,
            "layers": [_make_delta_layer("/Scene/Asset/Dress", 0.25)],
        }

        def build_graph(dep_path: str):
            return {
                "targetNodeId": "ce",
                "dependencies": [{"id": "d1", "path": dep_path}],
                "nodes": [
                    {"id": "src", "operation": "source", "inputDependencyId": "d1"},
                    {"id": "ce", "operation": "cache_edit", "cacheEdit": ce_cfg},
                ],
                "edges": [{"id": "e1", "source": "src", "target": "ce"}],
            }

        stage1, _, _ = usd_graph.compile_graph(build_graph(usd_a))
        pts1 = np.asarray(UsdGeom.Mesh(stage1.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(pts1[0, 1]), 0.25, places=5)
        self.assertEqual(pic.get_stats()["misses"], 1)

        # Clear node-level cache and switch to scene_b (Sword changed, Dress unchanged)
        usd_graph._NODE_RESULT_CACHE.clear()
        stage2, _, _ = usd_graph.compile_graph(build_graph(usd_b))
        pts2 = np.asarray(UsdGeom.Mesh(stage2.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        sword2 = np.asarray(UsdGeom.Mesh(stage2.GetPrimAtPath("/Scene/Asset/Sword")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(pts2[0, 1]), 0.25, places=5)
        self.assertAlmostEqual(float(sword2[0, 0]), 9.5, places=5)
        self.assertGreaterEqual(pic.get_stats()["mem_hits"], 1)

    def test_delete_then_undelete_reactivates_from_item_cache(self):
        usd_path = os.path.join(self._tmpdir.name, "scene_del.usda")
        _write_two_mesh_stage(usd_path, dress_y=0.0, sword_x=2.0)

        ce_cfg = {
            "targetQuery": "Dress",
            "simEnabled": False,
            "layers": [_make_delta_layer("/Scene/Asset/Dress", 0.5)],
        }

        def build_graph(delete_paths: list[str]):
            return {
                "targetNodeId": "del",
                "dependencies": [{"id": "d1", "path": usd_path}],
                "nodes": [
                    {"id": "src", "operation": "source", "inputDependencyId": "d1"},
                    {"id": "ce", "operation": "cache_edit", "cacheEdit": ce_cfg},
                    {"id": "del", "operation": "delete", "deletePaths": delete_paths},
                ],
                "edges": [
                    {"id": "e1", "source": "src", "target": "ce"},
                    {"id": "e2", "source": "ce", "target": "del"},
                ],
            }

        # 1. Initial compile caches Dress
        s1, _, _ = usd_graph.compile_graph(build_graph([]))
        p1 = np.asarray(UsdGeom.Mesh(s1.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(p1[0, 1]), 0.5, places=5)
        misses_after_first = pic.get_stats()["misses"]

        # 2. Delete Dress -> pruned upstream (no new miss)
        usd_graph._NODE_RESULT_CACHE.clear()
        s2, _, _ = usd_graph.compile_graph(build_graph(["/Scene/Asset/Dress"]))
        self.assertFalse(s2.GetPrimAtPath("/Scene/Asset/Dress").IsActive())
        self.assertEqual(pic.get_stats()["misses"], misses_after_first)

        # 3. Un-Delete Dress -> reactivates from prim_item_cache (mem_hit, zero new misses!)
        usd_graph._NODE_RESULT_CACHE.clear()
        s3, _, _ = usd_graph.compile_graph(build_graph([]))
        self.assertTrue(s3.GetPrimAtPath("/Scene/Asset/Dress").IsActive())
        p3 = np.asarray(UsdGeom.Mesh(s3.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(p3[0, 1]), 0.5, places=5)
        self.assertEqual(pic.get_stats()["misses"], misses_after_first)
        self.assertGreaterEqual(pic.get_stats()["mem_hits"], 1)

    def test_upstream_pin_and_downstream_alteration_coexist_in_item_cache(self):
        usd_path = os.path.join(self._tmpdir.name, "scene_pin.usda")
        _write_two_mesh_stage(usd_path, dress_y=0.0, sword_x=2.0)

        ce_a = {
            "targetQuery": "Dress",
            "simEnabled": False,
            "layers": [_make_delta_layer("/Scene/Asset/Dress", 0.1)],
        }
        ce_b = {
            "targetQuery": "Dress",
            "simEnabled": False,
            "layers": [_make_delta_layer("/Scene/Asset/Dress", 0.2)],
        }

        def build_graph(target_id: str):
            return {
                "targetNodeId": target_id,
                "dependencies": [{"id": "d1", "path": usd_path}],
                "nodes": [
                    {"id": "src", "operation": "source", "inputDependencyId": "d1"},
                    {"id": "nodeA", "operation": "cache_edit", "cacheEdit": ce_a},
                    {"id": "nodeB", "operation": "cache_edit", "cacheEdit": ce_b},
                ],
                "edges": [
                    {"id": "e1", "source": "src", "target": "nodeA"},
                    {"id": "e2", "source": "nodeA", "target": "nodeB"},
                ],
            }

        # 1. Compile downstream nodeB -> caches BOTH nodeA (+0.1) and nodeB (+0.3)
        sb1, _, _ = usd_graph.compile_graph(build_graph("nodeB"))
        pb1 = np.asarray(UsdGeom.Mesh(sb1.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(pb1[0, 1]), 0.3, places=5)
        misses_initial = pic.get_stats()["misses"]
        self.assertEqual(misses_initial, 2)

        # 2. Pin upstream nodeA (even after clearing node cache!) -> instant cache hit (+0.1)
        usd_graph._NODE_RESULT_CACHE.clear()
        sa, _, _ = usd_graph.compile_graph(build_graph("nodeA"))
        pa = np.asarray(UsdGeom.Mesh(sa.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(pa[0, 1]), 0.1, places=5)
        self.assertEqual(pic.get_stats()["misses"], misses_initial)

        # 3. Unpin back to nodeB -> BOTH nodeA and nodeB hit cache (+0.3, zero new misses!)
        usd_graph._NODE_RESULT_CACHE.clear()
        sb2, _, _ = usd_graph.compile_graph(build_graph("nodeB"))
        pb2 = np.asarray(UsdGeom.Mesh(sb2.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(pb2[0, 1]), 0.3, places=5)
        self.assertEqual(pic.get_stats()["misses"], misses_initial)
        self.assertGreaterEqual(pic.get_stats()["mem_hits"], 3)

    def test_genuine_target_prim_edit_invalidates_item_cache(self):
        usd_a = os.path.join(self._tmpdir.name, "scene_edit_a.usda")
        usd_b = os.path.join(self._tmpdir.name, "scene_edit_b.usda")
        _write_two_mesh_stage(usd_a, dress_y=0.0, sword_x=2.0)
        _write_two_mesh_stage(usd_b, dress_y=1.0, sword_x=2.0)

        ce_cfg = {
            "targetQuery": "Dress",
            "simEnabled": False,
            "layers": [_make_delta_layer("/Scene/Asset/Dress", 0.25)],
        }

        def build_graph(dep_path: str):
            return {
                "targetNodeId": "ce",
                "dependencies": [{"id": "d1", "path": dep_path}],
                "nodes": [
                    {"id": "src", "operation": "source", "inputDependencyId": "d1"},
                    {"id": "ce", "operation": "cache_edit", "cacheEdit": ce_cfg},
                ],
                "edges": [{"id": "e1", "source": "src", "target": "ce"}],
            }

        s1, _, _ = usd_graph.compile_graph(build_graph(usd_a))
        p1 = np.asarray(UsdGeom.Mesh(s1.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(p1[0, 1]), 0.25, places=5)

        usd_graph._NODE_RESULT_CACHE.clear()
        s2, _, _ = usd_graph.compile_graph(build_graph(usd_b))
        p2 = np.asarray(UsdGeom.Mesh(s2.GetPrimAtPath("/Scene/Asset/Dress")).GetPointsAttr().Get(), dtype=np.float32)
        self.assertAlmostEqual(float(p2[0, 1]), 1.25, places=5)
        self.assertEqual(pic.get_stats()["misses"], 2)


if __name__ == "__main__":
    unittest.main()
