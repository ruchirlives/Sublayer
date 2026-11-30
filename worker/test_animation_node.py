import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pxr import Gf, Sdf, Usd, UsdGeom, Vt

import animation_node
import usd_graph


def object_config(algorithm="linear", **kwargs):
    return {
        "id": "motion", "algorithmId": "sublayer." + algorithm,
        "version": "1", "startFrame": 1, "endFrame": 5, **kwargs,
    }


def overlay(source, objects, rows):
    layer = Sdf.Layer.CreateAnonymous()
    layer.subLayerPaths = [source.GetRootLayer().identifier]
    stage = Usd.Stage.Open(layer)
    animation_node.apply_animation(stage, source, {
        "id": "animation", "animation": {"objects": objects, "assignments": rows},
    })
    return stage


def row(query, ident="primary", obj="motion"):
    return {"id": ident, "objectId": obj, "query": query}


def position(stage, path, time):
    return tuple(UsdGeom.XformCache(Usd.TimeCode(time)).GetLocalToWorldTransform(
        stage.GetPrimAtPath(path),
    ).ExtractTranslation())


class AnimationTests(unittest.TestCase):
    def test_timing_and_relative_transform_under_rotated_parent(self):
        source = Usd.Stage.CreateInMemory()
        source.SetEndTimeCode(13)
        parent = UsdGeom.Xform.Define(source, "/Scene")
        parent.AddRotateYOp().Set(90)
        bat = UsdGeom.Xform.Define(source, "/Scene/Bat")
        bat.AddTranslateOp().Set(Gf.Vec3d(2, 0, 0))
        baseline = position(source, "/Scene/Bat", 0)
        for playback, at_samples in {
            "once": {0: 0, 1: 0, 3: 4, 5: 8, 9: 8},
            "loop": {1: 0, 3: 4, 5: 0, 7: 4, 9: 0, 11: 4, 15: 0},
            "pingpong": {1: 0, 5: 8, 7: 4, 9: 0, 13: 8, 15: 8},
        }.items():
            with self.subTest(playback=playback):
                stage = overlay(source, [object_config(playback=playback, parameters={"distance": 8})], [row("Bat")])
                for time, expected in at_samples.items():
                    self.assertAlmostEqual(position(stage, "/Scene/Bat", time)[0], baseline[0]+expected)
        self.assertEqual(position(source, "/Scene/Bat", 5), baseline)

    def test_spin_orbit_and_overlap_precedence(self):
        source = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(source, "/Scene/Bat")
        spin = object_config("spin", parameters={"degrees": 180})
        orbit = object_config("orbit", id="next", parameters={"radius": 2})
        spun = overlay(source, [spin], [row("Bat")])
        mat = UsdGeom.XformCache(Usd.TimeCode(3)).GetLocalToWorldTransform(spun.GetPrimAtPath("/Scene/Bat"))
        self.assertAlmostEqual(abs(mat.TransformDir(Gf.Vec3d(1,0,0))[2]), 1)
        stage = overlay(source, [spin, orbit], [row("*"), row("Bat", "second", "next")])
        self.assertAlmostEqual(Gf.Vec3d(*position(stage, "/Scene/Bat", 3)).GetLength(), 4)
        self.assertEqual(stage.GetRootLayer().customLayerData["sublayerAnimationDiagnostics"]["matches"]["second"], 1)

    def test_flock_varies_native_instances_and_scatter_prototypes(self):
        source = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(source, "/Model")
        for i in range(2):
            prim = UsdGeom.Xform.Define(source, f"/Scene/Bat{i}").GetPrim()
            prim.GetReferences().AddInternalReference("/Model")
            prim.SetInstanceable(True)
        scatter = UsdGeom.PointInstancer.Define(source, "/Scene/Scatter")
        UsdGeom.Cube.Define(source, "/Scene/Scatter/Prototypes/Bat")
        UsdGeom.Sphere.Define(source, "/Scene/Scatter/Prototypes/Stone")
        scatter.CreatePrototypesRel().SetTargets([
            Sdf.Path("/Scene/Scatter/Prototypes/Bat"), Sdf.Path("/Scene/Scatter/Prototypes/Stone"),
        ])
        scatter.CreateProtoIndicesAttr().Set(Vt.IntArray([0, 0, 1]))
        scatter.CreateIdsAttr().Set(Vt.Int64Array([99, 12, 55]))
        scatter.CreatePositionsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0), Gf.Vec3f(0), Gf.Vec3f(0)]))
        config = object_config("flock", playback="loop", repeatUntil=9, variation="vary", seed=71)
        stage = overlay(source, [config], [row("bats*"), row("bat*", "flock")])
        copy = overlay(source, [config], [row("bat*")])
        result = UsdGeom.PointInstancer(stage.GetPrimAtPath("/Scene/Scatter"))
        duplicate = UsdGeom.PointInstancer(copy.GetPrimAtPath("/Scene/Scatter"))
        first, second, stone = result.GetPositionsAttr().Get(3)
        self.assertNotEqual(first, second)
        self.assertEqual(stone, Gf.Vec3f(0))
        self.assertEqual(result.GetPositionsAttr().Get(3), duplicate.GetPositionsAttr().Get(3))
        self.assertEqual(result.GetPositionsAttr().Get(1), result.GetPositionsAttr().Get(5))
        for t in range(1, 10):
            for p in result.GetPositionsAttr().Get(t):
                self.assertTrue(all(abs(coord) <= limit for coord, limit in zip(p, [5, 3, 5])))
        self.assertNotEqual(position(stage, "/Scene/Bat0", 3), position(stage, "/Scene/Bat1", 3))
        self.assertTrue(stage.GetPrimAtPath("/Scene/Bat0").IsInstance())
        self.assertEqual(list(result.GetIdsAttr().Get()), [99, 12, 55])
        flat = Usd.Stage.Open(stage.Flatten(False))
        self.assertTrue(flat.GetPrimAtPath("/Scene/Bat0").IsInstance())
        self.assertEqual(UsdGeom.PointInstancer(flat.GetPrimAtPath("/Scene/Scatter")).GetPositionsAttr().Get(3), result.GetPositionsAttr().Get(3))

    def test_flock_guide_shapes_motion_and_incomplete_guide_keeps_preview(self):
        source = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(source, "/Scene/Bat")
        path = "/Scene/Bat"
        guide = [[-2, 0, -2], [2, 2, -2], [0, 0, 2]]

        def animate(parameters):
            return overlay(source, [object_config("flock", parameters=parameters)], [row("Bat")])

        baseline = animate({})
        partial = animate({"guide": guide[:2]})
        guided = animate({"guide": guide})
        other_height = animate({"guide": guide, "height": 1})
        self.assertEqual(position(partial, path, 3), position(baseline, path, 3))
        self.assertIn("three distinct points", partial.GetRootLayer().customLayerData[
            "sublayerAnimationDiagnostics"]["messages"][0])
        self.assertNotEqual(position(guided, path, 3), position(baseline, path, 3))
        self.assertEqual(position(guided, path, 3), position(other_height, path, 3))
        self.assertEqual(position(guided, path, 1), position(guided, path, 5))

    def test_chained_point_instancer_motion_preserves_both_tracks(self):
        source = Usd.Stage.CreateInMemory()
        scatter = UsdGeom.PointInstancer.Define(source, "/Scene/Scatter")
        proto = UsdGeom.Cube.Define(source, "/Scene/Scatter/Prototypes/Bat")
        scatter.CreatePrototypesRel().SetTargets([proto.GetPath()])
        scatter.CreateProtoIndicesAttr().Set(Vt.IntArray([0]))
        scatter.CreateIdsAttr().Set(Vt.Int64Array([42]))
        scatter.CreatePositionsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0)]))
        selector = row(str(proto.GetPath()))
        first = overlay(source, [object_config("linear", endFrame=9, parameters={"distance": 8})], [selector])
        second = overlay(first, [object_config("spin", startFrame=3, endFrame=7, parameters={"degrees": 180})], [selector])
        result = UsdGeom.PointInstancer(second.GetPrimAtPath(scatter.GetPath()))
        for t in range(1, 10):
            self.assertEqual(result.GetPositionsAttr().Get(t)[0], Gf.Vec3f(t-1, 0, 0))
        self.assertEqual(result.GetPositionsAttr().Get(11)[0], Gf.Vec3f(8, 0, 0))
        self.assertEqual(result.GetOrientationsAttr().Get(2)[0], Gf.Quath(1))
        self.assertAlmostEqual(abs(result.GetOrientationsAttr().Get(5)[0].GetImaginary()[1]), 0.707, places=2)
        self.assertAlmostEqual(abs(result.GetOrientationsAttr().Get(9)[0].GetImaginary()[1]), 1, places=3)
        third = overlay(second, [object_config("linear", startFrame=4, endFrame=6,
                                              parameters={"direction": [0, 1, 0], "distance": 2})], [selector])
        combined = UsdGeom.PointInstancer(third.GetPrimAtPath(scatter.GetPath()))
        self.assertEqual(combined.GetPositionsAttr().Get(5)[0], Gf.Vec3f(4, 1, 0))
        self.assertEqual(combined.GetPositionsAttr().Get(9)[0], Gf.Vec3f(8, 2, 0))
        self.assertEqual(combined.GetOrientationsAttr().Get(5), result.GetOrientationsAttr().Get(5))
        self.assertEqual(combined.GetPrototypesRel().GetTargets(), [proto.GetPath()])
        self.assertEqual(list(combined.GetIdsAttr().Get()), [42])
        self.assertEqual(list(third.GetRootLayer().customLayerData["sublayerAnimationDiagnostics"]["messages"]), [])

    def test_changing_point_count_still_reports_diagnostic(self):
        source = Usd.Stage.CreateInMemory()
        scatter = UsdGeom.PointInstancer.Define(source, "/Scene/Scatter")
        scatter.CreateProtoIndicesAttr().Set(Vt.IntArray([0]))
        positions = scatter.CreatePositionsAttr()
        positions.Set(Vt.Vec3fArray([Gf.Vec3f(0)]), 1)
        positions.Set(Vt.Vec3fArray([Gf.Vec3f(0), Gf.Vec3f(1)]), 5)
        stage = overlay(source, [object_config()], [row("Scatter")])
        diagnostics = stage.GetRootLayer().customLayerData["sublayerAnimationDiagnostics"]
        self.assertIn("changing or invalid PointInstancer array sizes", diagnostics["messages"][0])
        self.assertEqual(UsdGeom.PointInstancer(stage.GetPrimAtPath("/Scene/Scatter")).GetPositionsAttr().Get(5), positions.Get(5))

    def test_external_plugin_adds_a_motion_and_preserves_version(self):
        source = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(source, "/Scene/Bat")
        ident = "example.rise"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(animation_node, "plugins_root", return_value=root):
                for version, height in (("1", 4), ("2", 9)):
                    folder = root / ident / version
                    folder.mkdir(parents=True)
                    (folder / "motion.json").write_text(json.dumps({
                        "id": ident, "version": version, "apiVersion": 1,
                        "parameters": [], "targetKinds": ["prim"],
                    }), encoding="utf-8")
                    (folder / "algorithm.py").write_text(
                        'def evaluate(r):\n'
                        '    return {"targets": {t["id"]: [{"position": [0, s["cycle"] * '
                        + str(height) + ', 0]} for s in r["samples"]] for t in r["targets"]}}\n',
                        encoding="utf-8",
                    )
                    (folder / "enabled").touch()
                obj = object_config(algorithmId=ident)
                animated = overlay(source, [obj], [row("Bat")])
                self.assertEqual(position(animated, "/Scene/Bat", 5)[1], 4)
                (root / ident / "1" / "enabled").unlink()
                with self.assertRaisesRegex(ValueError, "disabled"):
                    overlay(source, [obj], [row("Bat")])
                (root / ident / "1" / "enabled").touch()
                (root / ident / "1" / "algorithm.py").write_text(
                    'def evaluate(r):\n    return {"targets": {r["targets"][0]["id"]: []}}\n', encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "sample count"):
                    overlay(source, [obj], [row("Bat")])

    def test_graph_overlay_does_not_write_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.usda"
            root = Usd.Stage.CreateNew(str(path))
            model = UsdGeom.Cube.Define(root, "/Bat")
            root.SetDefaultPrim(model.GetPrim())
            root.GetRootLayer().Save()
            original = path.read_bytes()
            graph = {"namespaceVersion": 2, "targetNodeId": "a", "nodes": [
                {"id": "s", "operation": "source", "inputDependencyId": "d"},
                {"id": "a", "operation": "animation", "animation": {
                    "objects": [object_config()], "assignments": [row("Bat")],
                }},
            ], "edges": [{"id": "e", "source": "s", "target": "a"}],
                "dependencies": [{"id": "d", "path": str(path)}]}
            stage, keepalive, stats = usd_graph.compile_graph(graph)
            self.assertGreater(position(stage, "/Scene/Bat", 5)[0], 0)
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
