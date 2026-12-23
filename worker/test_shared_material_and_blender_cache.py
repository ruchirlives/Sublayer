"""Tests for cross-project MaterialX, Blender MaterialX, and imported-project caches."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ORCHFLOW_SKIP_SDR_CHECK", "1")

from pxr import Sdf, Usd, UsdGeom, UsdShade
import usd_graph


class SharedMaterialAndBlenderCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.cache_root = os.path.join(self.root, "shared_cache")
        self._prev_cache_env = os.environ.get("ORCHFLOW_SHARED_CACHE_DIR")
        os.environ["ORCHFLOW_SHARED_CACHE_DIR"] = self.cache_root
        usd_graph.clear_graph_caches()

    def tearDown(self):
        usd_graph.clear_graph_caches()
        if self._prev_cache_env is None:
            os.environ.pop("ORCHFLOW_SHARED_CACHE_DIR", None)
        else:
            os.environ["ORCHFLOW_SHARED_CACHE_DIR"] = self._prev_cache_env
        self._tmp.cleanup()

    def _make_stage(self, default_prim_name):
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, f"/{default_prim_name}")
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.Mesh.Define(stage, f"/{default_prim_name}/Mesh")
        return stage

    def test_canonical_materialx_disk_cache_shared_across_projects_and_roots(self):
        tex_path = os.path.join(self.root, "albedo.png")
        with open(tex_path, "wb") as f:
            f.write(b"fake-png")

        # Project A: /Scene root, dependency ID "dep-proj-a"
        stage_a = self._make_stage("Scene")
        settings_a = {
            "name": "HeroSkin",
            "baseColor": [0.8, 0.5, 0.4],
            "roughness": 0.35,
            "baseColorTextureDependencyId": "dep-proj-a",
            "bindingTargets": ["/Scene/Mesh"],
        }
        mat_a = usd_graph.author_materialx(stage_a, settings_a, {"dep-proj-a": tex_path})
        mat_dir = os.path.join(self.cache_root, "materials")
        cached_files = [f for f in os.listdir(mat_dir) if f.endswith(".usdc")]
        self.assertEqual(len(cached_files), 1)

        # Cold restart / different project: clear in-memory caches, use /root and different dep ID
        usd_graph.clear_graph_caches()
        stage_b = self._make_stage("root")
        settings_b = {
            "name": "HeroSkin",
            "baseColor": [0.8, 0.5, 0.4],
            "roughness": 0.35,
            "baseColorTextureDependencyId": "dep-proj-b",
            "bindingTargets": ["/root/Mesh"],
        }
        mat_b = usd_graph.author_materialx(stage_b, settings_b, {"dep-proj-b": tex_path})

        # Same canonical prim name across projects
        self.assertEqual(mat_a.GetPrim().GetName(), mat_b.GetPrim().GetName())
        # Reused the exact same disk cache entry (still only 1 .usdc file)
        self.assertEqual(len([f for f in os.listdir(mat_dir) if f.endswith(".usdc")]), 1)

        # Verify internal shader connections were remapped to /root/... (not /_MatCache or /Scene)
        mtlx_out = mat_b.GetSurfaceOutput("mtlx")
        self.assertTrue(mtlx_out.HasConnectedSource())
        src_connectable, _out_name, _src_type = mtlx_out.GetConnectedSource()
        self.assertTrue(
            str(src_connectable.GetPath()).startswith(str(mat_b.GetPath()) + "/"),
            f"Expected remapped shader path under {mat_b.GetPath()}, got {src_connectable.GetPath()}",
        )
        surface_shader = UsdShade.Shader(src_connectable.GetPrim())
        bc_input = surface_shader.GetInput("base_color")
        self.assertTrue(bc_input.HasConnectedSource())
        tex_connectable, _, _ = bc_input.GetConnectedSource()
        self.assertTrue(
            str(tex_connectable.GetPath()).startswith(str(mat_b.GetPath()) + "/"),
            f"Expected remapped texture shader under {mat_b.GetPath()}, got {tex_connectable.GetPath()}",
        )

    def test_blender_materialx_layer_persists_on_disk_across_restarts(self):
        # Create a dummy .blend file and seed its raw cached USD + JSON (no Blender invocation)
        blend_path = os.path.join(self.root, "asset.blend")
        with open(blend_path, "wb") as f:
            f.write(b"BLENDER-dummy")
        mtime = os.path.getmtime(blend_path)
        size = os.path.getsize(blend_path)
        norm_path = os.path.normcase(os.path.abspath(blend_path))

        cache_dir, disk_usdc, disk_json = usd_graph._blender_disk_cache_paths(
            norm_path, mtime, size, export_skeletons=False, scene_name=None, collection_instances=False
        )
        os.makedirs(cache_dir, exist_ok=True)

        raw_stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(raw_stage, "/root")
        raw_stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(raw_stage, 1.0)
        mesh = UsdGeom.Mesh.Define(raw_stage, "/root/Body")
        old_mat = UsdShade.Material.Define(raw_stage, "/root/_materials/BodyMat")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(old_mat)
        raw_stage.GetRootLayer().Export(disk_usdc)

        with open(disk_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "scene": "Scene",
                    "sceneObjects": ["Body"],
                    "defaultVisible": ["Body"],
                    "hasMaterials": True,
                    "matBundles": {
                        "auto": {
                            "BodyMat": {
                                "baseColor": [0.2, 0.4, 0.8],
                                "roughness": 0.25,
                                "subsurface": 0.5,
                                "subsurfaceScale": 0.035,
                            }
                        }
                    },
                },
                f,
            )

        # First load converts materials and writes the persistent MaterialX layer cache
        res1 = usd_graph._get_or_extract_full_blender_layer(
            blend_path, mtime, material_mode="auto", convert_procedurals=False
        )
        mtlx_cache = usd_graph._blender_mtlx_disk_cache_path(disk_usdc, "auto", False)
        self.assertTrue(os.path.isfile(mtlx_cache), "Expected persisted Blender MaterialX layer on disk")
        self.assertIsNotNone(res1["layer"])

        # Clear all in-memory caches (simulating a new worker or another project importing this asset)
        usd_graph.clear_graph_caches()
        with mock.patch.object(
            usd_graph,
            "_apply_blender_materialx_to_layer",
            side_effect=AssertionError("Should load cached MaterialX layer from disk without reconverting"),
        ):
            res2 = usd_graph._get_or_extract_full_blender_layer(
                blend_path, mtime, material_mode="auto", convert_procedurals=False
            )
        stage2 = Usd.Stage.Open(res2["layer"])
        bound_mat, _ = UsdShade.MaterialBindingAPI(stage2.GetPrimAtPath("/root/Body")).ComputeBoundMaterial()
        self.assertTrue(bound_mat)
        self.assertIn("_OrchFlowMaterials", str(bound_mat.GetPath()))
        wrapped = usd_graph.get_or_extract_blender_memory_stage(blend_path, material_mode="auto")
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(wrapped), 1.0)
        surface = UsdShade.Shader(wrapped.GetPrimAtPath(bound_mat.GetPath().AppendChild("StandardSurface")))
        self.assertAlmostEqual(surface.GetInput("subsurface_scale").Get(), 0.035)

    def test_concurrent_blender_workers_share_one_cold_extraction(self):
        blend_path = os.path.join(self.root, "asset.blend")
        marker = os.path.join(self.root, "extractions.txt")
        with open(blend_path, "wb") as f:
            f.write(b"BLENDER-dummy")
        script = r'''
import json, os, sys, time
from pxr import Usd, UsdGeom
import usd_graph
blend_path, marker = sys.argv[1:]
def extract(cmd, payload):
    with open(marker, "a") as out:
        out.write("extracted\n")
    time.sleep(0.6)
    path = json.loads(payload)["usdPath"]
    layer = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(layer, "/root")
    layer.SetDefaultPrim(root.GetPrim())
    UsdGeom.Mesh.Define(layer, "/root/Body")
    assert layer.GetRootLayer().Export(path)
    meta = json.dumps({"scene":"Scene", "sceneObjects":["Body"], "defaultVisible":["Body"]})
    return 0, "ORCHFLOW_BLENDER_META:" + meta + "\nORCHFLOW_BLENDER_EXPORT:SUCCESS\n", ""
usd_graph.find_blender_executable = lambda: "fake-blender"
usd_graph._run_blender_extract_process = extract
entry = usd_graph._get_or_extract_full_blender_layer(blend_path, os.path.getmtime(blend_path), ["Body"], scene_name="Scene")
assert entry["layer"].GetPrimAtPath("/root/Body")
'''
        env = dict(os.environ, PYTHONPATH=os.path.dirname(usd_graph.__file__))
        cmd = [sys.executable, "-c", script, blend_path, marker]
        processes = [subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
        try:
            for process in processes:
                out, _ = process.communicate(timeout=30)
                self.assertEqual(process.returncode, 0, out)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        with open(marker) as f:
            self.assertEqual(f.read().splitlines(), ["extracted"])

    def test_imported_sublayer_project_cached_for_source_frame(self):
        src_usd = os.path.join(self.root, "prop.usda")
        s = Usd.Stage.CreateNew(src_usd)
        root = UsdGeom.Xform.Define(s, "/Prop")
        s.SetDefaultPrim(root.GetPrim())
        UsdGeom.Mesh.Define(s, "/Prop/Mesh")
        s.GetRootLayer().Save()

        proj_path = os.path.join(self.root, "child.sublayer")
        with open(proj_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dependencies": [{"id": "dep-1", "path": src_usd}],
                    "nodes": [
                        {
                            "id": "n-src",
                            "data": {"operation": "source", "inputDependencyId": "dep-1"},
                        }
                    ],
                    "edges": [],
                },
                f,
            )

        # First open at frame 12.0 compiles and writes to shared projects cache
        phases = []
        with mock.patch.object(usd_graph, "report_status", side_effect=lambda p, *_a, **_kw: phases.append(p)):
            stage1 = usd_graph._open_sublayer_source_stage(proj_path, source_frame=12.0)
        self.assertIsNotNone(stage1)
        self.assertTrue(any("Rebuilding imported project 'child.sublayer'" in p for p in phases), phases)
        self.assertTrue(any("Recalculating Source (1/1)" in p for p in phases), phases)
        proj_cache_dir = os.path.join(self.cache_root, "projects")
        cached_proj_files = [f for f in os.listdir(proj_cache_dir) if f.endswith(".usdc")]
        self.assertEqual(len(cached_proj_files), 1)

        # Second open at the same frame hits the disk cache without calling compile_graph
        phases2 = []
        with (
            mock.patch.object(usd_graph, "report_status", side_effect=lambda p, *_a, **_kw: phases2.append(p)),
            mock.patch.object(
                usd_graph,
                "compile_graph",
                side_effect=AssertionError("Should reuse cached imported project at source_frame=12.0"),
            ),
        ):
            stage2 = usd_graph._open_sublayer_source_stage(proj_path, source_frame=12.0)
        self.assertIsNotNone(stage2)
        self.assertTrue(any("Loading cached project 'child.sublayer'" in p for p in phases2), phases2)

    def test_obj_source_stage_uses_shared_disk_cache(self):
        mtl_path = os.path.join(self.root, "custom_look.mtl")
        with open(mtl_path, "w", encoding="utf-8") as f:
            f.write("newmtl Silk\nKd 0.8 0.1 0.1\n")
        obj_path = os.path.join(self.root, "garment.obj")
        with open(obj_path, "w", encoding="utf-8") as f:
            f.write("mtllib custom_look.mtl\no Dress\nusemtl Silk\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

        stage1 = usd_graph._open_obj_source_stage(obj_path)
        self.assertIsNotNone(stage1.GetPrimAtPath("/OBJ/Dress"))
        obj_cache_dir = os.path.join(self.cache_root, "obj")
        self.assertEqual(len([x for x in os.listdir(obj_cache_dir) if x.endswith(".usdc")]), 1)

        # Second open hits disk cache without rebuilding meshes
        with mock.patch.object(UsdGeom.Mesh, "Define", side_effect=AssertionError("Should load OBJ from shared .usdc cache")):
            stage2 = usd_graph._open_obj_source_stage(obj_path)
        self.assertTrue(stage2.GetPrimAtPath("/OBJ/Dress").IsValid())

        # Editing the custom mtllib invalidates the OBJ cache and rebuilds
        with open(mtl_path, "w", encoding="utf-8") as f:
            f.write("newmtl Silk\nKd 0.1 0.9 0.2\nNs 50.0\n")
        stage3 = usd_graph._open_obj_source_stage(obj_path)
        self.assertTrue(stage3.GetPrimAtPath("/OBJ/Dress").IsValid())
        self.assertEqual(len([x for x in os.listdir(obj_cache_dir) if x.endswith(".usdc")]), 1)

    def test_targeted_node_reload_keeps_upstream_nodes_cached(self):
        avatar_usd = os.path.join(self.root, "avatar.usda")
        s = Usd.Stage.CreateNew(avatar_usd)
        root = UsdGeom.Xform.Define(s, "/Avatar")
        s.SetDefaultPrim(root.GetPrim())
        UsdGeom.Mesh.Define(s, "/Avatar/Body")
        s.GetRootLayer().Save()

        garment_obj = os.path.join(self.root, "dress.obj")
        with open(garment_obj, "w", encoding="utf-8") as f:
            f.write("o Dress\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

        graph = {
            "dependencies": [
                {"id": "dep-avatar", "path": avatar_usd},
                {"id": "dep-garment", "path": garment_obj},
            ],
            "nodes": [
                {"id": "n-src", "operation": "source", "label": "Avatar", "inputDependencyId": "dep-avatar"},
                {"id": "n-xf", "operation": "transform", "label": "Move", "translate": [0, 1, 0]},
                {"id": "n-md", "operation": "marvelous_designer", "label": "MD", "mdBridgeDependencyId": "dep-garment"},
            ],
            "edges": [
                {"id": "e1", "source": "n-src", "target": "n-xf"},
                {"id": "e2", "source": "n-xf", "target": "n-md"},
            ],
            "targetNodeId": "n-md",
        }

        stage1, _k1, _s1 = usd_graph.compile_graph(graph)
        self.assertIsNotNone(stage1)

        # Overwrite garment OBJ in place with a different vertex count
        with open(garment_obj, "w", encoding="utf-8") as f:
            f.write("o Dress\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n")

        phases = []
        with mock.patch.object(usd_graph, "report_status", side_effect=lambda p, *_a, **_kw: phases.append(p)):
            stage2, _k2, _s2 = usd_graph.compile_graph(graph, reload=True, reload_node_id="n-md")
        self.assertIsNotNone(stage2)
        # Upstream Source and Transform must NOT recalculate
        self.assertFalse(any("Recalculating Source" in p for p in phases), phases)
        self.assertFalse(any("Recalculating Transform" in p for p in phases), phases)
        # Targeted MD node MUST recalculate and pick up the 4-vertex mesh
        self.assertTrue(any("Recalculating Marvelous Designer" in p for p in phases), phases)
        dress_mesh = next(
            p for p in stage2.Traverse()
            if p.IsA(UsdGeom.Mesh) and "Dress" in str(p.GetPath())
        )
        self.assertEqual(len(UsdGeom.Mesh(dress_mesh).GetPointsAttr().Get()), 4)

    def test_normalize_left_handed_mesh_preserves_uvs_and_flips_winding(self):
        from pxr import Gf, Vt

        layer_path = os.path.join(self.root, "left_handed.usdc")
        stage = Usd.Stage.CreateNew(layer_path)
        mesh = UsdGeom.Mesh.Define(stage, "/Garment")
        mesh.CreateOrientationAttr().Set(UsdGeom.Tokens.leftHanded)
        mesh.CreatePointsAttr().Set(
            Vt.Vec3fArray([
                Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 1, 0), Gf.Vec3f(0, 1, 0),
                Gf.Vec3f(2, 0, 0),
            ])
        )
        # Mixed quad + tri with clockwise (leftHanded) winding
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray([4, 3]))
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray([0, 3, 2, 1, 1, 2, 4]))
        uv_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        uv_pv.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(0, 1), Gf.Vec2f(1, 1), Gf.Vec2f(1, 0), Gf.Vec2f(2, 0)]))
        uv_pv.SetIndices(Vt.IntArray([0, 1, 2, 3, 3, 2, 4]))
        stage.GetRootLayer().Save()
        del stage

        self.assertTrue(usd_graph._normalize_left_handed_meshes_in_layer(layer_path))
        out = Usd.Stage.Open(layer_path)
        out_mesh = UsdGeom.Mesh(out.GetPrimAtPath("/Garment"))
        self.assertEqual(out_mesh.GetOrientationAttr().Get(), UsdGeom.Tokens.rightHanded)
        self.assertEqual(list(out_mesh.GetFaceVertexIndicesAttr().Get()), [1, 2, 3, 0, 4, 2, 1])
        out_uv = UsdGeom.PrimvarsAPI(out_mesh).GetPrimvar("st")
        # Each corner still maps to the exact same UV index as its vertex
        self.assertEqual(list(out_uv.GetIndices()), [3, 2, 1, 0, 4, 2, 3])

    def test_blender_filter_deactivates_unselected_leaf_meshes_and_keeps_selected_children(self):
        base_layer = Sdf.Layer.CreateAnonymous("blender_raw.usdc")
        base_stage = Usd.Stage.Open(base_layer)
        root = UsdGeom.Xform.Define(base_stage, "/root")
        base_stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.Mesh.Define(base_stage, "/root/SelectedMesh")
        UsdGeom.Mesh.Define(base_stage, "/root/UnselectedMesh")
        UsdGeom.Mesh.Define(base_stage, "/root/UnselectedParent")
        UsdGeom.Mesh.Define(base_stage, "/root/UnselectedParent/SelectedChild")

        overlay = Sdf.Layer.CreateAnonymous("blender_filter.usdc")
        overlay.subLayerPaths = [base_layer.identifier]
        overlay.defaultPrim = "root"
        stage = Usd.Stage.Open(overlay)

        usd_graph._filter_blender_stage_in_memory(stage, {"SelectedMesh", "SelectedChild"})

        self.assertTrue(stage.GetPrimAtPath("/root/SelectedMesh").IsActive())
        # Unselected leaf mesh is deactivated and excluded from flattened output
        self.assertFalse(stage.GetPrimAtPath("/root/UnselectedMesh").IsActive())
        # Unselected parent with a selected child stays active (invisible) so child survives
        parent_prim = stage.GetPrimAtPath("/root/UnselectedParent")
        self.assertTrue(parent_prim.IsActive())
        self.assertEqual(UsdGeom.Imageable(parent_prim).GetVisibilityAttr().Get(), UsdGeom.Tokens.invisible)
        self.assertTrue(stage.GetPrimAtPath("/root/UnselectedParent/SelectedChild").IsActive())

        flat = Usd.Stage.Open(stage.Flatten())
        flat_meshes = [str(p.GetPath()) for p in flat.Traverse() if p.IsA(UsdGeom.Mesh)]
        self.assertIn("/root/SelectedMesh", flat_meshes)
        self.assertIn("/root/UnselectedParent/SelectedChild", flat_meshes)
        self.assertNotIn("/root/UnselectedMesh", flat_meshes)

    def test_blender_gn_cache_hit_skips_input_flatten_and_persists_mtlx(self):
        blend_path = os.path.join(self.root, "gn_asset.blend")
        with open(blend_path, "wb") as f:
            f.write(b"BLENDER-gn-dummy")
        mtime = os.path.getmtime(blend_path)
        size = os.path.getsize(blend_path)
        norm_path = os.path.normcase(os.path.abspath(blend_path))
        input_sig = "upstream_sig_1234"
        input_hash = f"sig_{input_sig}"
        params_json = json.dumps({}, sort_keys=True)

        cache_dir, disk_usdc, disk_json = usd_graph._blender_gn_disk_cache_paths(
            norm_path, mtime, size, "GN_Obj", params_json, input_hash,
            export_skeletons=False, scene_name=None, material_mode="auto",
        )
        os.makedirs(cache_dir, exist_ok=True)
        raw_stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(raw_stage, "/root")
        raw_stage.SetDefaultPrim(root.GetPrim())
        mesh = UsdGeom.Mesh.Define(raw_stage, "/root/GNMesh")
        UsdGeom.SetStageMetersPerUnit(raw_stage, 0.001)
        UsdGeom.SetStageUpAxis(raw_stage, UsdGeom.Tokens.z)
        raw_stage.SetTimeCodesPerSecond(30)
        old_mat = UsdShade.Material.Define(raw_stage, "/root/_materials/GNMat")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(old_mat)
        raw_stage.GetRootLayer().Export(disk_usdc)
        with open(disk_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "scene": "Scene",
                    "hasMaterials": True,
                    "matBundles": {"auto": {"GNMat": {"baseColor": [0.1, 0.7, 0.3], "roughness": 0.4}}},
                },
                f,
            )

        class _NoFlattenStage:
            def Flatten(self):
                raise AssertionError("GN cache hit must not flatten upstream stage")

        # Run 1: hits GN disk cache without flattening input_stage, persists GN MaterialX layer
        st1 = usd_graph.get_or_process_blender_geometry_node_stage(
            blend_path, "GN_Obj", gn_params={}, input_stage=_NoFlattenStage(),
            material_mode="auto", input_sig=input_sig,
        )
        self.assertIsNotNone(st1)
        mtlx_cache = usd_graph._blender_mtlx_disk_cache_path(disk_usdc, "auto", False)
        self.assertTrue(os.path.isfile(mtlx_cache))

        # Run 2 (cold restart): loads persisted GN MaterialX layer without reconverting
        usd_graph.clear_graph_caches()
        with mock.patch.object(
            usd_graph,
            "_apply_blender_materialx_to_layer",
            side_effect=AssertionError("Should load cached GN MaterialX layer from disk"),
        ):
            st2 = usd_graph.get_or_process_blender_geometry_node_stage(
                blend_path, "GN_Obj", gn_params={}, input_stage=_NoFlattenStage(),
                material_mode="auto", input_sig=input_sig,
            )
        bound, _ = UsdShade.MaterialBindingAPI(st2.GetPrimAtPath("/root/GNMesh")).ComputeBoundMaterial()
        self.assertTrue(bound)
        self.assertIn("_OrchFlowMaterials", str(bound.GetPath()))
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(st2), 0.001)
        self.assertEqual(UsdGeom.GetStageUpAxis(st2), UsdGeom.Tokens.z)
        self.assertEqual(st2.GetTimeCodesPerSecond(), 30)


if __name__ == "__main__":
    unittest.main()
