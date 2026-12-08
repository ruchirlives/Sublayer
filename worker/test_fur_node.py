import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usd_worker  # noqa: E402, F401


class FurNodeTests(unittest.TestCase):
    def test_static_fur_is_reused_across_preview_targets_and_invalidated_on_edits(self):
        from unittest.mock import patch
        from pxr import Usd, UsdGeom
        import fur_node
        from usd_graph import clear_graph_caches, compile_graph

        clear_graph_caches()
        self.addCleanup(clear_graph_caches)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "surface.usda")
            source = Usd.Stage.CreateNew(path)
            UsdGeom.SetStageMetersPerUnit(source, 1)
            UsdGeom.Cube.Define(source, "/Cube")
            source.GetRootLayer().Save()
            source_node = {"id": "source", "operation": "source", "inputDependencyId": "surface"}
            groom = {
                "id": "groom", "mode": "generate", "surfaceMeshPath": "/Scene/Cube",
                "outputPrimPath": "/Scene/TestFur", "density": 16, "segments": 3,
            }
            graph = {
                "targetNodeId": "fur",
                "dependencies": [{"id": "surface", "path": path}],
                "nodes": [
                    source_node,
                    {"id": "fur", "operation": "fur", "fur": {"grooms": [groom]}},
                    {"id": "light", "operation": "light", "lightOverrides": []},
                    {"id": "camera", "operation": "camera"},
                ],
                "edges": [
                    {"id": "s-f", "source": "source", "target": "fur"},
                    {"id": "f-l", "source": "fur", "target": "light"},
                    {"id": "l-c", "source": "light", "target": "camera"},
                ],
            }

            def compiled_points(target, strand_count, reload=False):
                stage, keepalive, _ = compile_graph({**graph, "targetNodeId": target}, reload=reload)
                curves = UsdGeom.BasisCurves.Get(stage, "/Scene/TestFur")
                self.assertEqual(len(curves.GetCurveVertexCountsAttr().Get()), strand_count)
                return list(curves.GetPointsAttr().Get())

            with patch.object(fur_node, "apply_fur", wraps=fur_node.apply_fur) as apply:
                initial = compiled_points("fur", 16)
                self.assertEqual(compiled_points("light", 16), initial)
                self.assertEqual(compiled_points("camera", 16), initial)
                self.assertEqual(apply.call_count, 1)

                groom["density"] = 24
                denser = compiled_points("camera", 24)
                self.assertEqual(apply.call_count, 2)
                source_node["scale"] = 2
                self.assertNotEqual(compiled_points("camera", 24), denser)
                self.assertEqual(apply.call_count, 3)
                compiled_points("camera", 24, reload=True)
                self.assertEqual(apply.call_count, 4)

    def _make_deforming_cloth_stage(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, Vt

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/Scene")

        cloth = UsdGeom.Mesh.Define(stage, "/Scene/Cloth")
        cloth.CreateFaceVertexCountsAttr().Set(Vt.IntArray([4]))
        cloth.CreateFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 2, 3]))
        st = UsdGeom.PrimvarsAPI(cloth).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray([
            Gf.Vec2f(0.0, 0.0),
            Gf.Vec2f(1.0, 0.0),
            Gf.Vec2f(1.0, 1.0),
            Gf.Vec2f(0.0, 1.0),
        ]))
        pts_attr = cloth.CreatePointsAttr()
        for f in range(1, 6):
            dx = float(f - 1) * 0.25
            dy = float(f - 1) * 0.10
            pts_attr.Set(Vt.Vec3fArray([
                Gf.Vec3f(-0.5 + dx, 0.0 + dy, -0.5),
                Gf.Vec3f(0.5 + dx, 0.0 + dy, -0.5),
                Gf.Vec3f(0.5 + dx, 0.0 + dy, 0.5),
                Gf.Vec3f(-0.5 + dx, 0.0 + dy, 0.5),
            ]), Usd.TimeCode(float(f)))
        return stage, cloth

    def test_bounds_only_fur_contains_baked_animation_without_strands(self):
        import numpy as np
        from pxr import Usd, UsdGeom
        from fur_node import apply_fur, apply_fur_bounds

        proxy_stage, _ = self._make_deforming_cloth_stage()
        full_stage, _ = self._make_deforming_cloth_stage()
        groom = {
            "id": "groom", "mode": "generate", "surfaceMeshPath": "/Scene/Cloth",
            "outputPrimPath": "/Scene/TestFur", "density": 100, "segments": 6,
            "length": 0.08, "lengthJitter": 0.5, "clumpStrength": 0.65, "frizz": 0.6, "bend": 1.85,
        }
        cfg = {"grooms": [groom]}
        self.assertTrue(apply_fur_bounds(proxy_stage, cfg))
        proxy = UsdGeom.BasisCurves.Get(proxy_stage, "/Scene/TestFur")
        self.assertFalse(proxy.GetPointsAttr().HasAuthoredValueOpinion())
        self.assertFalse(proxy.GetCurveVertexCountsAttr().HasAuthoredValueOpinion())
        lower, upper = np.asarray(proxy.GetExtentAttr().Get())
        apply_fur(full_stage, cfg)
        full = UsdGeom.BasisCurves.Get(full_stage, "/Scene/TestFur")
        for frame in full.GetPointsAttr().GetTimeSamples():
            tc = Usd.TimeCode(frame)
            points = np.asarray(full.GetPointsAttr().Get(tc))
            self.assertTrue(np.all(points >= lower))
            self.assertTrue(np.all(points <= upper))
            extent = UsdGeom.BBoxCache(tc, ["default"]).ComputeWorldBound(proxy.GetPrim()).ComputeAlignedRange()
            self.assertFalse(extent.IsEmpty())
        unsupported, _ = self._make_deforming_cloth_stage()
        self.assertFalse(apply_fur_bounds(unsupported, {"grooms": [groom, {**groom, "guideQuery": "Guides"}]}))
        self.assertFalse(unsupported.GetPrimAtPath("/Scene/TestFur"))

    def test_procedural_fur_surface_binding_and_external_density_mask(self):
        import numpy as np
        from PIL import Image
        from pxr import Usd, UsdGeom
        import fur_node

        self.addCleanup(fur_node.reset_fur_mask_cache)
        fur_node.reset_fur_mask_cache()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Left half (u < 0.5) = 0, Right half (u >= 0.5) = 255
            mask_path = os.path.join(tmpdir, "density_mask.png")
            arr = np.zeros((64, 64), dtype=np.uint8)
            arr[:, 34:] = 255
            Image.fromarray(arr, mode="L").save(mask_path)

            stage, _ = self._make_deforming_cloth_stage()
            cfg = {
                "grooms": [
                    {
                        "id": "g1",
                        "name": "CollarFur",
                        "enabled": True,
                        "mode": "generate",
                        "surfaceMeshPath": "/Scene/Cloth",
                        "outputPrimPath": "/Scene/CollarFur",
                        "density": 400,
                        "length": 0.05,
                        "lengthJitter": 0.0,
                        "segments": 4,
                        "width": 0.001,
                        "taper": 0.5,
                        "rootScale": 1.0,
                        "clumpStrength": 0.2,
                        "clumpCount": 16,
                        "frizz": 0.05,
                        "frizzFreq": 2.0,
                        "bend": 0.1,
                        "seed": 7,
                    }
                ],
                "textureAssignments": [
                    {
                        "id": "a1",
                        "enabled": True,
                        "groomId": "g1",
                        "parameter": "density",
                        "textureDependencyId": "dep_mask",
                        "channel": "luma",
                        "invert": False,
                        "strength": 1.0,
                        "resolution": 64,
                    }
                ],
                "hideFurWhilePainting": False,
            }
            fur_node.apply_fur(stage, cfg, dep_paths={"dep_mask": mask_path}, node_id="fur1")

            fur_prim = stage.GetPrimAtPath("/Scene/CollarFur")
            self.assertTrue(fur_prim.IsValid())
            bc = UsdGeom.BasisCurves(fur_prim)
            counts = np.asarray(bc.GetCurveVertexCountsAttr().Get(), dtype=np.int32)
            self.assertGreater(len(counts), 50)
            pts_f1 = np.asarray(bc.GetPointsAttr().Get(Usd.TimeCode(1.0)), dtype=np.float32)
            pts_f5 = np.asarray(bc.GetPointsAttr().Get(Usd.TimeCode(5.0)), dtype=np.float32)
            roots_f1 = pts_f1[::4]
            roots_f5 = pts_f5[::4]
            # Density mask kept roots on the +X half (u >= 0.5 -> x >= 0.0)
            self.assertGreater(float(np.min(roots_f1[:, 0])), -0.02)
            # Frame 5 cloth moved by (+1.0, +0.4, 0.0)
            delta = roots_f5 - roots_f1
            self.assertTrue(np.allclose(delta, [1.0, 0.4, 0.0], atol=1e-3), f"fur did not follow cloth: {delta[0]}")

    def test_existing_groom_binding_and_uv_mask_painting_save(self):
        import numpy as np
        from PIL import Image
        from pxr import Gf, Usd, UsdGeom, Vt
        import fur_node

        self.addCleanup(fur_node.reset_fur_mask_cache)
        fur_node.reset_fur_mask_cache()

        stage, _ = self._make_deforming_cloth_stage()
        existing = UsdGeom.BasisCurves.Define(stage, "/Scene/ExistingCoatFur")
        existing.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
        existing.CreateCurveVertexCountsAttr().Set(Vt.IntArray([3]))
        existing.CreatePointsAttr().Set(Vt.Vec3fArray([
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 0.03, 0.0),
            Gf.Vec3f(0.0, 0.06, 0.0),
        ]))

        cfg = {
            "grooms": [
                {
                    "id": "g_ex",
                    "name": "Existing",
                    "enabled": True,
                    "mode": "existing",
                    "groomQuery": "*ExistingCoatFur*",
                    "surfaceMeshPath": "/Scene/Cloth",
                }
            ],
            "textureAssignments": [
                {
                    "id": "a_paint",
                    "enabled": True,
                    "groomId": "",
                    "parameter": "density",
                    "textureDependencyId": "",
                    "channel": "luma",
                    "invert": False,
                    "strength": 1.0,
                    "resolution": 64,
                }
            ],
            "hideFurWhilePainting": True,
        }

        # 1. Existing groom binds to deforming cloth and respects hideFurWhilePainting
        fur_node.apply_fur(stage, cfg, dep_paths={}, node_id="fur2", painting_active=True)
        self.assertEqual(UsdGeom.Imageable(existing.GetPrim()).GetVisibilityAttr().Get(), UsdGeom.Tokens.invisible)
        p5 = np.asarray(existing.GetPointsAttr().Get(Usd.TimeCode(5.0)), dtype=np.float32)
        self.assertTrue(np.allclose(p5[0], [1.0, 0.4, 0.0], atol=1e-4))

        # 2. Paint 3D brush onto center of cloth -> UV mask becomes non-zero -> save PNG -> clear -> undo
        cam = {
            "origin": (0.0, 2.0, 0.0),
            "forward": (0.0, -1.0, 0.0),
            "right": (1.0, 0.0, 0.0),
            "up": (0.0, 0.0, -1.0),
            "tan_half_fov": 0.4142,
            "aspect": 1.0,
        }
        res = fur_node.step_fur_mask_brush(
            stage, cfg, {}, "fur2",
            {"assignmentId": "a_paint", "action": "paint", "nx": 0.5, "ny": 0.5, "radius": 0.25, "strength": 1.0, "falloff": 0.3, "value": 1.0, "newStroke": True},
            cam, frame=1.0,
        )
        self.assertTrue(res["ok"] and res["changed"])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = os.path.join(tmpdir, "painted_mask.png")
            saved = fur_node.save_fur_mask_png("fur2", "a_paint", out_png, resolution=64)
            self.assertTrue(os.path.isfile(saved["savedPath"]))
            img_arr = np.asarray(Image.open(out_png), dtype=np.uint8)
            self.assertEqual(img_arr.shape, (128, 128))
            self.assertGreater(int(img_arr.max()), 200)
            self.assertEqual(int(img_arr[0, 0]), 0)

        # Clear mask resets to 0
        clr = fur_node.step_fur_mask_brush(stage, cfg, {}, "fur2", {"assignmentId": "a_paint", "action": "clear"}, cam)
        self.assertTrue(clr["ok"] and clr["changed"])
        self.assertEqual(float(fur_node._LIVE_FUR_MASKS[("fur2", "a_paint")]["img"].max()), 0.0)

    def test_curves_fur_interpolates_guide_curves_and_hides_guides(self):
        import numpy as np
        from pxr import Gf, Usd, UsdGeom, Vt
        import fur_node

        self.addCleanup(fur_node.reset_fur_mask_cache)
        fur_node.reset_fur_mask_cache()
        stage, _ = self._make_deforming_cloth_stage()

        # 2 guides with distinct lengths (0.04m vs 0.16m), orthogonal flows (+X vs +Z), and constant width (0.004)
        guides = UsdGeom.BasisCurves.Define(stage, "/Scene/GuideCurves")
        guides.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
        guides.CreateCurveVertexCountsAttr().Set(Vt.IntArray([3, 3]))
        guides.CreatePointsAttr().Set(Vt.Vec3fArray([
            Gf.Vec3f(-0.4, 0.0, 0.0), Gf.Vec3f(-0.38, 0.015, 0.0), Gf.Vec3f(-0.36, 0.02, 0.0),
            Gf.Vec3f(0.4, 0.0, 0.0), Gf.Vec3f(0.4, 0.06, 0.06), Gf.Vec3f(0.4, 0.08, 0.12),
        ]))
        guides.CreateWidthsAttr().Set(Vt.FloatArray([0.004]))
        guides.SetWidthsInterpolation(UsdGeom.Tokens.constant)

        cfg = {
            "grooms": [
                {
                    "id": "g_guided",
                    "name": "GuidedFur",
                    "enabled": True,
                    "mode": "generate",
                    "surfaceMeshPath": "/Scene/Cloth",
                    "outputPrimPath": "/Scene/GuidedCurvesFur",
                    "guideQuery": "*GuideCurves*",
                    "hideGuides": True,
                    "density": 400,
                    "length": 0.04,
                    "lengthJitter": 0.0,
                    "width": 0.0005,
                    "segments": 4,
                    "clumpStrength": 0.0,
                    "frizz": 0.0,
                }
            ],
            "textureAssignments": [],
        }
        fur_node.apply_fur(stage, cfg, dep_paths={}, node_id="fur_g")

        # Guides hidden when hideGuides=True
        self.assertEqual(UsdGeom.Imageable(guides.GetPrim()).GetVisibilityAttr().Get(), UsdGeom.Tokens.invisible)

        prim = stage.GetPrimAtPath("/Scene/GuidedCurvesFur")
        self.assertTrue(prim.IsValid() and prim.IsA(UsdGeom.BasisCurves))
        bc = UsdGeom.BasisCurves(prim)
        # Inherited guide width (~0.004 instead of 0.0005) and authored root UVs for MaterialX Root UV
        w = np.asarray(bc.GetWidthsAttr().Get(), dtype=np.float32)
        self.assertGreater(float(np.median(w)), 0.003)
        pv_api = UsdGeom.PrimvarsAPI(prim)
        self.assertTrue(pv_api.HasPrimvar("groom_root_uv"))
        ruv = np.asarray(pv_api.GetPrimvar("groom_root_uv").Get(), dtype=np.float32)
        self.assertEqual(ruv.shape, (400, 2))
        self.assertGreaterEqual(float(ruv.min()), 0.0)
        self.assertLessEqual(float(ruv.max()), 1.0)

        # Smoothly interpolated strand lengths from left guide (~0.04m) through middle to right guide (~0.16m)
        pts = np.asarray(bc.GetPointsAttr().Get(Usd.TimeCode(1.0)), dtype=np.float32).reshape(400, 4, 3)
        roots = pts[:, 0, :]
        lens = np.linalg.norm(pts[:, -1, :] - roots, axis=1)
        left_len = float(np.median(lens[roots[:, 0] < -0.25]))
        mid_len = float(np.median(lens[np.abs(roots[:, 0]) < 0.1]))
        right_len = float(np.median(lens[roots[:, 0] > 0.25]))
        self.assertLess(left_len, mid_len)
        self.assertLess(mid_len, right_len)

        # Follows deforming cloth across time samples
        pts5 = np.asarray(bc.GetPointsAttr().Get(Usd.TimeCode(5.0)), dtype=np.float32).reshape(400, 4, 3)
        self.assertTrue(np.allclose(pts5[:, 0, :] - roots, [1.0, 0.4, 0.0], atol=1e-3))

        # Persists sublayer:surfaceBinding:* metadata so downstream Pose/Character nodes keep following
        self.assertTrue(prim.HasRelationship("sublayer:surfaceBinding:mesh"))
        self.assertTrue(prim.HasAttribute("sublayer:surfaceBinding:triangles"))
        self.assertTrue(prim.HasAttribute("sublayer:surfaceBinding:barycentric"))
        self.assertTrue(prim.HasAttribute("sublayer:surfaceBinding:coordinates"))
        cloth_mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Scene/Cloth"))
        cloth_mesh.GetPointsAttr().Set(
            [Gf.Vec3f(v[0] + 2.5, v[1] - 0.3, v[2]) for v in cloth_mesh.GetPointsAttr().Get(Usd.TimeCode(1.0))],
            Usd.TimeCode(9.0),
        )
        import usd_graph
        usd_graph.update_surface_bound_hair(stage, 9.0, all_timecodes=True)
        pts9 = np.asarray(bc.GetPointsAttr().Get(Usd.TimeCode(9.0)), dtype=np.float32).reshape(400, 4, 3)
        self.assertTrue(np.allclose(pts9[:, 0, :] - roots, [2.5, -0.3, 0.0], atol=1e-3))


if __name__ == "__main__":
    unittest.main()
