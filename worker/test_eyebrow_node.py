import unittest
import numpy as np


def _build_curved_brow_stage():
    from pxr import Gf, Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.Xform.Define(stage, "/Scene")
    mesh = UsdGeom.Mesh.Define(stage, "/Scene/Head")

    # Build a curved cylindrical brow-ridge patch spanning X in [-0.08, 0.08], Y in [-0.04, 0.04]
    nx, ny = 24, 12
    xs = np.linspace(-0.08, 0.08, nx)
    ys = np.linspace(-0.04, 0.04, ny)
    verts = []
    for y in ys:
        for x in xs:
            z = 0.10 - 0.8 * (x * x) - 0.4 * (y * y)
            verts.append(Gf.Vec3f(float(x), float(y), float(z)))
    fvc = []
    fvi = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            i0 = iy * nx + ix
            i1 = i0 + 1
            i2 = i0 + nx + 1
            i3 = i0 + nx
            fvc.append(4)
            fvi.extend([i0, i1, i2, i3])
    mesh.CreatePointsAttr(Vt.Vec3fArray(verts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(fvc))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(fvi))
    return stage


class EyebrowAndEyelashTests(unittest.TestCase):
    def test_eyebrow_generation_and_mirror(self):
        from eyebrow_node import apply_eyebrow, project_eyebrow_point
        from pxr import UsdGeom

        stage = _build_curved_brow_stage()
        p0 = project_eyebrow_point(stage, "/Scene/Head", [0.015, 0.012, 0.10])
        p1 = project_eyebrow_point(stage, "/Scene/Head", [0.035, 0.018, 0.095])
        p2 = project_eyebrow_point(stage, "/Scene/Head", [0.055, 0.014, 0.090])
        self.assertIn("triIndex", p0)

        cfg = {
            "targetPrim": "/Scene/Head",
            "points": [
                {"worldPos": p0["worldPos"], "triIndex": p0["triIndex"], "barycentric": p0["barycentric"], "widthScale": 1.0},
                {"worldPos": p1["worldPos"], "triIndex": p1["triIndex"], "barycentric": p1["barycentric"], "widthScale": 1.0},
                {"worldPos": p2["worldPos"], "triIndex": p2["triIndex"], "barycentric": p2["barycentric"], "widthScale": 0.8},
            ],
            "mirrorEnabled": True,
            "mirrorBeforeRandom": True,
            "density": 80,
            "strayEnabled": True,
            "strayRatio": 0.2,
            "collisionPushOut": True,
        }
        res = apply_eyebrow(stage, cfg, node_id="test")
        self.assertGreater(res["strandCount"], 160)
        curves_prim = stage.GetPrimAtPath(res["curvesPath"])
        self.assertTrue(curves_prim.IsValid())
        curves = UsdGeom.BasisCurves(curves_prim)
        pts = np.asarray(curves.GetPointsAttr().Get(), dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(pts)))
        # Should span both +X and -X because of mirror
        self.assertGreater(float(np.max(pts[:, 0])), 0.01)
        self.assertLess(float(np.min(pts[:, 0])), -0.01)

    def test_eyelash_upper_and_lower(self):
        from eyebrow_node import apply_eyelash, project_eyebrow_point
        from pxr import UsdGeom

        stage = _build_curved_brow_stage()
        u0 = project_eyebrow_point(stage, "/Scene/Head", [0.018, 0.002, 0.10])
        u1 = project_eyebrow_point(stage, "/Scene/Head", [0.035, 0.005, 0.095])
        u2 = project_eyebrow_point(stage, "/Scene/Head", [0.050, 0.002, 0.090])
        l0 = project_eyebrow_point(stage, "/Scene/Head", [0.018, -0.004, 0.10])
        l1 = project_eyebrow_point(stage, "/Scene/Head", [0.035, -0.006, 0.095])
        l2 = project_eyebrow_point(stage, "/Scene/Head", [0.050, -0.004, 0.090])

        cfg = {
            "targetPrim": "/Scene/Head",
            "upperPoints": [
                {"worldPos": u0["worldPos"], "triIndex": u0["triIndex"], "barycentric": u0["barycentric"], "widthScale": 1.0},
                {"worldPos": u1["worldPos"], "triIndex": u1["triIndex"], "barycentric": u1["barycentric"], "widthScale": 1.0},
                {"worldPos": u2["worldPos"], "triIndex": u2["triIndex"], "barycentric": u2["barycentric"], "widthScale": 1.0},
            ],
            "lowerPoints": [
                {"worldPos": l0["worldPos"], "triIndex": l0["triIndex"], "barycentric": l0["barycentric"], "widthScale": 1.0},
                {"worldPos": l1["worldPos"], "triIndex": l1["triIndex"], "barycentric": l1["barycentric"], "widthScale": 1.0},
                {"worldPos": l2["worldPos"], "triIndex": l2["triIndex"], "barycentric": l2["barycentric"], "widthScale": 1.0},
            ],
            "upperCount": 30,
            "lowerCount": 20,
            "childrenCount": 2,
            "mirrorEnabled": True,
        }
        res = apply_eyelash(stage, cfg, node_id="test")
        # (30 + 20) * 2 children * 2 mirrored sides = 200 strands
        self.assertEqual(res["strandCount"], 200)
        curves_prim = stage.GetPrimAtPath(res["curvesPath"])
        self.assertTrue(curves_prim.IsValid())
        pts = np.asarray(UsdGeom.BasisCurves(curves_prim).GetPointsAttr().Get(), dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(pts)))

    def test_hair_locks(self):
        from eyebrow_node import apply_hair_locks
        from pxr import UsdGeom

        stage = _build_curved_brow_stage()
        locks = [
            {
                "id": "lock_1",
                "name": "Lock 1",
                "enabled": True,
                "points": [
                    {"worldPos": [0.02, 0.03, 0.09], "widthScale": 1.0},
                    {"worldPos": [0.04, 0.01, 0.08], "widthScale": 1.2},
                    {"worldPos": [0.05, -0.02, 0.07], "widthScale": 0.6},
                ],
                "mirrorEnabled": True,
                "strandCount": 40,
                "lockRadius": 0.01,
                "widthScale": 1.5,
            }
        ]
        res = apply_hair_locks(stage, locks, node_id="test")
        self.assertEqual(res["strandCount"], 80)
        curves_prim = stage.GetPrimAtPath(res["curvesPath"])
        self.assertTrue(curves_prim.IsValid())
        pts = np.asarray(UsdGeom.BasisCurves(curves_prim).GetPointsAttr().Get(), dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(pts)))
        # Verify every lock strand root (CV 0 of each 16-CV strand) is snapped to the head mesh surface
        from eyebrow_node import _extract_world_mesh, project_points_to_mesh
        mesh_data = _extract_world_mesh(stage.GetPrimAtPath("/Scene/Head"))
        roots = pts.reshape(80, 16, 3)[:, 0, :].astype(np.float64)
        proj, _, _, _ = project_points_to_mesh(mesh_data, roots)
        max_err = float(np.max(np.linalg.norm(roots - proj, axis=1)))
        self.assertLess(max_err, 1e-4)

    def test_adding_lock_preserves_existing_lock_on_separate_mesh(self):
        from pxr import Gf, Sdf, UsdGeom
        from eyebrow_node import apply_hair_locks

        stage = _build_curved_brow_stage()
        Sdf.CopySpec(stage.GetRootLayer(), Sdf.Path("/Scene/Head"), stage.GetRootLayer(), Sdf.Path("/Scene/OtherHead"))
        UsdGeom.Xformable(stage.GetPrimAtPath("/Scene/OtherHead")).AddTranslateOp().Set(Gf.Vec3d(1, 0, 0))
        first = {
            "id": "first", "targetPrim": "/Scene/Head", "strandCount": 12, "seed": 1,
            "points": [{"worldPos": [0.02, 0.03, 0.09]}, {"worldPos": [0.04, 0.01, 0.08]}],
        }
        second = {
            **first, "id": "second", "targetPrim": "/Scene/OtherHead", "seed": 2,
            "points": [{"worldPos": [1.02, 0.03, 0.09]}, {"worldPos": [1.04, 0.01, 0.08]}],
        }
        original = apply_hair_locks(stage, [first])
        expected = np.array(UsdGeom.BasisCurves.Get(stage, original["curvesPath"]).GetPointsAttr().Get())
        combined = apply_hair_locks(stage, [first, second])
        points = np.array(UsdGeom.BasisCurves.Get(stage, combined["curvesPath"]).GetPointsAttr().Get())
        self.assertEqual(combined["strandCount"], 24)
        np.testing.assert_array_equal(points[:len(expected)], expected)
        self.assertGreater(float(points[len(expected):, 0].mean()), 0.9)

    def test_downstream_hair_node_keeps_upstream_lock_geometry_and_scope(self):
        import tempfile
        from pathlib import Path
        from pxr import UsdGeom
        from usd_graph import compile_graph

        first = {
            "id": "first", "strandCount": 12, "seed": 1,
            "points": [{"worldPos": [0.02, 0.03, 0.09]}, {"worldPos": [0.04, 0.01, 0.08]}],
        }
        second = {
            **first, "id": "second", "seed": 2,
            "points": [{"worldPos": [-0.02, 0.03, 0.09]}, {"worldPos": [-0.04, 0.01, 0.08]}],
        }
        with tempfile.TemporaryDirectory() as folder:
            source_path = str(Path(folder) / "scalp.usda")
            source = _build_curved_brow_stage()
            source.SetDefaultPrim(source.GetPrimAtPath("/Scene"))
            source.GetRootLayer().Export(source_path)
            graph = {
                "dependencies": [{"id": "asset", "path": source_path, "kind": "usd"}],
                "nodes": [
                    {"id": "source", "operation": "source", "inputDependencyId": "asset"},
                    {"id": "upstream", "operation": "hair", "hair": {"hairLocks": [first]}},
                    {"id": "downstream", "operation": "hair", "hair": {"hairLocks": [second]}},
                ],
                "edges": [
                    {"id": "a", "source": "source", "target": "upstream"},
                    {"id": "b", "source": "upstream", "target": "downstream"},
                ],
                "targetNodeId": "upstream",
            }
            upstream, keepalive, _ = compile_graph(graph)
            original = next(p for p in upstream.Traverse() if p.IsA(UsdGeom.BasisCurves))
            path = original.GetPath()
            original_points = np.asarray(UsdGeom.BasisCurves(original).GetPointsAttr().Get()).copy()
            from usd_graph import has_foreign_hair_lock_scope
            self.assertFalse(has_foreign_hair_lock_scope(upstream, graph))
            self.assertTrue(has_foreign_hair_lock_scope(upstream, {"nodes": [graph["nodes"][-1]]}))
            graph["targetNodeId"] = "downstream"
            downstream, keepalive, _ = compile_graph(graph)
            curves = [p for p in downstream.Traverse() if p.IsA(UsdGeom.BasisCurves)]
            self.assertEqual(len(curves), 2)
            np.testing.assert_array_equal(np.asarray(UsdGeom.BasisCurves.Get(downstream, path).GetPointsAttr().Get()), original_points)
            new_curve = next(p for p in curves if p.GetPath() != path)
            self.assertEqual(str(new_curve.GetParent().GetPath()), "/Scene/HairLocks_Groom_downstream")

    def test_downstream_material_binding_reuses_generated_hair_layer(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from pxr import UsdGeom, UsdShade
        import eyebrow_node
        import prim_item_cache
        from usd_graph import compile_graph

        source = _build_curved_brow_stage()
        source.SetDefaultPrim(source.GetPrimAtPath("/Scene"))
        UsdShade.Material.Define(source, "/Scene/MatA")
        UsdShade.Material.Define(source, "/Scene/MatB")
        lock = {
            "id": "material-cache-test", "strandCount": 12, "targetPrim": "/Scene/Scene/Head",
            "points": [{"worldPos": [0.02, 0.03, 0.09]}, {"worldPos": [0.04, 0.01, 0.08]}],
        }
        with tempfile.TemporaryDirectory() as folder:
            asset = str(Path(folder) / "scalp.usda")
            source.GetRootLayer().Export(asset)
            graph = {
                "dependencies": [{"id": "asset", "path": asset, "kind": "usd"}],
                "nodes": [
                    {"id": "source", "operation": "source", "inputDependencyId": "asset", "instanced": False},
                    {"id": "hair", "operation": "hair", "hair": {"simEnabled": True, "simMode": "groom_only", "hairLocks": [lock]}},
                    {"id": "material", "operation": "material_bind", "materialBindings": [
                        {"targetQuery": "/Scene/Scene/Head", "materialPath": "/Scene/Scene/MatA"}
                    ]},
                ],
                "edges": [{"id": "a", "source": "source", "target": "hair"}, {"id": "b", "source": "hair", "target": "material"}],
                "targetNodeId": "material",
            }
            prim_item_cache.clear_item_cache("hair_locks")
            # Exercise the live node's generation path without a GPU dependency.
            with patch("hair_sim.apply_hair_simulation"), patch.object(eyebrow_node, "apply_hair_locks", wraps=eyebrow_node.apply_hair_locks) as generate, patch.object(prim_item_cache, "_shared_items_root", return_value=folder):
                first, keep, _ = compile_graph(graph, interactive_hair=True)
                curve = next(p for p in first.Traverse() if p.IsA(UsdGeom.BasisCurves))
                points = np.asarray(UsdGeom.BasisCurves(curve).GetPointsAttr().Get()).copy()
                self.assertEqual(generate.call_count, 1)
                graph["nodes"][-1]["materialBindings"][0]["materialPath"] = "/Scene/Scene/MatB"
                second, keep2, _ = compile_graph(graph, interactive_hair=True)
                self.assertEqual(generate.call_count, 1)
                np.testing.assert_array_equal(np.asarray(UsdGeom.BasisCurves.Get(second, curve.GetPath()).GetPointsAttr().Get()), points)
                head = second.GetPrimAtPath("/Scene/Scene/Head")
                self.assertEqual(str(UsdShade.MaterialBindingAPI(head).ComputeBoundMaterial()[0].GetPath()), "/Scene/Scene/MatB")
                lock["points"][1]["worldPos"][0] += 0.01
                third, keep3, _ = compile_graph(graph, interactive_hair=True)
                self.assertEqual(generate.call_count, 2)
                self.assertFalse(np.array_equal(np.asarray(UsdGeom.BasisCurves.Get(third, curve.GetPath()).GetPointsAttr().Get()), points))

    def test_hair_lock_projects_onto_posed_scalp(self):
        from pxr import Gf, Usd, UsdGeom, UsdSkel
        from eyebrow_node import _extract_world_mesh, apply_hair_locks, project_points_to_mesh

        stage = _build_curved_brow_stage()
        UsdSkel.Root.Define(stage, "/Scene")
        skeleton = UsdSkel.Skeleton.Define(stage, "/Scene/Skeleton")
        skeleton.CreateJointsAttr(["head"])
        skeleton.CreateBindTransformsAttr([Gf.Matrix4d(1)])
        skeleton.CreateRestTransformsAttr([Gf.Matrix4d(1)])
        anim = UsdSkel.Animation.Define(stage, "/Scene/Animation")
        anim.CreateJointsAttr(["head"])
        anim.CreateTranslationsAttr().Set([Gf.Vec3f(0, 0, 0)], 0)
        anim.GetTranslationsAttr().Set([Gf.Vec3f(1, 0, 0)], 1)
        anim.CreateRotationsAttr().Set([Gf.Quatf(1)])
        anim.CreateScalesAttr().Set([Gf.Vec3h(1)])
        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        scalp = stage.GetPrimAtPath("/Scene/Head")
        bind = UsdSkel.BindingAPI.Apply(scalp)
        bind.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
        bind.CreateJointIndicesPrimvar(True, 1).Set([0])
        bind.CreateJointWeightsPrimvar(True, 1).Set([1.0])

        rest = _extract_world_mesh(scalp, Usd.TimeCode(0))
        posed = _extract_world_mesh(scalp, Usd.TimeCode(1))
        np.testing.assert_allclose(posed["verts"] - rest["verts"], np.broadcast_to([1, 0, 0], posed["verts"].shape))
        from viewport_bounds import raycast_prim_hit, raycast_stage_mesh_hit
        origin = (1.02, 0.03, 0.3)
        direction = (0, 0, -1)
        self.assertIsNone(raycast_prim_hit(stage, "/Scene/Head", origin, direction, 0.0))
        hit = raycast_prim_hit(stage, "/Scene/Head", origin, direction, 1.0)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["point"][0], 1.02, places=5)
        np.testing.assert_allclose(hit["mirrorFrame"]["origin"], [1, 0, 0])
        all_mesh_hit = raycast_stage_mesh_hit(stage, origin, direction, Usd.TimeCode(1))
        self.assertEqual(all_mesh_hit, hit)
        locks = [{
            "id": "posed", "targetPrim": "/Scene/Head", "strandCount": 12,
            "points": [{"worldPos": [1.02, 0.03, 0.09]}, {"worldPos": [1.04, 0.01, 0.08]}],
        }]
        result = apply_hair_locks(stage, locks, time_code=Usd.TimeCode(1))
        points = np.asarray(UsdGeom.BasisCurves.Get(stage, result["curvesPath"]).GetPointsAttr().Get())
        roots = points.reshape(12, 16, 3)[:, 0, :]
        self.assertGreater(float(roots[:, 0].min()), 0.9)
        projected, _, _, _ = project_points_to_mesh(posed, roots)
        self.assertLess(float(np.max(np.linalg.norm(projected - roots, axis=1))), 1e-4)

        mirrored = apply_hair_locks(stage, [{**locks[0], "mirrorEnabled": True}], time_code=Usd.TimeCode(1))
        mirrored_points = np.asarray(UsdGeom.BasisCurves.Get(stage, mirrored["curvesPath"]).GetPointsAttr().Get())
        mirrored_roots = mirrored_points.reshape(-1, 16, 3)[:, 0, :]
        self.assertLess(float(mirrored_roots[:, 0].min()), 1.0)
        self.assertGreater(float(mirrored_roots[:, 0].max()), 1.0)
        self.assertGreater(float(mirrored_roots[:, 0].min()), 0.9)

        # A downstream Hair node must bind the already posed curves against
        # the evaluated surface, preserving their shape at the binding frame.
        from usd_graph import _apply_hair_surface_binding, update_surface_bound_hair
        bound_curve = UsdGeom.BasisCurves.Get(stage, mirrored["curvesPath"])
        self.assertTrue(_apply_hair_surface_binding(stage, {
            "surfaceBindings": [{"groomQuery": str(bound_curve.GetPath()), "targetMeshPath": "/Scene/Head"}],
        }, frame=1))
        np.testing.assert_allclose(np.asarray(bound_curve.GetPointsAttr().Get(1)), mirrored_points, atol=1e-6)
        anim.GetTranslationsAttr().Set([Gf.Vec3f(2, 0, 0)], 2)
        update_surface_bound_hair(stage, frame=2)
        np.testing.assert_allclose(np.asarray(bound_curve.GetPointsAttr().Get(2)), mirrored_points + [1, 0, 0], atol=2e-5)

        # Exercise the graph's frame and cache path as well as the generator.
        import tempfile
        from pathlib import Path
        from usd_graph import compile_graph
        stage.RemovePrim(result["curvesPath"])
        stage.RemovePrim("/Scene/HairLocks_Groom")
        stage.SetDefaultPrim(stage.GetPrimAtPath("/Scene"))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "posed-scalp.usda")
            stage.GetRootLayer().Export(path)
            graph = {
                "dependencies": [{"id": "asset", "path": path, "kind": "usd"}],
                "nodes": [
                    {"id": "source", "operation": "source", "inputDependencyId": "asset"},
                    {"id": "hair", "operation": "hair", "hair": {"hairLocks": [{**locks[0], "targetPrim": "/Scene/Scene/Head"}]}},
                ],
                "edges": [{"id": "a", "source": "source", "target": "hair"}],
                "targetNodeId": "hair",
            }
            posed_stage, keepalive, _ = compile_graph(graph, frame=1)
            posed_curve = next(p for p in posed_stage.Traverse() if p.IsA(UsdGeom.BasisCurves))
            posed_points = np.asarray(UsdGeom.BasisCurves(posed_curve).GetPointsAttr().Get()).copy()
            rest_stage, keepalive, _ = compile_graph(graph, frame=0)
            rest_curve = next(p for p in rest_stage.Traverse() if p.IsA(UsdGeom.BasisCurves))
            rest_points = np.asarray(UsdGeom.BasisCurves(rest_curve).GetPointsAttr().Get())
            self.assertGreater(float(posed_points[0, 0] - rest_points[0, 0]), 0.8)

    def test_raycast_stage_mesh_hit_ignores_groom_and_hair_curves(self):
        from eyebrow_node import apply_eyebrow, project_eyebrow_point
        from viewport_bounds import is_excluded_mesh_pick, raycast_stage_mesh_hit
        from pxr import Gf, Usd, UsdGeom, Vt

        stage = _build_curved_brow_stage()
        p0 = project_eyebrow_point(stage, "/Scene/Head", [0.015, 0.012, 0.10])
        p1 = project_eyebrow_point(stage, "/Scene/Head", [0.045, 0.015, 0.095])
        brow_res = apply_eyebrow(
            stage,
            {
                "targetPrim": "/Scene/Head",
                "points": [
                    {"worldPos": p0["worldPos"], "triIndex": p0["triIndex"], "barycentric": p0["barycentric"], "widthScale": 1.0},
                    {"worldPos": p1["worldPos"], "triIndex": p1["triIndex"], "barycentric": p1["barycentric"], "widthScale": 1.0},
                ],
                "density": 120,
            },
            node_id="Groom",
        )
        # Also author scalp BasisCurves, an invisible mesh, and a light mesh directly in front of /Scene/Head
        scalp_hair = UsdGeom.BasisCurves.Define(stage, "/Scene/ScalpHair")
        scalp_hair.CreateCurveVertexCountsAttr(Vt.IntArray([2]))
        scalp_hair.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(0.03, 0.013, 0.14), Gf.Vec3f(0.03, 0.013, 0.12)]))

        hidden_mesh = UsdGeom.Mesh.Define(stage, "/Scene/HiddenProxy")
        hidden_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(-0.1, -0.1, 0.2), Gf.Vec3f(0.1, -0.1, 0.2), Gf.Vec3f(0.0, 0.1, 0.2)]))
        hidden_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3]))
        hidden_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2]))
        hidden_mesh.MakeInvisible()

        light_mesh = UsdGeom.Mesh.Define(stage, "/Scene/StudioLightCard")
        light_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(-0.1, -0.1, 0.22), Gf.Vec3f(0.1, -0.1, 0.22), Gf.Vec3f(0.0, 0.1, 0.22)]))
        light_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3]))
        light_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2]))

        self.assertTrue(is_excluded_mesh_pick(stage, brow_res["curvesPath"]))
        self.assertTrue(is_excluded_mesh_pick(stage, "/Scene/ScalpHair"))
        self.assertTrue(is_excluded_mesh_pick(stage, "/Scene/StudioLightCard"))
        self.assertFalse(is_excluded_mesh_pick(stage, "/Scene/Head"))

        hit = raycast_stage_mesh_hit(
            stage,
            (0.03, 0.013, 0.5),
            (0.0, 0.0, -1.0),
            Usd.TimeCode.Default(),
            preferred_prim="/Scene/Head",
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit["meshPath"], "/Scene/Head")
        expected_z = 0.10 - 0.8 * (0.03 ** 2) - 0.4 * (0.013 ** 2)
        self.assertAlmostEqual(hit["point"][0], 0.03, places=4)
        self.assertAlmostEqual(hit["point"][1], 0.013, places=4)
        self.assertAlmostEqual(hit["point"][2], expected_z, places=4)

    def test_eyelash_length_variation_and_clump_spikes(self):
        from eyebrow_node import apply_eyelash, project_eyebrow_point
        from pxr import UsdGeom

        stage = _build_curved_brow_stage()
        u0 = project_eyebrow_point(stage, "/Scene/Head", [0.018, 0.002, 0.10])
        u1 = project_eyebrow_point(stage, "/Scene/Head", [0.035, 0.005, 0.095])
        u2 = project_eyebrow_point(stage, "/Scene/Head", [0.050, 0.002, 0.090])
        base_pts = [
            {"worldPos": u0["worldPos"], "triIndex": u0["triIndex"], "barycentric": u0["barycentric"], "widthScale": 1.0},
            {"worldPos": u1["worldPos"], "triIndex": u1["triIndex"], "barycentric": u1["barycentric"], "widthScale": 1.0},
            {"worldPos": u2["worldPos"], "triIndex": u2["triIndex"], "barycentric": u2["barycentric"], "widthScale": 1.0},
        ]

        def _arc_lengths(cfg_extra):
            cfg = {
                "targetPrim": "/Scene/Head",
                "upperPoints": base_pts,
                "lowerPoints": [],
                "upperCount": 60,
                "childrenCount": 2,
                "mirrorEnabled": False,
                "clump": 0.65,
                "clumpCount": 10,
                "seed": 7,
                **cfg_extra,
            }
            res = apply_eyelash(stage, cfg, node_id="lash_var")
            curves = UsdGeom.BasisCurves(stage.GetPrimAtPath(res["curvesPath"]))
            counts = np.asarray(curves.GetCurveVertexCountsAttr().Get(), dtype=np.int32)
            pts = np.asarray(curves.GetPointsAttr().Get(), dtype=np.float64).reshape(len(counts), int(counts[0]), 3)
            widths = np.asarray(curves.GetWidthsAttr().Get(), dtype=np.float64).reshape(len(counts), int(counts[0]))
            dc = np.asarray(UsdGeom.PrimvarsAPI(curves).GetPrimvar("displayColor").Get(), dtype=np.float32)
            lens = np.sum(np.linalg.norm(np.diff(pts, axis=1), axis=2), axis=1)
            return lens, widths, dc, pts

        lens_var, widths_var, dc_var, pts_var = _arc_lengths({"lengthVariation": 0.6})
        lens_uni, _, _, _ = _arc_lengths({"lengthVariation": 0.0})

        self.assertTrue(np.all(np.isfinite(pts_var)))
        # Multi-tier length variation produces tall hero spikes vs short filler lashes
        p95_var = float(np.percentile(lens_var, 95))
        p25_var = float(np.percentile(lens_var, 25))
        self.assertGreater(p95_var, p25_var * 1.45)
        self.assertGreater(float(np.std(lens_var)), float(np.std(lens_uni)) * 1.15)

        # Widths taper monotonically from root to tip and vary across strands
        self.assertTrue(np.all(np.diff(widths_var, axis=1) <= 1e-9))
        self.assertGreater(float(np.std(widths_var[:, 0])), 0.0)

        # displayColor primvar matches vertex count and stays within [0, 1]
        self.assertEqual(dc_var.shape[0], pts_var.shape[0] * pts_var.shape[1])
        self.assertTrue(np.all(np.isfinite(dc_var)))
        self.assertGreaterEqual(float(np.min(dc_var)), 0.0)
        self.assertLessEqual(float(np.max(dc_var)), 1.0)

    def test_cfg_hash_tag_matches_between_int_and_integral_float_json(self):
        from pxr import Usd
        from eyebrow_node import apply_eyebrow, apply_eyelash, apply_hair_locks

        pts_int = [
            {"worldPos": [-0.04, 0.05, 0.09], "widthScale": 1},
            {"worldPos": [-0.02, 0.055, 0.092], "widthScale": 1},
            {"worldPos": [0.0, 0.05, 0.09], "widthScale": 1},
        ]
        pts_flt = [
            {"worldPos": [-0.04, 0.05, 0.09], "widthScale": 1.0},
            {"worldPos": [-0.02, 0.055, 0.092], "widthScale": 1.0},
            {"worldPos": [0.0, 0.05, 0.09], "widthScale": 1.0},
        ]

        # Hair locks: JS sends curlFrequency=2, braidTwists=6, widthScale=1; Rust saves 2.0, 6.0, 1.0
        st_lock_int = Usd.Stage.CreateInMemory()
        st_lock_flt = Usd.Stage.CreateInMemory()
        lock_base = {"id": "lk1", "name": "Lock 1", "enabled": True, "strandCount": 24, "seed": 5}
        r_lock_int = apply_hair_locks(
            st_lock_int,
            [{**lock_base, "points": pts_int, "curlFrequency": 2, "braidTwists": 6, "widthScale": 1}],
        )
        r_lock_flt = apply_hair_locks(
            st_lock_flt,
            [{**lock_base, "points": pts_flt, "curlFrequency": 2.0, "braidTwists": 6.0, "widthScale": 1.0}],
        )
        self.assertEqual(r_lock_int["curvesPath"], r_lock_flt["curvesPath"])

        # Eyebrow & eyelash
        st_b1 = _build_curved_brow_stage()
        st_b2 = _build_curved_brow_stage()
        mesh_path = "/Scene/Head"
        brow_base = {"targetPrim": mesh_path, "density": 30, "mirrorEnabled": False, "seed": 3}
        self.assertEqual(
            apply_eyebrow(st_b1, {**brow_base, "points": pts_int, "headWidth": 1, "widthScale": 1})["curvesPath"],
            apply_eyebrow(st_b2, {**brow_base, "points": pts_flt, "headWidth": 1.0, "widthScale": 1.0})["curvesPath"],
        )

        st_l1 = _build_curved_brow_stage()
        st_l2 = _build_curved_brow_stage()
        lash_base = {"targetPrim": mesh_path, "upperCount": 16, "childrenCount": 2, "mirrorEnabled": False, "seed": 7}
        self.assertEqual(
            apply_eyelash(st_l1, {**lash_base, "upperPoints": pts_int, "widthScale": 1})["curvesPath"],
            apply_eyelash(st_l2, {**lash_base, "upperPoints": pts_flt, "widthScale": 1.0})["curvesPath"],
        )

    def test_ovrtx_overlay_stages_preserve_stage_metrics(self):
        import os
        import tempfile
        from pxr import Sdf, Usd, UsdGeom
        import ovrtx_worker

        src = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(src, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(src, 1.0)

        ov = Usd.Stage.CreateInMemory()
        self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(ov), 0.01, places=6)
        ovrtx_worker._copy_stage_metrics(ov, src)

        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "overlay.usdc")
            self.assertTrue(ov.GetRootLayer().Export(out_path))
            reopened = Usd.Stage.Open(out_path)
            self.assertEqual(UsdGeom.GetStageUpAxis(reopened), UsdGeom.Tokens.y)
            self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(reopened), 1.0, places=6)

        # Ensure every CreateInMemory overlay and pose overlay in ovrtx_worker copies metrics
        worker_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ovrtx_worker.py")
        lines = open(worker_src, "r", encoding="utf-8").read().splitlines()
        overlay_sites = [
            i for i, ln in enumerate(lines)
            if "ov_stage = Usd.Stage.CreateInMemory()" in ln
            or "previous_lock_stage = Usd.Stage.CreateInMemory()" in ln
            or 'Sdf.Layer.CreateAnonymous("ovrtx_pose_overlay.usdc")' in ln
        ]
        self.assertEqual(len(overlay_sites), 6)
        for idx in overlay_sites:
            window = "\n".join(lines[idx : idx + 3])
            self.assertIn("_copy_stage_metrics(", window, f"Missing _copy_stage_metrics near line {idx + 1}")

    def test_stable_curves_name_keeps_path_across_edits(self):
        from eyebrow_node import apply_eyebrow, apply_eyelash, apply_hair_locks

        st_b1 = _build_curved_brow_stage()
        st_b2 = _build_curved_brow_stage()
        pts = [{"worldPos": [-0.04, 0.05, 0.09]}, {"worldPos": [-0.02, 0.055, 0.092]}, {"worldPos": [0.0, 0.05, 0.09]}]
        brow_1 = {"targetPrim": "/Scene/Head", "points": pts, "density": 30, "mirrorEnabled": False, "seed": 1}
        brow_2 = {"targetPrim": "/Scene/Head", "points": pts, "density": 60, "mirrorEnabled": False, "seed": 2}
        # Default behavior still produces distinct hashed curve names across edits
        r_b1_def = apply_eyebrow(st_b1, brow_1)
        r_b2_def = apply_eyebrow(st_b2, brow_2)
        self.assertNotEqual(r_b1_def["curvesPath"], r_b2_def["curvesPath"])
        # Supplying curves_name keeps an identical BasisCurves prim path across edits
        st_b3 = _build_curved_brow_stage()
        st_b4 = _build_curved_brow_stage()
        stable_b = r_b1_def["curvesPath"].rsplit("/", 1)[-1]
        self.assertEqual(apply_eyebrow(st_b3, brow_1, curves_name=stable_b)["curvesPath"], r_b1_def["curvesPath"])
        self.assertEqual(apply_eyebrow(st_b4, brow_2, curves_name=stable_b)["curvesPath"], r_b1_def["curvesPath"])

        lash_1 = {"targetPrim": "/Scene/Head", "upperPoints": pts, "upperCount": 14, "childrenCount": 2, "mirrorEnabled": False, "seed": 5}
        lash_2 = {"targetPrim": "/Scene/Head", "upperPoints": pts, "upperCount": 24, "childrenCount": 2, "mirrorEnabled": False, "seed": 6}
        r_l1_def = apply_eyelash(_build_curved_brow_stage(), lash_1)
        r_l2_def = apply_eyelash(_build_curved_brow_stage(), lash_2)
        self.assertNotEqual(r_l1_def["curvesPath"], r_l2_def["curvesPath"])
        stable_l = r_l1_def["curvesPath"].rsplit("/", 1)[-1]
        self.assertEqual(apply_eyelash(_build_curved_brow_stage(), lash_2, curves_name=stable_l)["curvesPath"], r_l1_def["curvesPath"])

        lock_1 = [{"id": "lk1", "enabled": True, "points": pts, "strandCount": 8, "mirrorEnabled": False, "seed": 1}]
        lock_2 = [{"id": "lk1", "enabled": True, "points": pts, "strandCount": 14, "mirrorEnabled": False, "seed": 2}]
        r_k1_def = apply_hair_locks(_build_curved_brow_stage(), lock_1)
        r_k2_def = apply_hair_locks(_build_curved_brow_stage(), lock_2)
        self.assertNotEqual(r_k1_def["curvesPath"], r_k2_def["curvesPath"])
        shape_edit = [{**lock_1[0], "seed": 7, "rootJitter": 0.5, "points": [*pts[:2], {"worldPos": [0.01, 0.04, 0.09]}]}]
        self.assertEqual(apply_hair_locks(_build_curved_brow_stage(), shape_edit)["curvesPath"], r_k1_def["curvesPath"])
        stable_k = r_k1_def["curvesPath"].rsplit("/", 1)[-1]
        self.assertEqual(apply_hair_locks(_build_curved_brow_stage(), lock_2, curves_name=stable_k)["curvesPath"], r_k1_def["curvesPath"])

    def test_hair_surface_binding_supports_multiselect_and_wildcards_including_facial_grooms(self):
        from pxr import Gf, Usd, UsdGeom, Vt
        from usd_graph import _apply_hair_surface_binding, _hair_query_matches

        def make_stage():
            st = _build_curved_brow_stage()
            head = UsdGeom.Mesh(st.GetPrimAtPath("/Scene/Head"))
            rest_pts = head.GetPointsAttr().Get()
            head.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(p[0], p[1] + 0.05, p[2]) for p in rest_pts]), Usd.TimeCode(1.0))
            for scope, leaf, x_off in (
                ("/Scene/Eyebrow_Groom", "Curves_a", -0.02),
                ("/Scene/Eyelash_Groom", "Curves_b", 0.0),
                ("/Scene", "ScalpHair", 0.02),
            ):
                if scope != "/Scene":
                    UsdGeom.Scope.Define(st, scope)
                c = UsdGeom.BasisCurves.Define(st, f"{scope}/{leaf}")
                c.CreateCurveVertexCountsAttr().Set(Vt.IntArray([3]))
                c.CreatePointsAttr().Set(Vt.Vec3fArray([
                    Gf.Vec3f(x_off, 0.0, 0.10),
                    Gf.Vec3f(x_off, 0.005, 0.11),
                    Gf.Vec3f(x_off, 0.01, 0.12),
                ]))
                c.CreateWidthsAttr().Set(Vt.FloatArray([0.001, 0.001, 0.001]))
            return st

        def moved_at_frame_1(stage, prim_path):
            pts = UsdGeom.BasisCurves(stage.GetPrimAtPath(prim_path)).GetPointsAttr().Get(Usd.TimeCode(1.0))
            return abs(float(pts[0][1]) - 0.05) < 0.01

        # Default hair query still excludes facial grooms on '*' (for width/physics defaults)
        self.assertFalse(_hair_query_matches("*", "/Scene/Eyebrow_Groom/Curves_a"))
        self.assertTrue(_hair_query_matches("*", "/Scene/Eyebrow_Groom/Curves_a", include_facial_on_wildcard=True))

        # 1. Surface binding wildcard '*' binds all curves including facial grooms
        st_all = make_stage()
        self.assertTrue(_apply_hair_surface_binding(st_all, {
            "surfaceBindings": [{"id": "b1", "groomQuery": "*", "targetMeshPath": "/Scene/Head"}],
        }))
        for p in ("/Scene/Eyebrow_Groom/Curves_a", "/Scene/Eyelash_Groom/Curves_b", "/Scene/ScalpHair"):
            self.assertTrue(moved_at_frame_1(st_all, p), f"Expected {p} to follow head at frame 1")

        # 2. Multi-select comma-separated paths bind only selected curves
        st_multi = make_stage()
        self.assertTrue(_apply_hair_surface_binding(st_multi, {
            "surfaceBindings": [{
                "id": "b1",
                "groomQuery": "/Scene/Eyebrow_Groom/Curves_a, /Scene/ScalpHair",
                "targetMeshPath": "/Scene/Head",
            }],
        }))
        self.assertTrue(moved_at_frame_1(st_multi, "/Scene/Eyebrow_Groom/Curves_a"))
        self.assertTrue(moved_at_frame_1(st_multi, "/Scene/ScalpHair"))
        self.assertFalse(moved_at_frame_1(st_multi, "/Scene/Eyelash_Groom/Curves_b"))

        # 3. Wildcard + exclusion binds Eyebrow + ScalpHair and skips Eyelash
        st_exc = make_stage()
        self.assertTrue(_apply_hair_surface_binding(st_exc, {
            "surfaceBindings": [{
                "id": "b1",
                "groomQuery": "*, !*Eyelash*",
                "targetMeshPath": "/Scene/Head",
            }],
        }))
        self.assertTrue(moved_at_frame_1(st_exc, "/Scene/Eyebrow_Groom/Curves_a"))
        self.assertTrue(moved_at_frame_1(st_exc, "/Scene/ScalpHair"))
        self.assertFalse(moved_at_frame_1(st_exc, "/Scene/Eyelash_Groom/Curves_b"))

        # Separate saved lock leaves can resolve to the same regenerated groom.
        st_overlap = make_stage()
        lock_path = "/Scene/HairLocks_Groom/Curves_12345678"
        lock = UsdGeom.BasisCurves.Define(st_overlap, lock_path)
        source = UsdGeom.BasisCurves(st_overlap.GetPrimAtPath("/Scene/ScalpHair"))
        lock.CreateCurveVertexCountsAttr().Set(source.GetCurveVertexCountsAttr().Get())
        lock.CreatePointsAttr().Set(source.GetPointsAttr().Get())
        from pxr import Sdf
        lock.GetPrim().CreateAttribute("sublayer:hairLockIds", Sdf.ValueTypeNames.StringArray).Set(["lock"])
        rows = [
            {"groomQuery": "/Scene/HairLocks_Groom/Curves_00000001, /Scene/Eyebrow_Groom/Curves_a", "targetMeshPath": "/Scene/Head"},
            {"groomQuery": "/Scene/HairLocks_Groom/Curves_00000002, /Scene/Eyelash_Groom/Curves_b", "targetMeshPath": "/Scene/Head"},
        ]
        self.assertTrue(_apply_hair_surface_binding(st_overlap, {"surfaceBindings": rows}))
        for path in (lock_path, "/Scene/Eyebrow_Groom/Curves_a", "/Scene/Eyelash_Groom/Curves_b"):
            self.assertTrue(moved_at_frame_1(st_overlap, path))
        self.assertFalse(moved_at_frame_1(st_overlap, "/Scene/ScalpHair"))

        UsdGeom.Mesh.Define(st_overlap, "/Scene/OtherHead")
        rows[1]["targetMeshPath"] = "/Scene/OtherHead"
        with self.assertRaisesRegex(ValueError, "different meshes"):
            _apply_hair_surface_binding(st_overlap, {"surfaceBindings": rows})

    def test_spline_edits_preserve_comb_deltas_per_lock_and_scope(self):
        from pxr import UsdGeom
        from eyebrow_node import apply_eyebrow, apply_hair_locks
        import hair_sim

        # 1. Hair Locks: comb Lock 1, then move Lock 1 spline points AND add Lock 2 -> Lock 1 comb persists
        st1 = _build_curved_brow_stage()
        lock1 = {
            "id": "lk_bangs",
            "name": "Bangs",
            "enabled": True,
            "points": [
                {"worldPos": [0.02, 0.03, 0.09], "widthScale": 1.0},
                {"worldPos": [0.04, 0.01, 0.08], "widthScale": 1.0},
                {"worldPos": [0.05, -0.02, 0.07], "widthScale": 0.8},
            ],
            "mirrorEnabled": False,
            "strandCount": 12,
            "seed": 1,
        }
        r1 = apply_hair_locks(st1, [lock1])
        p1 = st1.GetPrimAtPath(r1["curvesPath"])
        counts1 = np.asarray(UsdGeom.BasisCurves(p1).GetCurveVertexCountsAttr().Get(), dtype=np.int32)
        total1 = int(counts1.sum())
        comb_offset = np.zeros((total1, 3), dtype=np.float32)
        comb_offset[:, 0] = 0.015
        saved_deltas = {
            "/Scene/HairLocks_Groom::lock:lk_bangs": hair_sim._encode_groom_delta(comb_offset, len(counts1), np),
        }

        # Move Lock 1 spline point and add Lock 2 -> new Curves_<hash> path and different total strand count
        lock1_moved = {
            **lock1,
            "points": [
                {"worldPos": [0.02, 0.03, 0.09], "widthScale": 1.0},
                {"worldPos": [0.045, 0.015, 0.08], "widthScale": 1.0},
                {"worldPos": [0.055, -0.015, 0.07], "widthScale": 0.8},
            ],
        }
        lock2 = {
            "id": "lk_side",
            "name": "Side",
            "enabled": True,
            "points": [
                {"worldPos": [-0.03, 0.03, 0.09], "widthScale": 1.0},
                {"worldPos": [-0.05, 0.0, 0.08], "widthScale": 1.0},
            ],
            "mirrorEnabled": False,
            "strandCount": 8,
            "seed": 2,
        }
        st2 = _build_curved_brow_stage()
        r2 = apply_hair_locks(st2, [lock1_moved, lock2])
        self.assertNotEqual(r1["curvesPath"], r2["curvesPath"])
        p2 = st2.GetPrimAtPath(r2["curvesPath"])
        counts2 = np.asarray(UsdGeom.BasisCurves(p2).GetCurveVertexCountsAttr().Get(), dtype=np.int32)
        total2 = int(counts2.sum())
        delta_resolved, sig_resolved, topo_ov = hair_sim._resolve_prim_groom_delta_and_sig(
            p2, r2["curvesPath"], saved_deltas, counts2, total2, np
        )
        self.assertIsNone(topo_ov)
        self.assertIsNotNone(delta_resolved)
        self.assertIsNotNone(sig_resolved)
        # Lock 1 vertices keep their 0.015 X comb offset; newly added Lock 2 vertices are 0
        self.assertTrue(np.allclose(delta_resolved[:total1, 0], 0.015, atol=1e-4))
        self.assertTrue(np.allclose(delta_resolved[total1:], 0.0, atol=1e-6))

        # 2. Eyebrow: moving spline points changes Curves_<hash>, scope-keyed comb delta still resolves
        st_b1 = _build_curved_brow_stage()
        brow_1 = {
            "targetPrim": "/Scene/Head",
            "points": [{"worldPos": [-0.04, 0.02, 0.09]}, {"worldPos": [0.0, 0.025, 0.095]}],
            "density": 24,
            "mirrorEnabled": False,
            "seed": 3,
        }
        rb1 = apply_eyebrow(st_b1, brow_1)
        pb1 = st_b1.GetPrimAtPath(rb1["curvesPath"])
        bc1 = np.asarray(UsdGeom.BasisCurves(pb1).GetCurveVertexCountsAttr().Get(), dtype=np.int32)
        bt1 = int(bc1.sum())
        brow_offset = np.zeros((bt1, 3), dtype=np.float32)
        brow_offset[:, 1] = 0.004
        brow_deltas = {"/Scene/Eyebrow_Groom": hair_sim._encode_groom_delta(brow_offset, len(bc1), np)}

        st_b2 = _build_curved_brow_stage()
        brow_2 = {**brow_1, "points": [{"worldPos": [-0.04, 0.02, 0.09]}, {"worldPos": [0.01, 0.028, 0.095]}]}
        rb2 = apply_eyebrow(st_b2, brow_2)
        self.assertNotEqual(rb1["curvesPath"], rb2["curvesPath"])
        pb2 = st_b2.GetPrimAtPath(rb2["curvesPath"])
        bc2 = np.asarray(UsdGeom.BasisCurves(pb2).GetCurveVertexCountsAttr().Get(), dtype=np.int32)
        bt2 = int(bc2.sum())
        if bt1 == bt2 and len(bc1) == len(bc2):
            b_delta, _, _ = hair_sim._resolve_prim_groom_delta_and_sig(pb2, rb2["curvesPath"], brow_deltas, bc2, bt2, np)
            self.assertIsNotNone(b_delta)
            self.assertTrue(np.allclose(b_delta[:, 1], 0.004, atol=1e-4))



if __name__ == "__main__":
    unittest.main()
