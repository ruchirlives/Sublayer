import copy
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from hair_post_effect import apply_guided_strands, is_generated_path, refresh_guided_children
from usd_graph import _hair_query_matches, apply_hair, compile_graph, graph_after_groom_commit


class GuidedHairTests(unittest.TestCase):
    settings = {"preset": "dreads", "strandsPerGuide": 4, "guideStep": 1,
                "radius": 0.004, "width": 0.0015, "turns": 3, "seed": 10}

    def make_stage(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Scene").GetPrim())
        guide = UsdGeom.BasisCurves.Define(stage, "/Scene/Guide")
        guide.CreateTypeAttr(UsdGeom.Tokens.linear)
        guide.CreateCurveVertexCountsAttr(Vt.IntArray([3, 4]))
        guide.CreatePointsAttr(Vt.Vec3fArray([
            (0, 0, 0), (0, 0.1, 0), (0.05, 0.2, 0),
            (0.1, 0, 0), (0.1, 0.05, 0), (0.1, 0.1, 0), (0.12, 0.2, 0),
        ]))
        guide.CreateWidthsAttr(Vt.FloatArray([0.001]))
        guide.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        mat = UsdShade.Material.Define(stage, "/Scene/HairMaterial")
        UsdShade.MaterialBindingAPI.Apply(guide.GetPrim()).Bind(mat)
        color = UsdGeom.PrimvarsAPI(guide).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
        color.Set(Vt.Vec3fArray([(0.1, 0.05, 0.03), (0.2, 0.1, 0.05)]))
        return stage, guide

    def generated(self, stage):
        return [UsdGeom.BasisCurves(p) for p in stage.Traverse() if p.IsA(UsdGeom.BasisCurves) and is_generated_path(p.GetPath())]

    def standalone_effect(self, stage, config, owner="hair"):
        apply_guided_strands(stage, config, _hair_query_matches, owner, lambda path: False)

    def test_presets_add_deterministic_curves_preserving_guides_and_material(self):
        outputs = []
        for preset in ("dreads", "waves", "curls", "fill"):
            stage, guide = self.make_stage()
            original = guide.GetPointsAttr().Get()
            config = {"postEffect": {**self.settings, "preset": preset}, "targetQuery": "Guide"}
            self.standalone_effect(stage, config)
            generated, = self.generated(stage)
            points = generated.GetPointsAttr().Get()
            self.assertEqual(guide.GetPointsAttr().Get(), original)
            self.assertEqual(len(generated.GetCurveVertexCountsAttr().Get()), 8)
            self.assertEqual(sum(generated.GetCurveVertexCountsAttr().Get()), len(points))
            self.assertTrue(np.isfinite(np.asarray(points)).all())
            self.assertEqual(UsdShade.MaterialBindingAPI(generated.GetPrim()).ComputeBoundMaterial()[0].GetPath(), "/Scene/HairMaterial")
            self.assertEqual(len(UsdGeom.PrimvarsAPI(generated).GetPrimvar("displayColor").Get()), 8)
            fresh, _ = self.make_stage()
            self.standalone_effect(fresh, config)
            self.assertEqual(self.generated(fresh)[0].GetPointsAttr().Get(), points)
            # A subsequent Hair node must only use the original guides.
            self.standalone_effect(stage, config, "second")
            self.assertEqual(len(self.generated(stage)), 2)
            outputs.append(np.asarray(points))
        self.assertFalse(np.array_equal(outputs[0], outputs[1]))
        self.assertFalse(np.array_equal(outputs[1], outputs[2]))

    def test_animated_samples_and_surface_refresh(self):
        stage, guide = self.make_stage()
        guide.AddScaleOp().Set(Gf.Vec3f(2, 2, 2))
        original = guide.GetPointsAttr().Get()
        shifted = Vt.Vec3fArray([p + Gf.Vec3f(0.3, 0, 0) for p in original])
        guide.GetPointsAttr().Set(original, 1)
        guide.GetPointsAttr().Set(shifted, 2)
        self.standalone_effect(stage, {"postEffect": {**self.settings, "guideStep": 2}})
        generated, = self.generated(stage)
        self.assertEqual(len(generated.GetCurveVertexCountsAttr().Get(1)), 4)
        self.assertAlmostEqual(generated.GetWidthsAttr().Get(1)[0], 0.00075)
        a = np.asarray(generated.GetPointsAttr().Get(1))
        b = np.asarray(generated.GetPointsAttr().Get(2))
        np.testing.assert_allclose(b - a, np.broadcast_to([0.3, 0, 0], a.shape), atol=1e-6)
        guide.GetPointsAttr().Set(shifted, 1)
        updates = refresh_guided_children(stage, guide.GetPrim(), Usd.TimeCode(1))
        self.assertEqual(updates[0][0], str(generated.GetPath()))
        np.testing.assert_allclose(updates[0][1], b, atol=1e-6)

    def test_graph_generates_only_outside_comb(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "guide.usda")
            source, _ = self.make_stage()
            source.GetRootLayer().Export(path)
            graph = {"targetNodeId": "output", "dependencies": [{"id": "asset", "path": path}],
                     "nodes": [{"id": "source", "operation": "source", "inputDependencyId": "asset", "instanced": False},
                               {"id": "hair", "operation": "hair", "hair": {"postEffect": self.settings}},
                               {"id": "output", "operation": "output"}],
                     "edges": [{"id": "in", "source": "source", "target": "hair"},
                               {"id": "out", "source": "hair", "target": "output"}]}
            stage, keepalive, _ = compile_graph(graph)
            self.assertEqual(len(self.generated(stage)), 1)
            self.assertEqual(len(self.generated(Usd.Stage.Open(stage.Flatten()))), 1)
            stage, keepalive, _ = compile_graph(graph, interactive_hair=True)
            self.assertEqual(len(self.generated(stage)), 1)
            stage, keepalive, _ = compile_graph(graph)
            self.assertEqual(len(self.generated(stage)), 1)
            off = copy.deepcopy(graph)
            off["nodes"][1]["hair"] = {}
            stage, keepalive, _ = compile_graph(off)
            self.assertEqual(self.generated(stage), [])
            self.assertEqual(self.generated(Usd.Stage.Open(path)), [])
            graph["nodes"][1]["hair"]["simEnabled"] = True
            self.assertIsNotNone(graph_after_groom_commit(graph, "hair", {}))

    @unittest.skipUnless(os.getenv("ORCHFLOW_TEST_HAIR_RTX") == "1", "Requires native RTX")
    def test_rtx_toggle_repopulates_strands_and_keeps_camera_live(self):
        from ovrtx_worker import OvrtxViewport

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "guide.usda")
            source, _ = self.make_stage()
            source.GetRootLayer().Export(path)
            viewport = OvrtxViewport()
            try:
                for enabled in (False, True, False, True, False):
                    hair = dict(simEnabled=True, simMode="groom_only", colliderQuery="__none__")
                    if enabled:
                        hair["postEffect"] = self.settings
                    graph = dict(targetNodeId="hair", dependencies=[dict(id="asset", path=path)],
                                 nodes=[dict(id="src", operation="source", inputDependencyId="asset", instanced=False),
                                        dict(id="hair", operation="hair", hair=hair)],
                                 edges=[dict(id="in", source="src", target="hair")])
                    request = dict(graph=graph, width=256, height=192, ovrtxMode="pathTracing",
                                   activeHairNodeId="hair", prepareHairSession=False, hairEditing=True,
                                   interactive=True, materials="scene", cameraSession="hairfx", yaw=15)
                    frame = viewport.render(request)
                    self.assertNotEqual(frame["updateKind"], "hair-delta")
                    self.assertEqual(len(self.generated(viewport.current_usd_stage)), int(enabled))
                    moved = viewport.render(dict(request, yaw=24))
                    self.assertNotEqual(frame["viewProjection"], moved["viewProjection"])
                    brush = dict(nx=.5, ny=.5, prevNx=.45, prevNy=.5, radius=1.0,
                                 strength=1.0, tool="comb", seq=100 + int(enabled), commitUsd=True)
                    viewport.last_hair_brush_seq = None
                    result = viewport.render(dict(request, hairBrush=brush))
                    self.assertIsNotNone(result.get("hairSolveStats"))
                    self.assertEqual(len(self.generated(viewport.current_usd_stage)), int(enabled))
            finally:
                viewport.close()

    def test_invalid_settings_rejected(self):
        stage, _ = self.make_stage()
        for invalid in ({"strandsPerGuide": 0}, {"radius": float("nan")}, {"preset": "unknown"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.standalone_effect(stage, {"postEffect": {**self.settings, **invalid}})
        self.assertEqual(self.generated(stage), [])

    def test_saved_groom_replays_before_post_effect(self):
        import hair_sim
        from hair_cache import _encode_groom_delta
        from usd_graph import _hair_query_matches

        self.addCleanup(hair_sim.reset_hair_sessions)
        cfg = {"simEnabled": True, "simMode": "groom_only", "colliderQuery": "__none__",
               "postEffect": self.settings}
        stage, guide = self.make_stage()
        apply_hair(stage, {k:v for k,v in cfg.items() if k != "postEffect"}, node_id="hair", interactive_hair=True)
        before = np.asarray(guide.GetPointsAttr().Get())
        self.assertEqual(self.generated(stage), [])
        hair_sim.reset_hair_sessions()
        stage, guide = self.make_stage()
        delta = np.zeros((7, 3), dtype=np.float32)
        delta[[1, 2, 4, 5, 6], 2] = [0.02, 0.04, 0.01, 0.02, 0.04]
        replay = {**cfg, "groomDeltas": {str(guide.GetPath()): _encode_groom_delta(delta, 2, np)}}
        apply_hair(stage, replay, node_id="hair")
        self.assertEqual(len(self.generated(stage)), 1)
        after = np.asarray(guide.GetPointsAttr().Get())
        self.assertGreater(float(np.max(after[:, 2] - before[:, 2])), 0.03)
        self.assertEqual(hair_sim._brush_curve_paths(stage, "*", _hair_query_matches, cfg), (str(guide.GetPath()),))

    def test_realistic_root_spread_and_surface_projection(self):
        # 1. Dreads/waves/curls must spread roots across a scalp follicle patch (never pinched to a needle point)
        for preset in ("dreads", "waves", "curls"):
            stage, guide = self.make_stage()
            cfg = {"postEffect": {**self.settings, "preset": preset, "strandsPerGuide": 16, "radius": 0.01}, "targetQuery": "Guide"}
            self.standalone_effect(stage, cfg)
            gen, = self.generated(stage)
            counts = np.asarray(gen.GetCurveVertexCountsAttr().Get())
            pts = np.asarray(gen.GetPointsAttr().Get()).reshape(len(counts), counts[0], 3)
            # First guide's 16 child roots around (0, 0, 0)
            roots = pts[:16, 0, :]
            root_radial = np.linalg.norm(roots[:, [0, 2]], axis=1)
            mid_radial = np.linalg.norm(pts[:16, counts[0] // 2, [0, 2]], axis=1)
            self.assertGreater(float(root_radial.mean()), 0.005, f"{preset} roots should not pinch to a needle")
            if preset == "dreads":
                # Dreads emerge from a wider parted scalp section and gather inward into the shaft
                self.assertGreater(float(root_radial.mean()), float(mid_radial.mean()))

        # 2. When a target scalp mesh is present, child roots project onto/embed into the actual curved surface
        stage, guide = self.make_stage()
        scalp = UsdGeom.Mesh.Define(stage, "/Scene/Scalp")
        # Plane at y = -0.02 (2cm below guide root at y=0) — proves projection actually snaps roots down onto mesh!
        scalp.CreatePointsAttr(Vt.Vec3fArray([
            (-0.5, -0.02, -0.5),
            (0.5, -0.02, -0.5),
            (0.5, -0.02, 0.5),
            (-0.5, -0.02, 0.5),
        ]))
        scalp.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        scalp.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 3, 2, 1]))
        cfg = {
            "postEffect": {**self.settings, "preset": "dreads", "strandsPerGuide": 16, "radius": 0.01},
            "targetQuery": "Guide",
            "colliderQuery": "/Scene/Scalp",
        }
        self.standalone_effect(stage, cfg)
        gen, = self.generated(stage)
        counts = np.asarray(gen.GetCurveVertexCountsAttr().Get())
        pts = np.asarray(gen.GetPointsAttr().Get()).reshape(len(counts), counts[0], 3)
        roots = pts[:16, 0, :]
        # Embedded 2.5mm below y=-0.02 along +Y scalp normal -> y = -0.0225
        np.testing.assert_allclose(roots[:, 1], -0.0225, atol=2e-4)
        # Dread roots on the scalp tangent plane fan out significantly wider (~2.4x) than the loc shaft
        root_spread = np.linalg.norm(roots[:, [0, 2]], axis=1).mean()
        mid_spread = np.linalg.norm(pts[:16, counts[0] // 2, [0, 2]], axis=1).mean()
        self.assertGreater(float(root_spread), float(mid_spread) * 1.6)

    def test_deduplicates_identical_time_samples_and_refresh(self):
        from unittest import mock
        import hair_post_effect as hpe

        hpe._GUIDED_GEN_CACHE.clear()
        stage, guide = self.make_stage()
        pts = guide.GetPointsAttr().Get()
        # Author an identical frame 0 sample alongside Default()
        guide.GetPointsAttr().Set(pts, Usd.TimeCode(0.0))
        cfg = {"postEffect": {**self.settings, "preset": "dreads"}, "targetQuery": "Guide"}
        real_gen = hpe._generate
        with mock.patch.object(hpe, "_generate", wraps=real_gen) as spy:
            self.standalone_effect(stage, cfg)
            refresh_guided_children(stage, guide.GetPrim(), Usd.TimeCode(0.0))
            self.assertEqual(spy.call_count, 1)
            # Changing points invalidates the cache and recomputes
            shifted = Vt.Vec3fArray([(p[0] + 0.01, p[1], p[2]) for p in pts])
            refresh_guided_children(stage, guide.GetPrim(), Usd.TimeCode(1.0), override_points=shifted)
            self.assertEqual(spy.call_count, 2)

    def test_hair_cache_key_normalizes_int_vs_float_and_binding_skips_post_fx(self):
        from hair_cache import _compute_cache_key
        from usd_graph import _apply_hair_surface_binding

        pts = np.zeros((6, 3), dtype=np.float32)
        cnts = np.asarray([3, 3], dtype=np.int32)
        k_js = _compute_cache_key("/Scene/Guide", {"simMode": "static", "startFrame": 1, "endFrame": 48, "wind": [0, 0, 0]}, pts, cnts, [], 24)
        k_rs = _compute_cache_key("/Scene/Guide", {"simMode": "static", "startFrame": 1.0, "endFrame": 48.0, "wind": [0.0, 0.0, 0.0]}, pts, cnts, [], 24.0)
        self.assertEqual(k_js, k_rs)

        stage, guide = self.make_stage()
        scalp = UsdGeom.Mesh.Define(stage, "/Scene/Scalp")
        scalp.CreatePointsAttr(Vt.Vec3fArray([(-0.5, 0.0, -0.5), (0.5, 0.0, -0.5), (0.5, 0.0, 0.5), (-0.5, 0.0, 0.5)]))
        scalp.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        scalp.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 3, 2, 1]))
        self.standalone_effect(stage, {"postEffect": {**self.settings, "preset": "dreads"}, "targetQuery": "Guide"})
        gen, = self.generated(stage)
        _apply_hair_surface_binding(stage, {
            "surfaceBindings": [{"id": "b1", "groomQuery": f"/Scene/Guide, {gen.GetPath()}", "targetMeshPath": "/Scene/Scalp"}],
        })
        self.assertTrue(guide.GetPrim().HasRelationship("sublayer:surfaceBinding:mesh"))
        self.assertFalse(gen.GetPrim().HasRelationship("sublayer:surfaceBinding:mesh"))


if __name__ == "__main__":
    unittest.main()
