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


if __name__ == "__main__":
    unittest.main()
