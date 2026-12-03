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


if __name__ == "__main__":
    unittest.main()
