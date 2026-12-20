"""Unit tests for the 3-layer functional ecorche volumetric tissue solver."""
import time
import unittest
import numpy as np

from anatomy_brush import FaceAtlas, displacement
from ecorche_tissue import (
    _compute_tet_rest_inverses,
    _prism_to_tets,
    solve_ecorche_brush,
)


def _make_grid_patch(nx=11, ny=11, size=10.0):
    """Create a planar skin grid in XY with +Z outward normal and triangles."""
    xs = np.linspace(-size * 0.5, size * 0.5, nx, dtype=np.float32)
    ys = np.linspace(-size * 0.5, size * 0.5, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(nx * ny, dtype=np.float32)))
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (nx * ny, 1))
    tris = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            i0 = r * nx + c
            i1 = i0 + 1
            i2 = i0 + nx
            i3 = i2 + 1
            tris.append((i0, i1, i3))
            tris.append((i0, i3, i2))
    return pts, normals, np.asarray(tris, dtype=np.int32)


def _make_atlas(pts, normals, *, depth_val=1.2, protection=None, attachment=None):
    n = len(pts)
    regions = np.zeros((n, 3), dtype=np.float32)
    regions[:, 0] = 1.0  # cheek region
    compartments = np.ones((n, 1), dtype=np.float32)
    axes = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)  # vertical fiber axis
    depth = np.full(n, depth_val, dtype=np.float32)
    bone = np.ones(n, dtype=np.float32)
    return FaceAtlas(
        rest=pts.copy(),
        normals=normals.copy(),
        regions=regions,
        compartments=compartments,
        axes=axes,
        depth=depth,
        protection=protection,
        attachment_weights=attachment,
        bone=bone,
    )


class EcorcheTissueTest(unittest.TestCase):
    def test_prism_to_tets_produces_positive_volumes(self):
        pts, normals, tris = _make_grid_patch(nx=6, ny=6, size=5.0)
        n_skin = len(pts)
        bone = pts - normals * 1.0
        pos = np.vstack((pts, bone)).astype(np.float64)
        tets = _prism_to_tets(tris, n_skin)
        self.assertEqual(len(tets), len(tris) * 3)
        tets_out, dm_inv, vol = _compute_tet_rest_inverses(pos, tets)
        self.assertEqual(len(tets_out), len(tris) * 3)
        self.assertTrue(np.all(vol > 0.0))
        self.assertTrue(np.isfinite(dm_inv).all())

    def test_fat_brush_expands_and_sags_under_gravity_with_ligament_pin(self):
        pts, normals, tris = _make_grid_patch(nx=11, ny=11, size=10.0)
        # Pin the bottom row (y == -5) as a retaining ligament
        protection = (pts[:, 1] <= -4.9).astype(np.float32)
        atlas = _make_atlas(pts, normals, depth_val=1.2, protection=protection)
        mask = np.zeros(len(pts), dtype=np.float32)
        hit = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        delta = displacement(
            "fat",
            atlas,
            pts,
            normals,
            hit,
            radius=4.5,
            strength=0.8,
            mask=mask,
            backface=None,
            gravity=(0.0, -1.0, 0.0),
            tris=tris,
        )
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        # Outward volumetric bulge (+Z)
        self.assertGreater(float(delta[center, 2]), 0.01)
        # Downhill gravity sag (-Y)
        self.assertLess(float(delta[center, 1]), -0.005)
        # Protected retaining ligament row does not move
        pinned = protection > 0.5
        self.assertTrue(np.allclose(delta[pinned], 0.0, atol=1e-6))

    def test_fat_removal_respects_rigid_bone_shell(self):
        pts, normals, tris = _make_grid_patch(nx=9, ny=9, size=8.0)
        depth_val = 1.0
        atlas = _make_atlas(pts, normals, depth_val=depth_val)
        mask = np.zeros(len(pts), dtype=np.float32)
        hit = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        curr = pts.copy()
        for _ in range(8):
            d = solve_ecorche_brush(
                "fat", atlas, curr, tris, normals, hit, 3.5, -1.0, mask, None, gravity=(0.0, -1.0, 0.0)
            )
            curr = curr + d

        # Skin should never penetrate past min_thickness (0.25 * depth) above bone (-depth)
        min_allowed_z = -depth_val + 0.25 * depth_val - 1e-4
        self.assertGreaterEqual(float(curr[:, 2].min()), min_allowed_z)

    def test_muscle_brush_respects_tendon_attachments(self):
        pts, normals, tris = _make_grid_patch(nx=11, ny=11, size=10.0)
        # Tendon origin/insertion pinned at top and bottom (|y| >= 3.5)
        attach = np.where(np.abs(pts[:, 1]) >= 3.5, 0.0, 1.0).astype(np.float32)[:, None]
        atlas = _make_atlas(pts, normals, depth_val=1.2, attachment=attach)
        mask = np.zeros(len(pts), dtype=np.float32)
        hit = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        delta = displacement(
            "muscle", atlas, pts, normals, hit, radius=4.5, strength=0.8, mask=mask, backface=None, tris=tris
        )
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        self.assertGreater(float(delta[center, 2]), 0.01)
        pinned = attach[:, 0] == 0.0
        self.assertTrue(np.allclose(delta[pinned], 0.0, atol=1e-6))

    def test_bone_brush_carries_overlying_tissue(self):
        pts, normals, tris = _make_grid_patch(nx=9, ny=9, size=8.0)
        atlas = _make_atlas(pts, normals, depth_val=1.0)
        mask = np.zeros(len(pts), dtype=np.float32)
        hit = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        delta = displacement(
            "bone", atlas, pts, normals, hit, radius=3.5, strength=0.8, mask=mask, backface=None, tris=tris
        )
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        self.assertGreater(float(delta[center, 2]), 0.005)

    def test_interactive_patch_performance(self):
        # 25x25 grid = 1,152 triangles (~3,456 tets in patch)
        pts, normals, tris = _make_grid_patch(nx=25, ny=25, size=10.0)
        atlas = _make_atlas(pts, normals, depth_val=1.0)
        mask = np.zeros(len(pts), dtype=np.float32)
        hit = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        t0 = time.perf_counter()
        delta = solve_ecorche_brush(
            "fat", atlas, pts, tris, normals, hit, 3.0, 0.6, mask, None, gravity=(0.0, -1.0, 0.0)
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(np.any(delta != 0.0))
        self.assertLess(elapsed_ms, 250.0, f"Volumetric patch solve too slow: {elapsed_ms:.1f} ms")

    def test_meter_scale_metahuman_head_scale_invariance(self):
        # Meter-scale MetaHuman cheek patch: 10 cm wide, 6 mm tissue depth, 3.5 cm brush radius
        pts, normals, tris = _make_grid_patch(nx=11, ny=11, size=0.10)
        atlas = _make_atlas(pts, normals, depth_val=0.006)
        mask = np.zeros(len(pts), dtype=np.float32)
        hit = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        delta_fat = displacement(
            "fat", atlas, pts, normals, hit, radius=0.035, strength=0.8,
            mask=mask, backface=None, gravity=(0.0, -1.0, 0.0), tris=tris,
        )
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        # Expect visible millimeter-scale outward bulge (> 0.3 mm) and downhill sag (> 0.1 mm)
        self.assertGreater(float(delta_fat[center, 2]), 0.0003)
        self.assertLess(float(delta_fat[center, 1]), -0.0001)

        delta_muscle = displacement(
            "muscle", atlas, pts, normals, hit, radius=0.035, strength=0.8,
            mask=mask, backface=None, tris=tris,
        )
        self.assertGreater(float(delta_muscle[center, 2]), 0.0003)

        # Multi-dab accumulation: 5 consecutive dabs should accumulate visibly (> 2 mm)
        curr = pts.copy()
        for _ in range(5):
            curr = curr + displacement(
                "fat", atlas, curr, normals, hit, radius=0.035, strength=0.6,
                mask=mask, backface=None, gravity=(0.0, -1.0, 0.0), tris=tris,
            )
        self.assertGreater(float(curr[center, 2] - pts[center, 2]), 0.002)
        self.assertLess(float(curr[center, 1] - pts[center, 1]), -0.001)


if __name__ == "__main__":
    unittest.main()
