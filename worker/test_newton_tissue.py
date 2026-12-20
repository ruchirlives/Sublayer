"""Unit tests for the coarse tet-cage + NVIDIA Newton VBD soft-tissue solver."""
import time
import unittest
import numpy as np

from anatomy_brush import FaceAtlas
from newton_tissue import NewtonTissueSession, build_coarse_tet_cage, find_open_boundary_vertices


def _make_curved_cheek_mesh(nx=21, ny=21, width=0.12, height=0.12):
    """Create a meter-scale curved cheek patch (12cm x 12cm) with outward +Z normal."""
    xs = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float32)
    ys = np.linspace(-height * 0.5, height * 0.5, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    # Gentle convex cheek curvature
    gz = 0.015 * (1.0 - (gx / (width * 0.5)) ** 2 - 0.5 * (gy / (height * 0.5)) ** 2)
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())).astype(np.float32)
    nrms = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pts), 1))
    return pts, nrms


def _make_atlas(pts, nrms, depth_val=0.008):
    n = len(pts)
    regions = np.zeros((n, 3), dtype=np.float32)
    regions[:, 0] = 1.0  # cheek
    compartments = np.ones((n, 1), dtype=np.float32)
    axes = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    depth = np.full(n, depth_val, dtype=np.float32)
    # Pin bottom row as mandibular retaining ligament
    protection = (pts[:, 1] <= (pts[:, 1].min() + 0.005)).astype(np.float32)
    return FaceAtlas(
        rest=pts.copy(),
        normals=nrms.copy(),
        regions=regions,
        compartments=compartments,
        axes=axes,
        depth=depth,
        protection=protection,
    )


class NewtonTissueTest(unittest.TestCase):
    def test_coarse_cage_barycentric_reconstruction_is_exact(self):
        pts, nrms = _make_curved_cheek_mesh()
        depth = np.full(len(pts), 0.008, dtype=np.float32)
        cage = build_coarse_tet_cage(pts, nrms, depth)
        self.assertIsNotNone(cage)
        v = cage["skin_tet_v"]
        b = cage["skin_bary"]
        q = cage["cage_verts"]
        recon = (
            b[:, 0:1] * q[v[:, 0]]
            + b[:, 1:2] * q[v[:, 1]]
            + b[:, 2:3] * q[v[:, 2]]
            + b[:, 3:4] * q[v[:, 3]]
        )
        max_err = float(np.max(np.linalg.norm(recon - pts, axis=1)))
        self.assertLess(max_err, 1e-5)

    def test_newton_vbd_fat_paint_expands_and_sags_smoothly_on_gpu(self):
        pts, nrms = _make_curved_cheek_mesh()
        atlas = _make_atlas(pts, nrms, depth_val=0.008)
        sess = NewtonTissueSession(atlas, gravity=(0.0, -1.0, 0.0))

        hit = np.array([0.0, 0.0, 0.015], dtype=np.float32)
        t0 = time.perf_counter()
        skin_after = None
        for _ in range(4):
            skin_after = sess.paint_fat_and_solve(hit, radius=0.04, strength=0.8, substeps=4)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        delta = skin_after - pts
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        # Outward smooth bulge (+Z)
        self.assertGreater(float(delta[center, 2]), 0.0005)
        # Downhill gravity sag (-Y)
        self.assertLess(float(delta[center, 1]), -0.0001)
        # No NaNs or explosions
        self.assertTrue(np.isfinite(skin_after).all())
        self.assertLess(float(np.max(np.linalg.norm(delta, axis=1))), 0.05)
        print(f"Newton VBD 4 dabs ({sess.n_tets} tets on {sess._dev}): {elapsed_ms:.1f} ms, "
              f"center dz={delta[center, 2]*1000:.2f}mm, dy={delta[center, 1]*1000:.2f}mm")

    def test_newton_vbd_muscle_paint_expands_cross_section_on_gpu(self):
        pts, nrms = _make_curved_cheek_mesh()
        atlas = _make_atlas(pts, nrms, depth_val=0.008)
        sess = NewtonTissueSession(atlas, gravity=(0.0, -1.0, 0.0))

        hit = np.array([0.0, 0.0, 0.015], dtype=np.float32)
        skin_after = None
        for _ in range(4):
            skin_after = sess.paint_muscle_and_solve(hit, radius=0.04, strength=0.8, substeps=4)

        delta = skin_after - pts
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        self.assertGreater(float(delta[center, 2]), 0.0005)
        self.assertTrue(np.isfinite(skin_after).all())

    def test_newton_vbd_body_mesh_muscle_and_fat(self):
        # Synthetic 1.8m body cylinder (upper arm / torso segment)
        n_theta, n_y = 24, 30
        thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float32)
        ys = np.linspace(0.0, 1.8, n_y, dtype=np.float32)
        gt, gy = np.meshgrid(thetas, ys, indexing="xy")
        r = 0.14
        gx = r * np.cos(gt)
        gz = r * np.sin(gt)
        pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())).astype(np.float32)
        nrms = np.column_stack((np.cos(gt).ravel(), np.zeros(pts.shape[0], dtype=np.float32), np.sin(gt).ravel())).astype(np.float32)
        n = len(pts)

        # Anterior muscle compartment on mid-torso/arm (0.5 <= y <= 1.3), tendons at ends
        in_seg = np.clip((pts[:, 1] - 0.5) / 0.1, 0.0, 1.0) * np.clip((1.3 - pts[:, 1]) / 0.1, 0.0, 1.0)
        front = np.clip(nrms[:, 2], 0.0, 1.0)
        comp = (in_seg * front).astype(np.float32)[:, None]
        attach = np.where((pts[:, 1] <= 0.58) | (pts[:, 1] >= 1.22), 0.0, 1.0).astype(np.float32)[:, None]
        regions = np.column_stack((in_seg.astype(np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)))
        depth = np.full(n, 0.025, dtype=np.float32)
        atlas = FaceAtlas(
            rest=pts.copy(),
            normals=nrms.copy(),
            regions=regions,
            compartments=comp,
            axes=np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
            depth=depth,
            attachment_weights=attach,
        )

        sess = NewtonTissueSession(atlas, gravity=(0.0, -1.0, 0.0))
        hit = np.array([0.0, 0.9, r], dtype=np.float32)
        skin_m = sess.paint_muscle_and_solve(hit, radius=0.08, strength=0.8, substeps=6)
        skin_f = sess.paint_fat_and_solve(hit, radius=0.08, strength=0.8, substeps=6)
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        self.assertGreater(float(skin_m[center, 2] - pts[center, 2]), 0.0005)
        self.assertGreater(float(skin_f[center, 2] - skin_m[center, 2]), 0.0002)
        self.assertTrue(np.isfinite(skin_f).all())

    def test_open_boundary_vertices_pinned_and_dynamic_gravity(self):
        # 5x5 open grid: 16 perimeter vertices are open-edge boundary, 9 interior are not
        tris = []
        for r in range(4):
            for c in range(4):
                i0 = r * 5 + c
                tris.append((i0, i0 + 1, i0 + 6))
                tris.append((i0, i0 + 6, i0 + 5))
        bmask = find_open_boundary_vertices(np.asarray(tris, dtype=np.int32), 25)
        self.assertEqual(int(bmask.sum()), 16)
        # Center vertex (2, 2) -> index 12 is interior
        self.assertFalse(bool(bmask[12]))
        # Corner vertex (0, 0) -> index 0 is on open boundary
        self.assertTrue(bool(bmask[0]))

        # Dynamic gravity update works without rebuilding solver
        pts, nrms = _make_curved_cheek_mesh()
        atlas = _make_atlas(pts, nrms, depth_val=0.008)
        sess = NewtonTissueSession(atlas, gravity=(0.0, -1.0, 0.0), gravity_strength=0.0)
        sess.set_gravity_strength(1.2)
        self.assertAlmostEqual(sess._gravity_strength, 1.2, places=5)

    def test_coupled_skin_shell_ligaments_bone_sdf_and_wrinkles(self):
        nx, ny = 21, 21
        pts, nrms = _make_curved_cheek_mesh(nx=nx, ny=ny)
        tris = []
        for r in range(ny - 1):
            for c in range(nx - 1):
                i0 = r * nx + c
                tris.append((i0, i0 + 1, i0 + nx + 1))
                tris.append((i0, i0 + nx + 1, i0 + nx))
        tris = np.asarray(tris, dtype=np.int32)
        atlas = _make_atlas(pts, nrms, depth_val=0.008)
        # Add a graded horizontal zygomatic retaining ligament across the upper-mid cheek
        atlas.ligament = np.exp(-((pts[:, 1] - 0.02) / 0.01) ** 2).astype(np.float32) * 0.85

        sess = NewtonTissueSession(atlas, tris=tris, gravity=(0.0, -1.0, 0.0), gravity_strength=0.8)
        self.assertTrue(sess._has_skin_shell)
        hit = np.array([0.0, -0.01, 0.015], dtype=np.float32)
        t0 = time.perf_counter()
        skin_after = sess.paint_fat_and_solve(hit, radius=0.04, strength=1.0, substeps=6)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertTrue(np.isfinite(skin_after).all())
        self.assertEqual(sess.skin_compression_strain.shape, (len(pts),))
        self.assertTrue(np.isfinite(sess.skin_compression_strain).all())
        # Verify bone SDF clearance: no skin vertex should penetrate behind the inner bone surface
        bone_p = pts - nrms * atlas.depth[:, None]
        sd_bone = np.einsum("ij,ij->i", skin_after - bone_p, nrms)
        self.assertGreater(float(sd_bone.min()), -0.0005)
        print(
            f"Coupled skin shell + bone SDF + ligaments ({sess.n_tets} tets, {len(pts)} skin verts): "
            f"{elapsed_ms:.1f} ms, max_strain={float(sess.skin_compression_strain.max()):.4f}"
        )

    def test_fat_pads_do_not_leak_across_septa_and_collide(self):
        nx, ny = 31, 31
        pts, nrms = _make_curved_cheek_mesh(nx=nx, ny=ny)
        n = len(pts)
        # Two adjacent fat compartments separated by a vertical septum at x = 0
        comp = np.zeros((n, 2), dtype=np.float32)
        comp[pts[:, 0] < 0.0, 0] = 1.0
        comp[pts[:, 0] >= 0.0, 1] = 1.0
        regions = np.zeros((n, 3), dtype=np.float32)
        regions[:, 0] = 1.0
        atlas = FaceAtlas(
            rest=pts.copy(),
            normals=nrms.copy(),
            regions=regions,
            compartments=comp,
            axes=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            depth=np.full(n, 0.008, dtype=np.float32),
            protection=(pts[:, 1] <= (pts[:, 1].min() + 0.005)).astype(np.float32),
        )
        sess = NewtonTissueSession(atlas, gravity=(0.0, -1.0, 0.0), gravity_strength=0.65)
        # Option C watertight écorché bodies are generated and the continuous cage prevents tearing
        self.assertGreater(len(sess.ecorche_bodies), 0)
        tet_pids = sess.cage_pad_id[sess.cage_tets]
        pad0_tets = (tet_pids == 0).all(axis=1)
        pad1_tets = (tet_pids == 1).all(axis=1)
        self.assertTrue(np.any(pad0_tets))
        self.assertTrue(np.any(pad1_tets))
        # Paint fat ONLY on Pad 0 (left side, x = -0.03)
        hit_left = np.array([-0.03, 0.0, 0.012], dtype=np.float32)
        sess.paint_fat_and_solve(hit_left, radius=0.04, strength=1.0, intensity=3.0, substeps=6)
        # Pad 0 expanded significantly
        self.assertGreater(float(sess.tet_fat_growth[pad0_tets].max()), 1.25)
        # Pad 1 had STRICTLY ZERO fat growth leakage
        self.assertAlmostEqual(float(sess.tet_fat_growth[pad1_tets].max()), 1.0, places=5)

    def test_reload_preserves_sculpted_fat_on_anatomy_phys(self):
        pts, nrms = _make_curved_cheek_mesh()
        atlas = _make_atlas(pts, nrms, depth_val=0.008)
        sess1 = NewtonTissueSession(atlas, gravity=(0.0, -1.0, 0.0), gravity_strength=0.65)
        hit = np.array([0.0, 0.0, 0.015], dtype=np.float32)
        sculpted = sess1.paint_fat_and_solve(hit, radius=0.04, strength=1.0, intensity=3.0, substeps=6)
        center = int(np.argmin(np.linalg.norm(pts - hit, axis=1)))
        orig_bulge = float(sculpted[center, 2] - pts[center, 2])
        self.assertGreater(orig_bulge, 0.001)

        # Simulate reloading the saved project: brand-new NewtonTissueSession from `initial_skin=sculpted`
        sess2 = NewtonTissueSession(atlas, initial_skin=sculpted, gravity=(0.0, -1.0, 0.0), gravity_strength=0.65)
        after_phys = sess2.relax_and_solve(substeps=4)
        new_bulge = float(after_phys[center, 2] - pts[center, 2])
        # Fat bulge must be preserved (not snapped back to rest pose)
        self.assertGreater(new_bulge, orig_bulge * 0.5)


if __name__ == "__main__":
    unittest.main()
