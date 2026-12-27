"""Unit and integration tests for the shared deformation geometry acceptance safeguard."""
import unittest
import numpy as np

from anatomy_brush import FaceAtlas
from deformation_guard import (
    GeometryAcceptanceGuard,
    compute_tet_determinants,
    sanitize_skin_bindings,
    validate_skin_bindings,
)
from newton_tissue import NewtonTissueSession


def _make_two_tet_mesh():
    """Two disjoint positive-volume tetrahedra (8 vertices, 2 tets, 2 regions)."""
    pts = np.array(
        [
            # Region 0 tet (verts 0..3)
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
            # Region 1 tet (verts 4..7)
            [1.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [1.0, 0.1, 0.0],
            [1.0, 0.0, 0.1],
        ],
        dtype=np.float32,
    )
    tets = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    regions = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    return pts, tets, regions


def _make_two_tri_surface():
    """Two disjoint upward-facing surface triangles (6 vertices, 2 tris)."""
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [1.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [1.0, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    regions = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    return pts, tris, regions


def _make_cheek_session(*, with_tris: bool = False):
    nx, ny = 15, 15
    width, height = 0.12, 0.12
    xs = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float32)
    ys = np.linspace(-height * 0.5, height * 0.5, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    gz = 0.015 * (1.0 - (gx / (width * 0.5)) ** 2 - 0.5 * (gy / (height * 0.5)) ** 2)
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())).astype(np.float32)
    nrms = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(pts), 1))
    n = len(pts)
    regions = np.zeros((n, 3), dtype=np.float32)
    regions[:, 0] = 1.0
    compartments = np.ones((n, 1), dtype=np.float32)
    axes = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    depth = np.full(n, 0.008, dtype=np.float32)
    protection = (pts[:, 1] <= (pts[:, 1].min() + 0.005)).astype(np.float32)
    atlas = FaceAtlas(
        rest=pts.copy(),
        normals=nrms.copy(),
        regions=regions,
        compartments=compartments,
        axes=axes,
        depth=depth,
        protection=protection,
    )
    tris = None
    if with_tris:
        t_list = []
        for r in range(ny - 1):
            for c in range(nx - 1):
                i0 = r * nx + c
                t_list.append((i0, i0 + 1, i0 + nx + 1))
                t_list.append((i0, i0 + nx + 1, i0 + nx))
        tris = np.asarray(t_list, dtype=np.int32)
    return NewtonTissueSession(atlas, tris=tris, gravity=(0.0, -1.0, 0.0))


class GeometryAcceptanceGuardTests(unittest.TestCase):
    def test_max_vertex_travel_scales_with_body_size_and_subdivides(self):
        pts, tets, regions = _make_two_tet_mesh()
        # Small body_size=0.2 -> 5% limit is 0.01m; large body_size=2.0 -> 5% limit is 0.10m
        small_guard = GeometryAcceptanceGuard(
            pts, body_size=0.2, tets=tets, region_ids=regions, max_step_travel_ratio=0.05
        )
        large_guard = GeometryAcceptanceGuard(
            pts, body_size=2.0, tets=tets, region_ids=regions, max_step_travel_ratio=0.05
        )
        # Uniform translation by 0.03m: rejected on small body, accepted on large body
        moved = pts + np.array([0.0, 0.0, 0.03], dtype=np.float32)
        rep_small = small_guard.check(moved, previous=pts)
        rep_large = large_guard.check(moved, previous=pts)
        self.assertFalse(rep_small.accepted)
        self.assertIn("max_travel", rep_small.reasons)
        self.assertEqual(rep_small.excess_travel_count, len(pts))
        self.assertTrue(rep_large.accepted)

        # Subdividing the 0.03m move on the small guard succeeds cleanly in 4 sub-steps (0.0075m each)
        total_delta = moved - pts
        accepted, sub_rep = small_guard.subdivide_step(
            pts,
            lambda a0, a1, cur: cur + total_delta * (a1 - a0),
            max_depth=3,
        )
        self.assertEqual(sub_rep.action, "subdivided")
        self.assertGreaterEqual(sub_rep.subdivision_depth, 2)
        np.testing.assert_allclose(accepted, moved, atol=1e-5)

    def test_extreme_edge_stretching_rolls_back_only_affected_region(self):
        pts, tris, regions = _make_two_tri_surface()
        guard = GeometryAcceptanceGuard(
            pts,
            body_size=2.0,
            tris=tris,
            region_ids=regions,
            max_step_travel_ratio=0.50,
            max_edge_stretch=2.5,
        )
        proposed = pts.copy()
        # Region 0: extreme stretch (vertex 1 pulled 4x further along +X)
        proposed[1, 0] += 0.35
        # Region 1: valid gentle lift (+0.02 along +Z)
        proposed[3:6, 2] += 0.02

        rep = guard.check(proposed, previous=pts)
        self.assertFalse(rep.accepted)
        self.assertIn("extreme_edge_stretch", rep.reasons)
        self.assertGreater(rep.extreme_stretch_count, 0)

        accepted, rb_rep = guard.accept_or_rollback(proposed, pts)
        self.assertEqual(rb_rep.action, "region_rollback")
        # Region 1 kept its valid deformation untouched
        np.testing.assert_allclose(accepted[3:6], proposed[3:6], atol=1e-6)
        # Region 0 was damped/rolled back into valid edge stretch
        final_check = guard.check(accepted, previous=pts)
        self.assertTrue(final_check.accepted)

    def test_inverted_tetrahedron_rolls_back_only_affected_tet(self):
        pts, tets, regions = _make_two_tet_mesh()
        guard = GeometryAcceptanceGuard(
            pts,
            body_size=2.0,
            tets=tets,
            region_ids=regions,
            max_step_travel_ratio=0.25,
            min_tet_vol_ratio=0.15,
        )
        proposed = pts.copy()
        # Invert tet 0 by pushing apex vertex 3 through the z=0 base face
        proposed[3, 2] = -0.05
        # Valid slight expansion on tet 1
        proposed[7, 2] += 0.01

        rep = guard.check(proposed, previous=pts)
        self.assertFalse(rep.accepted)
        self.assertIn("inverted_tets", rep.reasons)
        self.assertEqual(rep.inverted_tet_count, 1)

        accepted, rb_rep = guard.accept_or_rollback(proposed, pts)
        self.assertEqual(rb_rep.action, "region_rollback")
        # Tet 0 is positive volume again; Tet 1 kept its valid growth
        dets = compute_tet_determinants(accepted, tets)
        self.assertGreater(dets[0], 0.0)
        self.assertGreater(dets[1], 0.0)
        np.testing.assert_allclose(accepted[4:8], proposed[4:8], atol=1e-6)

    def test_inverted_surface_triangle_rolls_back_only_affected_region(self):
        pts, tris, regions = _make_two_tri_surface()
        guard = GeometryAcceptanceGuard(
            pts,
            body_size=2.0,
            tris=tris,
            region_ids=regions,
            max_step_travel_ratio=0.25,
            min_tri_area_ratio=0.02,
        )
        proposed = pts.copy()
        # Flip triangle 0 upside down by moving vertex 2 across edge (0, 1)
        proposed[2, 1] = -0.08
        # Valid shift on triangle 1
        proposed[3:6, 2] += 0.015

        rep = guard.check(proposed, previous=pts)
        self.assertFalse(rep.accepted)
        self.assertIn("inverted_tris", rep.reasons)
        self.assertEqual(rep.inverted_tri_count, 1)

        accepted, rb_rep = guard.accept_or_rollback(proposed, pts)
        self.assertEqual(rb_rep.action, "region_rollback")
        np.testing.assert_allclose(accepted[3:6], proposed[3:6], atol=1e-6)
        self.assertTrue(guard.check(accepted, previous=pts).accepted)

    def test_non_finite_coordinates_and_invalid_skin_bindings(self):
        pts, tris, regions = _make_two_tri_surface()
        guard = GeometryAcceptanceGuard(pts, body_size=2.0, tris=tris, region_ids=regions)

        # Non-finite coordinate on vertex 0, valid shift on region 1
        proposed = pts.copy()
        proposed[0, 1] = np.nan
        proposed[3:6, 2] += 0.01
        rep = guard.check(proposed, previous=pts)
        self.assertFalse(rep.accepted)
        self.assertIn("non_finite", rep.reasons)
        self.assertEqual(rep.non_finite_count, 1)

        accepted, rb_rep = guard.accept_or_rollback(proposed, pts)
        self.assertTrue(np.isfinite(accepted).all())
        np.testing.assert_allclose(accepted[0], pts[0], atol=1e-6)
        np.testing.assert_allclose(accepted[3:6], proposed[3:6], atol=1e-6)

        # Invalid skin bindings: out-of-bounds index, NaN weight, bad sum
        skin_tet_v = np.array(
            [
                [0, 1, 2, 3],
                [0, 1, 99, 3],   # out of bounds
                [0, 1, 2, 3],    # NaN weight
                [0, 1, 2, 3],    # bad sum
                [0, 1, 2, 3],    # valid
                [0, 1, 2, 3],    # valid
            ],
            dtype=np.int32,
        )
        skin_bary = np.array(
            [
                [0.25, 0.25, 0.25, 0.25],
                [0.25, 0.25, 0.25, 0.25],
                [np.nan, 0.5, 0.25, 0.25],
                [0.5, 0.5, 0.5, 0.5],
                [0.25, 0.25, 0.25, 0.25],
                [0.25, 0.25, 0.25, 0.25],
            ],
            dtype=np.float32,
        )
        valid_mask, invalid_count = validate_skin_bindings(skin_tet_v, skin_bary, n_cage=8, n_skin=6)
        self.assertEqual(invalid_count, 3)
        np.testing.assert_array_equal(valid_mask, [True, False, False, False, True, True])

        san_idx, san_bary, san_valid = sanitize_skin_bindings(skin_tet_v, skin_bary, n_cage=8)
        self.assertTrue(np.all((san_idx >= 0) & (san_idx < 8)))
        self.assertTrue(np.isfinite(san_bary).all())
        np.testing.assert_allclose(san_bary.sum(axis=1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(san_valid, valid_mask)

        # Guard rejects invalid bindings and rolls back only the invalid skin vertices
        valid_prop = pts.copy()
        valid_prop[:, 2] += 0.01
        bind_rep = guard.check(
            valid_prop,
            previous=pts,
            skin_tet_v=skin_tet_v,
            skin_bary=skin_bary,
            n_cage_for_binding=8,
        )
        self.assertFalse(bind_rep.accepted)
        self.assertIn("invalid_skin_binding", bind_rep.reasons)
        self.assertEqual(bind_rep.invalid_binding_count, 3)

        accepted_b, _ = guard.accept_or_rollback(
            valid_prop,
            pts,
            skin_tet_v=skin_tet_v,
            skin_bary=skin_bary,
            n_cage_for_binding=8,
        )
        # Invalid binding rows rolled back to safe; valid rows kept deformation
        np.testing.assert_allclose(accepted_b[[1, 2, 3]], pts[[1, 2, 3]], atol=1e-6)
        np.testing.assert_allclose(accepted_b[[0, 4, 5]], valid_prop[[0, 4, 5]], atol=1e-6)


class SharedPipelineGuardIntegrationTests(unittest.TestCase):
    def test_shared_guard_recovers_corrupted_cage_and_invalid_skin_binding(self):
        sess = _make_cheek_session(with_tris=True)
        hit = np.array([0.0, 0.0, 0.015], dtype=np.float32)

        # Normal muscle and fat edits pass through the shared guard cleanly
        skin_m = sess.paint_muscle_and_solve(hit, radius=0.04, strength=0.6, substeps=4)
        self.assertTrue(np.isfinite(skin_m).all())
        self.assertIsNotNone(sess.last_cage_guard_report)
        self.assertIsNotNone(sess.last_skin_guard_report)

        skin_f = sess.paint_fat_and_solve(hit, radius=0.04, strength=0.6, substeps=4)
        self.assertTrue(np.isfinite(skin_f).all())

        # Inject a corrupted NaN + huge spike into the cage state and step again
        q_bad = sess.state_0.particle_q.numpy().copy()
        free_verts = np.flatnonzero(~sess.pinned)
        self.assertGreater(len(free_verts), 2)
        q_bad[free_verts[0]] = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
        q_bad[free_verts[1]] += np.array([0.0, 0.0, 5.0], dtype=np.float32)
        sess.state_0.particle_q.assign(q_bad)

        recovered_skin = sess.relax_and_solve(substeps=2)
        self.assertTrue(np.isfinite(recovered_skin).all())
        self.assertTrue(np.isfinite(sess.state_0.particle_q.numpy()).all())
        self.assertLess(
            float(np.max(np.linalg.norm(recovered_skin - sess.atlas.rest, axis=1))),
            sess._body_size * 0.35,
        )

        # Corrupt one skin binding row and confirm evaluate_skin catches and rolls it back
        safe_before = sess._last_safe_skin.copy()
        sess._raw_skin_tet_v[0, 0] = -1
        sess._skin_binding_valid_mask[0] = False
        skin_after_bad_bind = sess.evaluate_skin()
        self.assertTrue(np.isfinite(skin_after_bad_bind).all())
        self.assertIn("invalid_skin_binding", sess.last_skin_guard_report.reasons)
        np.testing.assert_allclose(skin_after_bad_bind[0], safe_before[0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
