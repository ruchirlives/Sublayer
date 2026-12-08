import unittest
import numpy as np

from spatial_grid import SpatialPointGrid


def _brute_force_knn(ref_pts: np.ndarray, query_pts: np.ndarray, k: int):
    k_eff = min(max(int(k), 0), len(ref_pts))
    diff = query_pts[:, None, :] - ref_pts[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    order = np.argsort(d2, axis=1)[:, :k_eff]
    d = np.sqrt(np.take_along_axis(d2, order, axis=1)).astype(np.float32)
    return d, order.astype(np.int32)


class SpatialPointGridTests(unittest.TestCase):
    def _assert_matches_brute_force(self, ref_pts: np.ndarray, query_pts: np.ndarray, k: int):
        grid = SpatialPointGrid(ref_pts)
        # Force pure-NumPy path verification even if scipy is later installed
        grid._tree = None
        if ref_pts.shape[0] > 64 and not grid._has_grid:
            grid = SpatialPointGrid(ref_pts)
        ref_d, ref_idx = _brute_force_knn(ref_pts, query_pts, k)

        for sort_results in (True, False):
            got_d, got_idx = grid.query(query_pts, k=k, sort_results=sort_results)
            self.assertEqual(got_d.shape, ref_d.shape)
            self.assertEqual(got_idx.shape, ref_idx.shape)
            self.assertEqual(got_d.dtype, np.float32)
            self.assertEqual(got_idx.dtype, np.int32)
            if len(query_pts) == 0 or ref_d.shape[1] == 0:
                continue

            if sort_results:
                np.testing.assert_allclose(got_d, ref_d, rtol=1e-4, atol=1e-5)
            else:
                got_sorted_d = np.sort(got_d, axis=1)
                np.testing.assert_allclose(got_sorted_d, ref_d, rtol=1e-4, atol=1e-5)

            # Verify every returned index is unique per query and matches the claimed distance
            for r in range(len(query_pts)):
                self.assertEqual(len(set(got_idx[r].tolist())), got_idx.shape[1])
                true_d_for_got = np.linalg.norm(ref_pts[got_idx[r]] - query_pts[r], axis=1)
                if sort_results:
                    np.testing.assert_allclose(true_d_for_got, ref_d[r], rtol=1e-4, atol=1e-5)
                else:
                    np.testing.assert_allclose(np.sort(true_d_for_got), ref_d[r], rtol=1e-4, atol=1e-5)

    def test_small_cloud_gemm_path(self):
        rng = np.random.default_rng(7)
        ref_pts = rng.uniform(-1.0, 1.0, size=(32, 3))
        query_pts = rng.uniform(-1.5, 1.5, size=(40, 3))
        for k in (1, 8, 24, 40):
            self._assert_matches_brute_force(ref_pts, query_pts, k)

    def test_surface_shell_and_out_of_bounds_queries(self):
        rng = np.random.default_rng(42)
        # Points sampled on an offset spherical scalp shell (mimics mesh centroids)
        u = rng.uniform(0.0, 2.0 * np.pi, size=1800)
        z = rng.uniform(-1.0, 1.0, size=1800)
        r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        center = np.array([12.5, -3.25, 1.6], dtype=np.float64)
        ref_pts = center + 0.12 * np.column_stack([r_xy * np.cos(u), r_xy * np.sin(u), z])

        # Mix of tight surface queries, moderately outside queries, and extreme far-away outliers
        q_near = center + 0.12 * rng.normal(0.0, 1.0, size=(200, 3))
        q_mid = center + rng.uniform(-0.8, 0.8, size=(60, 3))
        q_far = np.array([[10000.0, -5000.0, 2500.0], [-1e7, 0.0, 1e7]])
        query_pts = np.vstack([q_near, q_mid, q_far])

        for k in (1, 8, 16, 24):
            self._assert_matches_brute_force(ref_pts, query_pts, k)

    def test_dense_cluster_exceeding_max_cands_fallback(self):
        rng = np.random.default_rng(99)
        # Put 2300 points tightly inside one tiny region + 200 spread out -> forces tot > 2048 fallback
        cluster = rng.normal(0.0, 1e-4, size=(2300, 3))
        outer = rng.uniform(-2.0, 2.0, size=(200, 3))
        ref_pts = np.vstack([cluster, outer])
        query_pts = np.vstack([rng.normal(0.0, 2e-4, size=(30, 3)), rng.uniform(-2.0, 2.0, size=(30, 3))])
        self._assert_matches_brute_force(ref_pts, query_pts, k=16)

    def test_empty_queries(self):
        ref_pts = np.zeros((100, 3), dtype=np.float64)
        grid = SpatialPointGrid(ref_pts)
        d, idx = grid.query(np.empty((0, 3), dtype=np.float64), k=16)
        self.assertEqual(d.shape, (0, 16))
        self.assertEqual(idx.shape, (0, 16))


if __name__ == "__main__":
    unittest.main()
