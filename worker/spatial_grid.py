"""Exact 3D uniform spatial hash grid for fast pure-NumPy k-NN point queries."""

from __future__ import annotations

import math
import numpy as np

try:
    from scipy.spatial import cKDTree as _ScipyKDTree  # type: ignore
except Exception:
    _ScipyKDTree = None


_GRID_BIAS = 1 << 19
_GRID_MAX_COORD = 500000
_NBR_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)


def _auto_cell_size(bmin: np.ndarray, bmax: np.ndarray, n_pts: int) -> float:
    extent = np.maximum(bmax - bmin, 0.0)
    e0, e1, e2 = sorted((float(extent[0]), float(extent[1]), float(extent[2])))
    area = 2.0 * (e0 * e1 + e1 * e2 + e2 * e0)
    eff_area = max(area, e2 * e2 * 0.01)
    h = math.sqrt(eff_area * 12.0 / float(max(n_pts, 1)))
    return max(h, e2 * 1e-4, 1e-6)


class SpatialPointGrid:
    """Exact k-nearest-neighbor point index backed by SciPy cKDTree or a NumPy 3D hash grid."""

    def __init__(self, points: np.ndarray, cell_size: float | None = None):
        pts64 = np.ascontiguousarray(points, dtype=np.float64)
        if pts64.ndim != 2 or pts64.shape[1] != 3:
            raise ValueError(f"SpatialPointGrid requires (M, 3) points, got {pts64.shape}")
        self.n_points = int(pts64.shape[0])
        self._pts64 = pts64
        self._tree = _ScipyKDTree(pts64) if (_ScipyKDTree is not None and self.n_points > 0) else None
        self._has_grid = False

        if self._tree is not None or self.n_points == 0:
            return

        bmin = np.min(pts64, axis=0)
        bmax = np.max(pts64, axis=0)
        self._center64 = 0.5 * (bmin + bmax)
        self._pts_rel64 = np.ascontiguousarray(pts64 - self._center64, dtype=np.float64)
        self._ref_n2_64 = np.einsum("ij,ij->i", self._pts_rel64, self._pts_rel64)

        if self.n_points <= 64:
            return

        h = float(cell_size) if (cell_size is not None and cell_size > 0.0) else _auto_cell_size(bmin, bmax, self.n_points)
        self._h = h
        self._inv_h = 1.0 / h
        self._h2_thresh = np.float32(0.999 * h * h)
        self._grid_origin = bmin
        self._max_extent = float(np.max(bmax - bmin))

        coords = np.floor((pts64 - bmin) * self._inv_h).astype(np.int64)
        coords = np.clip(coords, -_GRID_MAX_COORD, _GRID_MAX_COORD)
        keys = (
            ((coords[:, 0] + _GRID_BIAS) << 40)
            | ((coords[:, 1] + _GRID_BIAS) << 20)
            | (coords[:, 2] + _GRID_BIAS)
        )
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        unique_keys, cell_starts, cell_counts = np.unique(
            sorted_keys, return_index=True, return_counts=True
        )

        self._order_i32 = order.astype(np.int32)
        self._unique_keys = unique_keys
        self._cell_starts = cell_starts.astype(np.int64)
        self._cell_counts = cell_counts.astype(np.int64)
        self._pts_sorted_f32 = np.ascontiguousarray(self._pts_rel64[order], dtype=np.float32)
        self._nbr_deltas = np.array(
            [(dx << 40) + (dy << 20) + dz for dx, dy, dz in _NBR_OFFSETS],
            dtype=np.int64,
        )
        self._has_grid = True

    def _gemm_knn(self, q64: np.ndarray, k_eff: int, sort_results: bool):
        n_q = int(q64.shape[0])
        if n_q == 0 or k_eff == 0:
            return np.empty((n_q, k_eff), dtype=np.float32), np.empty((n_q, k_eff), dtype=np.int32)

        dists = np.empty((n_q, k_eff), dtype=np.float32)
        indices = np.empty((n_q, k_eff), dtype=np.int32)
        q_rel = np.ascontiguousarray(q64 - self._center64, dtype=np.float64)
        q_n2 = np.einsum("ij,ij->i", q_rel, q_rel)
        chunk = 512
        for s0 in range(0, n_q, chunk):
            s1 = min(n_q, s0 + chunk)
            d2 = q_n2[s0:s1, None] + self._ref_n2_64[None, :] - 2.0 * (q_rel[s0:s1] @ self._pts_rel64.T)
            np.maximum(d2, 0.0, out=d2)
            if k_eff == 1:
                best = np.argmin(d2, axis=1)
                row_ar = np.arange(s1 - s0)
                dists[s0:s1, 0] = np.sqrt(d2[row_ar, best]).astype(np.float32)
                indices[s0:s1, 0] = best.astype(np.int32)
            else:
                if k_eff < self.n_points:
                    part = np.argpartition(d2, k_eff - 1, axis=1)[:, :k_eff]
                    row_ar = np.arange(s1 - s0)[:, None]
                    top_d2 = d2[row_ar, part]
                else:
                    part = np.broadcast_to(
                        np.arange(self.n_points, dtype=np.int64)[None, :], (s1 - s0, self.n_points)
                    )
                    top_d2 = d2
                if sort_results:
                    ord_k = np.argsort(top_d2, axis=1)
                    row_ar = np.arange(s1 - s0)[:, None]
                    top_d2 = top_d2[row_ar, ord_k]
                    part = part[row_ar, ord_k]
                dists[s0:s1] = np.sqrt(top_d2).astype(np.float32)
                indices[s0:s1] = part.astype(np.int32)
        return dists, indices

    def query(self, query_pts: np.ndarray, k: int = 1, sort_results: bool = True):
        """Query exact k nearest neighbors for (N, 3) points -> (dists (N, k_eff) float32, indices (N, k_eff) int32)."""
        q64 = np.asarray(query_pts, dtype=np.float64)
        if q64.ndim != 2 or q64.shape[1] != 3:
            raise ValueError(f"query expects (N, 3) points, got {q64.shape}")
        n_q = int(q64.shape[0])
        k_eff = min(max(int(k), 0), self.n_points)
        if n_q == 0 or k_eff == 0:
            return np.empty((n_q, k_eff), dtype=np.float32), np.empty((n_q, k_eff), dtype=np.int32)

        if self._tree is not None:
            d, idx = self._tree.query(q64, k=k_eff)
            if k_eff == 1:
                d = d[:, None]
                idx = idx[:, None]
            return np.asarray(d, dtype=np.float32), np.asarray(idx, dtype=np.int32)

        if not self._has_grid or k_eff > 2048:
            return self._gemm_knn(q64, k_eff, sort_results)

        dists = np.empty((n_q, k_eff), dtype=np.float32)
        indices = np.empty((n_q, k_eff), dtype=np.int32)

        unique_keys = self._unique_keys
        n_unique = len(unique_keys)
        cell_starts = self._cell_starts
        cell_counts = self._cell_counts
        pts_sorted_f32 = self._pts_sorted_f32
        order_i32 = self._order_i32
        nbr_deltas = self._nbr_deltas
        inv_h = self._inv_h
        grid_origin = self._grid_origin
        h2_thresh = self._h2_thresh
        max_cands = 2048
        # Guard against float32 cancellation if queries are far from reference center
        safe_f32_radius = max(self._max_extent * 64.0, 64.0)

        chunk_size = 4096
        for s0 in range(0, n_q, chunk_size):
            s1 = min(n_q, s0 + chunk_size)
            qc64 = q64[s0:s1]
            nq_c = s1 - s0

            qc_rel = qc64 - self._center64
            within_f32 = np.all(np.abs(qc_rel) <= safe_f32_radius, axis=1)

            c = np.floor((qc64 - grid_origin) * inv_h).astype(np.int64)
            in_bounds = within_f32 & np.all((c >= -_GRID_MAX_COORD) & (c <= _GRID_MAX_COORD), axis=1)

            c_safe = np.where(in_bounds[:, None], c, 0)
            base_keys = (
                ((c_safe[:, 0] + _GRID_BIAS) << 40)
                | ((c_safe[:, 1] + _GRID_BIAS) << 20)
                | (c_safe[:, 2] + _GRID_BIAS)
            )
            nbr_keys = base_keys[:, None] + nbr_deltas[None, :]
            flat_keys = nbr_keys.ravel()
            pos = np.searchsorted(unique_keys, flat_keys)
            pos_clamped = np.minimum(pos, n_unique - 1).reshape(nq_c, 27)
            hit = (unique_keys[pos_clamped] == nbr_keys) & in_bounds[:, None]

            counts = np.where(hit, cell_counts[pos_clamped], 0)
            tot = counts.sum(axis=1)
            fast_mask = in_bounds & (tot >= k_eff) & (tot <= max_cands)

            accepted = np.zeros(nq_c, dtype=bool)
            fast_rows = np.flatnonzero(fast_mask)
            if len(fast_rows) > 0:
                n_fast = len(fast_rows)
                fc = counts[fast_rows]
                active_row, active_nbr = np.nonzero(fc > 0)
                active_lens = fc[active_row, active_nbr]
                active_starts = cell_starts[pos_clamped[fast_rows[active_row], active_nbr]]

                cell_offsets = np.zeros(len(active_lens), dtype=np.int64)
                if len(active_lens) > 1:
                    cell_offsets[1:] = np.cumsum(active_lens[:-1])
                total_pairs = int(active_lens.sum())
                pair_idx = np.arange(total_pairs, dtype=np.int64)
                cand_sorted_idx = pair_idx - np.repeat(cell_offsets - active_starts, active_lens)
                cand_row = np.repeat(active_row, active_lens)

                row_tots = tot[fast_rows]
                row_offsets = np.zeros(n_fast, dtype=np.int64)
                if n_fast > 1:
                    row_offsets[1:] = np.cumsum(row_tots[:-1])
                cand_col = pair_idx - row_offsets[cand_row]

                q_fast_f32 = qc_rel[fast_rows].astype(np.float32)
                diff = pts_sorted_f32[cand_sorted_idx] - q_fast_f32[cand_row]
                cand_d2 = np.einsum("ij,ij->i", diff, diff)

                max_c = int(row_tots.max())
                buf_d2 = np.full((n_fast, max_c), np.inf, dtype=np.float32)
                buf_idx = np.full((n_fast, max_c), -1, dtype=np.int32)
                buf_d2[cand_row, cand_col] = cand_d2
                buf_idx[cand_row, cand_col] = order_i32[cand_sorted_idx]

                if k_eff == 1:
                    best_col = np.argmin(buf_d2, axis=1)
                    row_ar = np.arange(n_fast)
                    best_d2 = buf_d2[row_ar, best_col][:, None]
                    best_i = buf_idx[row_ar, best_col][:, None]
                    kth_d2 = best_d2[:, 0]
                else:
                    if k_eff < max_c:
                        part = np.argpartition(buf_d2, k_eff - 1, axis=1)[:, :k_eff]
                        row_ar = np.arange(n_fast)[:, None]
                        top_d2 = buf_d2[row_ar, part]
                        top_i = buf_idx[row_ar, part]
                    else:
                        top_d2 = buf_d2
                        top_i = buf_idx
                    kth_d2 = np.max(top_d2, axis=1)
                    if sort_results:
                        ord_k = np.argsort(top_d2, axis=1)
                        row_ar = np.arange(n_fast)[:, None]
                        best_d2 = top_d2[row_ar, ord_k]
                        best_i = top_i[row_ar, ord_k]
                    else:
                        best_d2, best_i = top_d2, top_i

                exact_ok = kth_d2 <= h2_thresh
                ok_rows = fast_rows[exact_ok]
                if len(ok_rows) > 0:
                    dists[s0 + ok_rows] = np.sqrt(np.maximum(best_d2[exact_ok], 0.0)).astype(np.float32)
                    indices[s0 + ok_rows] = best_i[exact_ok]
                    accepted[ok_rows] = True

            need_fb = np.flatnonzero(~accepted)
            if len(need_fb) > 0:
                fb_d, fb_i = self._gemm_knn(qc64[need_fb], k_eff, sort_results)
                dists[s0 + need_fb] = fb_d
                indices[s0 + need_fb] = fb_i

        return dists, indices
