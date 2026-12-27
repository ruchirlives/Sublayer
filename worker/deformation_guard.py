"""Common geometry acceptance safeguard for the shared deformation pipeline.

Both muscle growth and fat simulation feed into the same skin and tissue-cage
deformation. This module provides a unified acceptance check and recovery
mechanism (step subdivision and affected-region rollback) for:

  1. Maximum vertex travel relative to body size.
  2. Extreme edge stretching (and optional collapse).
  3. Inverted or degenerate tetrahedra and surface triangles.
  4. Invalid skin bindings and non-finite coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class GeometryCheckReport:
    """Structured result from evaluating a proposed deformation step."""

    accepted: bool
    reasons: tuple[str, ...]
    non_finite_count: int
    invalid_binding_count: int
    excess_travel_count: int
    max_travel_ratio: float
    extreme_stretch_count: int
    max_stretch_ratio: float
    inverted_tet_count: int
    inverted_tri_count: int
    bad_vertices: np.ndarray
    action: str = "accepted"
    subdivision_depth: int = 0
    rolled_back_vertices: int = 0


def extract_unique_edges(
    tets: np.ndarray | None = None,
    tris: np.ndarray | None = None,
) -> np.ndarray:
    """Extract unique undirected edges (E, 2) from tetrahedra and/or triangles."""
    parts = []
    if tets is not None and len(tets) > 0:
        t = np.asarray(tets, dtype=np.int32).reshape(-1, 4)
        parts.append(
            np.concatenate(
                (
                    t[:, [0, 1]],
                    t[:, [0, 2]],
                    t[:, [0, 3]],
                    t[:, [1, 2]],
                    t[:, [1, 3]],
                    t[:, [2, 3]],
                ),
                axis=0,
            )
        )
    if tris is not None and len(tris) > 0:
        f = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        parts.append(
            np.concatenate(
                (f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]),
                axis=0,
            )
        )
    if not parts:
        return np.empty((0, 2), dtype=np.int32)
    edges = np.sort(np.concatenate(parts, axis=0), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    if len(edges) == 0:
        return np.empty((0, 2), dtype=np.int32)
    stride = int(edges.max()) + 1
    keys = edges[:, 0].astype(np.int64) * np.int64(stride) + edges[:, 1].astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    return edges[uniq_idx].astype(np.int32)


def validate_skin_bindings(
    skin_tet_v: np.ndarray | None,
    skin_bary: np.ndarray | None,
    n_cage: int,
    *,
    n_skin: int | None = None,
    cage_points: np.ndarray | None = None,
    weight_tol: float = 1e-4,
    sum_tol: float = 1e-3,
) -> tuple[np.ndarray, int]:
    """Validate skin-to-cage barycentric/IDW bindings.

    Returns (valid_mask, invalid_count) where valid_mask has shape (n_skin,).
    """
    if skin_tet_v is None or skin_bary is None:
        count = int(n_skin or 0)
        return np.ones(count, dtype=bool), 0

    idx = np.asarray(skin_tet_v)
    bary = np.asarray(skin_bary, dtype=np.float64)
    if idx.ndim != 2 or bary.ndim != 2 or idx.shape != bary.shape:
        count = int(n_skin if n_skin is not None else (len(idx) if idx.ndim >= 1 else 0))
        return np.zeros(count, dtype=bool), count
    if n_skin is not None and len(idx) != n_skin:
        return np.zeros(int(n_skin), dtype=bool), int(n_skin)

    n = len(idx)
    if n == 0:
        return np.ones(0, dtype=bool), 0
    if n_cage <= 0:
        return np.zeros(n, dtype=bool), n

    if not np.issubdtype(idx.dtype, np.integer):
        return np.zeros(n, dtype=bool), n

    in_bounds = np.all((idx >= 0) & (idx < n_cage), axis=1)
    finite_w = np.all(np.isfinite(bary), axis=1)
    bounds_w = np.all((bary >= -weight_tol) & (bary <= 1.0 + weight_tol), axis=1)
    sum_w = np.abs(bary.sum(axis=1) - 1.0) <= sum_tol
    valid = in_bounds & finite_w & bounds_w & sum_w

    if cage_points is not None:
        cp = np.asarray(cage_points)
        if cp.ndim != 2 or len(cp) < n_cage:
            return np.zeros(n, dtype=bool), n
        cage_finite = np.isfinite(cp).all(axis=1)
        safe_idx = np.clip(idx, 0, len(cp) - 1)
        valid &= np.all(cage_finite[safe_idx], axis=1)

    invalid_count = int(np.count_nonzero(~valid))
    return valid, invalid_count


def sanitize_skin_bindings(
    skin_tet_v: np.ndarray,
    skin_bary: np.ndarray,
    n_cage: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return safe clamped/normalized bindings along with the original valid_mask.

    Guarantees GPU embedding kernels never read out-of-bounds cage indices or
    multiply by NaN/Inf weights, while preserving `valid_mask` so invalid rows
    can be reported and rolled back to their safe skin positions.
    """
    valid_mask, _ = validate_skin_bindings(skin_tet_v, skin_bary, n_cage)
    idx = np.asarray(skin_tet_v, dtype=np.int32).copy()
    bary = np.asarray(skin_bary, dtype=np.float32).copy()
    if n_cage > 0 and len(idx) > 0:
        idx = np.clip(idx, 0, n_cage - 1)
        bad_w = ~np.isfinite(bary)
        if np.any(bad_w):
            bary[bad_w] = 0.0
        bary = np.clip(bary, 0.0, 1.0)
        row_sum = bary.sum(axis=1, keepdims=True)
        zero_rows = row_sum[:, 0] <= 1e-8
        if np.any(zero_rows):
            bary[zero_rows] = 0.0
            bary[zero_rows, 0] = 1.0
            row_sum[zero_rows] = 1.0
        bary = (bary / row_sum).astype(np.float32)
    return idx, bary, valid_mask


def compute_tet_determinants(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed tetrahedral determinants (6 * signed volume)."""
    if len(tets) == 0:
        return np.empty(0, dtype=np.float64)
    corners = np.asarray(points, dtype=np.float64)[tets]
    return np.einsum(
        "ij,ij->i",
        corners[:, 1] - corners[:, 0],
        np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]),
    )


def compute_tri_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute unnormalized triangle face normals (2 * area * unit_normal)."""
    if len(tris) == 0:
        return np.empty((0, 3), dtype=np.float64)
    tri_pts = np.asarray(points, dtype=np.float64)[tris]
    return np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])


class GeometryAcceptanceGuard:
    """Unified geometry quality guard with step subdivision and region rollback.

    Intended to sit at every shared deformation boundary (tissue cage rest-shape
    updates, VBD / live fat stepping, muscle growth/relaxation, and skin
    embedding/wrapping).
    """

    def __init__(
        self,
        rest_points: np.ndarray,
        *,
        body_size: float | None = None,
        tets: np.ndarray | None = None,
        tris: np.ndarray | None = None,
        edges: np.ndarray | None = None,
        rest_tet_det: np.ndarray | None = None,
        region_ids: np.ndarray | None = None,
        paired_stride: int | None = None,
        pinned: np.ndarray | None = None,
        max_step_travel_ratio: float = 0.06,
        max_total_travel_ratio: float | None = 0.35,
        max_edge_stretch: float = 3.5,
        min_edge_ratio: float = 0.05,
        min_tet_vol_ratio: float = 0.15,
        max_tet_vol_ratio: float = 4.5,
        min_tri_area_ratio: float = 0.02,
    ):
        rest = np.asarray(rest_points, dtype=np.float64)
        self.rest_points = rest.copy()
        self.n_verts = len(rest)
        if body_size is None:
            if self.n_verts > 0 and np.isfinite(rest).all():
                span = float(np.max(rest.max(axis=0) - rest.min(axis=0)))
            else:
                span = 1.0
            self.body_size = max(span, 1e-4)
        else:
            self.body_size = max(float(body_size), 1e-4)

        self.tets = (
            np.asarray(tets, dtype=np.int32).reshape(-1, 4)
            if tets is not None and len(tets) > 0
            else np.empty((0, 4), dtype=np.int32)
        )
        self.tris = (
            np.asarray(tris, dtype=np.int32).reshape(-1, 3)
            if tris is not None and len(tris) > 0
            else np.empty((0, 3), dtype=np.int32)
        )
        if edges is not None:
            self.edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        else:
            # For conforming 2-layer cages with surface tris provided alongside
            # tets, prefer surface tris edges if edges weren't explicitly given
            # so legitimate radial thickness growth isn't conflated with lateral
            # surface stretching; otherwise extract edges from tets/tris.
            if paired_stride is not None and len(self.tris) > 0:
                self.edges = extract_unique_edges(tris=self.tris)
            else:
                self.edges = extract_unique_edges(tets=self.tets, tris=self.tris)

        self.region_ids = (
            np.asarray(region_ids, dtype=np.int32).copy()
            if region_ids is not None
            else None
        )
        self.paired_stride = int(paired_stride) if paired_stride is not None else None
        self.pinned = (
            np.asarray(pinned, dtype=bool).copy()
            if pinned is not None
            else np.zeros(self.n_verts, dtype=bool)
        )

        self.max_step_travel_ratio = float(max_step_travel_ratio)
        self.max_total_travel_ratio = (
            None if max_total_travel_ratio is None else float(max_total_travel_ratio)
        )
        self.max_edge_stretch = float(max_edge_stretch)
        self.min_edge_ratio = float(min_edge_ratio)
        self.min_tet_vol_ratio = float(min_tet_vol_ratio)
        self.max_tet_vol_ratio = float(max_tet_vol_ratio)
        self.min_tri_area_ratio = float(min_tri_area_ratio)

        # Precompute reference geometry metrics
        if len(self.tets) > 0:
            det = (
                np.asarray(rest_tet_det, dtype=np.float64).copy()
                if rest_tet_det is not None
                else compute_tet_determinants(rest, self.tets)
            )
            self.rest_tet_det = det
            self.valid_tet_mask = np.isfinite(det) & (det > 1e-15)
        else:
            self.rest_tet_det = np.empty(0, dtype=np.float64)
            self.valid_tet_mask = np.empty(0, dtype=bool)

        if len(self.tris) > 0:
            tri_pts = rest[self.tris]
            e1 = tri_pts[:, 1] - tri_pts[:, 0]
            e2 = tri_pts[:, 2] - tri_pts[:, 0]
            normals = np.cross(e1, e2)
            area2 = np.einsum("ij,ij->i", normals, normals)
            side = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
            self.rest_tri_normals = normals
            self.rest_tri_area2 = area2
            # Exclude degenerate and near-collinear sliver rest triangles so
            # pre-existing template slivers do not trigger false rollbacks.
            self.valid_tri_mask = (
                np.isfinite(area2)
                & (area2 > 1e-18)
                & (np.sqrt(np.maximum(area2, 0.0)) > 0.025 * side)
            )
        else:
            self.rest_tri_normals = np.empty((0, 3), dtype=np.float64)
            self.rest_tri_area2 = np.empty(0, dtype=np.float64)
            self.valid_tri_mask = np.empty(0, dtype=bool)

        if len(self.edges) > 0:
            elen = np.linalg.norm(
                rest[self.edges[:, 1]] - rest[self.edges[:, 0]], axis=1
            )
            self.rest_edge_lengths = elen
            self.valid_edge_mask = np.isfinite(elen) & (elen > 1e-6)
            self._adj_ea = np.concatenate((self.edges[:, 0], self.edges[:, 1]))
            self._adj_eb = np.concatenate((self.edges[:, 1], self.edges[:, 0]))
            self._adj_deg = np.maximum(
                np.bincount(self._adj_ea, minlength=self.n_verts).astype(np.float64), 1.0
            )
        else:
            self.rest_edge_lengths = np.empty(0, dtype=np.float64)
            self.valid_edge_mask = np.empty(0, dtype=bool)
            self._adj_ea = np.empty(0, dtype=np.int32)
            self._adj_eb = np.empty(0, dtype=np.int32)
            self._adj_deg = np.ones(self.n_verts, dtype=np.float64)

    def update_reference(
        self,
        ref_points: np.ndarray | None = None,
        *,
        ref_tet_det: np.ndarray | None = None,
        ref_edge_lengths: np.ndarray | None = None,
    ) -> None:
        """Update reference points, tet determinants, tri normals, and edge lengths after a rest-shape edit."""
        if ref_points is not None:
            pts = np.asarray(ref_points, dtype=np.float64)
            if len(pts) == self.n_verts and np.isfinite(pts).all():
                self.rest_points = pts.copy()
                if len(self.tris) > 0:
                    tri_pts = pts[self.tris]
                    e1 = tri_pts[:, 1] - tri_pts[:, 0]
                    e2 = tri_pts[:, 2] - tri_pts[:, 0]
                    normals = np.cross(e1, e2)
                    area2 = np.einsum("ij,ij->i", normals, normals)
                    side = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
                    self.rest_tri_normals = normals
                    self.rest_tri_area2 = area2
                    self.valid_tri_mask = (
                        np.isfinite(area2)
                        & (area2 > 1e-18)
                        & (np.sqrt(np.maximum(area2, 0.0)) > 0.025 * side)
                    )

        if ref_tet_det is not None and len(self.tets) > 0:
            det = np.asarray(ref_tet_det, dtype=np.float64).copy()
            self.rest_tet_det = det
            self.valid_tet_mask = np.isfinite(det) & (det > 1e-15)
        elif ref_points is not None and len(self.tets) > 0:
            det = compute_tet_determinants(ref_points, self.tets)
            self.rest_tet_det = det
            self.valid_tet_mask = np.isfinite(det) & (det > 1e-15)

        if ref_edge_lengths is not None and len(self.edges) > 0:
            elen = np.asarray(ref_edge_lengths, dtype=np.float64).copy()
            self.rest_edge_lengths = elen
            self.valid_edge_mask = np.isfinite(elen) & (elen > 1e-6)
        elif ref_points is not None and len(self.edges) > 0:
            pts = np.asarray(ref_points, dtype=np.float64)
            elen = np.linalg.norm(
                pts[self.edges[:, 1]] - pts[self.edges[:, 0]], axis=1
            )
            self.rest_edge_lengths = elen
            self.valid_edge_mask = np.isfinite(elen) & (elen > 1e-6)

    def _expand_paired_vertices(self, mask: np.ndarray) -> np.ndarray:
        """For 2-layer conforming prism cages, pair outer and inner fascia columns."""
        stride = self.paired_stride
        if stride is None or stride <= 0 or len(mask) < 2 * stride:
            return mask
        out = mask.copy()
        col_bad = out[:stride] | out[stride : 2 * stride]
        out[:stride] |= col_bad
        out[stride : 2 * stride] |= col_bad
        return out

    def check(
        self,
        proposed: np.ndarray,
        previous: np.ndarray | None = None,
        *,
        expected_tet_det: np.ndarray | None = None,
        ref_edge_lengths: np.ndarray | None = None,
        skin_tet_v: np.ndarray | None = None,
        skin_bary: np.ndarray | None = None,
        cage_points_for_binding: np.ndarray | None = None,
        n_cage_for_binding: int | None = None,
        max_step_travel_ratio: float | None = None,
        max_total_travel_ratio: float | None = None,
        max_edge_stretch: float | None = None,
        min_edge_ratio: float | None = None,
        min_tet_vol_ratio: float | None = None,
        max_tet_vol_ratio: float | None = None,
        min_tri_area_ratio: float | None = None,
    ) -> GeometryCheckReport:
        """Run all geometry acceptance checks on `proposed`."""
        pts = np.asarray(proposed, dtype=np.float64)
        n = len(pts)
        bad_verts = np.zeros(n, dtype=bool)
        reasons: list[str] = []

        # 1. Non-finite coordinates
        finite_v = np.isfinite(pts).all(axis=1)
        non_finite_mask = ~finite_v
        non_finite_count = int(np.count_nonzero(non_finite_mask))
        if non_finite_count > 0:
            bad_verts |= non_finite_mask
            reasons.append("non_finite")

        # Use finite-substituted points for subsequent geometric checks so one
        # NaN vertex does not corrupt unrelated vectorized reductions.
        eval_pts = pts
        if non_finite_count > 0:
            eval_pts = pts.copy()
            fallback = (
                np.asarray(previous, dtype=np.float64)
                if previous is not None
                else self.rest_points
            )
            eval_pts[non_finite_mask] = fallback[non_finite_mask]

        # 2. Invalid skin bindings (when supplied)
        invalid_binding_count = 0
        if skin_tet_v is not None or skin_bary is not None:
            nc = (
                int(n_cage_for_binding)
                if n_cage_for_binding is not None
                else (
                    len(cage_points_for_binding)
                    if cage_points_for_binding is not None
                    else 0
                )
            )
            valid_bind, invalid_binding_count = validate_skin_bindings(
                skin_tet_v,
                skin_bary,
                nc,
                n_skin=n,
                cage_points=cage_points_for_binding,
            )
            if invalid_binding_count > 0:
                if len(valid_bind) == n:
                    bad_verts |= ~valid_bind
                else:
                    bad_verts[:] = True
                reasons.append("invalid_skin_binding")

        # 3. Maximum vertex travel relative to body size
        step_lim_ratio = (
            self.max_step_travel_ratio
            if max_step_travel_ratio is None
            else float(max_step_travel_ratio)
        )
        total_lim_ratio = (
            self.max_total_travel_ratio
            if max_total_travel_ratio is None
            else float(max_total_travel_ratio)
        )
        excess_travel = np.zeros(n, dtype=bool)
        max_travel_ratio = 0.0
        if previous is not None and step_lim_ratio > 0.0:
            prev = np.asarray(previous, dtype=np.float64)
            step_dist = np.linalg.norm(eval_pts - prev, axis=1)
            step_ratio = step_dist / self.body_size
            if len(step_ratio) > 0:
                max_travel_ratio = max(max_travel_ratio, float(np.max(step_ratio)))
            excess_travel |= (~np.isfinite(step_ratio)) | (step_ratio > step_lim_ratio)
        if total_lim_ratio is not None and total_lim_ratio > 0.0 and len(self.rest_points) == n:
            total_dist = np.linalg.norm(eval_pts - self.rest_points, axis=1)
            total_ratio = total_dist / self.body_size
            if len(total_ratio) > 0:
                max_travel_ratio = max(
                    max_travel_ratio, float(np.max(total_ratio)) if previous is None else max_travel_ratio
                )
            excess_travel |= (~np.isfinite(total_ratio)) | (total_ratio > total_lim_ratio)
        excess_travel_count = int(np.count_nonzero(excess_travel))
        if excess_travel_count > 0:
            bad_verts |= excess_travel
            reasons.append("max_travel")

        # 4. Extreme edge stretching
        extreme_stretch_count = 0
        max_stretch_ratio = 1.0
        if len(self.edges) > 0:
            ref_e = (
                np.asarray(ref_edge_lengths, dtype=np.float64)
                if ref_edge_lengths is not None
                else self.rest_edge_lengths
            )
            valid_e = np.isfinite(ref_e) & (ref_e > 1e-6)
            if np.any(valid_e):
                e_lim_max = (
                    self.max_edge_stretch
                    if max_edge_stretch is None
                    else float(max_edge_stretch)
                )
                e_lim_min = (
                    self.min_edge_ratio
                    if min_edge_ratio is None
                    else float(min_edge_ratio)
                )
                cur_e = np.linalg.norm(
                    eval_pts[self.edges[:, 1]] - eval_pts[self.edges[:, 0]], axis=1
                )
                ratio = np.ones(len(self.edges), dtype=np.float64)
                ratio[valid_e] = cur_e[valid_e] / ref_e[valid_e]
                max_stretch_ratio = float(np.max(ratio[valid_e]))
                bad_e = valid_e & (
                    (~np.isfinite(ratio))
                    | (ratio > e_lim_max)
                    | ((e_lim_min > 0.0) & (ratio < e_lim_min))
                )
                extreme_stretch_count = int(np.count_nonzero(bad_e))
                if extreme_stretch_count > 0:
                    bad_verts[self.edges[bad_e].ravel()] = True
                    reasons.append("extreme_edge_stretch")

        # 5. Inverted or degenerate tetrahedra
        inverted_tet_count = 0
        if len(self.tets) > 0:
            exp_det = (
                np.asarray(expected_tet_det, dtype=np.float64)
                if expected_tet_det is not None
                else self.rest_tet_det
            )
            valid_t = np.isfinite(exp_det) & (exp_det > 1e-15)
            if np.any(valid_t):
                t_min = (
                    self.min_tet_vol_ratio
                    if min_tet_vol_ratio is None
                    else float(min_tet_vol_ratio)
                )
                t_max = (
                    self.max_tet_vol_ratio
                    if max_tet_vol_ratio is None
                    else float(max_tet_vol_ratio)
                )
                cur_det = compute_tet_determinants(eval_pts, self.tets)
                if len(self.rest_tet_det) == len(exp_det) and np.all(self.rest_tet_det[valid_t] > 1e-15):
                    lower_ref = np.minimum(self.rest_tet_det, exp_det)
                    upper_ref = np.maximum(self.rest_tet_det, exp_det)
                else:
                    lower_ref = exp_det
                    upper_ref = exp_det
                # Always reject truly inverted/collapsed tets; only apply tight
                # volume-ratio bounds on non-microscopic tets so float32 noise on
                # sub-millimeter fingernail slivers does not roll back the body.
                ratio_valid = valid_t & (lower_ref > 1e-11 * (self.body_size ** 3))
                bad_t = (
                    (valid_t & ((~np.isfinite(cur_det)) | (cur_det <= 0.0)))
                    | (ratio_valid & ((cur_det < t_min * lower_ref) | (cur_det > t_max * upper_ref)))
                )
                inverted_tet_count = int(np.count_nonzero(bad_t))
                if inverted_tet_count > 0:
                    bad_verts[self.tets[bad_t].ravel()] = True
                    reasons.append("inverted_tets")

        # 6. Inverted or collapsed surface triangles
        inverted_tri_count = 0
        if len(self.tris) > 0 and np.any(self.valid_tri_mask):
            f_min = (
                self.min_tri_area_ratio
                if min_tri_area_ratio is None
                else float(min_tri_area_ratio)
            )
            cur_n = compute_tri_normals(eval_pts, self.tris)
            proj = np.einsum("ij,ij->i", cur_n, self.rest_tri_normals)
            bad_f = self.valid_tri_mask & (
                (~np.isfinite(proj)) | (proj < f_min * self.rest_tri_area2)
            )
            inverted_tri_count = int(np.count_nonzero(bad_f))
            if inverted_tri_count > 0:
                bad_verts[self.tris[bad_f].ravel()] = True
                reasons.append("inverted_tris")

        bad_verts = self._expand_paired_vertices(bad_verts)
        accepted = len(reasons) == 0
        return GeometryCheckReport(
            accepted=accepted,
            reasons=tuple(reasons),
            non_finite_count=non_finite_count,
            invalid_binding_count=invalid_binding_count,
            excess_travel_count=excess_travel_count,
            max_travel_ratio=max_travel_ratio,
            extreme_stretch_count=extreme_stretch_count,
            max_stretch_ratio=max_stretch_ratio,
            inverted_tet_count=inverted_tet_count,
            inverted_tri_count=inverted_tri_count,
            bad_vertices=bad_verts,
            action="accepted" if accepted else "rejected",
        )

    def accept_or_rollback(
        self,
        proposed: np.ndarray,
        safe: np.ndarray,
        *,
        expected_tet_det: np.ndarray | None = None,
        ref_edge_lengths: np.ndarray | None = None,
        skin_tet_v: np.ndarray | None = None,
        skin_bary: np.ndarray | None = None,
        cage_points_for_binding: np.ndarray | None = None,
        n_cage_for_binding: int | None = None,
        max_damp_iters: int = 6,
        max_rollback_iters: int = 8,
        use_region_ids: bool = True,
        **check_kwargs,
    ) -> tuple[np.ndarray, GeometryCheckReport]:
        """Accept `proposed` if valid; otherwise damp or roll back only the affected region."""
        out_dtype = np.asarray(proposed).dtype
        cand = np.asarray(proposed, dtype=np.float64).copy()
        safe64 = np.asarray(safe, dtype=np.float64)

        common_kw = dict(
            expected_tet_det=expected_tet_det,
            ref_edge_lengths=ref_edge_lengths,
            skin_tet_v=skin_tet_v,
            skin_bary=skin_bary,
            cage_points_for_binding=cage_points_for_binding,
            n_cage_for_binding=n_cage_for_binding,
            **check_kwargs,
        )
        initial_report = self.check(cand, previous=safe64, **common_kw)
        if initial_report.accepted:
            return cand.astype(out_dtype), initial_report

        rolled_mask = np.zeros(len(cand), dtype=bool)

        # Immediately restore any non-finite vertices or vertices with invalid bindings
        non_finite = ~np.isfinite(cand).all(axis=1)
        if np.any(non_finite):
            cand[non_finite] = safe64[non_finite]
            rolled_mask |= non_finite
        if initial_report.invalid_binding_count > 0 and (
            skin_tet_v is not None or skin_bary is not None
        ):
            nc = (
                int(n_cage_for_binding)
                if n_cage_for_binding is not None
                else (
                    len(cage_points_for_binding)
                    if cage_points_for_binding is not None
                    else 0
                )
            )
            valid_b, _ = validate_skin_bindings(
                skin_tet_v,
                skin_bary,
                nc,
                n_skin=len(cand),
                cage_points=cage_points_for_binding,
            )
            if len(valid_b) == len(cand) and np.any(~valid_b):
                inv_b = ~valid_b
                cand[inv_b] = safe64[inv_b]
                rolled_mask |= inv_b

        # For subsequent geometry-only checks, skip re-flagging already-rolled-back
        # invalid bindings so valid vertices in unaffected regions can still advance.
        geom_kw = dict(
            expected_tet_det=expected_tet_det,
            ref_edge_lengths=ref_edge_lengths,
            **check_kwargs,
        )

        # Phase 1: Smoothly clamp any excess vertex travel before structural checks
        step_lim = float(check_kwargs.get("max_step_travel_ratio", self.max_step_travel_ratio) or 0.0)
        if step_lim > 0.0:
            max_step_d = step_lim * self.body_size
            disp_s = cand - safe64
            dist_s = np.linalg.norm(disp_s, axis=1)
            over_s = dist_s > max_step_d
            if np.any(over_s):
                cand[over_s] = safe64[over_s] + disp_s[over_s] * (max_step_d / np.maximum(dist_s[over_s], 1e-12))[:, None]
                rolled_mask |= over_s

        tot_lim = check_kwargs.get("max_total_travel_ratio", self.max_total_travel_ratio)
        if tot_lim is not None and float(tot_lim) > 0.0 and len(self.rest_points) == len(cand):
            max_tot_d = float(tot_lim) * self.body_size
            disp_t = cand - self.rest_points
            dist_t = np.linalg.norm(disp_t, axis=1)
            over_t = dist_t > max_tot_d
            if np.any(over_t):
                cand[over_t] = self.rest_points[over_t] + disp_t[over_t] * (max_tot_d / np.maximum(dist_t[over_t], 1e-12))[:, None]
                rolled_mask |= over_t

        # Phase 2: Damped local backtrack + neighborhood displacement fairing
        # For surface meshes (no tets), fairing displacement across the 1-ring of
        # folded/stretched triangles resolves concave creases without creating a
        # step-cliff wavefront that would otherwise wipe out unaffected regions.
        is_surface_only = len(self.tets) == 0
        report = self.check(cand, previous=safe64, **geom_kw)
        if is_surface_only and len(self._adj_ea) > 0 and not report.accepted:
            ea, eb, deg = self._adj_ea, self._adj_eb, self._adj_deg
            for it in range(max_damp_iters + max_rollback_iters + 8):
                if report.accepted:
                    break
                affected = report.bad_vertices
                if not np.any(affected):
                    break
                ring = affected.copy()
                ring[ea[affected[eb]]] = True
                ring &= ~self.pinned
                if not np.any(ring):
                    cand[affected] = safe64[affected]
                    rolled_mask |= affected
                    report = self.check(cand, previous=safe64, **geom_kw)
                    break
                disp = cand - safe64
                avg_disp = np.column_stack([
                    np.bincount(ea, weights=disp[eb, c], minlength=len(cand)) / deg
                    for c in range(3)
                ])
                # Fair displacement toward neighborhood average + gentle damping on bad cores
                disp[ring] = 0.30 * disp[ring] + 0.70 * avg_disp[ring]
                core = affected & (~self.pinned)
                if it >= 4 and np.any(core):
                    disp[core] *= 0.75
                cand = safe64 + disp
                rolled_mask |= ring
                report = self.check(cand, previous=safe64, **geom_kw)
            # If isolated seam slivers still fail on a surface mesh, damp only those
            # remaining vertices locally rather than nuking the entire body.
            if not report.accepted:
                rem = report.bad_vertices & (~self.pinned)
                if np.any(rem):
                    cand[rem] = 0.5 * (cand[rem] + safe64[rem])
                    rolled_mask |= rem
                action = "region_rollback"
            else:
                action = "region_rollback"
        else:
            for _ in range(max_damp_iters):
                if report.accepted:
                    break
                affected = report.bad_vertices
                if not np.any(affected):
                    break
                cand[affected] = 0.5 * (cand[affected] + safe64[affected])
                rolled_mask |= affected
                report = self.check(cand, previous=safe64, **geom_kw)

            # Hard local rollback on any vertices still failing (critical for FEM tets)
            for _ in range(max_rollback_iters):
                if report.accepted:
                    break
                affected = report.bad_vertices
                if not np.any(affected):
                    break
                cand[affected] = safe64[affected]
                rolled_mask |= affected
                report = self.check(cand, previous=safe64, **geom_kw)

            # Region/compartment rollback if region_ids are provided and enabled
            if use_region_ids and not report.accepted and self.region_ids is not None and len(self.region_ids) == len(cand):
                bad_regions = np.unique(self.region_ids[report.bad_vertices])
                if len(bad_regions) > 0:
                    reg_mask = np.isin(self.region_ids, bad_regions)
                    reg_mask = self._expand_paired_vertices(reg_mask)
                    cand[reg_mask] = safe64[reg_mask]
                    rolled_mask |= reg_mask
                    report = self.check(cand, previous=safe64, **geom_kw)

            # Guaranteed safe full rollback if coupled volumetric instability remains
            if not report.accepted:
                cand = safe64.copy()
                rolled_mask[:] = True
                action = "full_rollback"
            else:
                action = "region_rollback"

        final_report = GeometryCheckReport(
            accepted=True,
            reasons=initial_report.reasons,
            non_finite_count=initial_report.non_finite_count,
            invalid_binding_count=initial_report.invalid_binding_count,
            excess_travel_count=initial_report.excess_travel_count,
            max_travel_ratio=initial_report.max_travel_ratio,
            extreme_stretch_count=initial_report.extreme_stretch_count,
            max_stretch_ratio=initial_report.max_stretch_ratio,
            inverted_tet_count=initial_report.inverted_tet_count,
            inverted_tri_count=initial_report.inverted_tri_count,
            bad_vertices=rolled_mask,
            action=action,
            subdivision_depth=0,
            rolled_back_vertices=int(np.count_nonzero(rolled_mask)),
        )
        return cand.astype(out_dtype), final_report

    def subdivide_step(
        self,
        safe_start: np.ndarray,
        propose_fn: Callable[[float, float, np.ndarray], np.ndarray],
        *,
        restore_fn: Callable[[np.ndarray], None] | None = None,
        max_depth: int = 3,
        allow_region_rollback: bool = True,
        use_region_ids: bool = True,
        expected_tet_det: np.ndarray | None = None,
        ref_edge_lengths: np.ndarray | None = None,
        **check_kwargs,
    ) -> tuple[np.ndarray, GeometryCheckReport]:
        """Execute a deformation step [0, 1], subdividing on failure and rolling back if needed.

        `propose_fn(alpha_start, alpha_end, current_safe)` computes and returns
        the proposed vertex positions for the sub-interval `[alpha_start, alpha_end]`.
        If a sub-interval fails acceptance and `depth < max_depth`, `restore_fn`
        is called with `current_safe` and the interval is split in half.
        At `max_depth`, if `allow_region_rollback` is True, only the affected
        region is rolled back so unaffected regions still progress.
        """
        current_safe = np.asarray(safe_start).copy()
        max_used_depth = 0
        any_rollback = False
        total_rolled_mask = np.zeros(len(current_safe), dtype=bool)
        accumulated_reasons: list[str] = []
        last_report: GeometryCheckReport | None = None

        def _run_interval(a0: float, a1: float, depth: int) -> None:
            nonlocal current_safe, max_used_depth, any_rollback, last_report, total_rolled_mask
            proposed = propose_fn(a0, a1, current_safe)
            rep = self.check(
                proposed,
                previous=current_safe,
                expected_tet_det=expected_tet_det,
                ref_edge_lengths=ref_edge_lengths,
                **check_kwargs,
            )
            if rep.accepted:
                current_safe = np.asarray(proposed).copy()
                last_report = rep
                return

            for r in rep.reasons:
                if r not in accumulated_reasons:
                    accumulated_reasons.append(r)

            if depth < max_depth:
                max_used_depth = max(max_used_depth, depth + 1)
                if restore_fn is not None:
                    restore_fn(current_safe)
                mid = 0.5 * (a0 + a1)
                _run_interval(a0, mid, depth + 1)
                _run_interval(mid, a1, depth + 1)
                return

            if allow_region_rollback:
                accepted_pts, rb_rep = self.accept_or_rollback(
                    proposed,
                    current_safe,
                    expected_tet_det=expected_tet_det,
                    ref_edge_lengths=ref_edge_lengths,
                    use_region_ids=use_region_ids,
                    **check_kwargs,
                )
                current_safe = accepted_pts.copy()
                if restore_fn is not None:
                    restore_fn(current_safe)
                any_rollback = True
                total_rolled_mask |= rb_rep.bad_vertices
                last_report = rb_rep
            else:
                if restore_fn is not None:
                    restore_fn(current_safe)
                any_rollback = True
                total_rolled_mask[:] = True
                last_report = rep

        _run_interval(0.0, 1.0, 0)

        if any_rollback:
            action = (
                "full_rollback"
                if np.all(total_rolled_mask) and len(total_rolled_mask) > 0
                else "region_rollback"
            )
        elif max_used_depth > 0:
            action = "subdivided"
        else:
            action = "accepted"

        base_rep = last_report or self.check(current_safe, previous=safe_start, **check_kwargs)
        summary = GeometryCheckReport(
            accepted=True,
            reasons=tuple(accumulated_reasons) if accumulated_reasons else base_rep.reasons,
            non_finite_count=base_rep.non_finite_count,
            invalid_binding_count=base_rep.invalid_binding_count,
            excess_travel_count=base_rep.excess_travel_count,
            max_travel_ratio=base_rep.max_travel_ratio,
            extreme_stretch_count=base_rep.extreme_stretch_count,
            max_stretch_ratio=base_rep.max_stretch_ratio,
            inverted_tet_count=base_rep.inverted_tet_count,
            inverted_tri_count=base_rep.inverted_tri_count,
            bad_vertices=total_rolled_mask,
            action=action,
            subdivision_depth=max_used_depth,
            rolled_back_vertices=int(np.count_nonzero(total_rolled_mask)),
        )
        return current_safe, summary
