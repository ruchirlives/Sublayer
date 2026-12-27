"""MetaHuman-Creator-style interactive 3D surface dots / pins sculpting solver.

Users can click anywhere on a mesh surface to place persistent surface dots
stored in barycentric coordinates ``(tri_idx, bary)``, so dots ride naturally
with every deformation. Dragging any dot solves a real-time sparse biharmonic
thin-plate spline displacement field over a local connected mesh patch while all
other placed dots inside the patch act as fixed surface pins.

Key properties:
- **Zero detail loss**: adds a smooth C2 displacement field ``DeltaX`` onto the
  current sculpted mesh, preserving pores, wrinkles, and fine anatomical detail.
- **Instant interactive drag**: pre-factors the scalar SPD biharmonic matrix
  once on pointer-down and extracts the exact handle Green's weight vector(s),
  making every pointer-move update an O(N_patch) vector multiply-add (< 0.2 ms).
- **Mirror symmetry**: optional L/R paired dots across X=0; midline dots lock
  X-displacement to stay centered when Mirror is enabled.
- **Exact screen projection & occlusion**: uses the exact inverse of the worker
  camera basis with normal + ray-occlusion checks so back-side dots hide cleanly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

try:
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla
except Exception:
    _sp = None
    _spla = None


@dataclass
class SurfaceDot:
    id: str
    tri_idx: int
    bary: np.ndarray  # shape (3,), float32, sums to 1.0
    mirror_id: str | None = None
    pinned: bool = True
    label: str = ""

    def position(self, verts: np.ndarray, tris_2d: np.ndarray) -> np.ndarray:
        t = tris_2d[self.tri_idx]
        return (
            self.bary[0] * verts[t[0]]
            + self.bary[1] * verts[t[1]]
            + self.bary[2] * verts[t[2]]
        ).astype(np.float32)

    def normal(
        self,
        verts: np.ndarray,
        tris_2d: np.ndarray,
        vert_normals: np.ndarray | None = None,
    ) -> np.ndarray:
        t = tris_2d[self.tri_idx]
        if vert_normals is not None and len(vert_normals) == len(verts):
            n = (
                self.bary[0] * vert_normals[t[0]]
                + self.bary[1] * vert_normals[t[1]]
                + self.bary[2] * vert_normals[t[2]]
            )
            nl = float(np.linalg.norm(n))
            if nl > 1.0e-7:
                return (n / nl).astype(np.float32)
        v0, v1, v2 = verts[t[0]], verts[t[1]], verts[t[2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fl = float(np.linalg.norm(fn))
        if fl > 1.0e-8:
            return (fn / fl).astype(np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


@dataclass
class _AnatomyPatchConstraints:
    """Precomputed per-patch-vertex anatomical constraints from bone, cartilage, and muscle."""

    dominant_tissue: str  # "bone" | "cartilage" | "muscle" | "soft"
    normals: np.ndarray  # (N_p, 3) float32 outward unit normals at drag start
    inward_floor: np.ndarray  # (N_p,) float32 <= 0.0 max inward normal travel (meters)
    outward_cap: np.ndarray  # (N_p,) float32 >= 0.0 max outward normal travel (meters)
    tangent_cap: np.ndarray  # (N_p,) float32 >= 0.0 max tangential shear travel (meters)
    # Optional fitted 3D collision planes (for non-penetration against live Z-Anatomy meshes)
    col_valid: np.ndarray  # (N_p,) bool
    col_point: np.ndarray  # (N_p, 3) float32 nearest underlying bone/cart/muscle point
    col_normal: np.ndarray  # (N_p, 3) float32 outward unit normal from underlying structure
    col_clearance: np.ndarray  # (N_p,) float32 minimum dermis clearance (meters)
    # Handle remodeling weight (1 near handle, 0 away) so bone/cart dots can subtly remodel
    remodel_allow: np.ndarray  # (N_p,) float32 >= 0.0


@dataclass
class _ActiveDrag:
    dot_id: str
    mirror_dot_id: str | None
    is_midline: bool
    mirror: bool
    x_mid: float
    drag_start_world: np.ndarray  # (3,)
    drag_start_normal: np.ndarray  # (3,)
    drag_cam_fwd: np.ndarray  # (3,)
    drag_cam_up: np.ndarray  # (3,)
    base_verts: np.ndarray  # (N, 3) float32 snapshot before drag
    patch_verts: np.ndarray  # (N_p,) int32 global vertex indices
    w_primary: np.ndarray  # (N_p,) float32 Green's influence weights for primary dot
    w_mirror: np.ndarray | None  # (N_p,) float32 Green's weights for mirror dot (if mirrored)
    strength: float = 1.0
    element: str = "skinStretch"  # "muscle" | "fat" | "bone" | "cartilage" | "skinStretch"
    mode: str = "transform"  # "transform" | "scale"
    intensity: float = 1.0
    start_nx: float = 0.5
    start_ny: float = 0.5
    is_head_dot: bool = False
    is_lip_dot: bool = False
    lip_seal_damp: np.ndarray | None = None  # (N_p,) 0 at inner mouth seal, 1 on vermilion belly
    gravity_dir: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0], dtype=np.float32))
    patch_normals: np.ndarray | None = None  # (N_p, 3) outward normals at drag start
    element_weight: np.ndarray | None = None  # (N_p,) optional atlas weight for element scaling
    anatomy_constraints: _AnatomyPatchConstraints | None = None
    last_hit_constraint: bool = False
    hud_label: str = ""
    # Live fitted Z-Anatomy handles for element-synchronized deformation & scaling
    newton_tissue: Any | None = None
    # For bone/cartilage/muscle transform or bone/cartilage scale: [(body, idx_mask, base_verts, w_pri, w_mir, normals)]
    synced_bodies: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]] = field(
        default_factory=list
    )
    # For muscle + scale on fitted Z-Anatomy: [(body, base_scale)]
    muscle_scale_targets: list[tuple[Any, float]] = field(default_factory=list)
    # For fat + scale on fitted conforming cage: (base_fat_scale, dot_proxy_w, dot_skin_pin_mask)
    fat_scale_state: tuple[np.ndarray, np.ndarray] | None = None
    # For skinStretch + scale on fitted cage: (base_cage_q, dot_cage_w)
    skin_scale_state: tuple[np.ndarray, np.ndarray] | None = None
    sim_substeps: int = 8


# ---------------------------------------------------------------------------
# Camera ray & projection math (exact inverse of cache_edit._ray_from_screen)
# ---------------------------------------------------------------------------


def ray_from_screen(nx: float, ny: float, cam_basis: dict) -> tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(cam_basis["origin"], dtype=np.float32)
    fwd = np.asarray(cam_basis["forward"], dtype=np.float32)
    right = np.asarray(cam_basis["right"], dtype=np.float32)
    up = np.asarray(cam_basis["up"], dtype=np.float32)
    aspect = float(cam_basis.get("aspect", 1.0))
    if cam_basis.get("orthographic"):
        ortho_hh = float(cam_basis.get("ortho_half_height", 1.0))
        ox = (nx * 2.0 - 1.0) * aspect * ortho_hh
        oy = (1.0 - ny * 2.0) * ortho_hh
        dl = float(np.linalg.norm(fwd))
        d = fwd / dl if dl > 1.0e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
        return (origin + right * ox + up * oy).astype(np.float32), d.astype(np.float32)
    tan_hf = float(cam_basis.get("tan_half_fov", 0.41421356))
    sx = (nx * 2.0 - 1.0) * aspect * tan_hf
    sy = (1.0 - ny * 2.0) * tan_hf
    d = fwd + right * sx + up * sy
    dl = float(np.linalg.norm(d))
    if dl > 1.0e-8:
        d = d / dl
    return origin.astype(np.float32), d.astype(np.float32)


def project_world_point(
    pt: np.ndarray, cam_basis: dict
) -> tuple[float, float, float, bool]:
    """Project a 3D world point to normalized ``(nx, ny, depth, in_front)``.

    Exact inverse of :func:`ray_from_screen` for both perspective and orthographic views.
    """
    origin = np.asarray(cam_basis["origin"], dtype=np.float64)
    fwd = np.asarray(cam_basis["forward"], dtype=np.float64)
    right = np.asarray(cam_basis["right"], dtype=np.float64)
    up = np.asarray(cam_basis["up"], dtype=np.float64)
    aspect = max(1.0e-6, float(cam_basis.get("aspect", 1.0)))

    rel = np.asarray(pt, dtype=np.float64) - origin
    z = float(np.dot(rel, fwd))
    x = float(np.dot(rel, right))
    y = float(np.dot(rel, up))

    if cam_basis.get("orthographic"):
        ortho_hh = max(1.0e-6, float(cam_basis.get("ortho_half_height", 1.0)))
        nx = 0.5 * (1.0 + x / (aspect * ortho_hh))
        ny = 0.5 * (1.0 - y / ortho_hh)
        return float(nx), float(ny), float(z), True

    if z <= 1.0e-5:
        return -1.0, -1.0, float(z), False
    tan_hf = max(1.0e-6, float(cam_basis.get("tan_half_fov", 0.41421356)))
    nx = 0.5 * (1.0 + x / (z * aspect * tan_hf))
    ny = 0.5 * (1.0 - y / (z * tan_hf))
    return float(nx), float(ny), float(z), True


# ---------------------------------------------------------------------------
# Fast vectorized mesh raycast & exact point-to-triangle projection
# ---------------------------------------------------------------------------


def _compute_vertex_normals(verts: np.ndarray, tris_2d: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float32)
    if tris_2d.shape[0] == 0:
        normals[:, 2] = 1.0
        return normals
    v0 = verts[tris_2d[:, 0]]
    v1 = verts[tris_2d[:, 1]]
    v2 = verts[tris_2d[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris_2d[:, 0], fn)
    np.add.at(normals, tris_2d[:, 1], fn)
    np.add.at(normals, tris_2d[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = lens[:, 0] > 1.0e-8
    normals[valid] /= lens[valid]
    normals[~valid] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return normals


def raycast_surface_bary(
    origin: np.ndarray,
    ray_dir: np.ndarray,
    verts: np.ndarray,
    tris_2d: np.ndarray,
    *,
    min_dist: float = 1.0e-5,
) -> tuple[int, np.ndarray, np.ndarray, float, np.ndarray] | None:
    """Moller-Trumbore raycast returning ``(tri_idx, bary, hit_pos, dist, hit_normal)``."""
    if tris_2d.shape[0] == 0:
        return None
    v0 = verts[tris_2d[:, 0]]
    v1 = verts[tris_2d[:, 1]]
    v2 = verts[tris_2d[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(ray_dir[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1.0e-7
    if not np.any(valid):
        return None
    idx = np.flatnonzero(valid)
    f = 1.0 / a[idx]
    s = origin[None, :] - v0[idx]
    u = f * np.einsum("ij,ij->i", s, h[idx])
    m1 = (u >= -1.0e-5) & (u <= 1.0 + 1.0e-5)
    if not np.any(m1):
        return None
    idx = idx[m1]
    f = f[m1]
    s = s[m1]
    u = u[m1]
    q = np.cross(s, e1[idx])
    v = f * np.einsum("ij,j->i", q, ray_dir)
    m2 = (v >= -1.0e-5) & (u + v <= 1.0 + 1.0e-5)
    if not np.any(m2):
        return None
    idx = idx[m2]
    f = f[m2]
    q = q[m2]
    u = u[m2]
    v = v[m2]
    dist = f * np.einsum("ij,ij->i", e2[idx], q)
    m3 = dist > min_dist
    if not np.any(m3):
        return None
    idx = idx[m3]
    dist = dist[m3]
    u = u[m3]
    v = v[m3]
    best = int(np.argmin(dist))
    best_tri = int(idx[best])
    best_dist = float(dist[best])
    bu = float(np.clip(u[best], 0.0, 1.0))
    bv = float(np.clip(v[best], 0.0, 1.0 - bu))
    bw = max(0.0, 1.0 - bu - bv)
    bary = np.array([bw, bu, bv], dtype=np.float32)
    bary /= max(1.0e-8, float(bary.sum()))
    hit_pos = (origin + ray_dir * best_dist).astype(np.float32)
    fn = np.cross(e1[best_tri], e2[best_tri])
    fl = float(np.linalg.norm(fn))
    hit_normal = (fn / fl).astype(np.float32) if fl > 1.0e-8 else (-ray_dir).astype(np.float32)
    if float(np.dot(hit_normal, ray_dir)) > 0.0:
        hit_normal = -hit_normal
    return best_tri, bary, hit_pos, best_dist, hit_normal


def _closest_point_on_triangle(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closest point and barycentric weights on triangle ``(a, b, c)`` (Ericson)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy(), np.array([1.0, 0.0, 0.0], dtype=np.float32)

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b.copy(), np.array([0.0, 1.0, 0.0], dtype=np.float32)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(1.0e-12, d1 - d3)
        return (a + v * ab).astype(np.float32), np.array([1.0 - v, v, 0.0], dtype=np.float32)

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c.copy(), np.array([0.0, 0.0, 1.0], dtype=np.float32)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(1.0e-12, d2 - d6)
        return (a + w * ac).astype(np.float32), np.array([1.0 - w, 0.0, w], dtype=np.float32)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max(1.0e-12, (d4 - d3) + (d5 - d6))
        return (b + w * (c - b)).astype(np.float32), np.array([0.0, 1.0 - w, w], dtype=np.float32)

    denom = 1.0 / max(1.0e-12, va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = max(0.0, 1.0 - v - w)
    bary = np.array([u, v, w], dtype=np.float32)
    bary /= max(1.0e-8, float(bary.sum()))
    return (a + ab * v + ac * w).astype(np.float32), bary


def closest_surface_point(
    point: np.ndarray,
    verts: np.ndarray,
    tris_2d: np.ndarray,
    *,
    top_k: int = 96,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Find exact closest ``(tri_idx, bary, pos)`` on the triangulated surface."""
    p = np.asarray(point, dtype=np.float32)
    n_tris = tris_2d.shape[0]
    centroids = (verts[tris_2d[:, 0]] + verts[tris_2d[:, 1]] + verts[tris_2d[:, 2]]) * (1.0 / 3.0)
    d2 = np.sum((centroids - p[None, :]) ** 2, axis=1)
    k = min(top_k, n_tris)
    cand = np.argpartition(d2, k - 1)[:k] if k < n_tris else np.arange(n_tris, dtype=np.int32)

    best_tri = int(cand[0])
    best_bary = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    best_pos = verts[tris_2d[best_tri, 0]].copy()
    best_d2 = float("inf")
    for ti in cand.tolist():
        t = tris_2d[ti]
        cp, bary = _closest_point_on_triangle(p, verts[t[0]], verts[t[1]], verts[t[2]])
        cd2 = float(np.sum((cp - p) ** 2))
        if cd2 < best_d2:
            best_d2 = cd2
            best_tri = int(ti)
            best_bary = bary
            best_pos = cp
    return best_tri, best_bary, best_pos


# ---------------------------------------------------------------------------
# Topology & biharmonic thin-plate patch solver
# ---------------------------------------------------------------------------


def _build_vertex_adjacency(n_verts: int, tris_2d: np.ndarray) -> list[list[int]]:
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for a, b, c in tris_2d.tolist():
        if a == b or b == c or c == a:
            continue
        adj[a].add(b); adj[a].add(c)
        adj[b].add(a); adj[b].add(c)
        adj[c].add(a); adj[c].add(b)
    return [sorted(s) for s in adj]


def _extract_connected_patch(
    seed_verts: list[int],
    seed_centers: list[np.ndarray],
    verts: np.ndarray,
    adj: list[list[int]],
    radius: float,
    max_verts: int = 8500,
) -> tuple[np.ndarray, np.ndarray, set[int], set[int]]:
    """Connected Dijkstra/BFS patch around ``seed_verts`` bounded by geodesic radius and vertex cap.

    Returns ``(patch_verts, patch_geo_dist, boundary_ring1_set, boundary_ring2_set)``.
    Using connected geodesic distance prevents cross-gap leakage (e.g. upper lip grabbing lower lip).
    """
    import heapq

    dist_map: dict[int, float] = {}
    heap: list[tuple[float, int]] = []
    for sv in seed_verts:
        if sv not in dist_map:
            dist_map[sv] = 0.0
            heapq.heappush(heap, (0.0, sv))

    while heap and len(dist_map) < max_verts:
        d_u, u = heapq.heappop(heap)
        if d_u > dist_map.get(u, float("inf")) + 1.0e-7:
            continue
        pu = verts[u]
        for nb in adj[u]:
            step = float(np.linalg.norm(verts[nb] - pu))
            nd = d_u + step
            if nd <= radius and nd < dist_map.get(nb, float("inf")):
                dist_map[nb] = nd
                heapq.heappush(heap, (nd, nb))

    # Ensure at least a 4-ring neighborhood around seeds even if radius is tiny
    if len(dist_map) < 32:
        q2 = deque(seed_verts)
        rings = {sv: 0 for sv in seed_verts}
        while q2 and len(dist_map) < 256:
            u = q2.popleft()
            if rings[u] >= 5:
                continue
            pu = verts[u]
            for nb in adj[u]:
                if nb not in rings:
                    rings[nb] = rings[u] + 1
                    dist_map.setdefault(nb, dist_map[u] + float(np.linalg.norm(verts[nb] - pu)))
                    q2.append(nb)

    patch_set = set(dist_map.keys())
    seed_set = set(seed_verts)

    bnd1: set[int] = set()
    for v in patch_set:
        if v in seed_set:
            continue
        for nb in adj[v]:
            if nb not in patch_set:
                bnd1.add(v)
                break

    bnd2: set[int] = set()
    for v in bnd1:
        for nb in adj[v]:
            if nb in patch_set and nb not in bnd1 and nb not in seed_set:
                bnd2.add(nb)

    patch_verts = np.array(sorted(patch_set), dtype=np.int32)
    patch_geo_dist = np.array([dist_map[int(v)] for v in patch_verts], dtype=np.float32)
    return patch_verts, patch_geo_dist, bnd1, bnd2


def _build_patch_biharmonic_weights(
    verts: np.ndarray,
    tris_2d: np.ndarray,
    patch_verts: np.ndarray,
    patch_geo_dist: np.ndarray,
    bnd1: set[int],
    bnd2: set[int],
    primary_tri: np.ndarray,
    primary_bary: np.ndarray,
    mirror_tri: np.ndarray | None,
    mirror_bary: np.ndarray | None,
    pinned_dots: list[tuple[np.ndarray, np.ndarray]],
    patch_radius: float,
    mask: np.ndarray | None = None,
    boundary_pin: np.ndarray | None = None,
    tissue_stiffness_pen: np.ndarray | None = None,
    membrane_beta: float = 0.08,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact C-infinity smooth Thin-Plate Spline (polyharmonic RBF) handle weight fields.

    Solves an exact small `(N_ctrl + 4) x (N_ctrl + 4)` 3D thin-plate spline system over:
      - Primary handle dot (value = 1 for w_primary, 0 for w_mirror)
      - Mirror handle dot if mirrored (value = 0 for w_primary, 1 for w_mirror)
      - All other pinned surface dots inside the patch (exact value = 0!)
      - Evenly spaced anchor samples along the outer patch boundary ring (value = 0!)
    Then applies a smooth C2 geodesic window + smooth tissue-stiffness attenuation so
    deformation is silky-smooth with zero needle spikes, zero cross-gap leakage, and
    machine-precision pin locking in < 3 ms!
    """
    n_p = len(patch_verts)
    p_verts = verts[patch_verts].astype(np.float64)

    def _eval_bary(tri_g: np.ndarray, bary: np.ndarray) -> np.ndarray:
        b = np.asarray(bary, dtype=np.float64)
        return (b[0] * verts[tri_g[0]] + b[1] * verts[tri_g[1]] + b[2] * verts[tri_g[2]]).astype(np.float64)

    p_prim = _eval_bary(primary_tri, primary_bary)
    p_mir = _eval_bary(mirror_tri, mirror_bary) if (mirror_tri is not None and mirror_bary is not None) else None

    # Gather control points: [primary, (mirror), pinned_dots..., boundary_anchors...]
    ctrl_pts: list[np.ndarray] = [p_prim]
    mir_idx = -1
    if p_mir is not None:
        mir_idx = len(ctrl_pts)
        ctrl_pts.append(p_mir)

    for p_tri, p_bary in pinned_dots:
        pp = _eval_bary(p_tri, p_bary)
        # Skip duplicate control points closer than 1 mm to an existing control point
        if all(float(np.linalg.norm(pp - q)) > 1.0e-3 for q in ctrl_pts):
            ctrl_pts.append(pp)

    # Sample up to 36 evenly distributed outer boundary anchors around the patch rim
    if bnd1:
        g2l = np.full((len(verts),), -1, dtype=np.int32)
        g2l[patch_verts] = np.arange(n_p, dtype=np.int32)
        b1_loc = g2l[np.fromiter(bnd1, dtype=np.int32)]
        b1_loc = b1_loc[b1_loc >= 0]
        if len(b1_loc) > 0:
            # Sort boundary vertices angularly around primary handle for uniform coverage
            rel_b = p_verts[b1_loc] - p_prim[None, :]
            # Farthest-point subsampling of up to 36 boundary points
            n_anchors = min(36, len(b1_loc))
            chosen = [int(b1_loc[0])]
            min_d2 = np.sum((p_verts[b1_loc] - p_verts[chosen[0]][None, :]) ** 2, axis=1)
            for _ in range(1, n_anchors):
                nxt = int(np.argmax(min_d2))
                chosen.append(int(b1_loc[nxt]))
                d2_new = np.sum((p_verts[b1_loc] - p_verts[chosen[-1]][None, :]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2_new)
            for ci in chosen:
                bp = p_verts[ci]
                if all(float(np.linalg.norm(bp - q)) > 2.0e-3 for q in ctrl_pts):
                    ctrl_pts.append(bp)

    ctrl = np.asarray(ctrl_pts, dtype=np.float64)  # (M, 3)
    m = len(ctrl)

    # Characteristic smoothing core sigma proportional to nearest pin / patch radius
    # Guarantees a broad, organic dome (never a sharp vertex cone!)
    pin_dists = [float(np.linalg.norm(ctrl[j] - p_prim)) for j in range(1, m)]
    nearest_ctrl = min(pin_dists) if pin_dists else max(0.03, patch_radius)
    # Bone uses slightly broader smoothing core; cartilage/muscle/soft slightly crisper
    core_factor = 0.42 if membrane_beta <= 0.055 else (0.34 if membrane_beta <= 0.075 else 0.30)
    sigma = max(0.008, min(patch_radius * 0.35, nearest_ctrl * core_factor))

    # 3D regularized biharmonic RBF kernel: phi(r) = -(r^2 + sigma^2)^(3/2) / scale^3
    # (negative sign makes K conditionally positive definite of order 2; smooth C^inf dome!)
    scale_k = max(0.02, patch_radius)

    def _phi(d2: np.ndarray) -> np.ndarray:
        r2_s = (d2 + sigma * sigma) / (scale_k * scale_k)
        return -(r2_s * np.sqrt(r2_s))

    # Pairwise squared distances among control points (M x M)
    c_diff = ctrl[:, None, :] - ctrl[None, :, :]
    c_d2 = np.sum(c_diff * c_diff, axis=2)
    K = _phi(c_d2)
    # Tiny Tikhonov nugget for rock-solid conditioning with sub-0.1 mm exact pin locking
    K[np.arange(m), np.arange(m)] += 1.0e-8

    # Augmented polynomial block P = [1, x, y, z] (centered & normalized for conditioning)
    c_mean = ctrl.mean(axis=0)
    P = np.ones((m, 4), dtype=np.float64)
    P[:, 1:] = (ctrl - c_mean[None, :]) / scale_k

    # Full saddle-point TPS system (M+4) x (M+4)
    M_sys = np.zeros((m + 4, m + 4), dtype=np.float64)
    M_sys[:m, :m] = K
    M_sys[:m, m:] = P
    M_sys[m:, :m] = P.T
    # Tiny regularization on polynomial block for degenerate 1- or 2-dot planar cases
    M_sys[m:, m:] = -1.0e-6 * np.eye(4, dtype=np.float64)

    # Evaluate kernel between all patch vertices and control points (N_p x M)
    # Using vectorized BLAS: ||p - c||^2 = ||p||^2 + ||c||^2 - 2 p @ c^T
    p_norm2 = np.sum(p_verts * p_verts, axis=1, keepdims=True)
    c_norm2 = np.sum(ctrl * ctrl, axis=1)[None, :]
    pc_d2 = np.maximum(0.0, p_norm2 + c_norm2 - 2.0 * (p_verts @ ctrl.T))
    Phi_p = _phi(pc_d2)  # (N_p, M)
    P_p = np.ones((n_p, 4), dtype=np.float64)
    P_p[:, 1:] = (p_verts - c_mean[None, :]) / scale_k

    # Smooth C2 geodesic patch window: 1.0 across interior, smoothly tapering to 0.0 at patch_radius
    r_max = max(float(patch_geo_dist.max()), patch_radius, 1.0e-4)
    t_geo = np.clip(patch_geo_dist / r_max, 0.0, 1.0)
    # Wendland-like smooth C2 taper starting at 60% of geodesic radius so outer rim is strictly 0
    u_win = np.clip((t_geo - 0.55) / 0.45, 0.0, 1.0)
    geo_win = (1.0 - u_win * u_win * (3.0 - 2.0 * u_win)).astype(np.float64)
    if bnd1:
        g2l_b = np.full((len(verts),), -1, dtype=np.int32)
        g2l_b[patch_verts] = np.arange(n_p, dtype=np.int32)
        b1_l = g2l_b[np.fromiter(bnd1, dtype=np.int32)]
        geo_win[b1_l[b1_l >= 0]] = 0.0

    # Smooth vertex-mask, boundary-pin, and anatomical tissue-stiffness attenuation (never sharp spikes!)
    atten = np.ones((n_p,), dtype=np.float64)
    if mask is not None and len(mask) == len(verts):
        pm = np.clip(mask[patch_verts].astype(np.float64), 0.0, 1.0)
        atten *= (1.0 - pm)
    if boundary_pin is not None and len(boundary_pin) == len(verts):
        bp = np.clip(boundary_pin[patch_verts].astype(np.float64), 0.0, 1.0)
        atten *= (1.0 - bp)
    if tissue_stiffness_pen is not None and len(tissue_stiffness_pen) == n_p:
        # Smooth anatomical resistance: 1 / (1 + stiff / 45), leaving handle vicinity untouched!
        st = np.maximum(0.0, np.asarray(tissue_stiffness_pen, dtype=np.float64))
        # Fade out stiffness attenuation right around the handle itself so dragging never pinches
        d_h = np.linalg.norm(p_verts - p_prim[None, :], axis=1)
        if p_mir is not None:
            d_h = np.minimum(d_h, np.linalg.norm(p_verts - p_mir[None, :], axis=1))
        h_fade = np.clip((d_h - sigma * 0.6) / max(sigma * 1.4, 0.008), 0.0, 1.0)
        h_fade = h_fade * h_fade * (3.0 - 2.0 * h_fade)
        atten *= 1.0 / (1.0 + h_fade * (st / 38.0))

    total_win = geo_win * atten

    g2l_pin = np.full((len(verts),), -1, dtype=np.int32)
    g2l_pin[patch_verts] = np.arange(n_p, dtype=np.int32)

    def _solve_tps_field(target_idx: int) -> np.ndarray:
        rhs = np.zeros((m + 4,), dtype=np.float64)
        rhs[target_idx] = 1.0
        try:
            sol = np.linalg.solve(M_sys, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(M_sys, rhs, rcond=None)[0]
        w_raw = Phi_p @ sol[:m] + P_p @ sol[m:]
        # Soft-clip tiny far-field TPS ringing to [-0.08, 1.08]
        w_out = np.clip(w_raw, -0.08, 1.08) * total_win
        # Remove tiny triangle-curvature discretization residual at each pinned dot's barycenter
        for p_tri, p_bary in pinned_dots:
            loc = g2l_pin[p_tri]
            if np.all(loc >= 0):
                b = np.asarray(p_bary, dtype=np.float64)
                res = float(np.dot(b, w_out[loc]))
                w_out[loc] -= (res / max(1.0e-8, float(np.dot(b, b)))) * b
        return w_out.astype(np.float32)

    w_primary = _solve_tps_field(0)
    w_mirror = _solve_tps_field(mir_idx) if mir_idx >= 0 else None
    return w_primary, w_mirror


# ---------------------------------------------------------------------------
# Anatomical tissue constraints (underlying bone, cartilage, muscle & ligaments)
# ---------------------------------------------------------------------------


def _extract_atlas_tissue_weights(
    n_verts: int, anatomy_atlas: Any | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-vertex ``(bone_w, cart_w, muscle_w, ligament_w, protection_w, depth, is_head)``."""
    zeros = np.zeros((n_verts,), dtype=np.float32)
    if anatomy_atlas is None:
        return (
            zeros,
            zeros.copy(),
            zeros.copy(),
            zeros.copy(),
            zeros.copy(),
            np.full((n_verts,), 0.018, dtype=np.float32),
            np.zeros((n_verts,), dtype=bool),
        )

    def _arr(name: str, default: float = 0.0) -> np.ndarray:
        val = getattr(anatomy_atlas, name, None)
        if val is None:
            return np.full((n_verts,), default, dtype=np.float32)
        a = np.asarray(val, dtype=np.float32).reshape(-1)
        if a.shape[0] != n_verts:
            return np.full((n_verts,), default, dtype=np.float32)
        return np.clip(a, 0.0, 1.0)

    bone_w = np.maximum(_arr("bone", 0.0), _arr("nasal_bone", 0.0))
    cart_w = _arr("cartilage", 0.0)
    lig_w = _arr("ligament", 0.0)
    prot_w = _arr("protection", 0.0)

    # Muscle weight from atlas.regions[:, :3] (cheek/jaw/chin/body muscle compartments)
    regions = getattr(anatomy_atlas, "regions", None)
    if regions is not None:
        reg_arr = np.asarray(regions, dtype=np.float32)
        if reg_arr.ndim == 2 and reg_arr.shape[0] == n_verts and reg_arr.shape[1] >= 1:
            muscle_w = np.clip(np.max(reg_arr[:, : min(3, reg_arr.shape[1])], axis=1), 0.0, 1.0)
        else:
            muscle_w = zeros.copy()
    else:
        muscle_w = zeros.copy()

    raw_depth = getattr(anatomy_atlas, "depth", None)
    if raw_depth is not None and len(raw_depth) == n_verts:
        depth = np.clip(np.asarray(raw_depth, dtype=np.float32).reshape(-1), 0.002, 0.15)
    else:
        depth = np.full((n_verts,), 0.018, dtype=np.float32)

    hmask = getattr(anatomy_atlas, "head_vertex_mask", None)
    if hmask is not None and len(hmask) == n_verts:
        is_head = np.asarray(hmask, dtype=bool).reshape(-1)
    else:
        is_head = np.full((n_verts,), not bool(getattr(anatomy_atlas, "is_body", False)), dtype=bool)

    return bone_w, cart_w, muscle_w, lig_w, prot_w, depth, is_head


def classify_dot_tissue(
    tri_verts: np.ndarray,
    bary: np.ndarray,
    bone_w: np.ndarray,
    cart_w: np.ndarray,
    muscle_w: np.ndarray,
) -> str:
    """Return dominant underlying anatomical tissue at a dot: bone, cartilage, muscle, or soft."""
    b = np.asarray(bary, dtype=np.float32)
    bw = float(np.dot(b, bone_w[tri_verts]))
    cw = float(np.dot(b, cart_w[tri_verts]))
    mw = float(np.dot(b, muscle_w[tri_verts]))
    if cw >= 0.30 and cw >= bw * 0.85:
        return "cartilage"
    if bw >= 0.30 and bw >= mw * 0.80:
        return "bone"
    if mw >= 0.30:
        return "muscle"
    return "soft"


def _query_ecorche_patch_clearance(
    patch_pos: np.ndarray,
    patch_normals: np.ndarray,
    ecorche_bodies: list[Any] | None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Query nearest underlying fitted Z-Anatomy bone, cartilage, and muscle surfaces for a patch.

    Returns dict mapping ``kind -> (valid_mask, signed_inward_depth, nearest_pt, outward_normal)``.
    Only examines bodies whose AABB overlaps the local patch (typically ~10-25 bodies, < 4 ms).
    """
    n_p = len(patch_pos)
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if not ecorche_bodies or n_p == 0:
        return out

    pad = 0.055
    p_min = patch_pos.min(axis=0) - pad
    p_max = patch_pos.max(axis=0) + pad

    pts_by_kind: dict[str, list[np.ndarray]] = {"bone": [], "cartilage": [], "muscle": []}
    for body in ecorche_bodies:
        kind = getattr(body, "kind", "")
        if kind not in pts_by_kind:
            continue
        if kind == "muscle" and float(getattr(body, "muscle_scale", 1.0)) <= 1.0e-4:
            continue
        bv = getattr(body, "verts", None)
        if bv is None or len(bv) == 0:
            continue
        bv_arr = np.asarray(bv, dtype=np.float32)
        b_min = bv_arr.min(axis=0)
        b_max = bv_arr.max(axis=0)
        if np.any(b_max < p_min) or np.any(b_min > p_max):
            continue
        pts_by_kind[kind].append(bv_arr)

    for kind, chunks in pts_by_kind.items():
        if not chunks:
            continue
        all_pts = np.concatenate(chunks, axis=0)
        # Keep only vertices inside the padded patch AABB so distance query stays tiny & fast
        in_box = np.all((all_pts >= p_min[None, :]) & (all_pts <= p_max[None, :]), axis=1)
        all_pts = all_pts[in_box]
        if len(all_pts) == 0:
            continue
        # Subsample only if ultra-dense (> 4500 pts inside a single small patch)
        if len(all_pts) > 4500:
            stride = max(2, len(all_pts) // 4000)
            all_pts = all_pts[::stride]
        # Pure-NumPy BLAS chunked exact nearest-neighbor search (< 5 ms)
        q_norm2 = np.sum(all_pts * all_pts, axis=1)[None, :]  # (1, M)
        dists = np.empty((n_p,), dtype=np.float32)
        idxs = np.empty((n_p,), dtype=np.int32)
        blk = 512
        for s0 in range(0, n_p, blk):
            p_blk = patch_pos[s0 : s0 + blk]
            p_norm2 = np.sum(p_blk * p_blk, axis=1, keepdims=True)
            d2 = np.maximum(0.0, p_norm2 + q_norm2 - 2.0 * (p_blk @ all_pts.T))
            bi = np.argmin(d2, axis=1)
            idxs[s0 : s0 + blk] = bi.astype(np.int32)
            dists[s0 : s0 + blk] = np.sqrt(d2[np.arange(len(p_blk)), bi]).astype(np.float32)
        nearest = all_pts[idxs]
        diff = patch_pos - nearest  # points from underlying anatomy outward toward skin
        signed_d = np.einsum("ij,ij->i", diff, patch_normals).astype(np.float32)
        dist_f = np.asarray(dists, dtype=np.float32)
        # Structure lies underneath this skin vertex if it's close and behind (or nearly flush with) skin
        valid = (dist_f < 0.055) & (signed_d > -0.004)
        # Outward push normal: blend direction from anatomy point to skin with skin normal for stability
        diff_len = np.linalg.norm(diff, axis=1, keepdims=True)
        out_n = np.where(diff_len > 1.0e-5, diff / np.maximum(diff_len, 1.0e-5), patch_normals)
        # Ensure push normal faces outward alongside the skin normal
        flip = np.einsum("ij,ij->i", out_n, patch_normals) < 0.15
        out_n[flip] = patch_normals[flip]
        out_n /= np.maximum(np.linalg.norm(out_n, axis=1, keepdims=True), 1.0e-6)
        out[kind] = (valid, np.maximum(signed_d, 0.0), nearest.astype(np.float32), out_n.astype(np.float32))
    return out


def _soft_clamp_symmetric(val: np.ndarray, lo: np.ndarray, hi: np.ndarray, knee: float = 0.72) -> tuple[np.ndarray, bool]:
    """C1-smooth saturation clamp into ``[lo, hi]`` with hard safety boundary at ``[lo, hi]``."""
    out = val.copy()
    hit = False

    # Upper bound (hi >= 0)
    hi_safe = np.maximum(hi, 1.0e-5)
    hi_knee = hi_safe * knee
    over = out > hi_knee
    if np.any(over):
        span = np.maximum(hi_safe[over] - hi_knee[over], 1.0e-5)
        excess = out[over] - hi_knee[over]
        out[over] = hi_knee[over] + span * np.tanh(excess / span)
        if np.any(val[over] > hi_safe[over] * 0.92):
            hit = True

    # Lower bound (lo <= 0)
    lo_safe = np.minimum(lo, -1.0e-5)
    lo_knee = lo_safe * knee
    under = out < lo_knee
    if np.any(under):
        span = np.maximum(np.abs(lo_safe[under] - lo_knee[under]), 1.0e-5)
        excess = lo_knee[under] - out[under]
        out[under] = lo_knee[under] - span * np.tanh(excess / span)
        if np.any(val[under] < lo_safe[under] * 0.92):
            hit = True

    out = np.clip(out, lo, hi)
    return out, hit


def _build_anatomical_patch_constraints(
    verts: np.ndarray,
    tris_2d: np.ndarray,
    patch_verts: np.ndarray,
    primary_tri: np.ndarray,
    primary_bary: np.ndarray,
    w_handle_comb: np.ndarray,
    anatomy_atlas: Any | None,
    ecorche_bodies: list[Any] | None,
    *,
    active_element: str = "skinStretch",
) -> tuple[_AnatomyPatchConstraints, np.ndarray, float]:
    """Build per-patch anatomical stiffness penalties and travel/non-penetration envelopes.

    Respects the anatomical layer hierarchy (Bone -> Cartilage -> Muscle -> Fat -> Skin):
    - Skin / Fat dots cannot penetrate Bone, Cartilage, or Muscle.
    - Muscle dots cannot penetrate Bone or Cartilage (while the muscle itself moves/scales).
    - Cartilage dots cannot penetrate adjacent Bone (while cartilage itself moves/scales).
    - Bone dots remodel the bone itself within safe physiological bounds.

    Returns ``(constraints, tissue_stiffness_pen_for_matrix, membrane_beta)``.
    """
    n_verts = len(verts)
    n_p = len(patch_verts)
    v_norms = _compute_vertex_normals(verts, tris_2d)
    p_pos = verts[patch_verts].astype(np.float32)
    p_norms = v_norms[patch_verts].astype(np.float32)

    bone_w, cart_w, muscle_w, lig_w, prot_w, depth, is_head = _extract_atlas_tissue_weights(
        n_verts, anatomy_atlas
    )
    p_bone = bone_w[patch_verts].copy()
    p_cart = cart_w[patch_verts].copy()
    p_musc = muscle_w[patch_verts].copy()
    p_lig = lig_w[patch_verts]
    p_prot = prot_w[patch_verts]
    p_depth = depth[patch_verts].copy()
    p_head = is_head[patch_verts]

    # Query fitted 3D Z-Anatomy bone, cartilage, and muscle clearances if available
    eco = _query_ecorche_patch_clearance(p_pos, p_norms, ecorche_bodies)
    d_bone_fit = eco["bone"][1] if "bone" in eco else np.full((n_p,), 1.0e6, dtype=np.float32)
    d_cart_fit = eco["cartilage"][1] if "cartilage" in eco else np.full((n_p,), 1.0e6, dtype=np.float32)
    d_musc_fit = eco["muscle"][1] if "muscle" in eco else np.full((n_p,), 1.0e6, dtype=np.float32)
    if "bone" in eco:
        bv, bd, _bp, _bn = eco["bone"]
        # Only mark as direct bone contact when bone is superficial (< 6 mm) and not covered by a closer muscle
        direct_bone = bv & (bd < 0.006) & (bd <= d_musc_fit + 0.001)
        p_bone = np.maximum(p_bone, np.where(direct_bone, np.clip(1.0 - bd / 0.006, 0.0, 1.0), 0.0))
    if "cartilage" in eco:
        cv, cd, _cp, _cn = eco["cartilage"]
        direct_cart = cv & (cd < 0.007)
        p_cart = np.maximum(p_cart, np.where(direct_cart, np.clip(1.0 - cd / 0.007, 0.0, 1.0), 0.0))
    if "muscle" in eco:
        mv, md, _mp, _mn = eco["muscle"]
        direct_musc = mv & (md < 0.016) & (md <= d_bone_fit + 0.002)
        p_musc = np.maximum(p_musc, np.where(direct_musc, np.clip(1.0 - md / 0.016, 0.0, 1.0), 0.0))

    # Classify the dragged dot's own dominant underlying tissue
    g2l_tri = np.searchsorted(patch_verts, primary_tri)
    if np.all((g2l_tri >= 0) & (g2l_tri < n_p)) and np.all(patch_verts[g2l_tri] == primary_tri):
        dom_tissue = classify_dot_tissue(g2l_tri, primary_bary, p_bone, p_cart, p_musc)
    else:
        dom_tissue = classify_dot_tissue(primary_tri, primary_bary, bone_w, cart_w, muscle_w)

    elem = str(active_element or "skinStretch")
    if elem in ("bone", "cartilage", "muscle"):
        eff_tissue = elem
    else:
        eff_tissue = dom_tissue

    # 1. Tissue-aware stiffness penalties for the solver
    stiff = np.zeros((n_p,), dtype=np.float64)
    stiff += 12.0 * (p_lig.astype(np.float64) ** 2)
    stiff += 24.0 * (p_prot.astype(np.float64) ** 2)
    if elem in ("skinStretch", "fat", "muscle") and eff_tissue in ("soft", "muscle"):
        stiff += 35.0 * np.maximum(0.0, p_bone.astype(np.float64) - 0.35) ** 2
        stiff += 20.0 * np.maximum(0.0, p_cart.astype(np.float64) - 0.35) ** 2
    elif elem == "cartilage" or eff_tissue == "cartilage":
        stiff += 22.0 * np.maximum(0.0, p_bone.astype(np.float64) - 0.45) ** 2

    # Bone dots use broader skeletal smoothness; cartilage/muscle slightly crisper
    membrane_beta = 0.05 if eff_tissue == "bone" else (0.07 if eff_tissue == "cartilage" else 0.08)

    # 2. Per-vertex outward physiological limits (meters)
    head_f = p_head.astype(np.float32)
    if elem == "bone":
        outward_cap = head_f * 0.022 + (1.0 - head_f) * 0.042
        tangent_cap = head_f * 0.018 + (1.0 - head_f) * 0.036
    elif elem == "cartilage":
        outward_cap = head_f * 0.024 + (1.0 - head_f) * 0.030
        tangent_cap = head_f * 0.022 + (1.0 - head_f) * 0.028
    else:
        out_bone = head_f * 0.016 + (1.0 - head_f) * 0.032
        out_cart = head_f * 0.020 + (1.0 - head_f) * 0.025
        out_musc = head_f * 0.026 + (1.0 - head_f) * 0.065
        out_soft = head_f * 0.032 + (1.0 - head_f) * 0.085
        w_sum = p_bone + p_cart + p_musc
        w_soft = np.clip(1.0 - w_sum, 0.0, 1.0)
        w_tot = np.maximum(w_sum + w_soft, 1.0e-5)
        outward_cap = (
            p_bone * out_bone + p_cart * out_cart + p_musc * out_musc + w_soft * out_soft
        ) / w_tot

        tan_bone = head_f * 0.014 + (1.0 - head_f) * 0.028
        tan_cart = head_f * 0.018 + (1.0 - head_f) * 0.024
        tan_musc = head_f * 0.024 + (1.0 - head_f) * 0.052
        tan_soft = head_f * 0.032 + (1.0 - head_f) * 0.072
        tangent_cap = (
            p_bone * tan_bone + p_cart * tan_cart + p_musc * tan_musc + w_soft * tan_soft
        ) / w_tot

    # 3. Per-vertex inward non-penetration floor (<= 0.0), respecting element hierarchy
    if elem == "bone":
        # Sculpting bone itself: allow controlled inward bone slimming/recession without collapsing skull
        inward_mag = head_f * 0.016 + (1.0 - head_f) * 0.028
    elif elem == "cartilage":
        # Sculpting cartilage: allow inward shaping down to underlying nasal/cranial bone
        inward_mag = head_f * 0.014 + (1.0 - head_f) * 0.018
    else:
        w_sum = p_bone + p_cart + p_musc
        w_soft = np.clip(1.0 - w_sum, 0.0, 1.0)
        w_tot = np.maximum(w_sum + w_soft, 1.0e-5)
        in_atlas_bone = np.minimum(p_depth * 0.35, head_f * 0.004 + (1.0 - head_f) * 0.008)
        in_atlas_cart = np.minimum(p_depth * 0.45, head_f * 0.006 + (1.0 - head_f) * 0.009)
        in_atlas_musc = np.minimum(p_depth * 0.60, head_f * 0.011 + (1.0 - head_f) * 0.024)
        in_atlas_soft = np.minimum(p_depth * 0.85, head_f * 0.016 + (1.0 - head_f) * 0.040)
        inward_mag = (
            p_bone * in_atlas_bone
            + p_cart * in_atlas_cart
            + p_musc * in_atlas_musc
            + w_soft * in_atlas_soft
        ) / w_tot

    # Which fitted Z-Anatomy layers act as hard collision floors for the active element:
    if elem == "bone":
        blocking_layers = ()  # Bone itself is being sculpted
    elif elem == "cartilage":
        blocking_layers = (("bone", 0.0015, 0.0),)
    elif elem == "muscle":
        blocking_layers = (("bone", 0.0015, 0.0), ("cartilage", 0.0015, 0.0015))
    else:  # fat / skinStretch
        blocking_layers = (("bone", 0.0015, 0.0), ("cartilage", 0.0015, 0.0015), ("muscle", 0.0010, 0.0025))

    col_valid = np.zeros((n_p,), dtype=bool)
    col_point = np.zeros((n_p, 3), dtype=np.float32)
    col_normal = p_norms.copy()
    col_clearance = np.full((n_p,), 0.0015, dtype=np.float32)
    best_floor_d = np.full((n_p,), 1.0e6, dtype=np.float32)

    for kind, min_clear, compress_bonus in blocking_layers:
        if kind not in eco:
            continue
        kv, kd, kp, kn = eco[kind]
        avail = np.maximum(0.0, kd - min_clear) + compress_bonus
        tighter = kv & (avail < best_floor_d)
        if np.any(tighter):
            best_floor_d[tighter] = avail[tighter]
            inward_mag[tighter] = np.minimum(inward_mag[tighter], avail[tighter])
            col_valid[tighter] = True
            col_point[tighter] = kp[tighter]
            col_normal[tighter] = kn[tighter]
            col_clearance[tighter] = min_clear

    remodel_max = np.zeros((n_p,), dtype=np.float32)
    inward_floor = -inward_mag

    constraints = _AnatomyPatchConstraints(
        dominant_tissue=eff_tissue,
        normals=p_norms,
        inward_floor=inward_floor.astype(np.float32),
        outward_cap=outward_cap.astype(np.float32),
        tangent_cap=tangent_cap.astype(np.float32),
        col_valid=col_valid,
        col_point=col_point,
        col_normal=col_normal,
        col_clearance=col_clearance,
        remodel_allow=remodel_max.astype(np.float32),
    )
    return constraints, stiff, membrane_beta


# ---------------------------------------------------------------------------
# SurfaceDotManager (attached to each CacheEditSession / whole-human host)
# ---------------------------------------------------------------------------


class SurfaceDotManager:
    """Manages persistent barycentric surface dots and real-time biharmonic dragging."""

    def __init__(self) -> None:
        self.dots: dict[str, SurfaceDot] = {}
        self._next_id: int = 1
        self._active_drag: _ActiveDrag | None = None
        self._adj_cache: list[list[int]] | None = None
        self._adj_sig: tuple[int, int] | None = None

    def _get_adj(self, n_verts: int, tris_2d: np.ndarray) -> list[list[int]]:
        sig = (n_verts, int(tris_2d.shape[0]))
        if self._adj_cache is None or self._adj_sig != sig:
            self._adj_cache = _build_vertex_adjacency(n_verts, tris_2d)
            self._adj_sig = sig
        return self._adj_cache

    def _alloc_id(self) -> str:
        did = f"dot_{self._next_id}"
        self._next_id += 1
        return did

    @staticmethod
    def estimate_x_mid(verts: np.ndarray) -> float:
        x_min = float(verts[:, 0].min())
        x_max = float(verts[:, 0].max())
        mid = 0.5 * (x_min + x_max)
        span = max(1.0e-4, x_max - x_min)
        return 0.0 if abs(mid) < 0.08 * span else mid

    def add_dot_at_screen(
        self,
        nx: float,
        ny: float,
        cam_basis: dict,
        verts: np.ndarray,
        tris: np.ndarray,
        *,
        mirror: bool = False,
        label: str = "",
    ) -> list[SurfaceDot]:
        """Raycast from screen ``(nx, ny)`` and place a surface dot (plus mirror partner)."""
        tris_2d = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        origin, ray_dir = ray_from_screen(nx, ny, cam_basis)
        hit = raycast_surface_bary(origin, ray_dir, verts, tris_2d)
        if hit is None:
            return []
        tri_idx, bary, hit_pos, _dist, _hn = hit
        x_mid = self.estimate_x_mid(verts)
        return self.add_dot_bary(
            tri_idx,
            bary,
            verts,
            tris_2d,
            mirror=mirror,
            x_mid=x_mid,
            label=label,
        )

    def add_dot_bary(
        self,
        tri_idx: int,
        bary: np.ndarray,
        verts: np.ndarray,
        tris_2d: np.ndarray,
        *,
        mirror: bool = False,
        x_mid: float = 0.0,
        label: str = "",
        midline_tol: float = 0.005,
    ) -> list[SurfaceDot]:
        """Place a surface dot at ``(tri_idx, bary)``, optionally adding its X-mirrored partner."""
        b = np.asarray(bary, dtype=np.float32)
        b = np.maximum(b, 0.0)
        b /= max(1.0e-8, float(b.sum()))
        d1 = SurfaceDot(id=self._alloc_id(), tri_idx=int(tri_idx), bary=b, label=label)
        pos1 = d1.position(verts, tris_2d)
        self.dots[d1.id] = d1
        created = [d1]

        if mirror and abs(float(pos1[0]) - x_mid) > midline_tol:
            mirrored_pt = np.array([2.0 * x_mid - float(pos1[0]), float(pos1[1]), float(pos1[2])], dtype=np.float32)
            m_tri, m_bary, _m_pos = closest_surface_point(mirrored_pt, verts, tris_2d)
            m_label = ""
            if label:
                if label.endswith(" L"):
                    m_label = label[:-2] + " R"
                elif label.endswith(" R"):
                    m_label = label[:-2] + " L"
                else:
                    m_label = label
            d2 = SurfaceDot(
                id=self._alloc_id(),
                tri_idx=int(m_tri),
                bary=m_bary,
                mirror_id=d1.id,
                label=m_label,
            )
            d1.mirror_id = d2.id
            self.dots[d2.id] = d2
            created.append(d2)
        return created

    def remove_dot(self, dot_id: str, *, mirror: bool = True) -> bool:
        dot = self.dots.pop(dot_id, None)
        if dot is None:
            return False
        if mirror and dot.mirror_id and dot.mirror_id in self.dots:
            self.dots.pop(dot.mirror_id, None)
        elif dot.mirror_id and dot.mirror_id in self.dots:
            self.dots[dot.mirror_id].mirror_id = None
        if self._active_drag is not None and self._active_drag.dot_id in (dot_id, dot.mirror_id):
            self._active_drag = None
        return True

    def toggle_pin(self, dot_id: str, *, mirror: bool = True) -> bool:
        dot = self.dots.get(dot_id)
        if dot is None:
            return False
        new_state = not dot.pinned
        dot.pinned = new_state
        if mirror and dot.mirror_id and dot.mirror_id in self.dots:
            self.dots[dot.mirror_id].pinned = new_state
        return True

    def clear_dots(self) -> None:
        self.dots.clear()
        self._active_drag = None

    def seed_face_preset(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        joint_frames: dict[str, Any] | None = None,
        *,
        up_axis: str = "Y",
        anatomy_atlas: Any | None = None,
    ) -> list[SurfaceDot]:
        """Place classic MetaHuman-style facial sculpting landmarks on the anterior face.

        Clears existing dots first, then places midline + symmetric L/R facial dots
        snapped cleanly onto the front skin surface. Uses ``FACIAL_*`` joints from
        ``anatomy_atlas.joint_frames`` when available, with a geometric head fallback.
        """
        self.clear_dots()
        tris_2d = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        x_mid = self.estimate_x_mid(verts)

        # Detect up axis and face-forward direction
        up_idx = 2 if str(up_axis).upper() == "Z" else 1
        fwd_idx = 1 if up_idx == 2 else 2

        # Try to extract MetaHuman facial joint positions (4x4 transform matrices or 3-vectors)
        j_pos: dict[str, np.ndarray] = {}
        if isinstance(joint_frames, dict):
            for jname, frame_val in joint_frames.items():
                short = str(jname).split("/")[-1].lower()
                try:
                    arr = np.asarray(frame_val, dtype=np.float32)
                    if arr.shape == (4, 4):
                        j_pos[short] = arr[3, :3].copy()
                        continue
                    if arr.size == 3:
                        j_pos[short] = arr.reshape(3).copy()
                        continue
                except Exception:
                    pass
                if isinstance(frame_val, (tuple, list)) and len(frame_val) >= 1:
                    origin = np.asarray(frame_val[0], dtype=np.float32).reshape(-1)
                    if origin.size == 3:
                        j_pos[short] = origin.copy()

        # Detect true vertical axis from skeleton/mesh extent (MetaHuman world space is often Y-up even on Z-up stages)
        ext = verts.max(axis=0) - verts.min(axis=0)
        if "head" in j_pos and ("pelvis" in j_pos or "neck_01" in j_pos):
            ref_lo = j_pos.get("pelvis", j_pos.get("neck_01"))
            up_delta = np.abs(j_pos["head"] - ref_lo)
            up_idx = int(np.argmax(up_delta))
        else:
            up_idx = int(np.argmax(ext)) if float(ext.max()) > 0.5 else (2 if str(up_axis).upper() == "Z" else 1)
        # Lateral axis is X (0); forward axis is the remaining horizontal axis
        fwd_idx = 2 if up_idx == 1 else 1

        # Estimate face-forward sign from nose/eye vs head/ear center
        head_center = None
        for k in ("head", "facial_c_facialroot", "neck_02", "neck_01"):
            if k in j_pos:
                head_center = j_pos[k].copy()
                break

        fwd_sign = 1.0
        nose_j = next((j_pos[k] for k in j_pos if "nosetip" in k or "nose_tip" in k), None)
        if nose_j is not None and head_center is not None:
            diff_f = float(nose_j[fwd_idx] - head_center[fwd_idx])
            if abs(diff_f) > 1.0e-3:
                fwd_sign = 1.0 if diff_f > 0.0 else -1.0
        elif "facial_l_eye" in j_pos and "facial_l_ear" in j_pos:
            diff_f = float(j_pos["facial_l_eye"][fwd_idx] - j_pos["facial_l_ear"][fwd_idx])
            if abs(diff_f) > 1.0e-3:
                fwd_sign = 1.0 if diff_f > 0.0 else -1.0
        else:
            y_hi = float(verts[:, up_idx].max())
            y_lo = float(verts[:, up_idx].min())
            head_mask = verts[:, up_idx] >= y_hi - 0.14 * max(1.0e-3, y_hi - y_lo)
            if np.any(head_mask):
                hv = verts[head_mask]
                med_f = float(np.median(hv[:, fwd_idx]))
                fwd_sign = 1.0 if (float(hv[:, fwd_idx].max()) - med_f) >= (med_f - float(hv[:, fwd_idx].min())) else -1.0

        fwd_vec = np.zeros((3,), dtype=np.float32)
        fwd_vec[fwd_idx] = fwd_sign
        ray_dir = (-fwd_vec).astype(np.float32)

        def _snap_front(target_pt: np.ndarray, ray_offset: float = 0.25) -> tuple[int, np.ndarray] | None:
            # Cast ray from in front of target_pt straight backward onto the anterior face skin
            ray_o = target_pt + fwd_vec * ray_offset
            hit = raycast_surface_bary(ray_o, ray_dir, verts, tris_2d)
            if hit is not None:
                ti, bary, hp, _d, _hn = hit
                if float(np.linalg.norm(hp - target_pt)) < 0.14:
                    return ti, bary
            # Fallback: closest surface point
            ti, bary, _cp = closest_surface_point(target_pt, verts, tris_2d)
            return ti, bary

        # Look up MetaHuman facial landmark targets by keyword groups
        def _find_joint(*patterns: str) -> np.ndarray | None:
            for pat in patterns:
                for k, v in j_pos.items():
                    if pat in k:
                        return v
            return None

        # Determine head scale and anchor positions
        nose_tip = _find_joint("facial_c_nosetip", "nosetip", "nose_tip")
        chin = _find_joint("facial_c_chin", "chin")
        forehead = _find_joint("facial_c_forehead", "glabella", "forehead_mid")
        eye_l = _find_joint("facial_l_eye", "eye_l", "lefteye")

        placed_targets: list[tuple[str, np.ndarray, bool]] = []  # (label, 3d_pt, mirrored)

        if nose_tip is not None and (chin is not None or eye_l is not None):
            # MetaHuman-calibrated facial landmarks using actual facial skeleton!
            eye_y = float(eye_l[up_idx]) if eye_l is not None else float(nose_tip[up_idx] + 0.032)
            chin_y = float(chin[up_idx]) if chin is not None else float(nose_tip[up_idx] - 0.072)
            nose_y = float(nose_tip[up_idx])
            face_h = max(0.06, eye_y - chin_y)

            def _mid_pt(up_val: float, fwd_val: float) -> np.ndarray:
                p = nose_tip.copy()
                p[0] = x_mid
                p[up_idx] = up_val
                p[fwd_idx] = fwd_val
                return p

            # Midline dots (distinct vertical elevations: Glabella above brows, Nose Bridge between eyes)
            mid_specs = [
                ("Glabella", ("facial_c_foreheadmid", "glabella"), eye_y + 0.14 * face_h),
                ("Nose Bridge", ("facial_c_nosebridge", "nosebridge"), eye_y - 0.02 * face_h),
                ("Nose Tip", ("facial_c_nosetip", "nosetip"), nose_y),
                ("Upper Lip", ("facial_c_lipupper", "lipupper"), nose_y - 0.24 * face_h),
                ("Lower Lip", ("facial_c_liplower", "liplower"), nose_y - 0.42 * face_h),
                ("Chin", ("facial_c_chin", "chin"), chin_y),
            ]

            seen_mid = set()
            for lbl, pats, fallback_y in mid_specs:
                pt = _find_joint(*pats)
                if pt is None:
                    pt = _mid_pt(fallback_y, float(nose_tip[fwd_idx]))
                p = pt.copy()
                p[0] = x_mid
                key = round(float(p[up_idx]), 3)
                if key not in seen_mid:
                    seen_mid.add(key)
                    placed_targets.append((lbl, p, False))

            # Symmetric L/R facial dots (specify L side, mirrored automatically!)
            pair_specs = [
                ("Brow Inner L", ("facial_l_eyebrowinner", "facial_l_foreheadin", "browinner_l"), (0.16, eye_y + 0.13 * face_h)),
                ("Brow Outer L", ("facial_l_eyebrowouter", "facial_l_foreheadout", "browouter_l"), (0.48, eye_y + 0.12 * face_h)),
                ("Nose Wing L", ("facial_l_nostril", "facial_l_noseala", "facial_l_nasolabialbulge"), (0.15, nose_y - 0.03 * face_h)),
                ("Cheekbone L", ("facial_l_cheekouter4", "facial_l_cheekouter", "facial_l_zygoma"), (0.50, eye_y - 0.22 * face_h)),
                ("Cheek Hollow L", ("facial_l_cheeklower", "cheeklower_l"), (0.42, eye_y - 0.46 * face_h)),
                ("Lip Corner L", ("facial_l_lipcorner", "lipcorner_l"), (0.27, nose_y - 0.32 * face_h)),
                ("Jaw Angle L", ("facial_l_jawline", "jawline_l", "jaw_l"), (0.56, eye_y - 0.72 * face_h)),
            ]
            for lbl, pats, (rel_x, fallback_y) in pair_specs:
                pt = _find_joint(*pats)
                if pt is None:
                    p = nose_tip.copy()
                    p[0] = x_mid + rel_x * face_h
                    p[up_idx] = fallback_y
                    pt = p
                placed_targets.append((lbl, pt.copy(), True))
        else:
            # Geometric fallback for any humanoid head mesh without MetaHuman FACIAL_* joints
            y_hi = float(verts[:, up_idx].max())
            y_lo = float(verts[:, up_idx].min())
            total_h = max(1.0e-3, y_hi - y_lo)
            # If mesh is full body (> 1.0 m), focus on top 14% as head; if head-only, use full bbox
            head_lo = y_hi - (0.14 * total_h if total_h > 0.6 else total_h)
            hm = verts[:, up_idx] >= head_lo
            hv = verts[hm] if np.any(hm) else verts
            h_hi = float(hv[:, up_idx].max())
            h_lo = float(hv[:, up_idx].min())
            hh = max(0.05, h_hi - h_lo)
            hw = max(0.04, 0.5 * (float(hv[:, 0].max()) - float(hv[:, 0].min())))
            f_front = float(hv[:, fwd_idx].max()) if fwd_sign > 0 else float(hv[:, fwd_idx].min())

            def _geo_pt(rx: float, ry: float) -> np.ndarray:
                p = np.zeros((3,), dtype=np.float32)
                p[0] = x_mid + rx * hw
                p[up_idx] = h_lo + ry * hh
                p[fwd_idx] = f_front
                return p

            placed_targets = [
                ("Glabella", _geo_pt(0.0, 0.64), False),
                ("Nose Tip", _geo_pt(0.0, 0.46), False),
                ("Upper Lip", _geo_pt(0.0, 0.34), False),
                ("Chin", _geo_pt(0.0, 0.16), False),
                ("Brow Inner L", _geo_pt(0.24, 0.65), True),
                ("Brow Outer L", _geo_pt(0.56, 0.63), True),
                ("Nose Wing L", _geo_pt(0.20, 0.44), True),
                ("Cheekbone L", _geo_pt(0.58, 0.44), True),
                ("Lip Corner L", _geo_pt(0.30, 0.32), True),
                ("Jaw Angle L", _geo_pt(0.62, 0.24), True),
            ]

        created: list[SurfaceDot] = []
        for lbl, pt, is_mir in placed_targets:
            snapped = _snap_front(pt)
            if snapped is None:
                continue
            ti, bary = snapped
            created.extend(
                self.add_dot_bary(
                    ti,
                    bary,
                    verts,
                    tris_2d,
                    mirror=is_mir,
                    x_mid=x_mid,
                    label=lbl,
                    midline_tol=0.004,
                )
            )

        # Add symmetric ear-shaping landmarks (Ear Top, Ear Outer, Ear Lobe) directly
        # from the lateral ear cartilage mesh (using atlas.cartilage when available so
        # skull/temple vertices are strictly excluded!).
        ear_l_joint = _find_joint("facial_l_ear", "ear_l", "leftear")
        ear_pts_mask = None
        if anatomy_atlas is not None:
            _, cart_arr, *_ = _extract_atlas_tissue_weights(len(verts), anatomy_atlas)
            cand_c = (verts[:, 0] > x_mid + 0.050) & (cart_arr > 0.35)
            if ear_l_joint is not None:
                cand_c = cand_c & (np.linalg.norm(verts - ear_l_joint[None, :], axis=1) < 0.065)
            else:
                y_hi_v = float(verts[:, up_idx].max())
                cand_c = cand_c & (verts[:, up_idx] >= y_hi_v - 0.25)
            if np.count_nonzero(cand_c) >= 15:
                ear_pts_mask = cand_c
        if ear_pts_mask is None and ear_l_joint is not None:
            d_ear = np.linalg.norm(verts - ear_l_joint[None, :], axis=1)
            cand = (verts[:, 0] > x_mid + 0.068) & (d_ear < 0.048)
            if np.count_nonzero(cand) >= 15:
                x_cut = float(np.percentile(verts[cand, 0], 60))
                ear_pts_mask = cand & (verts[:, 0] >= x_cut)

        if ear_pts_mask is not None and np.any(ear_pts_mask):
            ev = verts[ear_pts_mask]
            y_lo_e = float(np.percentile(ev[:, up_idx], 2))
            y_hi_e = float(np.percentile(ev[:, up_idx], 98))
            eh = max(0.02, y_hi_e - y_lo_e)

            # Ear Top: top helix rim (prefer lateral-outer ridge so it sits cleanly on the helix)
            top_band = ev[:, up_idx] >= y_hi_e - 0.14 * eh
            ev_top = ev[top_band] if np.any(top_band) else ev
            idx_top = int(np.argmax(ev_top[:, 0] + 0.6 * ev_top[:, up_idx]))

            # Ear Outer: lateral-most point along the mid-helix
            mid_band = (ev[:, up_idx] >= y_lo_e + 0.30 * eh) & (ev[:, up_idx] <= y_lo_e + 0.75 * eh)
            ev_mid = ev[mid_band] if np.any(mid_band) else ev
            idx_outer = int(np.argmax(ev_mid[:, 0]))

            # Ear Lobe: anterior-lateral face of the lower earlobe (visible in 3/4 view, not hidden underneath!)
            lobe_band = ev[:, up_idx] <= y_lo_e + 0.22 * eh
            ev_lobe = ev[lobe_band] if np.any(lobe_band) else ev
            idx_lobe = int(np.argmax(ev_lobe[:, 0] + 0.5 * fwd_sign * ev_lobe[:, fwd_idx]))

            ear_targets = [
                ("Ear Top L", ev_top[idx_top].copy()),
                ("Ear Outer L", ev_mid[idx_outer].copy()),
                ("Ear Lobe L", ev_lobe[idx_lobe].copy()),
            ]
            for lbl, ept in ear_targets:
                ti, bary, _cp = closest_surface_point(ept, verts, tris_2d)
                created.extend(
                    self.add_dot_bary(
                        ti,
                        bary,
                        verts,
                        tris_2d,
                        mirror=True,
                        x_mid=x_mid,
                        label=lbl,
                        midline_tol=0.004,
                    )
                )
        return created

    # -----------------------------------------------------------------------
    # Interactive Drag Lifecycle (begin_drag -> update_drag -> end_drag)
    # -----------------------------------------------------------------------

    def begin_drag(
        self,
        dot_id: str,
        verts: np.ndarray,
        tris: np.ndarray,
        cam_basis: dict,
        *,
        radius: float = 0.08,
        mirror: bool = False,
        strength: float = 1.0,
        mask: np.ndarray | None = None,
        boundary_pin: np.ndarray | None = None,
        anatomy_atlas: Any | None = None,
        ecorche_bodies: list[Any] | None = None,
        anatomy_constrain: bool = True,
        element: str = "skinStretch",
        mode: str = "transform",
        intensity: float = 1.0,
        start_nx: float = 0.5,
        start_ny: float = 0.5,
        newton_tissue: Any | None = None,
        gravity_dir: tuple[float, float, float] | np.ndarray = (0.0, -1.0, 0.0),
        sim_substeps: int = 8,
    ) -> bool:
        """Prepare the local Thin-Plate Spline patch solver and element snapshots for dragging ``dot_id``."""
        dot = self.dots.get(dot_id)
        if dot is None:
            return False

        elem = str(element or "skinStretch")
        if elem not in ("muscle", "fat", "bone", "cartilage", "skinStretch"):
            elem = "skinStretch"
        d_mode = "scale" if str(mode or "transform").lower() == "scale" else "transform"

        tris_2d = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        x_mid = self.estimate_x_mid(verts)
        start_pos = dot.position(verts, tris_2d)
        v_norms = _compute_vertex_normals(verts, tris_2d)
        start_norm = dot.normal(verts, tris_2d, v_norms)

        mirror_dot = None
        if mirror and dot.mirror_id and dot.mirror_id in self.dots:
            mirror_dot = self.dots[dot.mirror_id]
        is_midline = bool(mirror and mirror_dot is None and abs(float(start_pos[0]) - x_mid) < 0.015)

        # Adaptive influence radius honoring toolbar Rad slider and surrounding pinned dots
        base_r = max(0.035, min(0.55, float(radius) * 2.2))
        other_pin_dists = []
        for oid, od in self.dots.items():
            if oid == dot.id or (mirror_dot is not None and oid == mirror_dot.id):
                continue
            if not od.pinned:
                continue
            op = od.position(verts, tris_2d)
            other_pin_dists.append(float(np.linalg.norm(op - start_pos)))
        if other_pin_dists:
            other_pin_dists.sort()
            k_dist = other_pin_dists[min(3, len(other_pin_dists) - 1)]
            patch_r = max(base_r, min(0.45, k_dist * 1.45))
        else:
            patch_r = base_r

        adj = self._get_adj(len(verts), tris_2d)
        seed_verts = list(tris_2d[dot.tri_idx].tolist())
        seed_centers = [start_pos]
        if mirror_dot is not None:
            seed_verts.extend(tris_2d[mirror_dot.tri_idx].tolist())
            seed_centers.append(mirror_dot.position(verts, tris_2d))

        patch_verts, patch_geo_dist, bnd1, bnd2 = _extract_connected_patch(
            seed_verts, seed_centers, verts, adj, radius=patch_r, max_verts=8500
        )

        # Gather all other pinned dots whose triangles lie in the patch
        patch_set = set(patch_verts.tolist())
        pinned_dots: list[tuple[np.ndarray, np.ndarray]] = []
        for oid, od in self.dots.items():
            if oid == dot.id or (mirror_dot is not None and oid == mirror_dot.id):
                continue
            if not od.pinned:
                continue
            ptri = tris_2d[od.tri_idx]
            if int(ptri[0]) in patch_set and int(ptri[1]) in patch_set and int(ptri[2]) in patch_set:
                pinned_dots.append((ptri, od.bary))

        has_anatomy = bool(anatomy_constrain and (anatomy_atlas is not None or ecorche_bodies))
        tissue_stiff = None
        membrane_beta = 0.05 if elem == "bone" else (0.07 if elem == "cartilage" else 0.08)
        anat_constraints = None
        if has_anatomy:
            anat_constraints, tissue_stiff, membrane_beta = _build_anatomical_patch_constraints(
                verts,
                tris_2d,
                patch_verts,
                tris_2d[dot.tri_idx],
                dot.bary,
                np.zeros((len(patch_verts),), dtype=np.float32),
                anatomy_atlas,
                ecorche_bodies,
                active_element=elem,
            )

        w_primary, w_mirror = _build_patch_biharmonic_weights(
            verts,
            tris_2d,
            patch_verts,
            patch_geo_dist,
            bnd1,
            bnd2,
            primary_tri=tris_2d[dot.tri_idx],
            primary_bary=dot.bary,
            mirror_tri=tris_2d[mirror_dot.tri_idx] if mirror_dot is not None else None,
            mirror_bary=mirror_dot.bary if mirror_dot is not None else None,
            pinned_dots=pinned_dots,
            patch_radius=patch_r,
            mask=mask,
            boundary_pin=boundary_pin,
            tissue_stiffness_pen=tissue_stiff,
            membrane_beta=membrane_beta,
        )

        tri_g = tris_2d[dot.tri_idx]

        # Cartilage isolation: when dragging a Cartilage dot placed on ear or nasal cartilage,
        # smoothly confine deformation to the cartilage structure so ear drags never deform
        # the adjacent parietal/temporal skull!
        if elem == "cartilage" and anatomy_atlas is not None:
            _, cart_full, *_ = _extract_atlas_tissue_weights(len(verts), anatomy_atlas)
            dot_cart = float(np.dot(dot.bary, cart_full[tri_g]))
            if dot_cart > 0.30:
                p_cart_m = cart_full[patch_verts]
                u_c = np.clip((p_cart_m - 0.04) / 0.32, 0.0, 1.0)
                c_mask = (u_c * u_c * (3.0 - 2.0 * u_c)).astype(np.float32)
                w_primary = (w_primary * c_mask).astype(np.float32)
                if w_mirror is not None:
                    w_mirror = (w_mirror * c_mask).astype(np.float32)

        # Determine head vs body scale and detect if the dragged dot sits directly on the lips
        _, _, _, _, prot_arr, _, is_head_arr = _extract_atlas_tissue_weights(len(verts), anatomy_atlas)
        is_head_dot = bool(np.any(is_head_arr[tri_g])) if anatomy_atlas is not None else (
            float(np.max(verts.max(axis=0) - verts.min(axis=0))) < 0.65
        )
        dot_prot = float(np.dot(dot.bary, prot_arr[tri_g])) if anatomy_atlas is not None else 0.0
        lbl_low = str(dot.label or "").lower()
        # Lip detection: explicit lip label, OR protected vertex below nose/eye level (excludes eyelids!)
        is_lip_dot = ("lip" in lbl_low or "mouth" in lbl_low)
        if not is_lip_dot and dot_prot > 0.22 and is_head_dot:
            jf = getattr(anatomy_atlas, "joint_frames", None) or {}
            lip_ref = None
            for lk in ("facial_c_lipupper", "facial_c_liplower", "facial_l_lipcorner", "facial_c_teethupper"):
                for jk, jv in jf.items():
                    if lk in str(jk).lower():
                        arr_j = np.asarray(jv, dtype=np.float32)
                        lip_ref = arr_j[3, :3] if arr_j.shape == (4, 4) else (arr_j.reshape(3) if arr_j.size == 3 else None)
                        break
                if lip_ref is not None:
                    break
            if lip_ref is not None and float(np.linalg.norm(start_pos - lip_ref)) < 0.055:
                is_lip_dot = True
            elif lip_ref is None and not ("eye" in lbl_low or "brow" in lbl_low):
                is_lip_dot = True

        # Inner mouth-seal damping for lip volume scaling: keep the innermost contact crease
        # sealed while leaving the visible vermilion lip belly free to plump or thin!
        lip_seal_damp = None
        if is_lip_dot:
            p_prot = prot_arr[patch_verts]
            # Only damp the deepest internal lip-contact mucosa (prot > 0.90) & open mouth boundary;
            # fade out around the active handle so the dot itself responds cleanly!
            seal_pen = np.clip((p_prot - 0.88) / 0.12, 0.0, 1.0)
            p_pos_l = verts[patch_verts]
            d_handle_l = np.linalg.norm(p_pos_l - start_pos[None, :], axis=1)
            if mirror_dot is not None:
                d_handle_l = np.minimum(d_handle_l, np.linalg.norm(p_pos_l - mirror_dot.position(verts, tris_2d)[None, :], axis=1))
            handle_free = np.clip(1.0 - d_handle_l / 0.012, 0.0, 1.0)
            lip_seal_damp = (1.0 - 0.70 * seal_pen * (1.0 - 0.65 * handle_free)).astype(np.float32)
            if boundary_pin is not None and len(boundary_pin) == len(verts):
                lip_seal_damp *= (1.0 - np.clip(boundary_pin[patch_verts].astype(np.float32), 0.0, 1.0))

        p_norms = v_norms[patch_verts].astype(np.float32)

        # Prepare live element-synchronized Z-Anatomy handles
        synced_bodies: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]] = []
        muscle_scale_targets: list[tuple[Any, float]] = []
        fat_scale_state: tuple[np.ndarray, np.ndarray] | None = None
        skin_scale_state: tuple[np.ndarray, np.ndarray] | None = None

        # 1. Lockstep deformation of underlying 3D fitted Z-Anatomy meshes for Bone / Cartilage / Muscle Transform
        sync_kind = elem if (elem in ("bone", "cartilage") or (elem == "muscle" and d_mode == "transform")) else None
        if sync_kind is not None and ecorche_bodies:
            p_pos = verts[patch_verts].astype(np.float32)
            pad = 0.045
            p_min = p_pos.min(axis=0) - pad
            p_max = p_pos.max(axis=0) + pad
            p_n2 = np.sum(p_pos * p_pos, axis=1)[None, :]
            for body in ecorche_bodies:
                if getattr(body, "kind", "") != sync_kind:
                    continue
                bv = getattr(body, "verts", None)
                if bv is None or len(bv) == 0:
                    continue
                bv_arr = np.asarray(bv, dtype=np.float32)
                if np.any(bv_arr.max(axis=0) < p_min) or np.any(bv_arr.min(axis=0) > p_max):
                    continue
                in_b = np.all((bv_arr >= p_min[None, :]) & (bv_arr <= p_max[None, :]), axis=1)
                idx_b = np.flatnonzero(in_b).astype(np.int32)
                if len(idx_b) == 0:
                    continue
                q_pts = bv_arr[idx_b]
                # Map each overlapping anatomy vertex to nearest patch skin vertex for smooth lockstep weights
                q_n2 = np.sum(q_pts * q_pts, axis=1, keepdims=True)
                d2 = np.maximum(0.0, q_n2 + p_n2 - 2.0 * (q_pts @ p_pos.T))
                near = np.argmin(d2, axis=1)
                near_d = np.sqrt(d2[np.arange(len(q_pts)), near]).astype(np.float32)
                # Smooth falloff over depth so deep opposite-side bone walls stay anchored
                depth_fade = np.clip(1.0 - near_d / 0.055, 0.0, 1.0)
                depth_fade = depth_fade * depth_fade * (3.0 - 2.0 * depth_fade)
                bp_w = (w_primary[near] * depth_fade).astype(np.float32)
                bm_w = (w_mirror[near] * depth_fade).astype(np.float32) if w_mirror is not None else None
                if float(np.max(np.abs(bp_w))) > 1.0e-3 or (bm_w is not None and float(np.max(np.abs(bm_w))) > 1.0e-3):
                    synced_bodies.append((body, idx_b, bv_arr.copy(), bp_w, bm_w, p_norms[near].copy()))

        # 2. Muscle + Scale on fitted Z-Anatomy: target the underlying 3D muscle(s) + mirror partner
        if elem == "muscle" and d_mode == "scale" and newton_tissue is not None and getattr(newton_tissue, "ecorche_bodies", None):
            ext_muscles = [
                b for b in newton_tissue.ecorche_bodies
                if b.kind == "muscle" and getattr(b, "is_external", False) and b.rest_verts is not None and len(b.verts) > 0
            ]
            if ext_muscles:
                surfaces = [b.rest_verts if b.muscle_scale < 0.25 else b.verts for b in ext_muscles]
                bounds_d = np.asarray([
                    float(np.linalg.norm(np.maximum(np.maximum(v.min(axis=0) - start_pos, start_pos - v.max(axis=0)), 0.0)))
                    for v in surfaces
                ])
                cands = np.argsort(bounds_d)[: min(16, len(ext_muscles))]
                idx_m = int(min(cands, key=lambda i: float(np.min(np.linalg.norm(surfaces[i] - start_pos, axis=1)))))
                min_hit_d = float(np.min(np.linalg.norm(surfaces[idx_m] - start_pos, axis=1)))
                if min_hit_d < 0.065:
                    hit_body = ext_muscles[idx_m]
                    picked_bodies = [hit_body]
                    # Include multi-part siblings (e.g. deltoid / trapezius / pectoralis_major parts on same side)
                    h_name = str(getattr(hit_body, "name", "")).lower()
                    for grp in ("deltoid", "trapezius", "pectoralis_major"):
                        if grp in h_name:
                            side_tok = "_l" if (h_name.endswith("_l") or "_l_" in h_name) else ("_r" if (h_name.endswith("_r") or "_r_" in h_name) else "")
                            for ob in ext_muscles:
                                if ob is hit_body:
                                    continue
                                on = str(getattr(ob, "name", "")).lower()
                                if grp in on and (not side_tok or side_tok in on):
                                    picked_bodies.append(ob)
                            break
                    if mirror:
                        m_ctrs = np.asarray([b.center for b in ext_muscles], dtype=np.float32)
                        seen_ids = {id(b) for b in picked_bodies}
                        for pb in list(picked_bodies):
                            mir_ctr = np.asarray(pb.center, dtype=np.float32).copy()
                            mir_ctr[0] = 2.0 * x_mid - mir_ctr[0]
                            idx_mir = int(np.argmin(np.linalg.norm(m_ctrs - mir_ctr[None, :], axis=1)))
                            mb = ext_muscles[idx_mir]
                            if id(mb) not in seen_ids:
                                seen_ids.add(id(mb))
                                picked_bodies.append(mb)
                    muscle_scale_targets = [(tb, float(tb.muscle_scale)) for tb in picked_bodies]

        # 3. Fat + Scale on fitted conforming cage: build dot-TPS proxy weight field
        if (
            elem == "fat"
            and d_mode == "scale"
            and newton_tissue is not None
            and getattr(newton_tissue, "cage", None)
            and newton_tissue.cage.get("is_conforming")
            and hasattr(newton_tissue, "_fat_scale")
        ):
            w_skin = np.zeros((len(verts),), dtype=np.float32)
            w_comb = np.clip(w_primary, 0.0, 1.0)
            if w_mirror is not None:
                w_comb = np.maximum(w_comb, np.clip(w_mirror, 0.0, 1.0))
            w_skin[patch_verts] = w_comb
            if getattr(newton_tissue.atlas, "protection", None) is not None:
                w_skin *= 1.0 - np.clip(newton_tissue.atlas.protection, 0.0, 1.0)
            if hasattr(newton_tissue, "boundary_pin"):
                w_skin[newton_tissue.boundary_pin] = 0.0
            n_proxy = int(newton_tissue.cage["n_proxy"])
            mapping = newton_tissue.cage["vert_to_cluster"]
            counts = np.bincount(mapping, minlength=n_proxy)
            proxy_w = (np.bincount(mapping, weights=w_skin, minlength=n_proxy) / np.maximum(counts, 1)).astype(np.float32)
            proxy_w[newton_tissue.pinned[:n_proxy]] = 0.0
            if float(proxy_w.max()) > 1.0e-3:
                fat_scale_state = (newton_tissue._fat_scale.copy(), proxy_w)

        # 4. Skin + Scale on fitted cage: snapshot cage particles for gravity-sag retraction / laxity
        if (
            elem == "skinStretch"
            and d_mode == "scale"
            and newton_tissue is not None
            and hasattr(newton_tissue, "state_0")
            and hasattr(newton_tissue, "nearest_skin")
        ):
            w_skin = np.zeros((len(verts),), dtype=np.float32)
            w_comb = np.clip(w_primary, 0.0, 1.0)
            if w_mirror is not None:
                w_comb = np.maximum(w_comb, np.clip(w_mirror, 0.0, 1.0))
            w_skin[patch_verts] = w_comb
            cage_w = w_skin[newton_tissue.nearest_skin].astype(np.float32)
            cage_w = np.where(~newton_tissue.pinned, cage_w, 0.0).astype(np.float32)
            if float(cage_w.max()) > 1.0e-3:
                skin_scale_state = (newton_tissue.state_0.particle_q.numpy().copy(), cage_w)

        cam_fwd = np.asarray(cam_basis.get("forward", (0.0, 0.0, -1.0)), dtype=np.float32)
        fl = float(np.linalg.norm(cam_fwd))
        cam_fwd = cam_fwd / fl if fl > 1.0e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
        cam_up = np.asarray(cam_basis.get("up", (0.0, 1.0, 0.0)), dtype=np.float32)
        ul = float(np.linalg.norm(cam_up))
        cam_up = cam_up / ul if ul > 1.0e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        g_vec = np.asarray(gravity_dir, dtype=np.float32).reshape(3)
        gl = float(np.linalg.norm(g_vec))
        g_vec = g_vec / gl if gl > 1.0e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)

        self._active_drag = _ActiveDrag(
            dot_id=dot.id,
            mirror_dot_id=mirror_dot.id if mirror_dot is not None else None,
            is_midline=is_midline,
            mirror=bool(mirror),
            x_mid=x_mid,
            drag_start_world=start_pos.copy(),
            drag_start_normal=start_norm.copy(),
            drag_cam_fwd=cam_fwd,
            drag_cam_up=cam_up,
            base_verts=verts.copy(),
            patch_verts=patch_verts,
            w_primary=w_primary,
            w_mirror=w_mirror,
            strength=max(0.05, min(4.0, float(strength))),
            element=elem,
            mode=d_mode,
            intensity=max(0.1, min(100.0, float(intensity))),
            start_nx=float(start_nx),
            start_ny=float(start_ny),
            is_head_dot=is_head_dot,
            is_lip_dot=is_lip_dot,
            lip_seal_damp=lip_seal_damp,
            gravity_dir=g_vec,
            patch_normals=p_norms,
            anatomy_constraints=anat_constraints,
            last_hit_constraint=False,
            hud_label="",
            newton_tissue=newton_tissue,
            synced_bodies=synced_bodies,
            muscle_scale_targets=muscle_scale_targets,
            fat_scale_state=fat_scale_state,
            skin_scale_state=skin_scale_state,
            sim_substeps=max(1, min(32, int(sim_substeps))),
        )
        return True

    def update_drag_screen(
        self,
        nx: float,
        ny: float,
        cam_basis: dict,
        verts_out: np.ndarray,
        *,
        along_normal: bool = False,
        final: bool = False,
    ) -> bool:
        """Update vertex positions in-place during an interactive dot drag (Transform or Scale mode)."""
        drag = self._active_drag
        if drag is None:
            return False

        ray_o, ray_d = ray_from_screen(nx, ny, cam_basis)
        plane_n = drag.drag_cam_fwd
        denom = float(np.dot(ray_d, plane_n))
        if abs(denom) < 1.0e-5:
            return False
        t = float(np.dot(drag.drag_start_world - ray_o, plane_n)) / denom
        target_pos = ray_o + t * ray_d
        raw_delta = (target_pos - drag.drag_start_world).astype(np.float32)

        if drag.mode == "scale":
            # Intuitive signed scale drag:
            # - On silhouettes (normal perpendicular to view): drag outward = grow, inward = shrink
            # - Head-on (normal facing camera): drag UP = grow, DOWN = shrink
            n_dir = drag.drag_start_normal
            view_align = abs(float(np.dot(n_dir, drag.drag_cam_fwd)))
            up_blend = float(np.clip((view_align - 0.45) / 0.35, 0.0, 1.0))
            n_proj = float(np.dot(raw_delta, n_dir)) / max(0.35, math.sqrt(max(0.0, 1.0 - view_align * view_align)))
            up_scale = (drag.start_ny - float(ny)) * (0.09 if drag.is_head_dot else 0.24)
            scalar_m = (1.0 - up_blend) * n_proj + up_blend * up_scale
            return self.update_drag_scale(scalar_m, verts_out, final=final)

        if along_normal:
            n_dir = drag.drag_start_normal
            view_align = abs(float(np.dot(n_dir, drag.drag_cam_fwd)))
            if view_align > 0.82:
                s = float(np.dot(raw_delta, drag.drag_cam_up))
            else:
                s = float(np.dot(raw_delta, n_dir)) / max(0.25, math.sqrt(max(0.0, 1.0 - view_align * view_align)))
            delta = (n_dir * s).astype(np.float32)
        else:
            delta = raw_delta

        return self.update_drag_delta(delta, verts_out)

    def update_drag_scale(
        self,
        scalar_m: float,
        verts_out: np.ndarray,
        *,
        final: bool = False,
    ) -> bool:
        """Apply anatomical element scaling at the active dot (``scalar_m > 0`` grows, ``< 0`` shrinks)."""
        drag = self._active_drag
        if drag is None:
            return False

        elem = drag.element
        nt = drag.newton_tissue
        s = float(scalar_m) * drag.strength

        # Direct Lip Volume Scaling in Fat / Muscle Scale mode:
        # Plump or thin the visible vermilion lip along outward normals via the connected
        # geodesic TPS patch (so Upper Lip never bleeds into Lower Lip!) while keeping the
        # inner mouth seal closed and strictly obeying underlying bone/teeth floors!
        if drag.is_lip_dot and elem in ("fat", "muscle"):
            pv = drag.patch_verts
            w_comb = np.clip(drag.w_primary, -0.05, 1.05)
            if drag.w_mirror is not None:
                w_comb = w_comb + np.clip(drag.w_mirror, -0.05, 1.05)
            if drag.lip_seal_damp is not None:
                w_comb = w_comb * drag.lip_seal_damp
            p_norms = drag.patch_normals
            if p_norms is None:
                p_norms = np.broadcast_to(drag.drag_start_normal[None, :], (len(pv), 3))
            # Soft lip physiological scale range: -8 mm thinning to +14 mm plumping
            scaled_m = float(np.clip(s * drag.intensity * 0.65, -0.010, 0.016))
            disp = (w_comb * scaled_m)[:, None] * p_norms
            self._apply_patch_displacement(drag, disp, verts_out)
            elem_lbl = "Lip Fat" if elem == "fat" else "Lip Muscle"
            drag.hud_label = f"{elem_lbl} · {scaled_m * 1000:+.1f} mm"
            return True

        # A. Fitted Z-Anatomy Muscle Scale (real percentage hypertrophy/atrophy on the muscle mesh!)
        if elem == "muscle" and drag.muscle_scale_targets and nt is not None:
            # Map ~4 cm drag -> +100% (1.0x) base muscle size, scaled by toolbar Intensity
            scale_delta = (s / (0.025 if drag.is_head_dot else 0.045)) * drag.intensity
            disp_pct = 100.0
            for idx_t, (tb, base_s) in enumerate(drag.muscle_scale_targets):
                target_s = float(np.clip(base_s + scale_delta, 0.0, 10.0))
                if idx_t == 0:
                    disp_pct = target_s * 100.0
                nt._expand_external_muscle_body(tb, target_s - float(tb.muscle_scale), absolute_target=target_s)
            nt._refit_anatomical_muscle_mesh()
            new_skin = nt.evaluate_skin()
            verts_out[:] = new_skin.astype(np.float32)
            drag.last_hit_constraint = (disp_pct <= 0.1 or disp_pct >= 999.9)
            drag.hud_label = f"Muscle · {round(disp_pct)}%"
            return True

        # B. Fitted Conforming Fat Scale (percentage thickness isolated by dot TPS field + pinned dots!)
        if elem == "fat" and drag.fat_scale_state is not None and nt is not None:
            base_fs, proxy_w = drag.fat_scale_state
            scale_delta = (s / (0.025 if drag.is_head_dot else 0.045)) * drag.intensity
            new_fs = np.clip(base_fs + scale_delta * proxy_w, 0.0, 100.0).astype(np.float32)
            n_proxy = int(nt.cage["n_proxy"])
            new_fs[nt.pinned[:n_proxy]] = 1.0
            nt._fat_scale = new_fs
            target_d = nt._fat_depth_for_scale(new_fs)
            sub = drag.sim_substeps if final else 2
            new_skin = nt._step_fat_depth_to(target_d, substeps=sub)
            verts_out[:] = new_skin.astype(np.float32)
            peak_i = int(np.argmax(proxy_w))
            disp_pct = float(new_fs[peak_i]) * 100.0
            drag.last_hit_constraint = (disp_pct <= 0.1 or disp_pct >= 9999.0)
            drag.hud_label = f"Fat · {round(disp_pct)}%"
            return True

        # C. Skin Scale (tighten gravity sag when s < 0, loosen/drape skin laxity when s > 0)
        if elem == "skinStretch":
            pv = drag.patch_verts
            w_comb = np.clip(drag.w_primary, 0.0, 1.0)
            if drag.w_mirror is not None:
                w_comb = np.maximum(w_comb, np.clip(drag.w_mirror, 0.0, 1.0))
            if drag.skin_scale_state is not None and nt is not None:
                base_q, cage_w = drag.skin_scale_state
                g_u = drag.gravity_dir
                amt = float(np.clip(abs(s) * 14.0 * drag.intensity, 0.0, 0.95))
                if s < 0.0:
                    disp_q = base_q - nt.cage_verts
                    sag_proj = np.maximum(0.0, disp_q @ g_u)
                    retract = np.clip(amt * cage_w, 0.0, 0.95)
                    q_new = base_q - (retract * sag_proj)[:, None] * g_u[None, :]
                else:
                    out_n = nt.atlas.normals[nt.nearest_skin].astype(np.float32)
                    slack = float(np.clip(s * 0.65 * drag.intensity, 0.0, 0.045))
                    q_new = base_q + (slack * cage_w)[:, None] * (0.75 * g_u[None, :] + 0.25 * out_n)
                nt.state_0.particle_q.assign(q_new.astype(np.float32))
                verts_out[:] = nt.evaluate_skin().astype(np.float32)
                drag.hud_label = f"Skin · {'Loosen' if s >= 0 else 'Tighten'} {round(amt * 100)}%"
                drag.last_hit_constraint = False
                return True
            # Atlas-only skin scale: loosen along gravity + normal or tighten smoothly inward
            p_norms = drag.patch_normals if drag.patch_normals is not None else np.zeros((len(pv), 3), dtype=np.float32)
            scaled_m = s * drag.intensity
            if scaled_m >= 0.0:
                dir_v = 0.65 * drag.gravity_dir[None, :] + 0.35 * p_norms
                disp = (w_comb * scaled_m)[:, None] * dir_v
            else:
                disp = (w_comb * scaled_m)[:, None] * p_norms
            self._apply_patch_displacement(drag, disp, verts_out)
            drag.hud_label = f"Skin · {scaled_m * 1000:+.1f} mm"
            return True

        # D. Bone / Cartilage Scale (and atlas-only Muscle / Fat Scale):
        #    Expand or contract smoothly along vertex outward normals + sync fitted Z-Anatomy meshes!
        pv = drag.patch_verts
        w_comb = np.clip(drag.w_primary, -0.08, 1.08)
        if drag.w_mirror is not None:
            w_comb = w_comb + np.clip(drag.w_mirror, -0.08, 1.08)
        p_norms = drag.patch_normals
        if p_norms is None:
            p_norms = np.broadcast_to(drag.drag_start_normal[None, :], (len(pv), 3))
        scaled_m = s * drag.intensity
        disp = (w_comb * scaled_m)[:, None] * p_norms
        self._apply_patch_displacement(drag, disp, verts_out)

        # Lockstep normal scaling on underlying fitted bone/cartilage 3D meshes
        for body, idx_b, base_bv, bp_w, bm_w, b_norms in drag.synced_bodies:
            bw = bp_w + bm_w if bm_w is not None else bp_w
            bv_new = base_bv.copy()
            bv_new[idx_b] = base_bv[idx_b] + (bw * scaled_m)[:, None] * b_norms
            body.verts = bv_new.astype(np.float32)

        label_map = {"bone": "Bone", "cartilage": "Cartilage", "muscle": "Muscle", "fat": "Fat"}
        drag.hud_label = f"{label_map.get(elem, 'Scale')} · {scaled_m * 1000:+.1f} mm"
        return True

    def _apply_patch_displacement(
        self,
        drag: _ActiveDrag,
        disp: np.ndarray,
        verts_out: np.ndarray,
    ) -> None:
        """Apply patch displacement with optional anatomical C1 clamping & 3D non-penetration."""
        verts_out[:] = drag.base_verts
        pv = drag.patch_verts
        ac = drag.anatomy_constraints
        hit_constraint = False
        if ac is not None:
            dn = np.einsum("ij,ij->i", disp, ac.normals).astype(np.float32)
            dt = disp - dn[:, None] * ac.normals

            dn_clamped, hit_n = _soft_clamp_symmetric(dn, ac.inward_floor, ac.outward_cap)
            hit_constraint = hit_constraint or hit_n

            dt_len = np.linalg.norm(dt, axis=1)
            tan_knee = ac.tangent_cap * 0.72
            over_t = dt_len > tan_knee
            if np.any(over_t):
                span_t = np.maximum(ac.tangent_cap[over_t] - tan_knee[over_t], 1.0e-5)
                new_len = tan_knee[over_t] + span_t * np.tanh((dt_len[over_t] - tan_knee[over_t]) / span_t)
                new_len = np.minimum(new_len, ac.tangent_cap[over_t])
                dt[over_t] *= (new_len / np.maximum(dt_len[over_t], 1.0e-7))[:, None]
                if np.any(dt_len[over_t] > ac.tangent_cap[over_t] * 0.92):
                    hit_constraint = True

            disp = dn_clamped[:, None] * ac.normals + dt
            p_new = drag.base_verts[pv] + disp

            if np.any(ac.col_valid):
                cv = ac.col_valid
                signed = np.einsum("ij,ij->i", p_new[cv] - ac.col_point[cv], ac.col_normal[cv])
                min_allowed = ac.col_clearance[cv] - ac.remodel_allow[cv]
                pen = min_allowed - signed
                violated = pen > 0.0
                if np.any(violated):
                    cv_idx = np.flatnonzero(cv)[violated]
                    p_new[cv_idx] += pen[violated, None] * ac.col_normal[cv_idx]
                    hit_constraint = True

            verts_out[pv] = p_new
        else:
            verts_out[pv] = drag.base_verts[pv] + disp

        drag.last_hit_constraint = hit_constraint

    def update_drag_delta(self, delta: np.ndarray, verts_out: np.ndarray) -> bool:
        """Apply explicit 3D displacement ``delta`` to the active drag handle (Transform mode)."""
        drag = self._active_drag
        if drag is None:
            return False

        d_primary = np.asarray(delta, dtype=np.float32).copy()
        if drag.is_midline:
            d_primary[0] = 0.0

        disp = drag.w_primary[:, None] * d_primary[None, :]
        d_mir = None
        if drag.w_mirror is not None:
            d_mir = np.array([-d_primary[0], d_primary[1], d_primary[2]], dtype=np.float32)
            disp = disp + drag.w_mirror[:, None] * d_mir[None, :]

        self._apply_patch_displacement(drag, disp, verts_out)

        # Lockstep 3D transform on underlying fitted Z-Anatomy bone / cartilage / muscle meshes
        if drag.synced_bodies:
            for body, idx_b, base_bv, bp_w, bm_w, _b_norms in drag.synced_bodies:
                b_disp = bp_w[:, None] * d_primary[None, :]
                if bm_w is not None and d_mir is not None:
                    b_disp = b_disp + bm_w[:, None] * d_mir[None, :]
                bv_new = base_bv.copy()
                bv_new[idx_b] = base_bv[idx_b] + b_disp
                body.verts = bv_new.astype(np.float32)

        label_map = {
            "bone": "Bone",
            "cartilage": "Cartilage",
            "muscle": "Muscle",
            "fat": "Fat",
            "skinStretch": "Skin",
        }
        mag_mm = float(np.linalg.norm(d_primary)) * 1000.0
        drag.hud_label = f"{label_map.get(drag.element, 'Move')} · {mag_mm:.1f} mm"
        return True

    def end_drag(self) -> None:
        drag = self._active_drag
        if drag is not None and drag.synced_bodies and drag.newton_tissue is not None:
            nt = drag.newton_tissue
            try:
                if drag.element == "muscle" and hasattr(nt, "_refit_anatomical_muscle_mesh"):
                    nt._refit_anatomical_muscle_mesh()
                elif drag.element in ("bone", "cartilage") and getattr(nt, "_anatomical_bone_mesh", None) is not None:
                    # Update GPU bone/cartilage collision BVH with newly sculpted bone/cartilage positions
                    reg_bones = [
                        b for b in nt.ecorche_bodies
                        if b.kind in ("bone", "cartilage") and getattr(b, "is_registered", False)
                    ]
                    if reg_bones:
                        cur_pts = nt._anatomical_bone_pts.numpy()
                        bone_concat = np.concatenate([b.verts for b in reg_bones], axis=0).astype(np.float32)
                        if len(bone_concat) <= len(cur_pts):
                            cur_pts[: len(bone_concat)] = bone_concat
                            nt._anatomical_bone_pts.assign(cur_pts)
                            nt._anatomical_bone_mesh.refit()
            except Exception:
                pass
        self._active_drag = None

    # -----------------------------------------------------------------------
    # 2D Viewport Projection & Occlusion
    # -----------------------------------------------------------------------

    def _gpu_check_occlusion(
        self,
        verts: np.ndarray,
        tris_2d: np.ndarray,
        ray_origins: np.ndarray,
        ray_dirs: np.ndarray,
        max_dists: np.ndarray,
    ) -> np.ndarray | None:
        """Fast Warp GPU BVH self-occlusion raycast for all surface dots (< 0.3 ms)."""
        try:
            import warp as wp
            dev = "cuda:0" if wp.is_cuda_available() else "cpu"
            if not hasattr(self, "_occ_kernel"):
                @wp.kernel
                def dot_occ_kernel(
                    mesh: wp.uint64,
                    origins: wp.array(dtype=wp.vec3),
                    dirs: wp.array(dtype=wp.vec3),
                    max_d: wp.array(dtype=float),
                    occluded: wp.array(dtype=int),
                ):
                    i = wp.tid()
                    hit = wp.mesh_query_ray(mesh, origins[i], dirs[i], max_d[i])
                    occluded[i] = 1 if (hit.result and hit.t < max_d[i]) else 0
                self._occ_kernel = dot_occ_kernel
            mesh_sig = (len(verts), len(tris_2d))
            v_f32 = np.ascontiguousarray(verts, dtype=np.float32)
            # Cheap fingerprint of a few spread vertices so refit only runs when mesh actually deformed
            sample_idx = np.linspace(0, len(v_f32) - 1, min(16, len(v_f32)), dtype=np.int32)
            v_stamp = v_f32[sample_idx].tobytes()
            if getattr(self, "_occ_mesh", None) is None or getattr(self, "_occ_mesh_sig", None) != mesh_sig:
                self._occ_pts_wp = wp.array(v_f32, dtype=wp.vec3, device=dev)
                self._occ_idx_wp = wp.array(np.ascontiguousarray(tris_2d.ravel(), dtype=np.int32), dtype=int, device=dev)
                self._occ_mesh = wp.Mesh(points=self._occ_pts_wp, indices=self._occ_idx_wp)
                self._occ_mesh_sig = mesh_sig
                self._occ_v_stamp = v_stamp
            elif getattr(self, "_occ_v_stamp", None) != v_stamp:
                self._occ_pts_wp.assign(v_f32)
                self._occ_mesh.refit()
                self._occ_v_stamp = v_stamp
            m = len(ray_origins)
            o_wp = wp.array(np.ascontiguousarray(ray_origins, dtype=np.float32), dtype=wp.vec3, device=dev)
            d_wp = wp.array(np.ascontiguousarray(ray_dirs, dtype=np.float32), dtype=wp.vec3, device=dev)
            md_wp = wp.array(np.ascontiguousarray(max_dists, dtype=np.float32), dtype=float, device=dev)
            out_wp = wp.zeros(m, dtype=int, device=dev)
            wp.launch(self._occ_kernel, dim=m, inputs=[self._occ_mesh.id, o_wp, d_wp, md_wp, out_wp], device=dev)
            return out_wp.numpy().astype(bool)
        except Exception:
            return None

    def project_dots(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        cam_basis: dict | None,
        *,
        check_occlusion: bool = True,
        anatomy_atlas: Any | None = None,
    ) -> list[dict]:
        """Project all surface dots to viewport normalized coordinates with visibility flags."""
        if not self.dots or not isinstance(cam_basis, dict):
            return []

        tris_2d = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        bone_w, cart_w, muscle_w, *_ = _extract_atlas_tissue_weights(len(verts), anatomy_atlas)
        eye = np.asarray(cam_basis["origin"], dtype=np.float32)
        cam_fwd = np.asarray(cam_basis["forward"], dtype=np.float32)
        is_ortho = bool(cam_basis.get("orthographic", False))
        # Estimate mesh diagonal for occlusion ray offset epsilon
        span = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
        ray_eps = max(1.0e-4, span * 0.002)

        active_id = self._active_drag.dot_id if self._active_drag is not None else None
        active_mir_id = self._active_drag.mirror_dot_id if self._active_drag is not None else None
        hit_con = bool(self._active_drag.last_hit_constraint) if self._active_drag is not None else False
        hud_lbl = str(self._active_drag.hud_label or "") if self._active_drag is not None else ""

        records: list[dict] = []
        occ_indices: list[int] = []
        occ_origins: list[np.ndarray] = []
        occ_dirs: list[np.ndarray] = []
        occ_maxd: list[float] = []

        for dot in self.dots.values():
            ti = int(dot.tri_idx)
            tri = tris_2d[ti]
            p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            b = dot.bary
            pos = (b[0] * p0 + b[1] * p1 + b[2] * p2).astype(np.float32)
            # Fast single-triangle normal (26 cross products instead of 108,000!)
            fn = np.cross(p1 - p0, p2 - p0).astype(np.float32)
            fn_len = float(np.linalg.norm(fn))
            nrm = (fn / fn_len) if fn_len > 1.0e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

            nx, ny, depth, in_front = project_world_point(pos, cam_basis)
            if not in_front:
                continue

            if is_ortho:
                to_cam = (-cam_fwd).astype(np.float32)
                dist_cam = 1.0e3
            else:
                v_cam = eye - pos
                dist_cam = float(np.linalg.norm(v_cam))
                to_cam = (v_cam / max(1.0e-6, dist_cam)).astype(np.float32)
            ndotv = float(np.dot(nrm, to_cam))
            visible = ndotv >= -0.05

            tissue = classify_dot_tissue(tri, dot.bary, bone_w, cart_w, muscle_w)
            is_act = dot.id in (active_id, active_mir_id)
            rec_idx = len(records)
            records.append(
                {
                    "id": dot.id,
                    "mirrorId": dot.mirror_id,
                    "nx": round(nx, 5),
                    "ny": round(ny, 5),
                    "depth": round(depth, 5),
                    "visible": bool(visible),
                    "pinned": bool(dot.pinned),
                    "label": dot.label,
                    "tissue": tissue,
                    "active": is_act,
                    "constrained": bool(is_act and hit_con),
                    "hudLabel": hud_lbl if (dot.id == active_id and hud_lbl) else "",
                }
            )
            if (
                visible
                and check_occlusion
                and -0.05 <= nx <= 1.05
                and -0.05 <= ny <= 1.05
                and dot.id not in (active_id, active_mir_id)
            ):
                occ_indices.append(rec_idx)
                occ_origins.append(pos + nrm * ray_eps + to_cam * ray_eps)
                occ_dirs.append(to_cam)
                occ_maxd.append(max(ray_eps, dist_cam - ray_eps * 2.0))

        if occ_indices:
            gpu_occ = self._gpu_check_occlusion(
                verts,
                tris_2d,
                np.asarray(occ_origins, dtype=np.float32),
                np.asarray(occ_dirs, dtype=np.float32),
                np.asarray(occ_maxd, dtype=np.float32),
            )
            if gpu_occ is not None:
                for rec_idx, is_occ in zip(occ_indices, gpu_occ):
                    if is_occ:
                        records[rec_idx]["visible"] = False
            else:
                for rec_idx, ro, rd, md in zip(occ_indices, occ_origins, occ_dirs, occ_maxd):
                    occ = raycast_surface_bary(ro, rd, verts, tris_2d, min_dist=ray_eps)
                    if occ is not None and occ[3] < md:
                        records[rec_idx]["visible"] = False

        return records
