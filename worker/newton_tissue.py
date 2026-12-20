"""Coarse volumetric tetrahedral cage + NVIDIA Newton VBD soft-tissue solver.

Implements a Ziva-inspired 3-layer tissue architecture for MetaHuman sculpting:
  1. Rigid inner bone boundary (rig-derived from skin + anatomical depth, or a
     swappable canonical skull/skeleton mesh).
  2. Coarse uniform 3D tetrahedral cage (alternating 5-tet-per-voxel lattice)
     solved globally on GPU with NVIDIA Newton SolverVBD (Neo-Hookean volume +
     deviatoric elasticity + coupled outer epidermis surface tension + gravity).
  3. High-resolution MetaHuman skin mesh embedded inside the coarse tet cage
     via exact barycentric coordinates for smooth, artifact-free deformation.
"""
from __future__ import annotations

import os
import sys
import numpy as np


def _ensure_newton_importable():
    """Ensure shared Sublayer Python packages (I:/AI/Sublayer/packages/py312) are on sys.path."""
    try:
        import newton  # noqa: F401
        return True
    except ImportError:
        for candidate in (
            r"I:\AI\Sublayer\packages\py312",
            r"I:\AI\Sublayer\packages",
        ):
            if os.path.isdir(candidate) and candidate not in sys.path:
                sys.path.insert(0, candidate)
        try:
            import newton  # noqa: F401
            return True
        except ImportError:
            return False


def find_open_boundary_vertices(tris: np.ndarray, n_verts: int) -> np.ndarray:
    """Return a boolean mask of vertices lying on open mesh boundary edges (edges with 1 incident triangle)."""
    mask = np.zeros(n_verts, dtype=bool)
    if tris is None or len(tris) == 0 or n_verts <= 0:
        return mask
    t = np.asarray(tris, dtype=np.int32)
    if t.ndim == 1:
        if len(t) < 3 or (len(t) % 3) != 0:
            return mask
        t = t.reshape(-1, 3)
    if t.ndim != 2 or t.shape[1] != 3:
        return mask
    e01 = np.sort(t[:, [0, 1]], axis=1)
    e12 = np.sort(t[:, [1, 2]], axis=1)
    e20 = np.sort(t[:, [2, 0]], axis=1)
    edges = np.concatenate((e01, e12, e20), axis=0)
    # Encode undirected edge (a, b) as 64-bit key for fast vectorized counting
    keys = edges[:, 0].astype(np.int64) * np.int64(n_verts) + edges[:, 1].astype(np.int64)
    uniq, idx, counts = np.unique(keys, return_index=True, return_counts=True)
    open_edges = edges[idx[counts == 1]]
    if len(open_edges) > 0:
        mask[open_edges[:, 0]] = True
        mask[open_edges[:, 1]] = True
    return mask


def _build_skin_adjacency(tris: np.ndarray | None, n_verts: int, rest: np.ndarray):
    """Build CSR vertex-neighbor edge arrays and rest edge lengths from triangle indices."""
    if tris is None or len(tris) == 0 or n_verts <= 0:
        return None
    t = np.asarray(tris, dtype=np.int32)
    if t.ndim == 1:
        if len(t) < 3 or (len(t) % 3) != 0:
            return None
        t = t.reshape(-1, 3)
    if t.ndim != 2 or t.shape[1] != 3:
        return None
    e01 = np.sort(t[:, [0, 1]], axis=1)
    e12 = np.sort(t[:, [1, 2]], axis=1)
    e20 = np.sort(t[:, [2, 0]], axis=1)
    undir = np.concatenate((e01, e12, e20), axis=0)
    keys = undir[:, 0].astype(np.int64) * np.int64(n_verts) + undir[:, 1].astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    undir = undir[uniq_idx]
    a = np.concatenate((undir[:, 0], undir[:, 1]))
    b = np.concatenate((undir[:, 1], undir[:, 0]))
    order = np.argsort(a, kind="mergesort")
    a = a[order].astype(np.int32)
    b = b[order].astype(np.int32)
    counts = np.bincount(a, minlength=n_verts).astype(np.int32)
    offsets = np.zeros(n_verts + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    rest_len = np.linalg.norm(rest[b] - rest[a], axis=1).astype(np.float32)
    return offsets, b, np.maximum(rest_len, 1e-6)


_WARP_KERNELS_CACHE = None


def _get_tissue_warp_kernels(wp):
    """Lazily define and cache GPU Warp kernels for bone SDF, ligaments, sliding skin, and wrinkles."""
    global _WARP_KERNELS_CACHE
    if _WARP_KERNELS_CACHE is not None:
        return _WARP_KERNELS_CACHE

    @wp.func
    def _ellipsoid_sdf(p: wp.vec3, ctr: wp.vec3, inv_r: wp.vec3) -> float:
        q = wp.vec3((p[0] - ctr[0]) * inv_r[0], (p[1] - ctr[1]) * inv_r[1], (p[2] - ctr[2]) * inv_r[2])
        k0 = wp.length(q)
        if k0 < 1e-6:
            return -1.0 / wp.max(inv_r[0], wp.max(inv_r[1], inv_r[2]))
        q2 = wp.vec3(q[0] * inv_r[0], q[1] * inv_r[1], q[2] * inv_r[2])
        k1 = wp.length(q2)
        return k0 * (k0 - 1.0) / wp.max(k1, 1e-6)

    @wp.func
    def _skull_sdf_and_normal(
        p: wp.vec3,
        skull_ctrs: wp.array(dtype=wp.vec3),
        skull_inv_r: wp.array(dtype=wp.vec3),
        n_prims: int,
    ) -> wp.vec4:
        # Smooth union (minimum) of fitted anatomical skull ellipsoids:
        # cranium, nasal bone, L/R zygomatic arches, mandible/chin, cervical core.
        best_sd = float(1e6)
        best_idx = int(-1)
        for k in range(n_prims):
            sd_k = _ellipsoid_sdf(p, skull_ctrs[k], skull_inv_r[k])
            if sd_k < best_sd:
                best_sd = sd_k
                best_idx = k
        if best_idx < 0:
            return wp.vec4(0.0, 1.0, 0.0, 1.0)
        ctr = skull_ctrs[best_idx]
        ir = skull_inv_r[best_idx]
        g = wp.vec3(
            (p[0] - ctr[0]) * ir[0] * ir[0],
            (p[1] - ctr[1]) * ir[1] * ir[1],
            (p[2] - ctr[2]) * ir[2] * ir[2],
        )
        gl = wp.length(g)
        if gl > 1e-6:
            n = g / gl
        else:
            n = wp.vec3(0.0, 0.0, 1.0)
        return wp.vec4(n[0], n[1], n[2], best_sd)

    @wp.kernel
    def bone_sdf_and_ligament_tether_kernel(
        q: wp.array(dtype=wp.vec3),
        q_rest: wp.array(dtype=wp.vec3),
        pinned: wp.array(dtype=wp.int32),
        ligament_w: wp.array(dtype=wp.float32),
        bone_p: wp.array(dtype=wp.vec3),
        bone_n: wp.array(dtype=wp.vec3),
        skull_ctrs: wp.array(dtype=wp.vec3),
        skull_inv_r: wp.array(dtype=wp.vec3),
        n_skull: int,
        g_dir: wp.vec3,
        max_sag: float,
    ):
        i = wp.tid()
        if pinned[i] != 0:
            q[i] = q_rest[i]
            return
        pos = q[i]
        rest_pos = q_rest[i]
        # 1. Graded elastic retaining-ligament tether (smooth fascia anchoring)
        lw = ligament_w[i]
        if lw > 0.01:
            k_lig = wp.min(lw * lw * 0.22, 0.35)
            pos = pos + (rest_pos - pos) * k_lig
        # 2. Smooth inner bone plane + fitted anatomical skull/nasal-bone/mandible SDF collider
        bn = bone_n[i]
        sd = wp.dot(pos - bone_p[i], bn)
        if sd < 0.0:
            pos = pos - bn * sd
        if n_skull > 0:
            res = _skull_sdf_and_normal(pos, skull_ctrs, skull_inv_r, n_skull)
            if res[3] < 0.0:
                sn = wp.vec3(res[0], res[1], res[2])
                pos = pos - sn * res[3]
        # 3. Bound downward gravity sag along gravity axis only (preserves outward volume)
        disp = pos - rest_pos
        sag = wp.dot(disp, g_dir)
        if sag > max_sag:
            pos = pos - g_dir * (sag - max_sag)
        q[i] = pos

    @wp.kernel
    def coupled_skin_shell_step_kernel(
        q_in: wp.array(dtype=wp.vec3),
        q_out: wp.array(dtype=wp.vec3),
        x_target: wp.array(dtype=wp.vec3),
        n_target: wp.array(dtype=wp.vec3),
        bone_p: wp.array(dtype=wp.vec3),
        bone_n: wp.array(dtype=wp.vec3),
        bone_mesh_id: wp.uint64,
        ligament_w: wp.array(dtype=wp.float32),
        skin_pinned: wp.array(dtype=wp.int32),
        adj_off: wp.array(dtype=wp.int32),
        adj_nbr: wp.array(dtype=wp.int32),
        adj_rest_len: wp.array(dtype=wp.float32),
        stretch_stiffness: float,
    ):
        i = wp.tid()
        if skin_pinned[i] != 0:
            q_out[i] = x_target[i]
            return
        xi = q_in[i]
        start = adj_off[i]
        end = adj_off[i + 1]
        deg = end - start
        if deg <= 0:
            q_out[i] = x_target[i]
            return

        # In-plane stretch conservation + membrane bending fairing
        acc_stretch = wp.vec3(0.0, 0.0, 0.0)
        acc_avg = wp.vec3(0.0, 0.0, 0.0)
        for e in range(start, end):
            j = adj_nbr[e]
            xj = q_in[j]
            acc_avg = acc_avg + xj
            d = xi - xj
            dist = wp.length(d)
            l0 = adj_rest_len[e]
            if dist > 1e-6:
                acc_stretch = acc_stretch + (xj + d * (l0 / dist))
            else:
                acc_stretch = acc_stretch + xi
        inv_deg = 1.0 / float(deg)
        p_stretch = acc_stretch * inv_deg
        p_avg = acc_avg * inv_deg

        # Blend rest-length preservation with smooth epidermis membrane fairing
        w_s = wp.clamp(stretch_stiffness, 0.08, 0.55)
        w_b = 0.22
        x_prop = xi + (p_stretch - xi) * w_s + (p_avg - xi) * w_b

        # One-sided coupled wrapping contact over deformed volumetric tissue:
        #   - Inward (dn < 0): firm push-out so skin never penetrates fat/muscle
        #   - Outward (dn >= 0): soft wrap so taut epidermis bridges smoothly over
        #     valleys and drapes organically over fat pads & muscles
        xt = x_target[i]
        nt = n_target[i]
        dx = x_prop - xt
        dn = wp.dot(dx, nt)
        dt = dx - nt * dn
        lw = ligament_w[i]
        t_keep = 1.0 - wp.clamp(0.14 + 0.78 * lw, 0.14, 0.96)
        dn_keep = wp.where(dn < 0.0, dn * 0.08, dn * 0.72)
        x_new = xt + nt * dn_keep + dt * t_keep

        # Smooth per-vertex inner bone clearance guard (never teleports across concave
        # nose/eyelid folds where inward-offset meshes self-intersect).
        bn = bone_n[i]
        sd_b = wp.dot(x_new - bone_p[i], bn)
        if sd_b < 0.0005:
            x_new = x_new + bn * (0.0005 - sd_b)
        q_out[i] = x_new

    @wp.kernel
    def skin_self_collision_kernel(
        grid: wp.uint64,
        q_in: wp.array(dtype=wp.vec3),
        q_out: wp.array(dtype=wp.vec3),
        q_rest: wp.array(dtype=wp.vec3),
        skin_pinned: wp.array(dtype=wp.int32),
        contact_radius: float,
    ):
        i = wp.tid()
        xi = q_in[i]
        if skin_pinned[i] != 0:
            q_out[i] = xi
            return
        ri = q_rest[i]
        min_rest_sep = contact_radius * 2.2
        query = wp.hash_grid_query(grid, xi, contact_radius)
        push = wp.vec3(0.0, 0.0, 0.0)
        hits = int(0)
        j = int(0)
        while wp.hash_grid_query_next(query, j):
            if j == i:
                continue
            # Ignore topologically nearby rest-pose neighbors
            if wp.length(ri - q_rest[j]) < min_rest_sep:
                continue
            d = xi - q_in[j]
            dist = wp.length(d)
            if dist < contact_radius and dist > 1e-6:
                push = push + (d / dist) * (contact_radius - dist)
                hits = hits + 1
        if hits > 0:
            avg_push = (push / float(hits)) * 0.45
            plen = wp.length(avg_push)
            max_p = contact_radius * 0.45
            if plen > max_p:
                avg_push = avg_push * (max_p / plen)
            q_out[i] = xi + avg_push
        else:
            q_out[i] = xi

    @wp.kernel
    def skin_wrinkle_strain_kernel(
        q_in: wp.array(dtype=wp.vec3),
        q_out: wp.array(dtype=wp.vec3),
        n_target: wp.array(dtype=wp.vec3),
        ligament_w: wp.array(dtype=wp.float32),
        skin_pinned: wp.array(dtype=wp.int32),
        adj_off: wp.array(dtype=wp.int32),
        adj_nbr: wp.array(dtype=wp.int32),
        adj_rest_len: wp.array(dtype=wp.float32),
        out_strain: wp.array(dtype=wp.float32),
        crease_scale: float,
    ):
        i = wp.tid()
        start = adj_off[i]
        end = adj_off[i + 1]
        deg = end - start
        xi = q_in[i]
        if deg <= 0 or skin_pinned[i] != 0:
            out_strain[i] = 0.0
            q_out[i] = xi
            return
        comp_sum = float(0.0)
        avg_nbr = wp.vec3(0.0, 0.0, 0.0)
        for e in range(start, end):
            j = adj_nbr[e]
            xj = q_in[j]
            avg_nbr = avg_nbr + xj
            l_cur = wp.length(xi - xj)
            l0 = adj_rest_len[e]
            c = wp.max(0.0, 1.0 - l_cur / wp.max(l0, 1e-6))
            comp_sum = comp_sum + c
        inv_deg = 1.0 / float(deg)
        strain = wp.clamp(comp_sum * inv_deg, 0.0, 1.0)
        out_strain[i] = strain
        # Preserve smooth high-res epidermis without poking individual vertices inward
        q_out[i] = xi

    @wp.kernel
    def bary_embed_skin_kernel(
        cage_q: wp.array(dtype=wp.vec3),
        skin_tet_v: wp.array(dtype=wp.vec4i),
        skin_bary: wp.array(dtype=wp.vec4),
        out_x: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        tv = skin_tet_v[i]
        b = skin_bary[i]
        out_x[i] = (
            cage_q[tv[0]] * b[0]
            + cage_q[tv[1]] * b[1]
            + cage_q[tv[2]] * b[2]
            + cage_q[tv[3]] * b[3]
        )

    @wp.kernel
    def skin_seam_smooth_kernel(
        x_in: wp.array(dtype=wp.vec3),
        x_out: wp.array(dtype=wp.vec3),
        x_rest: wp.array(dtype=wp.vec3),
        seam_mask: wp.array(dtype=wp.int32),
        skin_pinned: wp.array(dtype=wp.int32),
        adj_off: wp.array(dtype=wp.int32),
        adj_nbr: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        if skin_pinned[i] != 0:
            x_out[i] = x_rest[i]
            return
        xi = x_in[i]
        if seam_mask[i] == 0:
            x_out[i] = xi
            return
        start = adj_off[i]
        end = adj_off[i + 1]
        deg = end - start
        if deg <= 0:
            x_out[i] = xi
            return
        ri = x_rest[i]
        di = xi - ri
        acc = wp.vec3(0.0, 0.0, 0.0)
        for e in range(start, end):
            j = adj_nbr[e]
            if skin_pinned[j] == 0:
                acc = acc + (x_in[j] - x_rest[j])
        avg_d = acc / float(deg)
        x_out[i] = ri + di * 0.35 + avg_d * 0.65

    _WARP_KERNELS_CACHE = (
        bone_sdf_and_ligament_tether_kernel,
        coupled_skin_shell_step_kernel,
        skin_self_collision_kernel,
        skin_wrinkle_strain_kernel,
        bary_embed_skin_kernel,
        skin_seam_smooth_kernel,
    )
    return _WARP_KERNELS_CACHE


def _fit_anatomical_skull_primitives(atlas):
    """Fit analytical anatomical skull bone ellipsoids (cranium, nasal bone,
    L/R zygomatic arches, mandible/chin, cervical core) from FaceAtlas landmarks.
    Returns (centers, inv_radii) as float32 (K, 3) arrays for zero-self-intersection GPU SDF.
    """
    pts = np.asarray(atlas.rest, dtype=np.float32)
    nrms = np.asarray(atlas.normals, dtype=np.float32)
    depth = np.maximum(np.asarray(atlas.depth, dtype=np.float32), 0.004)
    extent = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    if extent > 0.6 or len(pts) < 16:
        return np.zeros((1, 3), dtype=np.float32), np.ones((1, 3), dtype=np.float32), 0

    inner = pts - nrms * depth[:, None]
    ctrs = []
    inv_rs = []

    def _add_ellipsoid(mask, inset_scale=0.88):
        if mask is None or int(np.sum(mask)) < 4:
            return
        sub = inner[mask]
        c = sub.mean(axis=0)
        r = np.maximum(np.percentile(np.abs(sub - c[None, :]), 85, axis=0) * inset_scale, 0.006)
        ctrs.append(c.astype(np.float32))
        inv_rs.append((1.0 / r).astype(np.float32))

    # 1. Cranium / neurocranium (upper head above mid-face)
    y_mid = float(np.percentile(pts[:, 1], 55))
    _add_ellipsoid(pts[:, 1] >= y_mid, inset_scale=0.90)

    # 2. Nasal bone (explicitly fitted to upper nasal bridge, aligned with cartilage)
    nb = getattr(atlas, "nasal_bone", None)
    if nb is not None and np.any(nb > 0.15):
        _add_ellipsoid(nb > 0.15, inset_scale=0.85)

    # 3. L/R Zygomatic arches (upper cheek bony support)
    if atlas.regions.ndim == 2 and atlas.regions.shape[1] == 3:
        cheek, jaw, chin = atlas.regions.T
        x_mid = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
        if np.any(cheek > 0.2):
            cy_mid = float(np.median(pts[cheek > 0.2, 1]))
            _add_ellipsoid((cheek > 0.2) & (pts[:, 1] >= cy_mid) & (pts[:, 0] < x_mid), inset_scale=0.82)
            _add_ellipsoid((cheek > 0.2) & (pts[:, 1] >= cy_mid) & (pts[:, 0] >= x_mid), inset_scale=0.82)
        # 4. Mandible & chin symphysis
        _add_ellipsoid((jaw > 0.2) | (chin > 0.2), inset_scale=0.84)

    if not ctrs:
        return np.zeros((1, 3), dtype=np.float32), np.ones((1, 3), dtype=np.float32), 0
    return np.asarray(ctrs, dtype=np.float32), np.asarray(inv_rs, dtype=np.float32), len(ctrs)


def _split_cage_into_pad_bodies(
    cage_verts: np.ndarray,
    cage_tets: np.ndarray,
    pinned: np.ndarray,
    cage_ligament_w: np.ndarray,
    bone_p: np.ndarray,
    bone_n: np.ndarray,
    nearest_skin: np.ndarray,
    cage_pad_id: np.ndarray,
    norm_depth: np.ndarray,
    skin_tet_v: np.ndarray,
):
    """Split shared cage vertices across distinct fat-pad compartments so each major
    anatomical fat pad becomes its own separate tetrahedral body that physically
    collides via SolverVBD self-contact without leaking volume across septa.
    """
    tet_pids = cage_pad_id[cage_tets]  # (T, 4)
    # Assign each tet to its dominant non-negative compartment (or -1)
    # Fast vectorized majority over 4 corners:
    t0, t1, t2, t3 = tet_pids[:, 0], tet_pids[:, 1], tet_pids[:, 2], tet_pids[:, 3]
    dom = np.where((t1 == t2) | (t1 == t3), t1, np.where(t2 == t3, t2, t0)).astype(np.int32)
    uniq_pads = np.unique(dom)
    if len(uniq_pads) <= 1:
        return (
            cage_verts, cage_tets, pinned, cage_ligament_w,
            bone_p, bone_n, nearest_skin, cage_pad_id, norm_depth, skin_tet_v, dom,
        )

    # Map each unique (old_vertex, tet_dom_pad) pair to a new vertex index.
    # Keep pinned vertices AND any vertex touching background (-1: nose, eyelids,
    # cranium) welded so active fat pads NEVER tear away from the nose or lower
    # eyelids, while free vertices between two distinct active fat pads (>= 0)
    # split cleanly into separate colliding tetrahedral bodies.
    n_tets = len(cage_tets)
    flat_v = cage_tets.ravel().astype(np.int64)
    raw_p = np.repeat(dom, 4).astype(np.int64)
    # Mark any vertex that touches a background (-1) tet or is pinned so it stays welded
    touches_bg = np.zeros(len(cage_verts), dtype=bool)
    bg_mask = raw_p < 0
    if np.any(bg_mask):
        touches_bg[flat_v[bg_mask]] = True
    weld_v = pinned | touches_bg
    flat_p = np.where(weld_v[flat_v], np.int64(-1), raw_p)
    pad_shift = int(uniq_pads.max() - uniq_pads.min()) + 3
    p_off = int(-min(int(uniq_pads.min()), -1))
    pair_keys = flat_v * np.int64(pad_shift) + (flat_p + np.int64(p_off))
    uniq_keys, inv_idx = np.unique(pair_keys, return_inverse=True)
    src_v = (uniq_keys // np.int64(pad_shift)).astype(np.int32)
    new_pad = np.where(weld_v[src_v], cage_pad_id[src_v], ((uniq_keys % np.int64(pad_shift)) - np.int64(p_off)).astype(np.int32))

    new_tets = inv_idx.reshape(n_tets, 4).astype(np.int32)
    # Remap skin_tet_v (N, 4) to the new vertex indices of the matching compartment
    sp = cage_pad_id[skin_tet_v]
    s_dom = np.where((sp[:, 1] == sp[:, 2]) | (sp[:, 1] == sp[:, 3]), sp[:, 1], np.where(sp[:, 2] == sp[:, 3], sp[:, 2], sp[:, 0])).astype(np.int64)
    s_p = np.where(weld_v[skin_tet_v], np.int64(-1), s_dom[:, None])
    s_keys = skin_tet_v.astype(np.int64) * np.int64(pad_shift) + (s_p + np.int64(p_off))
    pos = np.searchsorted(uniq_keys, s_keys)
    pos = np.clip(pos, 0, len(uniq_keys) - 1)
    matched = uniq_keys[pos] == s_keys
    if not np.all(matched):
        # Fallback for any skin vertex whose tet had a different majority pad: pick first matching src_v
        first_for_v = np.zeros(len(cage_verts), dtype=np.int32)
        first_for_v[src_v] = np.arange(len(src_v), dtype=np.int32)
        pos = np.where(matched, pos, first_for_v[skin_tet_v])
    new_skin_tet_v = pos.astype(np.int32)

    return (
        cage_verts[src_v].copy(),
        new_tets,
        pinned[src_v].copy(),
        cage_ligament_w[src_v].copy(),
        bone_p[src_v].copy(),
        bone_n[src_v].copy(),
        nearest_skin[src_v].copy(),
        new_pad,
        norm_depth[src_v].copy(),
        new_skin_tet_v,
        dom,
    )


def build_coarse_tet_cage(
    skin_rest: np.ndarray,
    skin_normals: np.ndarray,
    skin_depth: np.ndarray,
    *,
    skin_protection: np.ndarray | None = None,
    skin_fat_weight: np.ndarray | None = None,
    skin_muscle_weight: np.ndarray | None = None,
    skin_tendon_pin: np.ndarray | None = None,
    skin_boundary_pin: np.ndarray | None = None,
    skin_ligament: np.ndarray | None = None,
    skin_cartilage: np.ndarray | None = None,
    cell_size: float | None = None,
    max_cells_per_axis: int = 68,
):
    """Build a coarse uniform 5-tet-per-voxel cage covering the skin-to-bone tissue shell.

    Returns a dict with:
      - cage_verts: (V, 3) float32 coarse vertex positions
      - cage_tets:  (T, 4) int32 positive-volume tetrahedra
      - pinned:     (V,) bool mask of rigid bone / ligament-pinned vertices
      - tet_fat_w:  (T,) float32 anatomical fat-pad weight per tet
      - skin_tet_v: (N, 4) int32 embedding tet vertex indices for each skin vertex
      - skin_bary:  (N, 4) float32 barycentric weights for each skin vertex
      - cell_size:  float voxel spacing used
    """
    pts = np.asarray(skin_rest, dtype=np.float64)
    nrms = np.asarray(skin_normals, dtype=np.float64)
    depth = np.maximum(np.asarray(skin_depth, dtype=np.float64), 1e-4)
    n_skin = len(pts)

    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)
    extent = np.maximum(bbox_max - bbox_min, 1e-4)
    max_ext = float(extent.max())

    auto_cell = cell_size is None
    if auto_cell:
        # Adapt resolution to mesh extent: ~64 cells for a head, ~80 for a full body,
        # then enforce an active-voxel budget (~5500 voxels => ~27.5k tets max) so
        # Newton CPU graph coloring always finishes in ~1.5-2.5s instead of hanging.
        eff_max_cells = max(max_cells_per_axis, 80) if max_ext > 0.6 else max_cells_per_axis
        med_depth = float(np.median(depth))
        cell_size = max(max_ext / float(eff_max_cells), med_depth * 0.55)
    h = float(cell_size)

    def _build_active_voxels(step_h: float):
        orig = bbox_min - 1.5 * step_h
        dm = np.ceil((bbox_max + 1.5 * step_h - orig) / step_h).astype(np.int32)
        dm = np.maximum(dm, 2)
        nx_, ny_, nz_ = int(dm[0]), int(dm[1]), int(dm[2])
        n_layers = max(3, min(10, int(np.ceil(float(depth.max()) / max(0.65 * step_h, 1e-4))) + 1))
        act = np.zeros((nx_, ny_, nz_), dtype=bool)
        for frac in np.linspace(0.0, 1.0, n_layers):
            sp = pts - nrms * (float(frac) * depth[:, None])
            ci = np.clip(np.floor((sp - orig[None, :]) / step_h).astype(np.int32), 0, dm[None, :] - 1)
            act[ci[:, 0], ci[:, 1], ci[:, 2]] = True
        return orig, dm, np.argwhere(act)

    max_active_voxels = 4000
    origin, dims, cell_ijk = _build_active_voxels(h)
    if auto_cell and len(cell_ijk) > max_active_voxels:
        # Scale voxel size up smoothly so total tets stay within ~27.5k for fast Prep & interactive VBD
        for _ in range(3):
            if len(cell_ijk) <= max_active_voxels:
                break
            h *= float((len(cell_ijk) / float(max_active_voxels)) ** 0.42)
            origin, dims, cell_ijk = _build_active_voxels(h)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

    def _to_cell(p):
        c = np.floor((p - origin[None, :]) / h).astype(np.int32)
        return np.clip(c, 0, dims[None, :] - 1)

    if len(cell_ijk) == 0:
        return None

    # Create unique corner vertices for all active cells
    # Corner offsets (0..1)^3
    corners_off = np.array(
        [
            [0, 0, 0],  # 0
            [1, 0, 0],  # 1
            [0, 1, 0],  # 2
            [1, 1, 0],  # 3
            [0, 0, 1],  # 4
            [1, 0, 1],  # 5
            [0, 1, 1],  # 6
            [1, 1, 1],  # 7
        ],
        dtype=np.int32,
    )
    all_corners = cell_ijk[:, None, :] + corners_off[None, :, :]  # (C, 8, 3)
    flat_corners = all_corners.reshape(-1, 3)
    # Linearize grid vertex index for fast deduplication
    stride_x = (ny + 1) * (nz + 1)
    stride_y = nz + 1
    corner_keys = (
        flat_corners[:, 0] * stride_x
        + flat_corners[:, 1] * stride_y
        + flat_corners[:, 2]
    )
    uniq_keys, inv_idx = np.unique(corner_keys, return_inverse=True)
    cell_v = inv_idx.reshape(-1, 8).astype(np.int32)

    uz = uniq_keys % stride_y
    uy = (uniq_keys // stride_y) % (ny + 1)
    ux = uniq_keys // stride_x
    cage_verts = origin[None, :] + np.column_stack((ux, uy, uz)) * h  # (V, 3)

    # Alternating 5-tet decomposition of each cube so shared faces have matching diagonals
    parity = ((cell_ijk[:, 0] + cell_ijk[:, 1] + cell_ijk[:, 2]) & 1).astype(bool)
    # Even parity cube -> 5 positive-volume tets
    even_tets = np.array(
        [
            [0, 1, 3, 5],
            [0, 3, 2, 6],
            [0, 5, 4, 6],
            [3, 5, 7, 6],
            [0, 3, 5, 6],
        ],
        dtype=np.int32,
    )
    # Odd parity cube -> 5 positive-volume tets (flipped face diagonals)
    odd_tets = np.array(
        [
            [1, 2, 0, 4],
            [1, 3, 2, 7],
            [1, 4, 5, 7],
            [2, 6, 4, 7],
            [1, 2, 4, 7],
        ],
        dtype=np.int32,
    )

    tets_list = []
    even_cells = cell_v[~parity]
    odd_cells = cell_v[parity]
    if len(even_cells):
        tets_list.append(even_cells[:, even_tets].reshape(-1, 4))
    if len(odd_cells):
        tets_list.append(odd_cells[:, odd_tets].reshape(-1, 4))
    cage_tets = np.concatenate(tets_list, axis=0)

    # Ensure strictly positive orientation for every tet
    p0 = cage_verts[cage_tets[:, 0]]
    e1 = cage_verts[cage_tets[:, 1]] - p0
    e2 = cage_verts[cage_tets[:, 2]] - p0
    e3 = cage_verts[cage_tets[:, 3]] - p0
    det = np.einsum("ij,ij->i", e1, np.cross(e2, e3))
    neg = det < 0.0
    if np.any(neg):
        cage_tets[neg, 1], cage_tets[neg, 2] = (
            cage_tets[neg, 2].copy(),
            cage_tets[neg, 1].copy(),
        )

    # Map each skin vertex to its containing voxel cell and compute exact barycentric
    # coordinates in one of the 5 tets of that cell.
    # Build lookup from cell linear key -> cell index in cell_v
    cell_stride_x = ny * nz
    cell_stride_y = nz
    cell_keys = cell_ijk[:, 0] * cell_stride_x + cell_ijk[:, 1] * cell_stride_y + cell_ijk[:, 2]
    order = np.argsort(cell_keys)
    sorted_keys = cell_keys[order]

    skin_ci = _to_cell(pts)
    skin_keys = skin_ci[:, 0] * cell_stride_x + skin_ci[:, 1] * cell_stride_y + skin_ci[:, 2]
    pos_in_sorted = np.searchsorted(sorted_keys, skin_keys)
    pos_in_sorted = np.clip(pos_in_sorted, 0, len(order) - 1)
    skin_cell_idx = order[pos_in_sorted]

    # Pick the best of the 5 tets in each vertex's cell (maximum min-barycentric coord)
    skin_parity = parity[skin_cell_idx]
    skin_cell_v = cell_v[skin_cell_idx]  # (N, 8)
    best_tet_v = np.zeros((n_skin, 4), dtype=np.int32)
    best_bary = np.zeros((n_skin, 4), dtype=np.float64)
    best_score = np.full(n_skin, -1e9, dtype=np.float64)

    for k in range(5):
        tv_even = skin_cell_v[:, even_tets[k]]
        tv_odd = skin_cell_v[:, odd_tets[k]]
        tv = np.where(skin_parity[:, None], tv_odd, tv_even)  # (N, 4)

        v0 = cage_verts[tv[:, 0]]
        v1 = cage_verts[tv[:, 1]]
        v2 = cage_verts[tv[:, 2]]
        v3 = cage_verts[tv[:, 3]]
        mat = np.stack((v1 - v0, v2 - v0, v3 - v0), axis=-1)  # (N, 3, 3)
        rhs = pts - v0  # (N, 3)
        w123 = np.linalg.solve(mat, rhs[:, :, None])[:, :, 0]
        w0 = 1.0 - w123.sum(axis=1)
        bary = np.column_stack((w0, w123))
        score = bary.min(axis=1)
        better = score > best_score
        best_score[better] = score[better]
        best_tet_v[better] = tv[better]
        best_bary[better] = bary[better]

    # Clamp tiny numerical overshoot and renormalize
    best_bary = np.clip(best_bary, 0.0, 1.0)
    bary_sum = np.maximum(best_bary.sum(axis=1, keepdims=True), 1e-8)
    best_bary = (best_bary / bary_sum).astype(np.float32)

    # Classify coarse cage vertices:
    # For each cage vertex, find nearest skin vertex. For dense high-res meshes
    # (>3k verts), stride-sampling ~3k skin points gives identical classification
    # on a ~1 cm coarse cage while cutting setup time by ~10x.
    n_cage = len(cage_verts)
    stride = max(1, n_skin // 3000)
    sample_idx = np.arange(0, n_skin, stride, dtype=np.int32)
    sample_pts = pts[sample_idx]
    nearest_skin = np.empty(n_cage, dtype=np.int32)
    chunk = 256
    for s in range(0, n_cage, chunk):
        e = min(s + chunk, n_cage)
        diff = cage_verts[s:e, None, :] - sample_pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        nearest_skin[s:e] = sample_idx[np.argmin(d2, axis=1)]

    rel = cage_verts - pts[nearest_skin]
    signed_dist = np.einsum("ij,ij->i", rel, nrms[nearest_skin])
    local_depth = depth[nearest_skin]

    # Smooth signed_dist across the 3D cage lattice before thresholding so the
    # inner bone shell forms a continuous curved surface with no isolated single-voxel pins.
    _e_all = np.concatenate(
        [
            cage_tets[:, [0, 1]], cage_tets[:, [0, 2]], cage_tets[:, [0, 3]],
            cage_tets[:, [1, 2]], cage_tets[:, [1, 3]], cage_tets[:, [2, 3]],
        ],
        axis=0,
    )
    _ea = np.concatenate([_e_all[:, 0], _e_all[:, 1]])
    _eb = np.concatenate([_e_all[:, 1], _e_all[:, 0]])
    _deg = np.maximum(np.bincount(_ea, minlength=n_cage).astype(np.float64), 1.0)
    smooth_sd = 0.5 * signed_dist + 0.5 * (np.bincount(_ea, weights=signed_dist[_eb], minlength=n_cage) / _deg)

    # Layer 1 (Bone): build a smooth continuous inner bone surface (cranium/mandible/ribcage)
    # so free tissue slides over the bone SDF instead of sinking inward.
    raw_bone_p = pts[nearest_skin] - nrms[nearest_skin] * (0.85 * local_depth)[:, None]
    raw_bone_n = nrms[nearest_skin].copy()
    bone_p = raw_bone_p.copy()
    bone_n = raw_bone_n.copy()
    for _ in range(3):
        bone_p = np.column_stack([
            0.45 * bone_p[:, c] + 0.55 * (np.bincount(_ea, weights=bone_p[_eb, c], minlength=n_cage) / _deg)
            for c in range(3)
        ])
        bone_n = np.column_stack([
            0.45 * bone_n[:, c] + 0.55 * (np.bincount(_ea, weights=bone_n[_eb, c], minlength=n_cage) / _deg)
            for c in range(3)
        ])
    bn_len = np.maximum(np.linalg.norm(bone_n, axis=1, keepdims=True), 1e-6)
    bone_n = (bone_n / bn_len).astype(np.float32)
    bone_p = bone_p.astype(np.float32)

    # Hard pins (mass = 0) anchor the rigid inner periosteum/bone core so expanding fat &
    # muscle push cleanly outward, plus open mesh boundaries, nose/ear cartilage,
    # eyelid/lip margins, and limb tendons.
    pinned = smooth_sd <= (-0.78 * local_depth)
    if skin_protection is not None:
        prot = np.asarray(skin_protection, dtype=np.float32)
        pinned = pinned | (prot[nearest_skin] > 0.35)
    if skin_cartilage is not None:
        cart = np.asarray(skin_cartilage, dtype=np.float32)
        pinned = pinned | (cart[nearest_skin] > 0.25)
    if skin_tendon_pin is not None:
        tpin = np.asarray(skin_tendon_pin, dtype=bool)
        pinned = pinned | tpin[nearest_skin]
    if skin_boundary_pin is not None:
        bpin = np.asarray(skin_boundary_pin, dtype=bool)
        if np.any(bpin):
            b_pts = pts[bpin]
            b_thresh2 = (1.15 * h) ** 2
            for s in range(0, n_cage, chunk):
                e = min(s + chunk, n_cage)
                diff = cage_verts[s:e, None, :] - b_pts[None, :, :]
                d2 = np.einsum("ijk,ijk->ij", diff, diff)
                pinned[s:e] |= np.any(d2 <= b_thresh2, axis=1)

    # Per-tet fat weight from nearest skin vertices
    if skin_fat_weight is not None:
        fw = np.asarray(skin_fat_weight, dtype=np.float32)
        cage_fat_w = fw[nearest_skin]
    else:
        cage_fat_w = np.ones(n_cage, dtype=np.float32)
    tet_fat_w = cage_fat_w[cage_tets].mean(axis=1).astype(np.float32)

    # Graded elastic retaining-ligament tether field (replaces abrupt binary pinning on
    # cranium/brow/zygoma/nasolabial/linea alba so fat drapes organically between ligaments)
    if skin_ligament is not None:
        cage_ligament_w = np.asarray(skin_ligament, dtype=np.float32)[nearest_skin].copy()
    else:
        cage_ligament_w = np.zeros(n_cage, dtype=np.float32)
    if skin_protection is not None:
        cage_ligament_w = np.maximum(cage_ligament_w, np.clip(prot[nearest_skin] * 1.1, 0.0, 0.95))
    if max_ext <= 0.6:
        # Smooth elastic cranial/scalp/ear fascia anchoring (instead of hard binary cliff)
        cranial_tether = np.clip((0.28 - cage_fat_w) / 0.28, 0.0, 1.0) * 0.88
        cage_ligament_w = np.maximum(cage_ligament_w, cranial_tether.astype(np.float32))
    else:
        if skin_muscle_weight is not None:
            mw = np.asarray(skin_muscle_weight, dtype=np.float32)
            cage_muscle_w = mw[nearest_skin]
        else:
            cage_muscle_w = np.zeros(n_cage, dtype=np.float32)
        non_tissue = np.clip((0.20 - np.maximum(cage_fat_w, cage_muscle_w)) / 0.20, 0.0, 1.0) * 0.85
        cage_ligament_w = np.maximum(cage_ligament_w, non_tissue.astype(np.float32))
    # Smooth ligament field across 2 cage passes for seamless anatomical transitions
    for _ in range(2):
        cage_ligament_w = (
            0.5 * cage_ligament_w
            + 0.5 * (np.bincount(_ea, weights=cage_ligament_w[_eb], minlength=n_cage) / _deg)
        ).astype(np.float32)
    cage_ligament_w = np.clip(cage_ligament_w, 0.0, 0.95)
    # Ensure at least some vertices are pinned (fallback to deepest 15% of cage)
    if not np.any(pinned):
        pinned = signed_dist <= np.percentile(signed_dist, 15.0)

    # Normalized depth fraction per cage vertex: 0.0 at inner bone shell -> 1.0 at outer skin
    norm_depth = np.clip((signed_dist + local_depth) / np.maximum(local_depth, 1e-4), 0.0, 1.0).astype(np.float32)
    tet_superficial = norm_depth[cage_tets].mean(axis=1).astype(np.float32)

    return {
        "cage_verts": cage_verts.astype(np.float32),
        "cage_tets": cage_tets.astype(np.int32),
        "pinned": pinned,
        "cage_ligament_w": cage_ligament_w,
        "bone_p": bone_p,
        "bone_n": bone_n,
        "tet_fat_w": tet_fat_w,
        "tet_superficial": tet_superficial,
        "norm_depth": norm_depth,
        "nearest_skin": nearest_skin,
        "skin_tet_v": best_tet_v.astype(np.int32),
        "skin_bary": best_bary,
        "cell_size": h,
    }


class NewtonTissueSession:
    """Persistent GPU NVIDIA Newton VBD soft-tissue session for a sculpted mesh."""

    def __init__(
        self,
        atlas,
        *,
        tris: np.ndarray | None = None,
        initial_skin: np.ndarray | None = None,
        ecorche_path: str | None = None,
        ecorche_offset=(0.0, 0.0, 0.0),
        ecorche_scale=(1.0, 1.0, 1.0),
        gravity=(0.0, -1.0, 0.0),
        gravity_strength: float = 0.65,
        k_mu: float = 16000.0,
        k_lambda: float = 70000.0,
        tri_ke: float = 140.0,
        tri_ka: float = 140.0,
        edge_ke: float = 65.0,
        device: str | None = None,
    ):
        if not _ensure_newton_importable():
            raise RuntimeError("NVIDIA Newton is not available in this Python environment.")
        import warp as wp
        import newton
        from newton.solvers import SolverVBD

        wp.init()
        self._wp = wp
        self._newton = newton
        self._dev = device or ("cuda:0" if wp.is_cuda_available() else "cpu")

        # Compute anatomical fat weight map from FaceAtlas
        cheek, jaw, chin = atlas.regions.T
        facial_fat = np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0.0, 1.0))
        if atlas.neck_fat is not None:
            fat_map = np.maximum(facial_fat, atlas.neck_fat)
        else:
            fat_map = facial_fat

        muscle_map = np.clip(atlas.compartments.sum(axis=1), 0.0, 1.0).astype(np.float32)
        extent = float(np.max(atlas.rest.max(axis=0) - atlas.rest.min(axis=0)))
        tendon_pin = None
        if extent > 0.6 and atlas.attachment_weights is not None and atlas.attachment_weights.size > 0:
            # On body limbs, vertices with muscle support and zero free-belly weight are bone-anchored tendons.
            # (Facial expression muscles insert into skin rather than rigid mid-cheek bone.)
            has_muscle = muscle_map > 0.05
            max_free = np.max(atlas.attachment_weights, axis=1)
            tendon_pin = has_muscle & (max_free < 0.08)
        # Anatomical crease / retaining-ligament pins (body joint creases like waist,
        # groin/gluteal fold, elbows, knees) so overhanging fat rolls over them cleanly.
        if extent > 0.6 and atlas.bone is not None:
            crease_pin = atlas.bone > 0.55
            tendon_pin = crease_pin if tendon_pin is None else (tendon_pin | crease_pin)
        self.boundary_pin = find_open_boundary_vertices(tris, len(atlas.rest))
        skin_ligament = getattr(atlas, "ligament", None)
        cage = build_coarse_tet_cage(
            atlas.rest,
            atlas.normals,
            atlas.depth,
            skin_protection=atlas.protection,
            skin_fat_weight=fat_map,
            skin_muscle_weight=muscle_map,
            skin_tendon_pin=tendon_pin,
            skin_boundary_pin=self.boundary_pin,
            skin_ligament=skin_ligament,
            skin_cartilage=atlas.cartilage,
        )
        if cage is None:
            raise RuntimeError("Failed to build coarse volumetric tet cage.")

        self.cage = cage
        self.atlas = atlas
        self.cage_verts = cage["cage_verts"]
        self.cage_tets = cage["cage_tets"]
        self.pinned = cage["pinned"]
        self.cage_ligament_w = cage["cage_ligament_w"]
        self.bone_p = cage["bone_p"]
        self.bone_n = cage["bone_n"]
        self.tet_fat_w = cage["tet_fat_w"]
        self.tet_superficial = cage["tet_superficial"]
        self.nearest_skin = cage["nearest_skin"]
        self.skin_tet_v = cage["skin_tet_v"]
        self.skin_bary = cage["skin_bary"]
        self.skin_compression_strain = np.zeros(len(atlas.rest), dtype=np.float32)
        self.n_tets = len(self.cage_tets)
        self.tet_centers = self.cage_verts[self.cage_tets].mean(axis=1)
        self.tet_fat_growth = np.ones(self.n_tets, dtype=np.float32)
        self._poses_dirty = True
        self._mirror_pairs_cache = None
        # Per-tet cumulative inverse growth matrix G^{-1} for anisotropic muscle edits
        self.tet_muscle_g_inv = np.broadcast_to(
            np.eye(3, dtype=np.float32)[None, :, :], (self.n_tets, 3, 3)
        ).copy()

        # Fit hidden virtual solid fusiform muscle volumes (one per compartment)
        # with fixed origin/insertion endpoints along atlas.axes.
        n_comp = atlas.compartments.shape[1] if atlas.compartments.ndim == 2 else 0
        self.muscle_scale = np.ones(n_comp, dtype=np.float32)
        self._muscle_capsules = []
        centers = atlas.muscle_centers
        for ci in range(n_comp):
            cw = atlas.compartments[:, ci]
            active_v = cw > 0.05
            if not np.any(active_v):
                self._muscle_capsules.append(None)
                continue
            axis = atlas.axes[ci].astype(np.float32)
            alen = float(np.linalg.norm(axis))
            axis = (axis / alen) if alen > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            ctr = centers[ci].astype(np.float32)
            rel = atlas.rest[active_v].astype(np.float32) - ctr[None, :]
            along = rel @ axis
            half_len = max(float(np.percentile(np.abs(along), 92)), 0.012)
            radial = rel - along[:, None] * axis[None, :]
            rest_r = max(float(np.median(np.linalg.norm(radial, axis=1))), 0.006)
            self._muscle_capsules.append((ctr, axis, half_len, rest_r))

        # Precompute dominant anatomical fat compartment IDs per skin & cage vertex so
        # fat pads never leak across inter-compartmental fibrous septa while still colliding.
        # On MetaHuman heads (extent <= 0.6 with facial cheek/jaw/chin regions), group the
        # ~25 overlapping facial rig joints into true macro anatomical fat compartments
        # (L/R Cheek, L/R Jowl, Chin, Anterior Neck) so the face isn't fragmented into
        # tiny locked septum walls while the neck inflates unopposed.
        n_skin_v = len(atlas.rest)
        has_facial_regions = (
            extent <= 0.6
            and atlas.regions.ndim == 2
            and atlas.regions.shape[1] == 3
            and (np.any(atlas.regions[:, 1] > 0.05) or np.any(atlas.regions[:, 2] > 0.05))
        )
        if has_facial_regions:
            mid_x = float(0.5 * (atlas.rest[:, 0].min() + atlas.rest[:, 0].max()))
            is_right = (atlas.rest[:, 0] >= mid_x).astype(np.float32)
            is_left = 1.0 - is_right
            ck = atlas.regions[:, 0].astype(np.float32)
            jw = atlas.regions[:, 1].astype(np.float32)
            ch = atlas.regions[:, 2].astype(np.float32)
            nk = (
                atlas.neck_fat.astype(np.float32) * 0.75
                if atlas.neck_fat is not None
                else np.zeros(n_skin_v, dtype=np.float32)
            )
            pad_stack = np.column_stack((
                ck * is_left,
                ck * is_right,
                jw * is_left,
                jw * is_right,
                ch,
                nk,
            ))
        else:
            comp_arr = atlas.compartments if (atlas.compartments.ndim == 2 and atlas.compartments.shape[1] > 0) else np.zeros((n_skin_v, 1), dtype=np.float32)
            if atlas.neck_fat is not None and np.any(atlas.neck_fat > 0.02):
                pad_stack = np.column_stack((comp_arr, atlas.neck_fat.astype(np.float32) * 0.75))
            else:
                pad_stack = comp_arr.astype(np.float32)
        pad_max = pad_stack.max(axis=1)
        self.skin_pad_id = np.where(pad_max > 0.02, pad_stack.argmax(axis=1), -1).astype(np.int32)
        self.cage_pad_id = self.skin_pad_id[self.nearest_skin]
        self.norm_depth = cage["norm_depth"].astype(np.float32)

        # Keep ONE continuous, watertight tetrahedral cage (never split vertices into
        # disconnected islands, which caused skin tearing across nose/eyelid seams).
        # Non-leaking fat pads are enforced via strict per-pad growth isolation, while
        # Option C watertight écorché bodies (procedural or external USD/OBJ) drive
        # the fitted anatomical skull/nasal-bone/zygoma/mandible collider.
        from ecorche_scene import (
            build_procedural_ecorche,
            compute_skin_to_ecorche_fat_depth,
            load_external_ecorche,
        )
        self.ecorche_bodies = (
            load_external_ecorche(ecorche_path, atlas, offset=ecorche_offset, scale_xyz=ecorche_scale)
            if ecorche_path
            else []
        ) or build_procedural_ecorche(atlas)
        self._has_external_ecorche = any(getattr(b, "is_external", False) for b in self.ecorche_bodies)
        self.ecorche_fat_depth = None
        if self._has_external_ecorche:
            # Derive subcutaneous fat thickness directly from the anatomical gap
            # between the outer skin and the imported bones, cartilage, and muscles.
            ef_d = compute_skin_to_ecorche_fat_depth(
                atlas.rest,
                self.ecorche_bodies,
                max_depth=0.025 if extent <= 0.6 else 0.055,
            )
            if ef_d is not None:
                self.ecorche_fat_depth = ef_d
                gap_norm = np.clip((ef_d - 0.003) / max(float(np.percentile(ef_d, 90)) - 0.003, 0.004), 0.0, 1.0)
                tet_gap = gap_norm[self.nearest_skin][self.cage_tets].mean(axis=1).astype(np.float32)
                self.tet_fat_w = np.clip(0.5 * self.tet_fat_w + 0.5 * tet_gap, 0.0, 1.0).astype(np.float32)
        tet_pids = self.cage_pad_id[self.cage_tets]
        t0, t1, t2, t3 = tet_pids[:, 0], tet_pids[:, 1], tet_pids[:, 2], tet_pids[:, 3]
        self.tet_pad_id = np.where((t1 == t2) | (t1 == t3), t1, np.where(t2 == t3, t2, t0)).astype(np.int32)
        self.tet_centers = self.cage_verts[self.cage_tets].mean(axis=1)

        # Precompute cage vertex neighbor pairs for smooth field diffusion
        t = self.cage_tets
        edges = np.concatenate(
            [t[:, [0, 1]], t[:, [0, 2]], t[:, [0, 3]], t[:, [1, 2]], t[:, [1, 3]], t[:, [2, 3]]],
            axis=0,
        )
        self._cage_edge_a = np.concatenate([edges[:, 0], edges[:, 1]])
        self._cage_edge_b = np.concatenate([edges[:, 1], edges[:, 0]])
        self._cage_deg = np.maximum(
            np.bincount(self._cage_edge_a, minlength=len(self.cage_verts)).astype(np.float32),
            1.0,
        )
        # Intra-compartment edges (never diffuse fat weights or displacements across septa)
        same_pad_mask = self.cage_pad_id[self._cage_edge_a] == self.cage_pad_id[self._cage_edge_b]
        self._pad_edge_a = self._cage_edge_a[same_pad_mask]
        self._pad_edge_b = self._cage_edge_b[same_pad_mask]
        self._pad_deg = np.maximum(
            np.bincount(self._pad_edge_a, minlength=len(self.cage_verts)).astype(np.float32),
            1.0,
        )
        # Identify fibrous septum boundaries separating distinct fat compartments
        # (used to block volume leakage between pads without carving hard surface trenches).
        tet_pids = self.cage_pad_id[self.cage_tets]
        self.tet_is_septum = (
            (tet_pids.min(axis=1) != tet_pids.max(axis=1))
            & (tet_pids.max(axis=1) >= 0)
        )

        # Build Newton Model with volumetric tets + coupled outer epidermis tension
        builder = newton.ModelBuilder()
        g_vec = np.asarray(gravity, dtype=np.float64)
        g_norm = np.linalg.norm(g_vec)
        self._g_dir = (g_vec / g_norm) if g_norm > 1e-8 else np.array([0.0, -1.0, 0.0])
        self._gravity_strength = float(max(0.0, gravity_strength))
        # Calm physical gravity scale (1.2 m/s^2 at Grav=1.0) so expanded cheeks &
        # jowls round out and droop 1-2 cm into equilibrium instead of melting downward.
        self._gravity_unit_scale = 1.2
        builder.gravity = tuple((self._g_dir * (self._gravity_strength * self._gravity_unit_scale)).tolist())

        # Depth-stratified per-tet materials:
        #   - Deep tets (near bone): stiffer muscle layer (pushes overlying fat & skin)
        #   - Superficial tets (near skin): softer shear, near-incompressible fat layer
        #     so fat collects realistically at the lower half of the pad under gravity.
        sup = self.tet_superficial
        tet_k_mu = (28000.0 * (1.0 - sup) + 7500.0 * sup).astype(np.float32)
        tet_k_lambda = (120000.0 * (1.0 - sup) + 90000.0 * sup).astype(np.float32)

        builder.add_soft_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=self.cage_verts.tolist(),
            indices=self.cage_tets.ravel().tolist(),
            density=900.0,
            k_mu=tet_k_mu,
            k_lambda=tet_k_lambda,
            k_damp=1.6,
            tri_ke=float(tri_ke),
            tri_ka=float(tri_ka),
            tri_kd=0.6,
            add_surface_mesh_edges=True,
            edge_ke=float(edge_ke),
            edge_kd=0.3,
        )

        # Pin Layer 1 (inner bone shell & retaining ligaments) by setting mass = 0
        for vid in np.flatnonzero(self.pinned):
            builder.particle_mass[int(vid)] = 0.0

        builder.color()
        self.model = builder.finalize(device=self._dev)
        cell_h = float(cage["cell_size"])
        self.solver = SolverVBD(
            self.model,
            iterations=10,
            particle_enable_self_contact=True,
            particle_self_contact_margin=cell_h * 0.25,
            particle_self_contact_gap=cell_h * 0.20,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Cache base rest-shape inverse matrices (T, 3, 3), tet materials, and epidermis materials
        self.base_tet_poses = self.model.tet_poses.numpy().copy()
        self._base_tet_materials = (
            self.model.tet_materials.numpy().copy()
            if hasattr(self.model, "tet_materials") and self.model.tet_materials is not None
            else None
        )
        self._skin_tension = 1.0
        self._base_tri_materials = (
            self.model.tri_materials.numpy().copy()
            if hasattr(self.model, "tri_materials") and self.model.tri_materials is not None
            else None
        )

        # Allocate GPU Warp arrays for zero-roundtrip bone SDF collision, ligament tethers & barycentric embed
        (
            self._k_bone_lig,
            self._k_skin_shell,
            self._k_skin_self_col,
            self._k_skin_wrinkle,
            self._k_bary_embed,
            self._k_seam_smooth,
        ) = _get_tissue_warp_kernels(wp)
        self._skin_tet_v_wp = wp.array(self.skin_tet_v.astype(np.int32), dtype=wp.vec4i, device=self._dev)
        self._skin_bary_wp = wp.array(self.skin_bary.astype(np.float32), dtype=wp.vec4, device=self._dev)
        self._cage_rest_wp = wp.array(self.cage_verts, dtype=wp.vec3, device=self._dev)
        self._cage_pinned_wp = wp.array(self.pinned.astype(np.int32), dtype=wp.int32, device=self._dev)
        self._cage_lig_wp = wp.array(self.cage_ligament_w, dtype=wp.float32, device=self._dev)
        self._cage_bone_p_wp = wp.array(self.bone_p, dtype=wp.vec3, device=self._dev)
        self._cage_bone_n_wp = wp.array(self.bone_n, dtype=wp.vec3, device=self._dev)
        bone_bodies = [b for b in self.ecorche_bodies if b.kind == "bone"]
        if bone_bodies:
            skull_ctrs = np.asarray([b.center for b in bone_bodies], dtype=np.float32)
            skull_inv_r = np.asarray([1.0 / np.maximum(b.radii, 0.005) for b in bone_bodies], dtype=np.float32)
            n_skull = len(bone_bodies)
        else:
            skull_ctrs, skull_inv_r, n_skull = _fit_anatomical_skull_primitives(atlas)
        self._skull_ctrs_wp = wp.array(skull_ctrs, dtype=wp.vec3, device=self._dev)
        self._skull_inv_r_wp = wp.array(skull_inv_r, dtype=wp.vec3, device=self._dev)
        self._n_skull_prims = int(n_skull)
        self._bone_mesh_wp = None
        self._bone_mesh_id = wp.uint64(0)

        self._skin_crease_scale = 0.0
        self._skin_seam_mask = None
        # Allocate GPU coupled high-res sliding skin shell + anatomical bone BVH + self-collision
        self._has_skin_shell = False
        adj = _build_skin_adjacency(tris, len(atlas.rest), atlas.rest)
        if adj is not None:
            adj_off, adj_nbr, adj_rest_len = adj
            n_skin = len(atlas.rest)
            self._skin_adj_off_wp = wp.array(adj_off, dtype=wp.int32, device=self._dev)
            self._skin_adj_nbr_wp = wp.array(adj_nbr, dtype=wp.int32, device=self._dev)
            self._skin_adj_rest_len_wp = wp.array(adj_rest_len, dtype=wp.float32, device=self._dev)
            # Build smooth rigid inner anatomical bone proxy mesh (cranium + zygoma +
            # mandible + clavicle/ribcage) and upload as a GPU Warp BVH collider.
            sb_p = (atlas.rest - atlas.normals * (0.90 * np.maximum(atlas.depth, 1e-4))[:, None]).astype(np.float32)
            s_ea = np.repeat(np.arange(n_skin, dtype=np.int32), np.diff(adj_off))
            s_deg = np.maximum(np.diff(adj_off).astype(np.float32), 1.0)
            for _ in range(4):
                sb_p = np.column_stack([
                    0.45 * sb_p[:, c] + 0.55 * (np.bincount(s_ea, weights=sb_p[adj_nbr, c], minlength=n_skin) / s_deg)
                    for c in range(3)
                ]).astype(np.float32)
            sb_n = atlas.normals.astype(np.float32)
            sb_n /= np.maximum(np.linalg.norm(sb_n, axis=1, keepdims=True), 1e-6)
            t_flat = np.asarray(tris, dtype=np.int32).ravel()
            try:
                self._bone_pts_wp = wp.array(sb_p, dtype=wp.vec3, device=self._dev)
                self._bone_idx_wp = wp.array(t_flat, dtype=wp.int32, device=self._dev)
                self._bone_mesh_wp = wp.Mesh(points=self._bone_pts_wp, indices=self._bone_idx_wp)
                self._bone_mesh_id = self._bone_mesh_wp.id
            except Exception:
                self._bone_mesh_wp = None
                self._bone_mesh_id = wp.uint64(0)
            self._skin_bone_p_wp = wp.array(sb_p, dtype=wp.vec3, device=self._dev)
            self._skin_bone_n_wp = wp.array(sb_n, dtype=wp.vec3, device=self._dev)
            self._skin_rest_wp = wp.array(atlas.rest.astype(np.float32), dtype=wp.vec3, device=self._dev)
            self._skin_hash_grid = wp.HashGrid(dim_x=64, dim_y=64, dim_z=64, device=self._dev)
            self._skin_contact_radius = float(0.0022 if extent <= 0.6 else 0.006)
            # Per-skin-vertex ligament tether weight (matches cage ligament field)
            s_lig = (
                np.asarray(skin_ligament, dtype=np.float32).copy()
                if skin_ligament is not None
                else np.zeros(n_skin, dtype=np.float32)
            )
            if atlas.protection is not None:
                s_lig = np.maximum(s_lig, np.clip(atlas.protection.astype(np.float32) * 1.1, 0.0, 0.95))
            if extent <= 0.6:
                s_lig = np.maximum(s_lig, np.clip((0.28 - fat_map) / 0.28, 0.0, 1.0) * 0.88)
            else:
                s_lig = np.maximum(s_lig, np.clip((0.20 - np.maximum(fat_map, muscle_map)) / 0.20, 0.0, 1.0) * 0.85)
            self._skin_lig_wp = wp.array(np.clip(s_lig, 0.0, 0.95).astype(np.float32), dtype=wp.float32, device=self._dev)
            s_pin = self.boundary_pin.copy()
            if atlas.protection is not None:
                s_pin |= atlas.protection > 0.35
            if atlas.cartilage is not None:
                s_pin |= atlas.cartilage > 0.25
            self._skin_pinned_wp = wp.array(s_pin.astype(np.int32), dtype=wp.int32, device=self._dev)
            self._skin_pin_cpu = s_pin
            self._skin_ea_cpu = s_ea
            self._skin_nbr_cpu = adj_nbr
            self._skin_deg_cpu = s_deg
            # Mark skin vertices within 5 hops of a compartment or pinned boundary
            # (eyelids, nose, lips) so displacement feathers smoothly with zero polygon stretching.
            seam_e = (self.skin_pad_id[s_ea] != self.skin_pad_id[adj_nbr]) | (s_pin[s_ea] != s_pin[adj_nbr])
            seam_mask = np.zeros(n_skin, dtype=bool)
            if np.any(seam_e):
                seam_mask[s_ea[seam_e]] = True
                for _ in range(4):
                    seam_mask[s_ea[seam_mask[adj_nbr]]] = True
            self._skin_seam_mask = seam_mask
            self._skin_seam_wp = wp.array((seam_mask & (~s_pin)).astype(np.int32), dtype=wp.int32, device=self._dev)
            self._skin_q0_wp = wp.empty(n_skin, dtype=wp.vec3, device=self._dev)
            self._skin_q1_wp = wp.empty(n_skin, dtype=wp.vec3, device=self._dev)
            self._skin_xt_wp = wp.empty(n_skin, dtype=wp.vec3, device=self._dev)
            self._skin_nt_wp = wp.array(sb_n, dtype=wp.vec3, device=self._dev)
            self._skin_strain_wp = wp.zeros(n_skin, dtype=wp.float32, device=self._dev)
            self._skin_crease_scale = float(0.0012 if extent <= 0.6 else 0.0035)
            self._has_skin_shell = True

        # If reloading a project that already has sculpted fat/muscle edits in
        # `initial_skin`, warm-start the cage positions AND reconstruct `tet_fat_growth`
        # from the sculpted volume ratio so AnatomyPhys never resets saved fat edits.
        if initial_skin is not None and len(initial_skin) == len(atlas.rest):
            skin_disp = (np.asarray(initial_skin, dtype=np.float32) - atlas.rest.astype(np.float32))
            if float(np.max(np.abs(skin_disp))) > 1e-4:
                nd = self.norm_depth
                init_disp = skin_disp[self.nearest_skin] * np.clip(nd, 0.0, 1.0)[:, None]
                init_disp[self.pinned] = 0.0
                q_init = (self.cage_verts + init_disp).astype(np.float32)
                self.state_0.particle_q.assign(q_init)
                # Reconstruct per-tet linear fat growth factor from deformed/rest tet volume ratio
                t = self.cage_tets
                v0_r = self.cage_verts[t[:, 0]]
                vol_r = np.einsum(
                    "ij,ij->i",
                    np.cross(self.cage_verts[t[:, 1]] - v0_r, self.cage_verts[t[:, 2]] - v0_r),
                    self.cage_verts[t[:, 3]] - v0_r,
                )
                v0_d = q_init[t[:, 0]]
                vol_d = np.einsum(
                    "ij,ij->i",
                    np.cross(q_init[t[:, 1]] - v0_d, q_init[t[:, 2]] - v0_d),
                    q_init[t[:, 3]] - v0_d,
                )
                valid_v = (vol_r > 1e-12) & (vol_d > 1e-12) & (~self.tet_is_septum) & (self.tet_fat_w > 0.05)
                if np.any(valid_v):
                    ratio = np.ones(self.n_tets, dtype=np.float32)
                    ratio[valid_v] = np.clip((vol_d[valid_v] / vol_r[valid_v]) ** (1.0 / 3.0), 0.55, 3.20)
                    # Blend toward the outer outward displacement scale for thin shells
                    out_disp = np.einsum("ij,ij->i", skin_disp, atlas.normals.astype(np.float32))
                    out_cage = out_disp[self.nearest_skin] / np.maximum(atlas.depth[self.nearest_skin].astype(np.float32), 0.005)
                    out_tet = np.clip(1.0 + out_cage[t].mean(axis=1), 0.55, 3.20)
                    reconstructed = np.where(valid_v, np.maximum(ratio, out_tet), 1.0).astype(np.float32)
                    self.tet_fat_growth = np.clip(reconstructed, 0.55, 3.20)

    def set_skin_tension(self, tension: float) -> None:
        """Dynamically scale outer epidermis surface tension (tri_ke, tri_ka) on GPU."""
        t_val = float(max(0.1, min(10.0, tension)))
        if abs(t_val - self._skin_tension) < 1e-4:
            return
        self._skin_tension = t_val
        if self._base_tri_materials is not None and hasattr(self.model, "tri_materials") and self.model.tri_materials is not None:
            mat = self._base_tri_materials.copy()
            mat[:, 0] *= t_val  # tri_ke
            mat[:, 1] *= t_val  # tri_ka
            self.model.tri_materials.assign(mat.astype(np.float32))

    def evaluate_skin(self) -> np.ndarray:
        """Evaluate high-res skin positions 100% on GPU (barycentric embed + seam feather + sliding skin shell)."""
        wp = self._wp
        n_skin = len(self.skin_tet_v)
        if not self._has_skin_shell:
            cage_q = self.state_0.particle_q.numpy()
            v = self.skin_tet_v
            b = self.skin_bary
            return (
                b[:, 0:1] * cage_q[v[:, 0]]
                + b[:, 1:2] * cage_q[v[:, 1]]
                + b[:, 2:3] * cage_q[v[:, 2]]
                + b[:, 3:4] * cage_q[v[:, 3]]
            ).astype(np.float32)

        # 1. Zero-copy GPU barycentric skin embedding directly from Newton VBD particle_q
        wp.launch(
            self._k_bary_embed,
            dim=n_skin,
            inputs=[self.state_0.particle_q, self._skin_tet_v_wp, self._skin_bary_wp, self._skin_q0_wp],
            device=self._dev,
        )

        # 2. GPU seam feathering across the 5-hop zone around pinned eyelids/nose/lips
        q_a, q_b = self._skin_q0_wp, self._skin_q1_wp
        for _ in range(6):
            wp.launch(
                self._k_seam_smooth,
                dim=n_skin,
                inputs=[
                    q_a,
                    q_b,
                    self._skin_rest_wp,
                    self._skin_seam_wp,
                    self._skin_pinned_wp,
                    self._skin_adj_off_wp,
                    self._skin_adj_nbr_wp,
                ],
                device=self._dev,
            )
            q_a, q_b = q_b, q_a
        wp.copy(self._skin_xt_wp, q_a)

        # 3. Coupled one-sided wrapping high-res skin shell on GPU (8 iterations)
        stretch_k = float(np.clip(0.16 * self._skin_tension, 0.08, 0.50))
        for _ in range(8):
            wp.launch(
                self._k_skin_shell,
                dim=n_skin,
                inputs=[
                    q_a,
                    q_b,
                    self._skin_xt_wp,
                    self._skin_nt_wp,
                    self._skin_bone_p_wp,
                    self._skin_bone_n_wp,
                    self._bone_mesh_id,
                    self._skin_lig_wp,
                    self._skin_pinned_wp,
                    self._skin_adj_off_wp,
                    self._skin_adj_nbr_wp,
                    self._skin_adj_rest_len_wp,
                    stretch_k,
                ],
                device=self._dev,
            )
            q_a, q_b = q_b, q_a

        # 4. Compression-driven wrinkle strain pass (exports to primvars:sublayerWrinkleStrain)
        wp.launch(
            self._k_skin_wrinkle,
            dim=n_skin,
            inputs=[
                q_a,
                q_b,
                self._skin_nt_wp,
                self._skin_lig_wp,
                self._skin_pinned_wp,
                self._skin_adj_off_wp,
                self._skin_adj_nbr_wp,
                self._skin_adj_rest_len_wp,
                self._skin_strain_wp,
                self._skin_crease_scale,
            ],
            device=self._dev,
        )
        self.skin_compression_strain = self._skin_strain_wp.numpy().astype(np.float32)
        return q_b.numpy().astype(np.float32)

    def set_gravity_strength(self, gravity_strength: float) -> None:
        """Dynamically update sag gravity on GPU without rebuilding the solver."""
        g_s = float(max(0.0, min(10.0, gravity_strength)))
        if abs(g_s - self._gravity_strength) < 1e-5:
            return
        self._gravity_strength = g_s
        g_vec = (self._g_dir * (g_s * self._gravity_unit_scale)).astype(np.float32)
        if hasattr(self.model, "gravity") and self.model.gravity is not None:
            g_arr = self.model.gravity.numpy()
            g_arr[:] = g_vec
            self.model.gravity.assign(g_arr)

    def _upload_and_step(self, substeps: int, dt: float) -> np.ndarray:
        """Compose fat + muscle rest-shape growth into model.tet_poses and step SolverVBD.

        Zeroes particle velocity before each substep (quasi-static relaxation) and runs
        GPU bone-SDF sliding collision + graded retaining-ligament tethers with zero
        CPU-GPU round-trips inside the substep loop.
        """
        if self._poses_dirty:
            new_poses = (self.base_tet_poses @ self.tet_muscle_g_inv) / self.tet_fat_growth[:, None, None]
            self.model.tet_poses.assign(new_poses.astype(np.float32))
            # Gently soften shear modulus (k_mu) on expanded fat tets while keeping a firm
            # 4,500 Pa floor + high bulk modulus (k_lambda) so fat rounds into plump jowls
            # without melting into long vertical icicles.
            if self._base_tet_materials is not None and hasattr(self.model, "tet_materials") and self.model.tet_materials is not None:
                fat_excess = np.maximum(0.0, self.tet_fat_growth - 1.0)
                shear_scale = (1.0 / (1.0 + 0.65 * fat_excess)).astype(np.float32)
                tmat = self._base_tet_materials.copy()
                tmat[:, 0] = np.maximum(tmat[:, 0] * shear_scale, 4500.0)
                self.model.tet_materials.assign(tmat.astype(np.float32))
            self._poses_dirty = False
        wp = self._wp
        step_dt = 1.0 / 45.0
        n_cage = len(self.cage_verts)
        g_vec = wp.vec3(float(self._g_dir[0]), float(self._g_dir[1]), float(self._g_dir[2]))
        is_head = float(np.max(self.cage_verts.max(axis=0) - self.cage_verts.min(axis=0))) <= 0.6
        max_growth = float(np.max(self.tet_fat_growth))
        sag_mult = min(1.8, max(1.0, max_growth ** 0.5))
        max_sag = min(0.028, 0.016 * sag_mult) if is_head else min(0.08, 0.045 * sag_mult)
        for _ in range(substeps):
            self.state_0.particle_qd.zero_()
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, None, step_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
            wp.launch(
                self._k_bone_lig,
                dim=n_cage,
                inputs=[
                    self.state_0.particle_q,
                    self._cage_rest_wp,
                    self._cage_pinned_wp,
                    self._cage_lig_wp,
                    self._cage_bone_p_wp,
                    self._cage_bone_n_wp,
                    self._skull_ctrs_wp,
                    self._skull_inv_r_wp,
                    self._n_skull_prims,
                    g_vec,
                    max_sag,
                ],
                device=self._dev,
            )
        return self.evaluate_skin()

    def reset_to_rest(self) -> np.ndarray:
        """Reset all accumulated fat, muscle, and soft-body physics back to the rest pose."""
        self.tet_fat_growth[:] = 1.0
        self.tet_muscle_g_inv[:] = np.eye(3, dtype=np.float32)[None, :, :]
        if hasattr(self, "muscle_scale") and self.muscle_scale is not None:
            self.muscle_scale[:] = 1.0
        for b in getattr(self, "ecorche_bodies", ()):
            if b.kind == "muscle" and b.rest_verts is not None:
                b.verts = b.rest_verts.copy()
                b.muscle_scale = 1.0
        self.state_0.particle_q.assign(self.cage_verts.astype(np.float32))
        self.state_0.particle_qd.zero_()
        self.skin_compression_strain[:] = 0.0
        self._poses_dirty = True
        return self.atlas.rest.astype(np.float32).copy()

    def relax_and_solve(self, *, substeps: int = 16, dt: float = 1.0 / 60.0) -> np.ndarray:
        """Run a multi-substep Newton VBD soft-body relaxation pass to settle and smooth tissue."""
        return self._upload_and_step(substeps, dt)

    def _apply_mirror_skin_weights(self, skin_w: np.ndarray, mirror: bool) -> np.ndarray:
        """Mirror per-skin-vertex weights symmetrically when Mirror is enabled."""
        if not mirror:
            return skin_w
        if self._mirror_pairs_cache is None:
            try:
                from cache_symmetry import mirror_pairs
                self._mirror_pairs_cache = mirror_pairs(self.atlas.rest)
            except Exception:
                self._mirror_pairs_cache = False
        pairs = self._mirror_pairs_cache
        if pairs is False or pairs is None or len(pairs) != len(skin_w):
            return skin_w
        valid = pairs >= 0
        out = skin_w.copy()
        out[valid] = np.maximum(out[valid], skin_w[pairs[valid]])
        return out

    def _smooth_cage_field(self, cage_w: np.ndarray, passes: int = 3, *, same_pad_only: bool = False) -> np.ndarray:
        n_cage = len(self.cage_verts)
        w = cage_w.astype(np.float32)
        if same_pad_only and len(self._pad_edge_a) > 0:
            ea, eb, deg = self._pad_edge_a, self._pad_edge_b, self._pad_deg
        else:
            ea, eb, deg = self._cage_edge_a, self._cage_edge_b, self._cage_deg
        for _ in range(passes):
            acc = np.bincount(ea, weights=w[eb], minlength=n_cage)
            w = 0.45 * w + 0.55 * (acc / deg).astype(np.float32)
        return w

    def paint_fat_and_solve(
        self,
        hit: np.ndarray,
        radius: float,
        strength: float,
        *,
        intensity: float = 1.0,
        mirror: bool = False,
        substeps: int = 4,
        dt: float = 1.0 / 60.0,
    ) -> np.ndarray:
        """Accumulate/decumulate rest-volume on the whole anatomical fat pad under `hit`."""
        atlas = self.atlas
        # Find the skin vertex directly under the cursor dot
        d2_skin = np.einsum("ij,ij->i", atlas.rest - hit[None, :], atlas.rest - hit[None, :])
        nearest = int(d2_skin.argmin())

        cheek, jaw, chin = atlas.regions.T
        influences = atlas.compartments[nearest]
        neck = atlas.neck_fat
        neck_hit = float(neck[nearest]) if neck is not None else 0.0
        total_hit = float(influences.sum()) + neck_hit
        if total_hit <= 1e-6:
            return self.evaluate_skin()

        # Whole-pad anatomical mask (no circular radius cutoff)
        overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
        facial_pad = overlap * np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0.0, 1.0))
        neck_mix = neck_hit / total_hit
        neck_pad = (neck * neck_hit) if (neck is not None and neck_hit > 0.0) else 0.0
        skin_pad_w = ((1.0 - neck_mix) * facial_pad + neck_mix * neck_pad).astype(np.float32)
        # Strictly isolate to the clicked fat compartment so volume never leaks into
        # neighboring pads (mirror activates the symmetric contralateral pad cleanly).
        target_pad = int(self.skin_pad_id[nearest])
        if target_pad >= 0:
            skin_pad_w = np.where(self.skin_pad_id == target_pad, skin_pad_w, 0.0).astype(np.float32)
        peak = float(skin_pad_w.max())
        if peak <= 1e-6:
            return self.evaluate_skin()
        skin_pad_w /= peak
        skin_pad_w = self._apply_mirror_skin_weights(skin_pad_w, mirror)

        raw_cage_w = skin_pad_w[self.nearest_skin]
        active_pads = np.unique(self.skin_pad_id[skin_pad_w > 1e-4])
        if len(active_pads) > 0:
            raw_cage_w = np.where(np.isin(self.cage_pad_id, active_pads), raw_cage_w, 0.0).astype(np.float32)
        cage_pad_w = self._smooth_cage_field(raw_cage_w, passes=3, same_pad_only=True)
        # Weight fat growth toward the superficial subcutaneous layer, and keep
        # inter-compartmental fibrous septum walls locked (zero inflation).
        tet_pad_w = (cage_pad_w[self.cage_tets].mean(axis=1) * (0.35 + 0.65 * self.tet_superficial)).astype(np.float32)
        tet_pad_w = np.where(self.tet_is_septum, 0.0, tet_pad_w).astype(np.float32)

        inten = float(max(0.1, min(100.0, intensity)))
        delta_g = np.clip(strength * 0.22 * inten * tet_pad_w, -1.2, 2.2)
        if not np.any(np.abs(delta_g) > 1e-6):
            return self.evaluate_skin()

        # Ramp large volume changes in safe increments (<= 0.35 per chunk) so high Int
        # produces dramatic, stable fat growth in a single drag with zero tet inversion.
        old_g = self.tet_fat_growth.copy()
        target_g = np.clip(old_g + delta_g, 0.45, 3.20)
        total_dg = target_g - old_g
        max_dg = float(np.max(np.abs(total_dg)))
        if max_dg <= 1e-6:
            return self.evaluate_skin()
        n_chunks = max(1, min(8, int(np.ceil(max_dg / 0.35))))
        chunk_substeps = max(2, int(np.ceil(substeps / n_chunks)))
        out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
        local_d = np.maximum(atlas.depth[self.nearest_skin].astype(np.float32), 1e-4)
        free = (~self.pinned).astype(np.float32)
        cage_dg = np.clip(strength * 0.22 * inten * cage_pad_w, -1.2, 2.2) / float(n_chunks)
        out = None
        for ci in range(n_chunks):
            frac = float(ci + 1) / float(n_chunks)
            self.tet_fat_growth = old_g + total_dg * frac
            self._poses_dirty = True
            q_curr = self.state_0.particle_q.numpy().copy()
            q_curr += (cage_dg * local_d * 0.55 * free)[:, None] * out_nrm
            self.state_0.particle_q.assign(q_curr.astype(np.float32))
            out = self._upload_and_step(chunk_substeps, dt)
        return out

    def _expand_external_muscle_body(self, body, delta_s: float) -> np.ndarray | None:
        """Expand/contract an imported muscle mesh radially around its fiber axis
        (preserving bone origin/insertion ends) and return the cage push vector.
        """
        if body.rest_verts is None or len(body.rest_verts) == 0:
            return None
        old_s = float(body.muscle_scale)
        new_s = float(np.clip(old_s + delta_s, 0.55, 3.0))
        ds = new_s - old_s
        if abs(ds) <= 1e-5:
            return None
        body.muscle_scale = new_s
        ctr = body.center
        ax = body.fiber_axis
        hlen = max(float(body.half_len), 0.008)
        # 1. Deform the imported muscle mesh itself (live vMusc feedback)
        rel_m = body.rest_verts - ctr[None, :]
        along_m = rel_m @ ax
        u_m = np.clip(np.abs(along_m) / hlen, 0.0, 1.0)
        belly_m = ((1.0 - u_m * u_m) ** 2).astype(np.float32)
        rad_m = rel_m - along_m[:, None] * ax[None, :]
        body.verts = (ctr[None, :] + along_m[:, None] * ax[None, :] + rad_m * (1.0 + (new_s - 1.0) * belly_m)[:, None]).astype(np.float32)

        # 2. Push overlying soft-body cage vertices outward from the expanded muscle
        rel_c = self.cage_verts - ctr[None, :]
        along_c = rel_c @ ax
        u_c = np.clip(np.abs(along_c) / (hlen * 1.15), 0.0, 1.0)
        rad_c = rel_c - along_c[:, None] * ax[None, :]
        rad_len = np.linalg.norm(rad_c, axis=1)
        m_rad = max(float(np.max(body.radii)), 0.008)
        prox = np.exp(-((rad_len / (m_rad * 1.65)) ** 2)).astype(np.float32)
        belly_c = ((1.0 - u_c * u_c) ** 2).astype(np.float32) * prox
        rad_dir = rad_c / np.maximum(rad_len[:, None], 1e-6)
        out_nrm = self.atlas.normals[self.nearest_skin].astype(np.float32)
        push_dir = 0.65 * rad_dir + 0.35 * out_nrm
        push_dir /= np.maximum(np.linalg.norm(push_dir, axis=1, keepdims=True), 1e-6)
        free = (~self.pinned).astype(np.float32)
        return ((ds * m_rad * 0.55 * belly_c * free)[:, None] * push_dir).astype(np.float32)

    def paint_muscle_and_solve(
        self,
        hit: np.ndarray,
        radius: float,
        strength: float,
        *,
        intensity: float = 1.0,
        mirror: bool = False,
        substeps: int = 4,
        dt: float = 1.0 / 60.0,
    ) -> np.ndarray:
        """Accumulate/decumulate anisotropic cross-section growth on the muscle under `hit`."""
        atlas = self.atlas
        d2_skin = np.einsum("ij,ij->i", atlas.rest - hit[None, :], atlas.rest - hit[None, :])
        nearest = int(d2_skin.argmin())

        picked = atlas.compartments[nearest]
        total_p = float(picked.sum())
        if total_p <= 1e-6:
            return self.evaluate_skin()

        dom_idx = int(np.argmax(picked))
        fiber_axis = atlas.axes[dom_idx].astype(np.float32)
        f_len = float(np.linalg.norm(fiber_axis))
        if f_len > 1e-6:
            fiber_axis = fiber_axis / f_len
        else:
            fiber_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        # Whole-muscle compartment weight with smooth tendon attachment taper
        skin_m_w = (atlas.compartments @ (picked / total_p)).astype(np.float32)
        if atlas.attachment_weights is not None:
            attach = atlas.attachment_weights[:, dom_idx].astype(np.float32)
            skin_m_w *= attach ** 2 * (3.0 - 2.0 * attach)
        peak = float(skin_m_w.max())
        if peak <= 1e-6:
            return self.evaluate_skin()
        skin_m_w /= peak
        skin_m_w = self._apply_mirror_skin_weights(skin_m_w, mirror)

        cage_m_w = self._smooth_cage_field(skin_m_w[self.nearest_skin], passes=3)
        # Weight muscle growth toward the deeper stiffer layer so muscle pushes fat & skin outward
        tet_m_w = (cage_m_w[self.cage_tets].mean(axis=1) * (1.0 - 0.55 * self.tet_superficial)).astype(np.float32)

        inten = float(max(0.1, min(100.0, intensity)))
        delta_s = float(np.clip(strength * 0.22 * inten, -1.0, 1.8))
        if abs(delta_s) <= 1e-5:
            return self.evaluate_skin()

        # 0. If an external écorché with real muscle meshes is loaded, pick and expand
        #    the imported muscle mesh under `hit` (plus its symmetric L/R mirror) directly.
        if self._has_external_ecorche:
            ext_muscles = [b for b in self.ecorche_bodies if b.kind == "muscle" and b.is_external]
            if ext_muscles:
                m_ctrs = np.asarray([b.center for b in ext_muscles], dtype=np.float32)
                idx_m = int(np.argmin(np.linalg.norm(m_ctrs - hit[None, :], axis=1)))
                targets = [ext_muscles[idx_m]]
                if mirror:
                    x_mid = float(0.5 * (atlas.rest[:, 0].min() + atlas.rest[:, 0].max()))
                    mir_ctr = m_ctrs[idx_m].copy()
                    mir_ctr[0] = 2.0 * x_mid - mir_ctr[0]
                    idx_mir = int(np.argmin(np.linalg.norm(m_ctrs - mir_ctr[None, :], axis=1)))
                    if idx_mir != idx_m:
                        targets.append(ext_muscles[idx_mir])
                q_curr = self.state_0.particle_q.numpy().copy()
                pushed = False
                for tb in targets:
                    p_vec = self._expand_external_muscle_body(tb, delta_s)
                    if p_vec is not None:
                        q_curr += p_vec
                        pushed = True
                if pushed:
                    self.state_0.particle_q.assign(q_curr.astype(np.float32))
                    return self._upload_and_step(substeps, dt)

        # 1. Expand/contract the hidden virtual solid muscle volume according to its
        #    anatomical architecture ('fusiform', 'block', or 'sheet') while strictly
        #    preserving its origin & insertion endpoints.
        kinds = getattr(atlas, "compartment_kinds", None)
        m_kind = kinds[dom_idx] if (kinds is not None and dom_idx < len(kinds)) else "fusiform"
        if dom_idx < len(self._muscle_capsules) and self._muscle_capsules[dom_idx] is not None:
            old_scale = float(self.muscle_scale[dom_idx])
            new_scale = float(np.clip(old_scale + delta_s, 0.45, 3.50))
            ds_applied = new_scale - old_scale
            self.muscle_scale[dom_idx] = new_scale
            if abs(ds_applied) > 1e-5:
                ctr, cap_axis, half_len, rest_r = self._muscle_capsules[dom_idx]
                rel_c = self.cage_verts - ctr[None, :]
                along_c = rel_c @ cap_axis
                u_len = np.clip(np.abs(along_c) / half_len, 0.0, 1.0)
                radial_c = rel_c - along_c[:, None] * cap_axis[None, :]
                rad_len = np.linalg.norm(radial_c, axis=1)
                rad_dir = radial_c / np.maximum(rad_len[:, None], 1e-6)
                out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
                free = (~self.pinned).astype(np.float32)

                if m_kind == "ab":
                    # Differentiated rectus abdominis belly: crisp rounded pillow with
                    # sharp tendinous-intersection & linea alba grooves
                    belly_profile = ((1.0 - u_len * u_len) ** 1.5).astype(np.float32)
                    push_dir = 0.25 * rad_dir + 0.75 * out_nrm
                    push_dir /= np.maximum(np.linalg.norm(push_dir, axis=1, keepdims=True), 1e-6)
                    gain = 0.55
                elif m_kind == "block":
                    # Broad/pennate block (masseter, pecs, traps, lats, abs): wide plateau
                    belly_profile = ((1.0 - (u_len ** 4)) ** 2).astype(np.float32)
                    push_dir = 0.55 * rad_dir + 0.45 * out_nrm
                    push_dir /= np.maximum(np.linalg.norm(push_dir, axis=1, keepdims=True), 1e-6)
                    gain = 0.50
                elif m_kind == "sheet":
                    # Facial expression sheet (cheek): broad, gentle outward thickening
                    belly_profile = (1.0 - u_len * u_len).astype(np.float32)
                    push_dir = out_nrm
                    gain = 0.32
                else:
                    # Fusiform / strap belly (SCM, biceps, triceps, quads, calves): tapered tendons
                    belly_profile = ((1.0 - u_len * u_len) ** 2).astype(np.float32)
                    # Bias outward away from bone floor
                    push_dir = 0.75 * rad_dir + 0.25 * out_nrm
                    push_dir /= np.maximum(np.linalg.norm(push_dir, axis=1, keepdims=True), 1e-6)
                    gain = 0.45

                push = (ds_applied * rest_r * gain * belly_profile * cage_m_w * free)[:, None] * push_dir
                q_curr = self.state_0.particle_q.numpy().copy()
                q_curr += push.astype(np.float32)
                self.state_0.particle_q.assign(q_curr)

        # 2. Also update deep-layer anisotropic rest-shape so VBD holds the expanded solid volume
        step_s = 1.0 + np.clip(delta_s * tet_m_w, -0.30, 0.35)
        active = np.abs(step_s - 1.0) > 1e-5
        if np.any(active):
            uu = np.outer(fiber_axis, fiber_axis).astype(np.float32)
            eye_minus_uu = (np.eye(3, dtype=np.float32) - uu)[None, :, :]
            inv_s = (1.0 / step_s[active])[:, None, None]
            g_step_inv = uu[None, :, :] + inv_s * eye_minus_uu
            updated = self.tet_muscle_g_inv[active] @ g_step_inv
            det_u = np.linalg.det(updated)
            valid = np.isfinite(det_u) & (det_u >= 0.30) & (det_u <= 2.4)
            active_idx = np.flatnonzero(active)
            self.tet_muscle_g_inv[active_idx[valid]] = updated[valid]
            self._poses_dirty = True

        return self._upload_and_step(substeps, dt)

    def paint_skin_stretch_and_solve(
        self,
        hit: np.ndarray,
        radius: float,
        strength: float,
        *,
        intensity: float = 1.0,
        mirror: bool = False,
        substeps: int = 6,
        dt: float = 1.0 / 60.0,
    ) -> np.ndarray:
        """Increase skin stretch/laxity (drag right, >0) or tighten/retract sagged skin (drag left, <0)."""
        atlas = self.atlas
        d2_skin = np.einsum("ij,ij->i", atlas.rest - hit[None, :], atlas.rest - hit[None, :])
        nearest = int(d2_skin.argmin())

        cheek, jaw, chin = atlas.regions.T
        influences = atlas.compartments[nearest]
        neck = atlas.neck_fat
        neck_hit = float(neck[nearest]) if neck is not None else 0.0
        total_hit = float(influences.sum()) + neck_hit
        if total_hit <= 1e-6:
            return self.evaluate_skin()

        overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
        facial_pad = overlap * np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0.0, 1.0))
        neck_mix = neck_hit / total_hit
        neck_pad = (neck * neck_hit) if (neck is not None and neck_hit > 0.0) else 0.0
        skin_w = ((1.0 - neck_mix) * facial_pad + neck_mix * neck_pad).astype(np.float32)
        peak = float(skin_w.max())
        if peak <= 1e-6:
            return self.evaluate_skin()
        skin_w /= peak
        skin_w = self._apply_mirror_skin_weights(skin_w, mirror)

        cage_w = self._smooth_cage_field(skin_w[self.nearest_skin], passes=3)
        free = ~self.pinned
        cage_w = np.where(free, cage_w, 0.0).astype(np.float32)
        if not np.any(cage_w > 1e-4):
            return self.evaluate_skin()

        inten = float(max(0.1, min(100.0, intensity)))
        amt = float(np.clip(abs(strength) * 0.25 * inten, 0.0, 0.92))
        q_curr = self.state_0.particle_q.numpy().copy()

        if strength < 0.0:
            # Drag left: retract only the downward gravity-sag component along g_dir
            # while preserving all outward fat and muscle volume.
            g_u = self._g_dir.astype(np.float32)
            disp = q_curr - self.cage_verts
            sag_proj = np.maximum(0.0, disp @ g_u)
            retract = np.clip(amt * cage_w, 0.0, 0.95)
            q_new = q_curr - (retract * sag_proj)[:, None] * g_u[None, :]
            self.state_0.particle_q.assign(q_new.astype(np.float32))
            saved_g = self._gravity_strength
            self.set_gravity_strength(0.0)
            out = self._upload_and_step(substeps, dt)
            self.set_gravity_strength(saved_g)
            return out
        else:
            # Drag right: stretch/loosen skin downward along gravity between pinned landmarks
            stretch_dist = float(self.cage["cell_size"]) * 1.4 * amt
            q_new = q_curr + (cage_w * stretch_dist)[:, None] * self._g_dir.astype(np.float32)[None, :]
            self.state_0.particle_q.assign(q_new.astype(np.float32))
            return self._upload_and_step(substeps, dt)

    def apply_global_and_solve(
        self,
        tool: str,
        amount: float,
        *,
        intensity: float = 1.0,
        substeps: int = 10,
        dt: float = 1.0 / 60.0,
    ) -> np.ndarray:
        """Apply the selected anatomy brush ('fat', 'muscle', or 'skinStretch') to all groups at once."""
        if abs(amount) <= 1e-5:
            return self.evaluate_skin()
        inten = float(max(0.1, min(100.0, intensity)))
        atlas = self.atlas

        if tool == "fat":
            tet_w = (self.tet_fat_w * (0.35 + 0.65 * self.tet_superficial)).astype(np.float32)
            tet_w = np.where(self.tet_is_septum, 0.0, tet_w).astype(np.float32)
            delta_g = np.clip(amount * 0.22 * inten * tet_w, -1.2, 2.2)
            old_g = self.tet_fat_growth.copy()
            target_g = np.clip(old_g + delta_g, 0.45, 3.20)
            total_dg = target_g - old_g
            max_dg = float(np.max(np.abs(total_dg)))
            if max_dg <= 1e-6:
                return self.evaluate_skin()
            n_chunks = max(1, min(8, int(np.ceil(max_dg / 0.35))))
            chunk_substeps = max(2, int(np.ceil(substeps / n_chunks)))
            out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
            local_d = np.maximum(atlas.depth[self.nearest_skin].astype(np.float32), 1e-4)
            free = (~self.pinned).astype(np.float32)
            cage_fw = self._smooth_cage_field(
                np.clip(atlas.regions[:, 0] + 0.35 * (atlas.regions[:, 1] + atlas.regions[:, 2]), 0.0, 1.0)[self.nearest_skin],
                passes=2,
            )
            step_g_cage = np.clip(amount * 0.22 * inten * cage_fw, -1.2, 2.2) / float(n_chunks)
            out = None
            for ci in range(n_chunks):
                frac = float(ci + 1) / float(n_chunks)
                self.tet_fat_growth = old_g + total_dg * frac
                self._poses_dirty = True
                q_curr = self.state_0.particle_q.numpy().copy()
                q_curr += (step_g_cage * local_d * 0.55 * free)[:, None] * out_nrm
                self.state_0.particle_q.assign(q_curr.astype(np.float32))
                out = self._upload_and_step(chunk_substeps, dt)
            return out

        if tool == "muscle":
            delta_s = float(np.clip(amount * 0.22 * inten, -1.0, 1.8))
            kinds = getattr(atlas, "compartment_kinds", None)
            out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
            free = (~self.pinned).astype(np.float32)
            q_curr = self.state_0.particle_q.numpy().copy()
            total_push = np.zeros_like(q_curr)
            for ci, cap in enumerate(self._muscle_capsules):
                if cap is None:
                    continue
                old_scale = float(self.muscle_scale[ci])
                new_scale = float(np.clip(old_scale + delta_s, 0.60, 2.20))
                ds_applied = new_scale - old_scale
                self.muscle_scale[ci] = new_scale
                if abs(ds_applied) <= 1e-5:
                    continue
                ctr, cap_axis, half_len, rest_r = cap
                cw = atlas.compartments[:, ci].astype(np.float32)
                peak = float(cw.max())
                if peak <= 1e-6:
                    continue
                cage_m_w = self._smooth_cage_field((cw / peak)[self.nearest_skin], passes=2)
                rel_c = self.cage_verts - ctr[None, :]
                along_c = rel_c @ cap_axis
                u_len = np.clip(np.abs(along_c) / half_len, 0.0, 1.0)
                radial_c = rel_c - along_c[:, None] * cap_axis[None, :]
                rad_dir = radial_c / np.maximum(np.linalg.norm(radial_c, axis=1, keepdims=True), 1e-6)
                m_kind = kinds[ci] if (kinds is not None and ci < len(kinds)) else "fusiform"
                if m_kind == "ab":
                    belly_profile = ((1.0 - u_len * u_len) ** 1.5).astype(np.float32)
                    push_dir = 0.25 * rad_dir + 0.75 * out_nrm
                    gain = 0.45
                elif m_kind == "block":
                    belly_profile = ((1.0 - (u_len ** 4)) ** 2).astype(np.float32)
                    push_dir = 0.55 * rad_dir + 0.45 * out_nrm
                    gain = 0.40
                elif m_kind == "sheet":
                    belly_profile = (1.0 - u_len * u_len).astype(np.float32)
                    push_dir = out_nrm
                    gain = 0.25
                else:
                    belly_profile = ((1.0 - u_len * u_len) ** 2).astype(np.float32)
                    push_dir = 0.75 * rad_dir + 0.25 * out_nrm
                    gain = 0.38
                push_dir /= np.maximum(np.linalg.norm(push_dir, axis=1, keepdims=True), 1e-6)
                total_push += (ds_applied * rest_r * gain * belly_profile * cage_m_w * free)[:, None] * push_dir
            q_curr += total_push.astype(np.float32)
            self.state_0.particle_q.assign(q_curr)
            return self._upload_and_step(substeps, dt)

        if tool == "skinStretch":
            free = (~self.pinned).astype(np.float32)
            amt = float(np.clip(abs(amount) * 0.25 * inten, 0.0, 0.92))
            q_curr = self.state_0.particle_q.numpy().copy()
            if amount < 0.0:
                g_u = self._g_dir.astype(np.float32)
                disp = q_curr - self.cage_verts
                sag_proj = np.maximum(0.0, disp @ g_u)
                retract = np.clip(amt * free, 0.0, 0.95)
                q_new = q_curr - (retract * sag_proj)[:, None] * g_u[None, :]
                self.state_0.particle_q.assign(q_new.astype(np.float32))
                saved_g = self._gravity_strength
                self.set_gravity_strength(0.0)
                out = self._upload_and_step(substeps, dt)
                self.set_gravity_strength(saved_g)
                return out
            stretch_dist = float(self.cage["cell_size"]) * 1.4 * amt
            q_new = q_curr + (free * stretch_dist)[:, None] * self._g_dir.astype(np.float32)[None, :]
            self.state_0.particle_q.assign(q_new.astype(np.float32))
            return self._upload_and_step(substeps, dt)

        return self.evaluate_skin()
