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
        anatomical_mesh_id: wp.uint64,
        anatomical_muscle_id: wp.uint64,
        g_dir: wp.vec3,
        max_sag: float,
    ):
        i = wp.tid()
        if pinned[i] != 0:
            q[i] = q_rest[i]
            return
        pos = q[i]
        rest_pos = q_rest[i]
        bn = bone_n[i]
        # 1. Graded elastic retaining-ligament tether: resists tangential/gravity slip and
        # outward ballooning at fascial anchors (linea alba, sternum, joints), without
        # pulling inward fat-loss / muscle-wasting back out into mid-air.
        lw = ligament_w[i]
        if lw > 0.01:
            k_lig = wp.min(lw * lw * 0.22, 0.35)
            disp_l = pos - rest_pos
            dn_l = wp.dot(disp_l, bn)
            dt_l = disp_l - bn * dn_l
            if dn_l > 0.0:
                pos = pos - disp_l * k_lig
            else:
                pos = pos - dt_l * k_lig
        # 2. Inner bone collider: use actual fitted 3D bone + muscle BVHs when registered,
        # falling back to the smooth offset plane / skull primitives otherwise.
        if anatomical_mesh_id == wp.uint64(0):
            sd = wp.dot(pos - bone_p[i], bn)
            if sd < 0.0:
                pos = pos - bn * sd
        if n_skull > 0:
            res = _skull_sdf_and_normal(pos, skull_ctrs, skull_inv_r, n_skull)
            if res[3] < 0.0:
                sn = wp.vec3(res[0], res[1], res[2])
                pos = pos - sn * res[3]
        if anatomical_mesh_id != wp.uint64(0):
            contact = wp.mesh_query_point_sign_normal(anatomical_mesh_id, pos, 0.04)
            if contact.result and contact.sign < 0.0:
                surface = wp.mesh_eval_position(anatomical_mesh_id, contact.face, contact.u, contact.v)
                depth = wp.max(0.0, -wp.dot(pos - surface, bn))
                rest_contact = wp.mesh_query_point_sign_normal(anatomical_mesh_id, rest_pos, 0.04)
                if rest_contact.result and rest_contact.sign < 0.0:
                    rest_surface = wp.mesh_eval_position(anatomical_mesh_id, rest_contact.face, rest_contact.u, rest_contact.v)
                    depth = wp.max(0.0, depth - wp.max(0.0, -wp.dot(rest_pos - rest_surface, bn)))
                pos = pos + bn * wp.min(depth, 0.012)
        if anatomical_muscle_id != wp.uint64(0):
            m_contact = wp.mesh_query_point_no_sign(anatomical_muscle_id, pos, 0.04)
            if m_contact.result:
                m_surface = wp.mesh_eval_position(anatomical_muscle_id, m_contact.face, m_contact.u, m_contact.v)
                h_m = wp.dot(pos - m_surface, bn)
                h_m_rest = wp.dot(rest_pos - m_surface, bn)
                floor_m = wp.min(0.0, h_m_rest)
                if h_m < floor_m:
                    pos = pos + bn * wp.min(floor_m - h_m, 0.012)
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
        use_bone_plane: int,
        ligament_w: wp.array(dtype=wp.float32),
        skin_lean: wp.array(dtype=wp.float32),
        skin_pinned: wp.array(dtype=wp.int32),
        adj_off: wp.array(dtype=wp.int32),
        adj_nbr: wp.array(dtype=wp.int32),
        adj_rest_len: wp.array(dtype=wp.float32),
        stretch_stiffness: float,
        skin_tension: float,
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

        # Tension-driven elastic skin recoil: as fat drops (lean -> 1), higher Tens
        # retracts skin snugly into muscle/rib grooves; lower Tens keeps it looser.
        lean_i = wp.clamp(skin_lean[i], 0.0, 1.0)
        retract = wp.clamp(lean_i * wp.clamp(0.65 + 0.35 * skin_tension, 0.45, 1.35), 0.0, 1.0)
        len_scale = 1.0 - 0.38 * retract

        # In-plane stretch conservation + membrane bending fairing
        acc_stretch = wp.vec3(0.0, 0.0, 0.0)
        acc_avg = wp.vec3(0.0, 0.0, 0.0)
        for e in range(start, end):
            j = adj_nbr[e]
            xj = q_in[j]
            acc_avg = acc_avg + xj
            d = xi - xj
            dist = wp.length(d)
            l0 = adj_rest_len[e] * len_scale
            if dist > 1e-6:
                acc_stretch = acc_stretch + (xj + d * (l0 / dist))
            else:
                acc_stretch = acc_stretch + xi
        inv_deg = 1.0 / float(deg)
        p_stretch = acc_stretch * inv_deg
        p_avg = acc_avg * inv_deg

        # Keep smooth membrane fairing while letting retracted skin resolve muscle/rib contours
        w_s = wp.clamp(stretch_stiffness, 0.10, 0.55) * (1.0 - 0.35 * retract)
        w_b = 0.28 - 0.12 * retract
        x_prop = xi + (p_stretch - xi) * w_s + (p_avg - xi) * w_b

        # One-sided coupled wrapping contact over deformed tissue + underlying anatomy:
        #   - Inward (dn < 0): firm push-out so skin never penetrates fat, muscle, or bone
        #   - Outward (dn >= 0): drops from 0.65 (soft bridging) to ~0.18 (snug muscle retraction)
        xt = x_target[i]
        nt = n_target[i]
        dx = x_prop - xt
        dn = wp.dot(dx, nt)
        dt = dx - nt * dn
        lw = ligament_w[i]
        t_keep = 1.0 - wp.clamp(0.14 + 0.72 * lw, 0.14, 0.92)
        out_keep = 0.65 * (1.0 - 0.72 * retract)
        dn_keep = wp.where(dn < 0.0, dn * 0.06, dn * out_keep)
        x_new = xt + nt * dn_keep + dt * t_keep

        # Fallback per-vertex inner bone plane guard only when no 3D anatomical BVH is active
        if use_bone_plane != 0:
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

    @wp.kernel
    def anatomy_skin_drape_kernel(
        x_io: wp.array(dtype=wp.vec3),
        x_target: wp.array(dtype=wp.vec3),
        x_rest: wp.array(dtype=wp.vec3),
        n_target: wp.array(dtype=wp.vec3),
        skin_pinned: wp.array(dtype=wp.int32),
        skin_lean: wp.array(dtype=wp.float32),
        skin_clearance: wp.array(dtype=wp.float32),
        skin_muscle_disp: wp.array(dtype=wp.float32),
        ligament_w: wp.array(dtype=wp.float32),
        g_dir: wp.vec3,
        sag_scale: float,
        skin_thickness: float,
    ):
        i = wp.tid()
        if skin_pinned[i] != 0:
            return
        pos = x_io[i]
        rest_i = x_rest[i]
        nt = n_target[i]
        lean = wp.clamp(skin_lean[i], 0.0, 1.0)
        m_disp = skin_muscle_disp[i]

        # Rest clearance from skin to underlying rest muscle/bone, shifted by live muscle
        # hypertrophy (+m_disp pushes floor outward) or wasting (-m_disp drops floor inward).
        base_clear = wp.max(0.0, skin_clearance[i] - skin_thickness)
        floor_pt = rest_i - nt * base_clear + nt * m_disp

        # Also shift the VBD soft-body position by the underlying muscle volume change
        pos_m = pos + nt * (m_disp * 0.65)
        h_above = wp.dot(pos_m - floor_pt, nt)
        if h_above < 0.0:
            # 1-sided normal collision: skin never sinks below the muscle/bone envelope
            new_pos = pos_m - nt * h_above
        elif lean > 0.01 or m_disp < -0.0005:
            # Settle radially toward the anatomical envelope when fat is lost OR muscle wastes,
            # plus add elastic downward gravity sag proportional to lost tissue thickness.
            waste_lean = wp.clamp(-m_disp / wp.max(base_clear + 0.012, 0.012), 0.0, 0.92)
            eff_lean = wp.clamp(wp.max(lean * 0.96, waste_lean), 0.0, 0.96)
            inward = pos_m - nt * (h_above * eff_lean)
            lost_d = wp.max(0.0, wp.dot(rest_i - inward, nt))
            free_sag = 1.0 - wp.clamp(ligament_w[i], 0.0, 0.92)
            g_tan = g_dir - nt * wp.min(0.0, wp.dot(g_dir, nt))
            sag_dist = wp.min(lost_d * sag_scale * free_sag, 0.024)
            new_pos = inward + g_tan * sag_dist
        elif wp.abs(m_disp) > 0.0002:
            new_pos = pos_m
        else:
            return
        x_io[i] = new_pos
        x_target[i] = new_pos

    _WARP_KERNELS_CACHE = (
        bone_sdf_and_ligament_tether_kernel,
        coupled_skin_shell_step_kernel,
        skin_self_collision_kernel,
        skin_wrinkle_strain_kernel,
        bary_embed_skin_kernel,
        skin_seam_smooth_kernel,
        anatomy_skin_drape_kernel,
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

    max_active_voxels = 7500 if max_ext > 0.6 else 4000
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

    # Hard pins (mass = 0) anchor the internal skeleton core of every segment (including
    # thin forearms, wrists, hands, and ankles whose radius is smaller than 0.65 * h)
    # so limbs never droop as unanchored cantilevers, while keeping outer skin-facing
    # voxel corners free to expand and contract.
    if max_ext > 0.6:
        pin_depth = np.maximum(0.65 * local_depth, 0.22 * h)
        pinned = signed_dist <= (-pin_depth)
        if skin_fat_weight is not None:
            fw_p = np.asarray(skin_fat_weight, dtype=np.float32)[nearest_skin]
            # Anchor distal low-fat extremities (fingers/hands/toes) at their core so fingernails never shear
            pinned = pinned | ((fw_p <= 0.26) & (signed_dist <= 0.15 * h))
    else:
        pin_depth = np.maximum(0.78 * local_depth, 0.55 * h)
        pinned = smooth_sd <= (-pin_depth)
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
        # Load external/procedural écorché first so the volumetric tissue cage depth
        # can be driven directly by the real skin-to-écorché subcutaneous gap.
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
            ef_d = compute_skin_to_ecorche_fat_depth(
                atlas.rest,
                self.ecorche_bodies,
                max_depth=0.025 if extent <= 0.6 else 0.055,
            )
            if ef_d is not None:
                # Cap against local cross-sectional atlas.depth * 1.65 so thin fingers,
                # wrists, and regions past the Z-Anatomy neck cutoff (where unsigned
                # query hits max_depth) never collapse past their bone centerline.
                if extent > 0.6:
                    max_local = np.maximum(atlas.depth * 1.65, 0.0035).astype(np.float32)
                    ef_d = np.minimum(ef_d, max_local)
                self.ecorche_fat_depth = ef_d
        self.tissue_depth = self.ecorche_fat_depth if self.ecorche_fat_depth is not None else atlas.depth

        # Body joint creases and tendons are already moderated by cage_ligament_w
        # and the fitted anatomical bone collider; hard-pinning them on the coarse
        # cage freezes large bands of the torso and limbs.
        tendon_pin = None
        self.boundary_pin = find_open_boundary_vertices(tris, len(atlas.rest))
        skin_ligament = getattr(atlas, "ligament", None)
        cage = build_coarse_tet_cage(
            atlas.rest,
            atlas.normals,
            self.tissue_depth,
            skin_protection=atlas.protection,
            skin_fat_weight=fat_map,
            skin_muscle_weight=muscle_map,
            skin_tendon_pin=tendon_pin,
            skin_boundary_pin=self.boundary_pin,
            skin_ligament=skin_ligament,
            skin_cartilage=atlas.cartilage if extent <= 0.6 else None,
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
        # Blend the real skin-to-écorché subcutaneous gap into per-tet fat weights.
        if self.ecorche_fat_depth is not None:
            ef_d = self.ecorche_fat_depth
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
        # Identify fibrous septum boundaries separating distinct facial fat compartments.
        # On the body (extent > 0.6), compartments are fine-grained per-segment regions so
        # marking inter-compartment coarse tets as locked septa would zero out most of the body.
        tet_pids = self.cage_pad_id[self.cage_tets]
        if extent <= 0.6:
            self.tet_is_septum = (
                (tet_pids.min(axis=1) != tet_pids.max(axis=1))
                & (tet_pids.max(axis=1) >= 0)
            )
        else:
            self.tet_is_septum = np.zeros(len(self.cage_tets), dtype=bool)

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

        eff_tri_k = float(tri_ke) if extent <= 0.6 else 10.0
        eff_tri_ka = float(tri_ka) if extent <= 0.6 else 10.0
        eff_edge_k = float(edge_ke) if extent <= 0.6 else 8.0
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
            k_damp=1.8,
            tri_ke=eff_tri_k,
            tri_ka=eff_tri_ka,
            tri_kd=0.6,
            add_surface_mesh_edges=True,
            edge_ke=eff_edge_k,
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
            particle_enable_self_contact=(extent <= 0.6),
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
            self._k_anatomy_drape,
        ) = _get_tissue_warp_kernels(wp)
        self._skin_tet_v_wp = wp.array(self.skin_tet_v.astype(np.int32), dtype=wp.vec4i, device=self._dev)
        self._skin_bary_wp = wp.array(self.skin_bary.astype(np.float32), dtype=wp.vec4, device=self._dev)
        self._cage_rest_wp = wp.array(self.cage_verts, dtype=wp.vec3, device=self._dev)
        self._cage_pinned_wp = wp.array(self.pinned.astype(np.int32), dtype=wp.int32, device=self._dev)
        self._cage_lig_wp = wp.array(self.cage_ligament_w, dtype=wp.float32, device=self._dev)
        self._cage_bone_p_wp = wp.array(self.bone_p, dtype=wp.vec3, device=self._dev)
        self._cage_bone_n_wp = wp.array(self.bone_n, dtype=wp.vec3, device=self._dev)
        bone_bodies = [b for b in self.ecorche_bodies if b.kind == "bone"]
        registered_bones = [b for b in bone_bodies if getattr(b, "is_registered", False)]
        self._anatomical_bone_mesh = None
        self._anatomical_bone_mesh_id = wp.uint64(0)
        if registered_bones:
            triangles = []
            cursor = 0
            for body in registered_bones:
                triangles.append(body.tris + cursor)
                cursor += len(body.verts)
            self._anatomical_bone_pts = wp.array(np.concatenate([b.verts for b in registered_bones]), dtype=wp.vec3, device=self._dev)
            self._anatomical_bone_idx = wp.array(np.concatenate(triangles).ravel(), dtype=wp.int32, device=self._dev)
            self._anatomical_bone_mesh = wp.Mesh(points=self._anatomical_bone_pts, indices=self._anatomical_bone_idx)
            self._anatomical_bone_mesh_id = self._anatomical_bone_mesh.id
            # The actual fitted bone surfaces replace the approximate skull
            # ellipsoids for the registered template, including long bones.
            skull_ctrs = np.zeros((1, 3), dtype=np.float32)
            skull_inv_r = np.ones((1, 3), dtype=np.float32)
            n_skull = 0
        elif bone_bodies:
            skull_ctrs = np.asarray([b.center for b in bone_bodies], dtype=np.float32)
            skull_inv_r = np.asarray([1.0 / np.maximum(b.radii, 0.005) for b in bone_bodies], dtype=np.float32)
            n_skull = len(bone_bodies)
        else:
            skull_ctrs, skull_inv_r, n_skull = _fit_anatomical_skull_primitives(atlas)
        registered_muscles = [b for b in self.ecorche_bodies if b.kind == "muscle" and getattr(b, "is_registered", False)]
        self._registered_muscles = registered_muscles
        self._anatomical_muscle_mesh = None
        self._anatomical_muscle_mesh_id = wp.uint64(0)
        if registered_muscles:
            m_tris = []
            cursor = 0
            for body in registered_muscles:
                m_tris.append(body.tris + cursor)
                cursor += len(body.verts)
            self._anatomical_muscle_pts = wp.array(np.concatenate([b.verts for b in registered_muscles]).astype(np.float32), dtype=wp.vec3, device=self._dev)
            self._anatomical_muscle_idx = wp.array(np.concatenate(m_tris).ravel().astype(np.int32), dtype=wp.int32, device=self._dev)
            self._anatomical_muscle_mesh = wp.Mesh(points=self._anatomical_muscle_pts, indices=self._anatomical_muscle_idx)
            self._anatomical_muscle_mesh_id = self._anatomical_muscle_mesh.id
        self._skin_lean_wp = wp.zeros(len(atlas.rest), dtype=wp.float32, device=self._dev)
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
            sb_p = (atlas.rest - atlas.normals * (0.90 * np.maximum(self.tissue_depth, 1e-4))[:, None]).astype(np.float32)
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
            if extent <= 0.6 and atlas.cartilage is not None:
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
            # Smooth ~10 cm geodesic ramp away from pinned seams (e.g. body-to-head neck
            # boundary) so inward fat/muscle edits never create a collar shelf.
            b_feather = (~s_pin).astype(np.float32)
            if np.any(s_pin):
                for _ in range(28):
                    b_feather = (0.35 * b_feather + 0.65 * (np.bincount(s_ea, weights=b_feather[adj_nbr], minlength=n_skin) / s_deg)).astype(np.float32)
                    b_feather[s_pin] = 0.0
                b_feather = np.clip(b_feather, 0.0, 1.0)
                b_feather = (b_feather * b_feather * (3.0 - 2.0 * b_feather)).astype(np.float32)
            self._skin_boundary_feather = b_feather
            self._skin_q0_wp = wp.empty(n_skin, dtype=wp.vec3, device=self._dev)
            self._skin_q1_wp = wp.empty(n_skin, dtype=wp.vec3, device=self._dev)
            self._skin_xt_wp = wp.empty(n_skin, dtype=wp.vec3, device=self._dev)
            self._skin_nt_wp = wp.array(sb_n, dtype=wp.vec3, device=self._dev)
            self._skin_strain_wp = wp.zeros(n_skin, dtype=wp.float32, device=self._dev)
            self._skin_clearance_wp = wp.zeros(n_skin, dtype=wp.float32, device=self._dev)
            self._skin_muscle_disp_wp = wp.zeros(n_skin, dtype=wp.float32, device=self._dev)
            self._skin_crease_scale = float(0.0012 if extent <= 0.6 else 0.0035)
            self._has_skin_shell = True
            self._init_base_skin_clearance()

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

        # 1. Smooth coarse-cage displacement across 3 cage-graph hops before barycentric
        #    skin embedding on full bodies so cubic voxel-grid staircases never imprint
        #    as lumps on forearms, chest, or thighs.
        extent_eval = float(np.max(self.atlas.rest.max(axis=0) - self.atlas.rest.min(axis=0)))
        if extent_eval > 0.6:
            q_np = self.state_0.particle_q.numpy()
            dq = (q_np - self.cage_verts).astype(np.float32)
            ea, eb, deg = self._cage_edge_a, self._cage_edge_b, self._cage_deg
            n_c = len(self.cage_verts)
            for _ in range(3):
                avg_dq = np.column_stack([
                    np.bincount(ea, weights=dq[eb, c], minlength=n_c) / deg
                    for c in range(3)
                ]).astype(np.float32)
                dq = 0.45 * dq + 0.55 * avg_dq
                dq[self.pinned] = 0.0
            if not hasattr(self, "_cage_smooth_q_wp"):
                self._cage_smooth_q_wp = wp.empty(n_c, dtype=wp.vec3, device=self._dev)
            self._cage_smooth_q_wp.assign((self.cage_verts + dq).astype(np.float32))
            embed_q_wp = self._cage_smooth_q_wp
        else:
            embed_q_wp = self.state_0.particle_q

        wp.launch(
            self._k_bary_embed,
            dim=n_skin,
            inputs=[embed_q_wp, self._skin_tet_v_wp, self._skin_bary_wp, self._skin_q0_wp],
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

        has_anat_bvh = (self._anatomical_muscle_mesh_id != wp.uint64(0)) or (self._anatomical_bone_mesh_id != wp.uint64(0))
        use_bone_plane = 0 if has_anat_bvh else 1
        if has_anat_bvh:
            cage_fg = np.zeros(len(self.cage_verts), dtype=np.float32)
            cage_cnt = np.zeros(len(self.cage_verts), dtype=np.float32)
            for c_col in range(4):
                np.add.at(cage_fg, self.cage_tets[:, c_col], self.tet_fat_growth)
                np.add.at(cage_cnt, self.cage_tets[:, c_col], 1.0)
            cage_fg = np.where(cage_cnt > 0.0, cage_fg / np.maximum(cage_cnt, 1.0), 1.0)
            v = self.skin_tet_v
            b = self.skin_bary
            skin_fg = (
                b[:, 0] * cage_fg[v[:, 0]]
                + b[:, 1] * cage_fg[v[:, 1]]
                + b[:, 2] * cage_fg[v[:, 2]]
                + b[:, 3] * cage_fg[v[:, 3]]
            )
            lean_np = np.clip((1.0 - skin_fg) / 0.55, 0.0, 1.0).astype(np.float32)
            if hasattr(self, "_skin_boundary_feather"):
                lean_np = (lean_np * self._skin_boundary_feather).astype(np.float32)
            self._skin_lean_wp.assign(lean_np)
            g_vec = wp.vec3(float(self._g_dir[0]), float(self._g_dir[1]), float(self._g_dir[2]))
            sag_scale = float(0.30 * min(2.0, max(0.0, self._gravity_strength)) / max(0.5, self._skin_tension))
            # Smooth normal-only anatomical envelope + elastic loose-skin gravity sag
            wp.launch(
                self._k_anatomy_drape,
                dim=n_skin,
                inputs=[
                    q_a,
                    self._skin_xt_wp,
                    self._skin_rest_wp,
                    self._skin_nt_wp,
                    self._skin_pinned_wp,
                    self._skin_lean_wp,
                    self._skin_clearance_wp,
                    self._skin_muscle_disp_wp,
                    self._skin_lig_wp,
                    g_vec,
                    sag_scale,
                    0.0025,
                ],
                device=self._dev,
            )
        else:
            self._skin_lean_wp.zero_()

        # 3. Coupled one-sided wrapping high-res elastic skin shell on GPU (14 iterations
        # so membrane tension & bending smoothness bridge hollows cleanly with zero jaggies)
        stretch_k = float(np.clip(0.20 * self._skin_tension, 0.10, 0.55))
        for _ in range(14):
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
                    use_bone_plane,
                    self._skin_lig_wp,
                    self._skin_lean_wp,
                    self._skin_pinned_wp,
                    self._skin_adj_off_wp,
                    self._skin_adj_nbr_wp,
                    self._skin_adj_rest_len_wp,
                    stretch_k,
                    float(self._skin_tension),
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
        out_skin = q_b.numpy().astype(np.float32)
        if not np.isfinite(out_skin).all():
            bad = ~np.isfinite(out_skin).all(axis=1)
            out_skin[bad] = self.atlas.rest[bad].astype(np.float32)
        return out_skin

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
                    self._anatomical_bone_mesh_id,
                    self._anatomical_muscle_mesh_id,
                    g_vec,
                    max_sag,
                ],
                device=self._dev,
            )
        # Guard against any singular-tet NaN/Inf ever corrupting particle_q or vanishing mesh faces
        q_chk = self.state_0.particle_q.numpy()
        if not np.isfinite(q_chk).all():
            bad_q = ~np.isfinite(q_chk).all(axis=1)
            q_chk = q_chk.copy()
            q_chk[bad_q] = self.cage_verts[bad_q]
            self.state_0.particle_q.assign(q_chk.astype(np.float32))
            self.state_0.particle_qd.zero_()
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
        if getattr(self, "_anatomical_muscle_mesh", None) is not None:
            self._refit_anatomical_muscle_mesh()
        if hasattr(self, "_skin_muscle_disp_wp"):
            self._skin_muscle_disp_wp.zero_()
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

        extent_f = float(np.max(atlas.rest.max(axis=0) - atlas.rest.min(axis=0)))
        max_fat_g = 1.85 if extent_f > 0.6 else 2.60
        inten = float(max(0.1, min(100.0, intensity)))
        # Keep VBD linear fat growth in [0.45, max_fat_g] so Neo-Hookean Dm^-1 never
        # blows up (1000x Hessian at 0.10 -> NaN), while 0.45 maps to 100% lean drape.
        delta_g = np.clip(strength * 0.22 * inten * tet_pad_w, -0.55, 0.55)
        if not np.any(np.abs(delta_g) > 1e-6):
            return self.evaluate_skin()

        # Ramp large volume changes in safe increments (<= 0.25 per chunk) for stable VBD
        old_g = self.tet_fat_growth.copy()
        target_g = np.clip(old_g + delta_g, 0.45, max_fat_g)
        total_dg = target_g - old_g
        max_dg = float(np.max(np.abs(total_dg)))
        if max_dg <= 1e-6:
            return self._upload_and_step(substeps, dt)
        n_chunks = max(1, min(8, int(np.ceil(max_dg / 0.30))))
        chunk_substeps = max(2, int(np.ceil(substeps / n_chunks)))
        out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
        local_d = np.maximum(self.tissue_depth[self.nearest_skin].astype(np.float32), 1e-4)
        free = (~self.pinned).astype(np.float32)
        # Derive cage warm-start push strictly from actual clamped total_dg so reversing
        # or hitting clamps never overshoots or tears wrists/hands.
        cage_dg_acc = np.zeros(len(self.cage_verts), dtype=np.float32)
        cage_dg_cnt = np.zeros(len(self.cage_verts), dtype=np.float32)
        for c_col in range(4):
            np.add.at(cage_dg_acc, self.cage_tets[:, c_col], total_dg)
            np.add.at(cage_dg_cnt, self.cage_tets[:, c_col], 1.0)
        cage_dg = (np.where(cage_dg_cnt > 0.0, cage_dg_acc / np.maximum(cage_dg_cnt, 1.0), 0.0) / float(n_chunks)).astype(np.float32)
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

    def _prepare_external_muscle_deform_meta(self, body) -> None:
        """Lazily compute thickness, oriented smooth vertex normals, superficial mask,
        and nearby cage mapping for an imported 3D muscle mesh so sheet muscles
        (latissimus, pectoralis, obliques, deltoid) thicken along their true anatomical
        surface normal instead of flinging 20 cm sideways off the ribcage.
        """
        if getattr(body, "_deform_meta", None) is not None:
            return
        rv = np.asarray(body.rest_verts, dtype=np.float32)
        n_v = len(rv)
        ctr = body.center.astype(np.float32)
        rel = (rv - ctr[None, :]).astype(np.float64)
        # Smallest PCA eigenvalue measures true muscle sheet/belly thickness (never sheet width)
        cov = (rel.T @ rel) / max(float(n_v), 1.0)
        evals = np.linalg.eigvalsh(cov)
        sigma_min = float(np.sqrt(max(float(evals[0]), 1e-8)))
        t_half = float(np.clip(1.65 * sigma_min, 0.003, 0.026))

        # Area-weighted vertex normals with winding check
        vn = np.zeros((n_v, 3), dtype=np.float32)
        tris = np.asarray(body.tris, dtype=np.int32).reshape(-1, 3)
        if len(tris) > 0:
            v0, v1, v2 = rv[tris[:, 0]], rv[tris[:, 1]], rv[tris[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            np.add.at(vn, tris[:, 0], fn)
            np.add.at(vn, tris[:, 1], fn)
            np.add.at(vn, tris[:, 2], fn)
            if float(np.sum(vn * (rv - ctr[None, :]))) < 0.0:
                vn = -vn
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.where(vn_len > 1e-6, vn / np.maximum(vn_len, 1e-6), 0.0).astype(np.float32)

        # Fast BLAS distance lookup: nearest skin outward normal for each muscle vertex
        skin_pts = self.atlas.rest
        skin_nrms = self.atlas.normals
        if not hasattr(self, "_muscle_skin_sub"):
            s_stride = max(1, len(skin_pts) // 2000)
            s_sub = np.ascontiguousarray(skin_pts[::s_stride], dtype=np.float32)
            n_sub = np.ascontiguousarray(skin_nrms[::s_stride], dtype=np.float32)
            s_norm2 = np.einsum("ij,ij->i", s_sub, s_sub)
            self._muscle_skin_sub = (s_sub, n_sub, s_norm2)
        s_sub, n_sub, s_norm2 = self._muscle_skin_sub
        rv_norm2 = np.einsum("ij,ij->i", rv, rv)
        d2_all = rv_norm2[:, None] + s_norm2[None, :] - 2.0 * (rv @ s_sub.T)
        nearest_s_sub = np.argmin(d2_all, axis=1)
        body_out = n_sub[nearest_s_sub]
        if not np.any(np.abs(vn) > 1e-5):
            vn = body_out.copy()

        # Deep bone-facing side stays seated on bone (0.0); superficial side thickens/thins outward
        facing = np.einsum("ij,ij->i", vn, body_out)
        superficial = np.clip((facing + 0.25) / 0.95, 0.0, 1.0).astype(np.float32)
        out_dir = 0.55 * vn + 0.45 * body_out
        out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-6)

        ax = body.fiber_axis.astype(np.float32)
        hlen = max(float(body.half_len), 0.012)
        u_m = np.clip(np.abs((rv - ctr[None, :]) @ ax) / (hlen * 1.08), 0.0, 1.0)
        belly_m = ((1.0 - (u_m ** 4)) * superficial).astype(np.float32)

        # Map nearby coarse cage vertices within (2.2 * t_half + cell_h) of actual muscle surface
        cell_h = float(self.cage["cell_size"])
        reach = 2.2 * t_half + 0.85 * cell_h
        m_min = rv.min(axis=0) - reach
        m_max = rv.max(axis=0) + reach
        cv = self.cage_verts
        in_box = np.all((cv >= m_min[None, :]) & (cv <= m_max[None, :]), axis=1) & (~self.pinned)
        cand_idx = np.flatnonzero(in_box).astype(np.int32)
        if len(cand_idx) > 0:
            m_stride = max(1, n_v // 500)
            rv_sub = np.ascontiguousarray(rv[::m_stride], dtype=np.float32)
            belly_sub = belly_m[::m_stride]
            dir_sub = out_dir[::m_stride]
            cv_c = cv[cand_idx]
            d2_c = np.einsum("ij,ij->i", cv_c, cv_c)[:, None] + np.einsum("ij,ij->i", rv_sub, rv_sub)[None, :] - 2.0 * (cv_c @ rv_sub.T)
            nearest_m = np.argmin(d2_c, axis=1)
            min_d = np.sqrt(np.maximum(d2_c[np.arange(len(cand_idx)), nearest_m], 0.0))
            keep = min_d < reach
            cand_idx = cand_idx[keep]
            nearest_m = nearest_m[keep]
            min_d = min_d[keep]
            prox = np.exp(-((min_d / max(reach * 0.65, 1e-4)) ** 2)).astype(np.float32)
            cage_w = (prox * belly_sub[nearest_m]).astype(np.float32)
            cage_dir = (0.60 * dir_sub[nearest_m] + 0.40 * skin_nrms[self.nearest_skin[cand_idx]]).astype(np.float32)
            cage_dir /= np.maximum(np.linalg.norm(cage_dir, axis=1, keepdims=True), 1e-6)
        else:
            cand_idx = np.empty(0, dtype=np.int32)
            cage_w = np.empty(0, dtype=np.float32)
            cage_dir = np.empty((0, 3), dtype=np.float32)

        # Also map nearby high-res skin vertices so signed muscle hypertrophy/wasting
        # transfers cleanly to overlying skin relief even at fat=1.0.
        s_reach = 2.4 * t_half + 0.025
        s_in_box = np.all((skin_pts >= (rv.min(axis=0) - s_reach)[None, :]) & (skin_pts <= (rv.max(axis=0) + s_reach)[None, :]), axis=1)
        s_cand = np.flatnonzero(s_in_box).astype(np.int32)
        if len(s_cand) > 0:
            m_stride2 = max(1, n_v // 400)
            rv_sub2 = np.ascontiguousarray(rv[::m_stride2], dtype=np.float32)
            belly_sub2 = belly_m[::m_stride2]
            sp_c = np.ascontiguousarray(skin_pts[s_cand], dtype=np.float32)
            d2_s = np.einsum("ij,ij->i", sp_c, sp_c)[:, None] + np.einsum("ij,ij->i", rv_sub2, rv_sub2)[None, :] - 2.0 * (sp_c @ rv_sub2.T)
            nm_s = np.argmin(d2_s, axis=1)
            md_s = np.sqrt(np.maximum(d2_s[np.arange(len(s_cand)), nm_s], 0.0))
            s_keep = (md_s < s_reach) & (belly_sub2[nm_s] > 0.05)
            s_cand = s_cand[s_keep]
            nm_s = nm_s[s_keep]
            md_s = md_s[s_keep]
            s_prox = np.exp(-((md_s / max(s_reach * 0.60, 1e-4)) ** 2)).astype(np.float32)
            skin_mw = (s_prox * belly_sub2[nm_s]).astype(np.float32)
        else:
            s_cand = np.empty(0, dtype=np.int32)
            skin_mw = np.empty(0, dtype=np.float32)

        body._deform_meta = (t_half, belly_m, out_dir.astype(np.float32), cand_idx, cage_w, cage_dir, s_cand, skin_mw)

    def _expand_external_muscle_body(self, body, delta_s: float) -> np.ndarray | None:
        """Hypertrophy/atrophy an imported 3D muscle mesh along its true superficial
        thickness normal (keeping bone-facing walls & tendon attachments anchored)
        and return the localized cage push vector.
        """
        if body.rest_verts is None or len(body.rest_verts) == 0:
            return None
        old_s = float(body.muscle_scale)
        new_s = float(np.clip(old_s + delta_s, 0.20, 2.40))
        ds = new_s - old_s
        if abs(ds) <= 1e-5:
            return None
        body.muscle_scale = new_s
        self._prepare_external_muscle_deform_meta(body)
        t_half, belly_m, out_dir, cand_idx, cage_w, cage_dir, _s_cand, _skin_mw = body._deform_meta

        # 1. Deform the imported muscle mesh smoothly along its outward thickness normal
        eff_delta = new_s - 1.0
        # Cap inward wasting to 0.80 * t_half so the superficial wall seats onto the deep wall without inverting
        disp_mag = float(np.clip(eff_delta, -0.80, 1.40)) * t_half
        body.verts = (body.rest_verts + (disp_mag * belly_m)[:, None] * out_dir).astype(np.float32)

        # 2. Push only coarse cage vertices that directly overlie this muscle surface
        if len(cand_idx) == 0:
            return None
        step_disp = float(np.clip(new_s, 0.20, 2.40) - np.clip(old_s, 0.20, 2.40)) * t_half * 0.85
        push = np.zeros_like(self.cage_verts, dtype=np.float32)
        push[cand_idx] = (step_disp * cage_w)[:, None] * cage_dir
        return push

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
        delta_s = float(np.clip(strength * 0.22 * inten, -1.20, 1.20))
        if abs(delta_s) <= 1e-5:
            return self.evaluate_skin()

        # 0. If an external écorché with real muscle meshes is loaded, pick and expand
        #    the imported muscle mesh under `hit` (plus its symmetric L/R mirror) directly,
        #    then continue to step 2 so VBD rest-shapes retain the expanded volume.
        pushed_external = False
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
                for tb in targets:
                    p_vec = self._expand_external_muscle_body(tb, delta_s)
                    if p_vec is not None:
                        q_curr += p_vec
                        pushed_external = True
                if pushed_external:
                    self.state_0.particle_q.assign(q_curr.astype(np.float32))
                    self._refit_anatomical_muscle_mesh()

        # 1. Expand/contract the hidden virtual solid muscle volume according to its
        #    anatomical architecture ('fusiform', 'block', or 'sheet') while strictly
        #    preserving its origin & insertion endpoints.
        kinds = getattr(atlas, "compartment_kinds", None)
        m_kind = kinds[dom_idx] if (kinds is not None and dom_idx < len(kinds)) else "fusiform"
        if not pushed_external and dom_idx < len(self._muscle_capsules) and self._muscle_capsules[dom_idx] is not None:
            old_scale = float(self.muscle_scale[dom_idx])
            new_scale = float(np.clip(old_scale + delta_s, 0.15, 3.50))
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
            valid = np.isfinite(det_u) & (det_u >= 0.35) & (det_u <= 3.0)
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

    def _init_base_skin_clearance(self) -> None:
        """Compute rest-state inward normal ray-cast clearance from outer skin to
        fitted muscles and bones (bridging ray-miss voids smoothly from neighbors)
        so retracting skin seats directly onto abs, ribs, clavicles, and muscle bellies.
        """
        if not getattr(self, "_has_skin_shell", False):
            return
        wp = self._wp
        n_skin = len(self.atlas.rest)
        extent = float(np.max(self.atlas.rest.max(axis=0) - self.atlas.rest.min(axis=0)))
        max_ray = 0.032 if extent <= 0.6 else 0.085
        m_id = self._anatomical_muscle_mesh_id
        b_id = self._anatomical_bone_mesh_id
        if m_id != wp.uint64(0) or b_id != wp.uint64(0):
            @wp.kernel
            def _ray_clear_k(
                pts: wp.array(dtype=wp.vec3),
                nrms: wp.array(dtype=wp.vec3),
                muscle_id: wp.uint64,
                bone_id: wp.uint64,
                max_d: float,
                out_d: wp.array(dtype=wp.float32),
                out_hit: wp.array(dtype=wp.int32),
            ):
                i = wp.tid()
                p = pts[i]
                n = nrms[i]
                # Start 4 mm outside rest skin so near-surface muscles/bones are never skipped
                ro = p + n * 0.004
                rd = -n
                best = max_d + 1.0
                got = int(0)
                if muscle_id != wp.uint64(0):
                    q = wp.mesh_query_ray(muscle_id, ro, rd, max_d + 0.004)
                    if q.result and q.t < best:
                        best = q.t
                        got = 1
                if bone_id != wp.uint64(0):
                    q = wp.mesh_query_ray(bone_id, ro, rd, max_d + 0.004)
                    if q.result and q.t < best:
                        best = q.t
                        got = 1
                if got != 0:
                    out_d[i] = wp.max(0.0, best - 0.004)
                    out_hit[i] = 1
                else:
                    out_d[i] = 0.0
                    out_hit[i] = 0

            d_wp = wp.zeros(n_skin, dtype=wp.float32, device=self._dev)
            h_wp = wp.zeros(n_skin, dtype=wp.int32, device=self._dev)
            wp.launch(
                _ray_clear_k,
                dim=n_skin,
                inputs=[self._skin_rest_wp, self._skin_nt_wp, m_id, b_id, float(max_ray), d_wp, h_wp],
                device=self._dev,
            )
            d = d_wp.numpy().astype(np.float32)
            hit_mask = h_wp.numpy() != 0
            s_ea = self._skin_ea_cpu
            s_nbr = self._skin_nbr_cpu
            s_deg = self._skin_deg_cpu
            # Bridge ray-miss voids (e.g. armpit cavity, neck cutoff) smoothly from hitting neighbors
            if np.any(hit_mask) and not np.all(hit_mask):
                w_known = hit_mask.astype(np.float32)
                val_known = d * w_known
                for _ in range(10):
                    sum_v = np.bincount(s_ea, weights=val_known[s_nbr], minlength=n_skin).astype(np.float32)
                    sum_w = np.bincount(s_ea, weights=w_known[s_nbr], minlength=n_skin).astype(np.float32)
                    fill = (~hit_mask) & (sum_w > 1e-4)
                    val_known = np.where(fill, sum_v / np.maximum(sum_w, 1e-4), val_known)
                    w_known = np.where(fill, 1.0, w_known)
                d = np.where(hit_mask, d, np.where(w_known > 0.5, val_known, 0.0)).astype(np.float32)
            if extent > 0.6:
                d = np.minimum(d, np.maximum(self.atlas.depth * 2.2, 0.004).astype(np.float32))
            # 2 light smoothing passes preserve crisp ab/rib/clavicle contours without jaggies
            for _ in range(2):
                avg = (np.bincount(s_ea, weights=d[s_nbr], minlength=n_skin) / s_deg).astype(np.float32)
                d = 0.55 * d + 0.45 * avg
        else:
            d = np.asarray(self.tissue_depth, dtype=np.float32).copy()
        if hasattr(self, "_skin_boundary_feather"):
            d = (d * self._skin_boundary_feather).astype(np.float32)
        self._skin_clearance_wp.assign(d)

    def _refit_anatomical_muscle_mesh(self) -> None:
        """Refit the GPU muscle collision BVH and update signed skin-surface muscle
        hypertrophy/wasting offset after external muscle meshes expand or contract.
        """
        if self._anatomical_muscle_mesh is None or not self._registered_muscles:
            return
        self._anatomical_muscle_pts.assign(
            np.concatenate([b.verts for b in self._registered_muscles]).astype(np.float32)
        )
        self._anatomical_muscle_mesh.refit()
        if not getattr(self, "_has_skin_shell", False):
            return
        n_skin = len(self.atlas.rest)
        pos_max = np.zeros(n_skin, dtype=np.float32)
        neg_min = np.zeros(n_skin, dtype=np.float32)
        for tb in self._registered_muscles:
            eff_d = float(tb.muscle_scale) - 1.0
            if abs(eff_d) <= 1e-4 or getattr(tb, "_deform_meta", None) is None:
                continue
            t_half, _bm, _od, _ci, _cw, _cd, s_cand, skin_mw = tb._deform_meta
            if len(s_cand) == 0:
                continue
            disp_m = float(np.clip(eff_d, -0.80, 1.40)) * t_half
            vals = (disp_m * skin_mw).astype(np.float32)
            if disp_m > 0.0:
                np.maximum.at(pos_max, s_cand, vals)
            else:
                np.minimum.at(neg_min, s_cand, vals)
        m_disp = pos_max + neg_min
        s_ea = self._skin_ea_cpu
        s_nbr = self._skin_nbr_cpu
        s_deg = self._skin_deg_cpu
        for _ in range(6):
            avg = (np.bincount(s_ea, weights=m_disp[s_nbr], minlength=n_skin) / s_deg).astype(np.float32)
            m_disp = 0.40 * m_disp + 0.60 * avg
        if hasattr(self, "_skin_boundary_feather"):
            m_disp = (m_disp * self._skin_boundary_feather).astype(np.float32)
        self._skin_muscle_disp_wp.assign(m_disp)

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
            extent_f = float(np.max(atlas.rest.max(axis=0) - atlas.rest.min(axis=0)))
            max_fat_g = 1.85 if extent_f > 0.6 else 2.60
            tet_w = (self.tet_fat_w * (0.35 + 0.65 * self.tet_superficial)).astype(np.float32)
            tet_w = np.where(self.tet_is_septum, 0.0, tet_w).astype(np.float32)
            # Symmetric [-0.55, +0.55] step in stable Neo-Hookean range [0.45, max_fat_g]
            # (0.45 maps to 100% lean drape; -100 then +100 returns cleanly to rest 1.0)
            delta_g = np.clip(amount * 0.22 * inten * tet_w, -0.55, 0.55)
            old_g = self.tet_fat_growth.copy()
            target_g = np.clip(old_g + delta_g, 0.45, max_fat_g)
            total_dg = target_g - old_g
            max_dg = float(np.max(np.abs(total_dg)))
            if max_dg <= 1e-6:
                return self._upload_and_step(substeps, dt)
            n_chunks = max(1, min(8, int(np.ceil(max_dg / 0.30))))
            chunk_substeps = max(2, int(np.ceil(substeps / n_chunks)))
            out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
            local_d = np.maximum(self.tissue_depth[self.nearest_skin].astype(np.float32), 1e-4)
            free = (~self.pinned).astype(np.float32)
            cage_dg_acc = np.zeros(len(self.cage_verts), dtype=np.float32)
            cage_dg_cnt = np.zeros(len(self.cage_verts), dtype=np.float32)
            for c_col in range(4):
                np.add.at(cage_dg_acc, self.cage_tets[:, c_col], total_dg)
                np.add.at(cage_dg_cnt, self.cage_tets[:, c_col], 1.0)
            step_g_cage = self._smooth_cage_field(
                np.where(cage_dg_cnt > 0.0, cage_dg_acc / np.maximum(cage_dg_cnt, 1.0), 0.0).astype(np.float32),
                passes=2,
            ) / float(n_chunks)
            out = None
            for ci in range(n_chunks):
                frac = float(ci + 1) / float(n_chunks)
                self.tet_fat_growth = old_g + total_dg * frac
                self._poses_dirty = True
                q_curr = self.state_0.particle_q.numpy().copy()
                q_curr += (step_g_cage * local_d * 0.45 * free)[:, None] * out_nrm
                self.state_0.particle_q.assign(q_curr.astype(np.float32))
                out = self._upload_and_step(chunk_substeps, dt)
            return out

        if tool == "muscle":
            # Symmetric [-1.20, +1.20] step so +100 followed by -100 returns cleanly to rest (1.0)
            delta_s = float(np.clip(amount * 0.22 * inten, -1.20, 1.20))
            kinds = getattr(atlas, "compartment_kinds", None)
            out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
            local_d = np.maximum(self.tissue_depth[self.nearest_skin].astype(np.float32), 1e-4)
            free = (~self.pinned).astype(np.float32)
            q_curr = self.state_0.particle_q.numpy().copy()
            total_push = np.zeros_like(q_curr)
            if self._has_external_ecorche:
                any_ext_m = False
                for tb in self.ecorche_bodies:
                    if tb.kind == "muscle" and tb.is_external:
                        p_vec = self._expand_external_muscle_body(tb, delta_s)
                        if p_vec is not None:
                            total_push += p_vec
                            any_ext_m = True
                if any_ext_m:
                    self._refit_anatomical_muscle_mesh()
            tet_updated = np.zeros(self.n_tets, dtype=bool)
            for ci, cap in enumerate(self._muscle_capsules):
                if cap is None:
                    continue
                old_scale = float(self.muscle_scale[ci])
                new_scale = float(np.clip(old_scale + delta_s, 0.15, 2.50))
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
                if not self._has_external_ecorche:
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
                # Update anisotropic rest-shape at most once per tet per call so overlapping
                # compartments never compound-invert G^-1.
                tet_m_w = (cage_m_w[self.cage_tets].mean(axis=1) * (1.0 - 0.55 * self.tet_superficial)).astype(np.float32)
                step_s = 1.0 + np.clip(ds_applied * tet_m_w, -0.30, 0.35)
                active = (np.abs(step_s - 1.0) > 1e-5) & (~tet_updated)
                if np.any(active):
                    uu = np.outer(cap_axis, cap_axis).astype(np.float32)
                    eye_minus_uu = (np.eye(3, dtype=np.float32) - uu)[None, :, :]
                    inv_s = (1.0 / step_s[active])[:, None, None]
                    g_step_inv = uu[None, :, :] + inv_s * eye_minus_uu
                    updated = self.tet_muscle_g_inv[active] @ g_step_inv
                    det_u = np.linalg.det(updated)
                    valid = np.isfinite(det_u) & (det_u >= 0.35) & (det_u <= 3.0)
                    active_idx = np.flatnonzero(active)
                    self.tet_muscle_g_inv[active_idx[valid]] = updated[valid]
                    tet_updated[active_idx[valid]] = True
                    self._poses_dirty = True
            # Clamp combined multi-muscle push per vertex so overlapping Z-Anatomy muscles
            # never overshoot through the bone centerline and invert limbs/hands.
            push_len = np.linalg.norm(total_push, axis=1)
            max_push = np.maximum(local_d * 0.65, 0.004)
            scale_clamp = np.minimum(1.0, max_push / np.maximum(push_len, 1e-8))
            q_curr += (total_push * scale_clamp[:, None]).astype(np.float32)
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
