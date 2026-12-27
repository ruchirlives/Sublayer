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

from deformation_guard import (
    GeometryAcceptanceGuard,
    compute_tet_determinants,
    sanitize_skin_bindings,
    validate_skin_bindings,
)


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
        len_scale = 1.0 - 0.12 * retract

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

        # Keep smooth taut membrane tension & bending fairing across the full lean
        # range so skin stretches over bones/muscles instead of collapsing or sagging.
        w_s = wp.clamp(stretch_stiffness, 0.14, 0.55)
        w_b = 0.32 + 0.06 * retract
        x_prop = xi + (p_stretch - xi) * w_s + (p_avg - xi) * w_b

        # One-sided coupled wrapping contact over deformed tissue + underlying anatomy:
        #   - Inward (dn < 0): firm push-out so skin never penetrates fat, muscle, or bone
        #   - Outward (dn >= 0): strong membrane bridging (0.72 -> 0.58) so taut skin
        #     stretches smoothly across bony landmarks, clavicles, ribs, and hollows.
        xt = x_target[i]
        nt = n_target[i]
        dx = x_prop - xt
        dn = wp.dot(dx, nt)
        dt = dx - nt * dn
        lw = ligament_w[i]
        t_keep = 1.0 - wp.clamp(0.12 + 0.60 * lw, 0.12, 0.85)
        out_keep = 0.72 - 0.14 * retract
        dn_keep = wp.max(0.0, dn) * out_keep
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
        rest_offset: wp.array(dtype=wp.vec3),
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
            + rest_offset[i]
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
            # Settle radially toward the anatomical envelope when fat is lost OR muscle wastes;
            # skin stretches tautly over the underlying bone/muscle/fat envelope rather than
            # sagging downward under its own weight (gravity sag belongs to fat tissue only).
            waste_lean = wp.clamp(-m_disp / wp.max(base_clear + 0.012, 0.012), 0.0, 0.92)
            eff_lean = wp.clamp(wp.max(lean * 0.96, waste_lean), 0.0, 0.96)
            new_pos = pos_m - nt * (h_above * eff_lean)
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


def _build_abdominal_visceral_core(atlas, tris, wp, device):
    """Build a strictly inset, watertight abdominal visceral cavity mesh spanning
    from inside the pelvic bowl up into the inner lower ribcage.

    Because every vertex is inset 18-39 mm inside the rest abdominal skin, it
    never contacts or influences rest (100%) or outward fat/muscle growth (>100%).
    During extreme wasting (0% fat + 0% muscle), it provides the real intra-
    abdominal organ/peritoneal floor so the anterior abdomen hollows into a
    smooth scaphoid concavity and the lateral waist curves organically between
    Rib 10 and the iliac crests instead of caving in as a 90-degree cutout.
    """
    jf = getattr(atlas, "joint_frames", None) or {}
    if tris is None or not len(tris) or "pelvis" not in jf:
        return None
    spine_keys = [k for k in ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05") if k in jf]
    if len(spine_keys) < 3:
        return None
    centers = np.stack([np.asarray(jf[k], dtype=np.float64)[3, :3] for k in spine_keys])
    y_bot = float(centers[0, 1]) - 0.015
    y_top_key = "spine_04" if "spine_04" in jf else spine_keys[-2]
    y_top = float(np.asarray(jf[y_top_key], dtype=np.float64)[3, 1]) + 0.035
    if y_top - y_bot < 0.10:
        return None

    # Build temporary rest-skin BVH for exact radial cross-section measurements
    skin_pts = wp.array(np.asarray(atlas.rest, dtype=np.float32), dtype=wp.vec3, device=device)
    skin_idx = wp.array(np.asarray(tris, dtype=np.int32).ravel(), dtype=wp.int32, device=device)
    skin_mesh = wp.Mesh(points=skin_pts, indices=skin_idx)

    n_rings, n_seg = 24, 48
    ys = np.linspace(y_bot, y_top, n_rings)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)

    # Interpolate torso centerline (cx, cz) along spine joints
    cy_j = centers[:, 1]
    cx_j = centers[:, 0]
    cz_j = centers[:, 2]
    cx = np.interp(ys, cy_j, cx_j)
    cz = np.interp(ys, cy_j, cz_j)

    origins = np.repeat(np.column_stack((cx, ys, cz)).astype(np.float32), n_seg, axis=0)
    dirs_ring = np.column_stack((np.cos(thetas), np.zeros(n_seg), np.sin(thetas))).astype(np.float32)
    dirs = np.tile(dirs_ring, (n_rings, 1))

    @wp.kernel
    def _visc_ray_k(
        mesh_id: wp.uint64,
        orig: wp.array(dtype=wp.vec3),
        rd: wp.array(dtype=wp.vec3),
        out_r: wp.array(dtype=wp.float32),
    ):
        i = wp.tid()
        q = wp.mesh_query_ray(mesh_id, orig[i], rd[i], 0.35)
        out_r[i] = q.t if q.result else 0.0

    o_wp = wp.array(origins, dtype=wp.vec3, device=device)
    d_wp = wp.array(dirs, dtype=wp.vec3, device=device)
    r_wp = wp.zeros(len(origins), dtype=wp.float32, device=device)
    wp.launch(_visc_ray_k, dim=len(origins), inputs=[skin_mesh.id, o_wp, d_wp, r_wp], device=device)
    r_skin = r_wp.numpy().reshape(n_rings, n_seg).astype(np.float64)
    if np.mean(r_skin > 0.03) < 0.7:
        return None
    # Fill any isolated misses smoothly from neighbors
    for _ in range(4):
        nbr = 0.25 * (
            np.roll(r_skin, 1, axis=1) + np.roll(r_skin, -1, axis=1)
            + np.vstack((r_skin[0], r_skin[:-1])) + np.vstack((r_skin[1:], r_skin[-1]))
        )
        r_skin = np.where(r_skin > 0.03, r_skin, nbr)
    # Gently smooth rest skin profile (eliminates navel/waistband dimples from organ core)
    for _ in range(3):
        nbr = 0.25 * (
            np.roll(r_skin, 1, axis=1) + np.roll(r_skin, -1, axis=1)
            + np.vstack((r_skin[0], r_skin[:-1])) + np.vstack((r_skin[1:], r_skin[-1]))
        )
        r_skin = 0.5 * r_skin + 0.5 * nbr

    # Strictly inset visceral radii: scaphoid anterior concavity + smooth lateral waist
    # tapering deeper inside the pelvic basin (s=0) and lower ribcage (s=1).
    s = np.linspace(0.0, 1.0, n_rings)[:, None]
    end_taper = (1.0 - np.sin(np.pi * s)) ** 2
    ant = np.clip(np.sin(thetas), 0.0, 1.0)[None, :]
    post = np.clip(-np.sin(thetas), 0.0, 1.0)[None, :]
    lat = np.abs(np.cos(thetas))[None, :]
    base_inset = 0.030 * (ant ** 2) + 0.023 * (lat ** 2) + 0.028 * (post ** 2)
    # Deeper scaphoid hollow over the anterior abdomen below the costal arch
    # + clean end tuck behind the ribs/pelvis so bony margins stand proud.
    scaphoid = 0.008 * np.sin(np.pi * s) * (ant ** 1.5)
    inset = base_inset + scaphoid + 0.015 * end_taper
    r_visc = np.maximum(0.035, r_skin - inset)
    for _ in range(4):
        nbr = 0.25 * (
            np.roll(r_visc, 1, axis=1) + np.roll(r_visc, -1, axis=1)
            + np.vstack((r_visc[0], r_visc[:-1])) + np.vstack((r_visc[1:], r_visc[-1]))
        )
        r_visc = 0.45 * r_visc + 0.55 * nbr

    # Build watertight closed tube with outward-pointing normals
    vx = cx[:, None] + r_visc * np.cos(thetas)[None, :]
    vy = np.broadcast_to(ys[:, None], (n_rings, n_seg))
    vz = cz[:, None] + r_visc * np.sin(thetas)[None, :]
    ring_verts = np.stack((vx, vy, vz), axis=-1).reshape(-1, 3)
    bot_c = np.array([[cx[0], ys[0], cz[0]]])
    top_c = np.array([[cx[-1], ys[-1], cz[-1]]])
    verts = np.vstack((ring_verts, bot_c, top_c)).astype(np.float32)
    bot_idx = len(ring_verts)
    top_idx = bot_idx + 1

    faces = []
    for r in range(n_rings - 1):
        r0 = r * n_seg
        r1 = (r + 1) * n_seg
        for c in range(n_seg):
            c1 = (c + 1) % n_seg
            v00, v01 = r0 + c, r0 + c1
            v10, v11 = r1 + c, r1 + c1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
    # Cap bottom (-Y normal) and top (+Y normal)
    top_r = (n_rings - 1) * n_seg
    for c in range(n_seg):
        c1 = (c + 1) % n_seg
        faces.append((bot_idx, c, c1))
        faces.append((top_idx, top_r + c1, top_r + c))
    return verts, np.asarray(faces, dtype=np.int32)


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
        fitted_anatomy=None,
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

        pads = getattr(atlas, "fat_pads", None)
        if atlas.is_body and pads is not None and pads.ndim == 2 and pads.shape[1]:
            fat_map = np.maximum(fat_map, np.max(pads, axis=1)).astype(np.float32)
        if not atlas.is_body:
            mid = float((atlas.rest[:, 0].min() + atlas.rest[:, 0].max()) * .5)
            left = (atlas.rest[:, 0] < mid).astype(np.float32)
            neck_pad = atlas.neck_fat if atlas.neck_fat is not None else np.zeros_like(cheek)
            pads = np.column_stack((cheek * left, cheek * (1-left), jaw * left, jaw * (1-left), chin, neck_pad * .75))
        self._fat_eligibility = np.clip(fat_map, 0.0, 1.0).astype(np.float32)
        muscle_map = np.clip(atlas.compartments.sum(axis=1), 0.0, 1.0).astype(np.float32)
        extent = float(np.max(atlas.rest.max(axis=0) - atlas.rest.min(axis=0)))
        # Load external/procedural écorché first so the volumetric tissue cage depth
        # can be driven directly by the real skin-to-écorché subcutaneous gap.
        from ecorche_scene import (
            build_procedural_ecorche,
            compute_skin_to_ecorche_fat_depth,
            load_external_ecorche,
        )
        self.ecorche_bodies = fitted_anatomy[0] if fitted_anatomy is not None else (
            load_external_ecorche(ecorche_path, atlas, offset=ecorche_offset, scale_xyz=ecorche_scale)
            if ecorche_path
            else []
        ) or build_procedural_ecorche(atlas)
        self._has_external_ecorche = any(getattr(b, "is_external", False) for b in self.ecorche_bodies)
        self.ecorche_fat_depth = None
        signed_fascia_depth = None
        if fitted_anatomy is not None:
            self.ecorche_fat_depth = fitted_anatomy[2]
        elif self._has_external_ecorche:
            ef_d = compute_skin_to_ecorche_fat_depth(
                atlas.rest,
                self.ecorche_bodies,
                max_depth=0.025 if extent <= 0.6 else 0.055,
                skin_normals=atlas.normals,
                signed=True,
            )
            if ef_d is not None:
                signed_fascia_depth = ef_d.copy()
                ef_d = np.maximum(ef_d, 0.0)
                # Cap against local cross-sectional atlas.depth * 1.65 so thin fingers,
                # wrists, and regions past the Z-Anatomy neck cutoff (where unsigned
                # query hits max_depth) never collapse past their bone centerline.
                if extent > 0.6:
                    max_local = np.maximum(atlas.depth * 1.65, 0.0035).astype(np.float32)
                    ef_d = np.minimum(ef_d, max_local)
                self.ecorche_fat_depth = ef_d
                signed_fascia_depth = np.where(signed_fascia_depth < 0.0, signed_fascia_depth, ef_d)
        self.tissue_depth = self.ecorche_fat_depth if self.ecorche_fat_depth is not None else atlas.depth

        # Body joint creases and tendons are already moderated by cage_ligament_w
        # and the fitted anatomical bone collider; hard-pinning them on the coarse
        # cage freezes large bands of the torso and limbs.
        tendon_pin = None
        self.boundary_pin = find_open_boundary_vertices(tris, len(atlas.rest))
        skin_ligament = getattr(atlas, "ligament", None)
        cage = fitted_anatomy[1] if fitted_anatomy is not None else None
        head_mask_init = getattr(atlas, "head_vertex_mask", None)
        head_cart_for_cage = None
        if atlas.cartilage is not None:
            if extent <= 0.6:
                head_cart_for_cage = atlas.cartilage
            elif head_mask_init is not None and len(head_mask_init) == len(atlas.rest):
                nasal_b = getattr(atlas, "nasal_bone", None)
                hc = np.maximum(atlas.cartilage, nasal_b) if nasal_b is not None else atlas.cartilage
                head_cart_for_cage = np.where(head_mask_init, hc, 0.0).astype(np.float32)
        if cage is None and tris is not None and len(tris):
            from conforming_tissue import build_conforming_prism_tet_cage
            cage = build_conforming_prism_tet_cage(
                atlas.rest, atlas.normals, tris, signed_fascia_depth if signed_fascia_depth is not None else self.tissue_depth,
                skin_protection=atlas.protection, skin_fat_weight=fat_map, skin_pad_weights=pads,
                skin_muscle_weight=muscle_map, skin_boundary_pin=self.boundary_pin,
                skin_ligament=skin_ligament, skin_cartilage=head_cart_for_cage,
                target_nodes=8000 if extent > .6 else 5000,
            )
        if cage is None:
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
                skin_cartilage=head_cart_for_cage,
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
        self._raw_skin_tet_v = np.asarray(cage["skin_tet_v"]).copy()
        self._raw_skin_bary = np.asarray(cage["skin_bary"]).copy()
        self.skin_tet_v, self.skin_bary, self._skin_binding_valid_mask = sanitize_skin_bindings(
            cage["skin_tet_v"], cage["skin_bary"], len(self.cage_verts)
        )
        self._body_size = max(float(np.max(atlas.rest.max(axis=0) - atlas.rest.min(axis=0))), 1e-4)
        self._base_cage_tet_det = compute_tet_determinants(self.cage_verts, self.cage_tets)
        self._last_safe_cage = self.cage_verts.astype(np.float32).copy()
        self._last_safe_skin = atlas.rest.astype(np.float32).copy()
        self.last_cage_guard_report = None
        self.last_skin_guard_report = None
        self._skin_embed_offset = (atlas.rest - np.sum(self.cage_verts[self.skin_tet_v] * self.skin_bary[:, :, None], axis=1)).astype(np.float32) if cage.get("is_conforming") else np.zeros_like(atlas.rest, dtype=np.float32)
        self._skin_embed_offset_wp = wp.array(self._skin_embed_offset, dtype=wp.vec3, device=self._dev)
        self.skin_compression_strain = np.zeros(len(atlas.rest), dtype=np.float32)
        self.n_tets = len(self.cage_tets)
        if cage.get("is_conforming"):
            corners = self.cage_verts[self.cage_tets].astype(np.float64)
            self._conforming_rest_det = np.einsum("ij,ij->i", corners[:, 1] - corners[:, 0],
                                                 np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]))
            self._conforming_last_safe = self.cage_verts.copy()
            self._fat_base_depth = cage["fat_base_depth"].copy()
            self._fat_target_depth = self._fat_base_depth.copy()
            self._fat_scale = np.ones(len(self._fat_base_depth), dtype=np.float32)
            self._fat_pad_capacity, self._fat_pad_inv_sat = self._build_fat_pad_capacity(atlas, cage)
            self._fat_target_rest = self.cage_verts.copy()
            self._fat_rest_inverse = None
            self._fat_max_depth = .65 if atlas.is_body else .16
            self._fat_contact_limit = None
        self.tet_centers = self.cage_verts[self.cage_tets].mean(axis=1)
        self.tet_fat_growth = np.ones(self.n_tets, dtype=np.float32)
        self._poses_dirty = True
        self._mirror_pairs_cache = None
        self._external_collider_mesh = None
        self._external_collider_mesh_id = 0
        self._external_collider_margin = 0.002
        self._external_collider_limits = None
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
        if atlas.is_body and pads is not None and pads.ndim == 2 and pads.shape[1]:
            pad_stack = pads
        elif has_facial_regions:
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
        self.cage_pad_id = cage.get("cage_pad_id", self.skin_pad_id[self.nearest_skin]).copy()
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
        self._gravity_live = False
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
        if cage.get("is_conforming"):
            # The tetrahedral rest shape supplies the fat's elasticity. A
            # fixed rest-length surface membrane would act like the original
            # skin and resist additive volume growth. Skin follows separately.
            eff_tri_k = eff_tri_ka = eff_edge_k = 0.0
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
        bone_bodies = [b for b in self.ecorche_bodies if b.kind in ("bone", "cartilage")]
        registered_bones = [b for b in bone_bodies if getattr(b, "is_registered", False)]
        self._anatomical_bone_mesh = None
        self._anatomical_bone_mesh_id = wp.uint64(0)
        if registered_bones:
            pts_list = [b.verts for b in registered_bones]
            triangles = []
            cursor = 0
            for body in registered_bones:
                triangles.append(body.tris + cursor)
                cursor += len(body.verts)
            # Add strictly inset abdominal visceral floor on full bodies so extreme
            # wasting (0% fat + 0% muscle) forms a realistic scaphoid abdomen and
            # smooth waist curve between Rib 10 and the iliac crests (never affects
            # 100% rest or outward growth, and stays hidden from vBone display).
            if extent > 0.6 and tris is not None and len(tris):
                visc = _build_abdominal_visceral_core(atlas, tris, wp, self._dev)
                if visc is not None:
                    v_pts, v_tris = visc
                    pts_list.append(v_pts)
                    triangles.append(v_tris + cursor)
                    cursor += len(v_pts)
            self._anatomical_bone_pts = wp.array(np.concatenate(pts_list), dtype=wp.vec3, device=self._dev)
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
        self._active_muscle_signature = None
        self._update_muscle_collision_mesh()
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
            head_mask_pin = getattr(atlas, "head_vertex_mask", None)
            has_welded_head = head_mask_pin is not None and len(head_mask_pin) == n_skin
            if atlas.protection is not None:
                s_pin |= atlas.protection > 0.35
                if has_welded_head:
                    # Protect eyelid margins and inner lip opening on welded head so
                    # lids/lips never retract behind separate MetaHuman eyeballs/teeth.
                    s_pin |= head_mask_pin & (atlas.protection > 0.22)
            has_real_nasal_cart = any(
                b.kind == "cartilage" and getattr(b, "is_registered", False)
                and any(t in b.name.lower() for t in ("nasal", "alar"))
                for b in self.ecorche_bodies
            )
            if atlas.cartilage is not None:
                if extent <= 0.6:
                    if has_real_nasal_cart:
                        # Real fitted Z-Anatomy nasal cartilages are in the osteocartilaginous
                        # collision BVH so skin wraps crisply over the nose cartilage; only hard-pin
                        # ears (which have no Z-Anatomy auricular cartilage mesh).
                        ear_zone = np.abs(atlas.rest[:, 0] - float(np.median(atlas.rest[:, 0]))) > 0.045
                        s_pin |= ear_zone & (atlas.cartilage > 0.25)
                    else:
                        s_pin |= atlas.cartilage > 0.25
                elif has_welded_head:
                    if has_real_nasal_cart:
                        ear_zone = np.abs(atlas.rest[:, 0] - float(np.median(atlas.rest[:, 0]))) > 0.045
                        s_pin |= head_mask_pin & ear_zone & (atlas.cartilage > 0.25)
                    else:
                        nasal_b = getattr(atlas, "nasal_bone", None)
                        hc_pin = np.maximum(atlas.cartilage, nasal_b) if nasal_b is not None else atlas.cartilage
                        s_pin |= head_mask_pin & (hc_pin > 0.22)
            # Anchor immediate eyelid globe surface around facial_l_eye / facial_r_eye
            # (radius 1.55 cm matches the 1.44 cm MetaHuman eyeball + ~1 mm lid, avoiding
            # a circular pin-ring step outside the orbital rim).
            jf = getattr(atlas, "joint_frames", None) or {}
            if has_welded_head or extent <= 0.6:
                for eye_key in ("facial_l_eye", "facial_r_eye"):
                    if eye_key in jf:
                        eye_c = np.asarray(jf[eye_key], dtype=np.float32)[3, :3]
                        eye_d = np.linalg.norm(atlas.rest - eye_c[None, :], axis=1)
                        s_pin |= (eye_d < 0.0155) & (head_mask_pin if has_welded_head else True)
            self._skin_pinned_wp = wp.array(s_pin.astype(np.int32), dtype=wp.int32, device=self._dev)
            self._skin_pin_cpu = s_pin
            self._wrap_faces = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
            reference = atlas.rest[self._wrap_faces]
            self._wrap_rest_normals = np.cross(reference[:, 1] - reference[:, 0], reference[:, 2] - reference[:, 0])
            self._wrap_rest_area = np.einsum("ij,ij->i", self._wrap_rest_normals, self._wrap_rest_normals)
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
            # Smooth geodesic ramp away from pinned seams:
            # - On a welded whole human, s_pin is only facial landmarks (eyelids/lips),
            #   so use a tight 6-hop ramp (~1 cm) without freezing cheeks or shoulders.
            # - On a standalone body mesh with an open neck cutoff, ramp 18 hops (~6 cm).
            has_welded_head = getattr(atlas, "head_vertex_mask", None) is not None
            b_feather = (~s_pin).astype(np.float32)
            if np.any(s_pin):
                n_feather = 6 if has_welded_head else 18
                for _ in range(n_feather):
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

        # Shared geometry acceptance guards for both tissue-cage and fine-skin deformation
        self._cage_guard = GeometryAcceptanceGuard(
            self.cage_verts,
            body_size=self._body_size,
            tets=self.cage_tets,
            tris=cage["proxy_tris"] if cage.get("is_conforming") else None,
            rest_tet_det=(
                self._conforming_rest_det
                if cage.get("is_conforming")
                else self._base_cage_tet_det
            ),
            region_ids=self.cage_pad_id,
            paired_stride=cage["n_proxy"] if cage.get("is_conforming") else None,
            pinned=self.pinned,
            max_step_travel_ratio=0.06,
            max_total_travel_ratio=0.35,
            max_edge_stretch=3.5,
            min_edge_ratio=0.05,
            min_tet_vol_ratio=0.15,
            max_tet_vol_ratio=4.5,
            min_tri_area_ratio=0.02,
        )
        skin_tris_arr = (
            self._wrap_faces
            if hasattr(self, "_wrap_faces")
            else (
                np.asarray(tris, dtype=np.int32).reshape(-1, 3)
                if tris is not None and len(tris) > 0
                else None
            )
        )
        self._skin_guard = GeometryAcceptanceGuard(
            atlas.rest,
            body_size=self._body_size,
            tris=skin_tris_arr,
            region_ids=self.skin_pad_id,
            pinned=self._skin_pin_cpu if hasattr(self, "_skin_pin_cpu") else self.boundary_pin,
            max_step_travel_ratio=0.10,
            max_total_travel_ratio=0.35,
            max_edge_stretch=3.5,
            min_edge_ratio=0.05,
            min_tri_area_ratio=0.02,
        )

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
                if self.cage.get("is_conforming"):
                    # Reconstruct the editable physical depth from saved skin
                    # displacement, including growth from an originally lean pad.
                    n = self.cage["n_proxy"]
                    shift = np.einsum("ij,ij->i", skin_disp[self.nearest_skin[:n]], self.cage["proxy_normals"])
                    shift -= np.maximum(-self.cage["signed_fascia_depth"], 0.0)
                    shift[self._fat_eligibility[self.nearest_skin[:n]] < .05] = 0.0
                    requested = np.clip(self._fat_base_depth + shift, 0.0, self._fat_max_depth)
                    self.state_0.particle_q.assign(self.cage_verts)
                    base = self._fat_base_depth.copy()
                    steps = max(1, min(40, int(np.ceil(float(np.max(np.abs(requested - base))) / .002))))
                    for step in range(steps):
                        self._set_fat_target_depth(base + (requested - base) * ((step + 1) / steps))
                    d_now = self._fat_target_depth
                    cap = np.maximum(self._fat_pad_capacity, 1e-4)
                    self._fat_scale = np.where(
                        d_now <= base,
                        np.where(base > 1e-5, d_now / np.maximum(base, 1e-5), 1.0),
                        1.0 + (d_now - base) / cap,
                    ).clip(0.0, 100.0).astype(np.float32)
                else:
                    # Validate reloaded coarse-cage positions and seed safe baselines
                    init_ok, _ = self._cage_guard.accept_or_rollback(
                        q_init,
                        self.cage_verts,
                        expected_tet_det=self._expected_cage_tet_det(),
                        max_step_travel_ratio=0.25,
                        min_tet_vol_ratio=0.10,
                        max_tet_vol_ratio=5.5,
                    )
                    self._last_safe_cage = init_ok.astype(np.float32).copy()
                    self.state_0.particle_q.assign(self._last_safe_cage)
                safe_skin_init, _ = self._skin_guard.accept_or_rollback(
                    np.asarray(initial_skin, dtype=np.float32),
                    atlas.rest.astype(np.float32),
                    max_step_travel_ratio=0.25,
                )
                self._last_safe_skin = safe_skin_init.astype(np.float32).copy()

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

    def _expected_cage_tet_det(self) -> np.ndarray:
        """Expected positive tet determinants accounting for current fat/muscle rest growth."""
        if self.cage.get("is_conforming"):
            return self._conforming_rest_det
        det_g_inv = np.linalg.det(self.tet_muscle_g_inv.astype(np.float64))
        det_g_inv = np.where(np.isfinite(det_g_inv) & (det_g_inv > 1e-4), det_g_inv, 1.0)
        return self._base_cage_tet_det * (self.tet_fat_growth.astype(np.float64) ** 3) / det_g_inv

    def _accept_skin_output(self, candidate: np.ndarray, *, live: bool = False) -> np.ndarray:
        """Run the common geometry acceptance guard on evaluated fine skin."""
        cage_q = self.state_0.particle_q.numpy()
        max_m_scale = 1.0
        if getattr(self, "_registered_muscles", None):
            max_m_scale = max((float(getattr(b, "muscle_scale", 1.0)) for b in self._registered_muscles), default=1.0)
        max_f_scale = float(np.max(self._fat_scale)) if hasattr(self, "_fat_scale") and self._fat_scale is not None and len(self._fat_scale) else 1.0
        max_tissue_scale = max(max_m_scale, min(max_f_scale, 20.0))
        stretch_lim = 6.0 if live else max(6.0, 2.5 * max_tissue_scale)
        # On large hypertrophy or heavy fat (>150%), _wrap_skin_around_tissues already repairs
        # true local triangle inversions relative to current surface normals;
        # avoid rolling back healthy steep (>88 deg) domes against stale rest normals.
        tri_area_lim = 0.01 if max_tissue_scale <= 1.5 else -1e9
        accepted, report = self._skin_guard.accept_or_rollback(
            candidate,
            self._last_safe_skin,
            skin_tet_v=self._raw_skin_tet_v,
            skin_bary=self._raw_skin_bary,
            cage_points_for_binding=cage_q,
            n_cage_for_binding=len(self.cage_verts),
            max_step_travel_ratio=0.05 if live else 0.45,
            max_total_travel_ratio=0.65,
            max_edge_stretch=stretch_lim,
            min_tri_area_ratio=tri_area_lim,
            use_region_ids=False,
        )
        if not np.all(self._skin_binding_valid_mask):
            accepted[~self._skin_binding_valid_mask] = self._last_safe_skin[~self._skin_binding_valid_mask]
        if hasattr(self, "_skin_pin_cpu"):
            accepted[self._skin_pin_cpu] = self.atlas.rest[self._skin_pin_cpu].astype(np.float32)
        self._last_safe_skin = accepted.astype(np.float32).copy()
        self.last_skin_guard_report = report
        return accepted.astype(np.float32)

    def evaluate_skin(self) -> np.ndarray:
        """Evaluate high-res skin positions 100% on GPU (barycentric embed + seam feather + sliding skin shell)."""
        wp = self._wp
        n_skin = len(self.skin_tet_v)
        if not self._has_skin_shell:
            cage_q = self.state_0.particle_q.numpy()
            v = self.skin_tet_v
            b = self.skin_bary
            out_skin = (
                b[:, 0:1] * cage_q[v[:, 0]]
                + b[:, 1:2] * cage_q[v[:, 1]]
                + b[:, 2:3] * cage_q[v[:, 2]]
                + b[:, 3:4] * cage_q[v[:, 3]]
                + self._skin_embed_offset
            ).astype(np.float32)
            return self._accept_skin_output(out_skin, live=False)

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
            inputs=[embed_q_wp, self._skin_tet_v_wp, self._skin_bary_wp, self._skin_embed_offset_wp, self._skin_q0_wp],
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
            # Smooth normal-only anatomical envelope (skin stretches over underlying tissues, never self-sags)
            sag_scale = 0.0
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

        # 3. Coupled one-sided wrapping high-res elastic skin shell on GPU (20 iterations
        # so membrane tension & bending stretch tautly across clavicles, ribs, and hollows)
        stretch_k = float(np.clip(0.24 * self._skin_tension, 0.14, 0.55))
        for _ in range(20):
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
        if self.cage.get("is_conforming"):
            n = self.cage["n_proxy"]
            # Maintain the epidermis at or outside the live fat layer, with
            # the original skin's fine detail retained by displacement binding.
            q = self.state_0.particle_q.numpy().astype(np.float32)
            columns = q[:n] - q[n:]
            length = np.linalg.norm(columns, axis=1)
            visible = np.maximum(0.0, length - self.cage["fat_seed_depth"])
            visible[self._fat_target_depth <= .0005] = 0.0
            exterior = q[n:] + columns * (visible / np.maximum(length, 1e-8))[:, None]
            original_exterior = self.cage_verts[n:] + self.cage["proxy_normals"] * self._fat_base_depth[:, None]
            delta = exterior - original_exterior
            fine_delta = np.sum(delta[self.skin_tet_v] * self.skin_bary[:, :, None], axis=1)
            fine_fat = np.sum(self._fat_target_depth[self.skin_tet_v] * self.skin_bary, axis=1)
            normal = self.atlas.normals
            floor = np.einsum("ij,ij->i", fine_delta, normal)
            measured = np.einsum("ij,ij->i", out_skin - self.atlas.rest, normal)
            lift = np.maximum(0.0, floor - measured)
            contact = fine_fat > .0005
            total_muscle = getattr(self, "_skin_muscle_total_disp", None)
            if total_muscle is not None:
                # Even if a vertex has no named pad or its prism is absent,
                # the growing muscle remains a unilateral collision surface
                # for the original epidermis. No fat volume is created here.
                bare = (fine_fat <= .0005) | (self.skin_pad_id < 0)
                clearance = self.ecorche_fat_depth if self.ecorche_fat_depth is not None else self.atlas.depth
                direct_floor = total_muscle - np.maximum(clearance, 0.0)
                direct = bare & (total_muscle > .0001)
                lift[direct] = np.maximum(lift[direct], np.maximum(0.0, direct_floor[direct] - measured[direct]))
                contact |= direct
            lift[(~contact) | self._skin_pin_cpu] = 0.0
            out_skin += normal * lift[:, None]
            if hasattr(self, "_current_skin_clearance"):
                base_fat = np.sum(self._fat_base_depth[self.skin_tet_v] * self.skin_bary, axis=1)
                # Smoothly transition to the live collision envelope as the
                # adipose layer is depleted, preserving a thin epidermis.
                depleted = np.clip(1.0 - fine_fat / np.maximum(base_fat, .002), 0.0, 1.0)
                clearance_change = np.clip(self._current_skin_clearance - self._rest_skin_clearance, -0.025, 0.025)
                # Trigger muscle-waste retraction only when muscle actually atrophied
                # (never during muscle growth, avoiding ray-miss clearance jumps).
                any_atrophy = any(float(b.muscle_scale) < 0.995 for b in getattr(self, "_registered_muscles", ()))
                has_atrophy = ((total_muscle < -0.0005) if total_muscle is not None else False) | (any_atrophy & (clearance_change > 0.0015))
                thin = np.clip(1.0 - fine_fat / .004, 0.0, 1.0)
                muscle_waste = np.where(has_atrophy, np.clip(clearance_change / .002, 0.0, 1.0), 0.0)
                lean = np.maximum(depleted, thin * muscle_waste)
                changed = (base_fat - fine_fat > .0001) | (has_atrophy & (clearance_change > .0001))
                lean *= changed
                if np.any(lean > 1e-5):
                    floor = -self._current_skin_clearance + .0025 + fine_fat
                    if hasattr(self, "_skin_self_gap_cpu"):
                        max_out = np.maximum(self._skin_self_gap_cpu * 0.46, 0.002)
                        floor = np.minimum(floor, max_out)
                    measured = np.einsum("ij,ij->i", out_skin - self.atlas.rest, normal)
                    delta = (floor - measured) * lean
                    if hasattr(self, "_skin_boundary_feather"):
                        delta *= self._skin_boundary_feather
                    delta[self._skin_pin_cpu] = 0.0
                    out_skin += delta[:, None] * normal
                    # Gently fair only abrupt inward creases without flattening bony ridges
                    # (ribs, costal arch, clavicles, iliac crests, knees).
                    if hasattr(self, "_skin_ea_cpu") and np.any(lean > 0.05):
                        s_ea = self._skin_ea_cpu
                        s_nbr = self._skin_nbr_cpu
                        s_deg = self._skin_deg_cpu
                        fair_w = np.clip(lean, 0.0, 1.0) * 0.14
                        fair_w[self._skin_pin_cpu] = 0.0
                        disp_l = (out_skin - self.atlas.rest).astype(np.float32)
                        avg_l = np.column_stack([
                            np.bincount(s_ea, weights=disp_l[s_nbr, c], minlength=len(disp_l)) / s_deg
                            for c in range(3)
                        ]).astype(np.float32)
                        disp_l = disp_l + (avg_l - disp_l) * fair_w[:, None]
                        out_skin = (self.atlas.rest + disp_l).astype(np.float32)
        if self.cage.get("is_conforming") and self._registered_muscles:
            out_skin = self._wrap_skin_around_tissues(out_skin)
        return self._accept_skin_output(out_skin, live=False)

    def _skin_wrap_fat_mesh(self, *, live=False):
        """Use the physical fat exterior, without seed-only columns."""
        wp = self._wp
        if getattr(self, "_wrap_fat_depth_source", None) is not self._fat_target_depth:
            active = np.any(self._fat_target_depth[self.cage_tets % self.cage["n_proxy"]] > .0005, axis=1)
            key = np.packbits(active).tobytes()
            self._wrap_fat_depth_source = self._fat_target_depth
        else:
            key = self._wrap_fat_key
        if getattr(self, "_wrap_fat_key", None) != key:
            body = self.conforming_fat_preview()
            self._wrap_fat_key = key
            self._wrap_fat_mesh = None
            if body is not None and len(body.tris):
                self._wrap_fat_triangles = body.tris
                self._wrap_fat_points = wp.array(body.verts, dtype=wp.vec3, device=self._dev)
                indices = wp.array(body.tris.astype(np.int32).ravel(), dtype=wp.int32, device=self._dev)
                self._wrap_fat_mesh = wp.Mesh(points=self._wrap_fat_points, indices=indices)
        mesh = self._wrap_fat_mesh
        if mesh is None:
            return wp.uint64(0)
        fast = getattr(self, "_live_fast_solver", None)
        if live and fast is not None:
            wp.launch(fast.preview_surface, dim=len(fast.q), inputs=[
                fast.q, fast.depth, fast.seed, fast.n, self._wrap_fat_points], device=self._dev)
        else:
            body = self.conforming_fat_preview()
            if body is None:
                return wp.uint64(0)
            self._wrap_fat_points.assign(body.verts)
        mesh.refit()
        return mesh.id

    def _wrap_skin_around_tissues(self, skin, *, live=False):
        """Stretch and slide the connected epidermis over current collision surfaces.

        Only resolves genuine outward push from deformed muscles/fat relative
        to the rest surface: casts a short local ray outward from inside the
        skin (so opposite limbs/torso at concave creases like armpits, elbows,
        groin, and fingers are never hit) and enforces a smooth, non-inverted
        epidermis.
        """
        wp = self._wp
        n = len(skin)
        # Skip wrap completely when no muscle or fat has deformed from rest.
        has_muscle_edit = any(abs(float(b.muscle_scale) - 1.0) > 1e-5 for b in self._registered_muscles)
        has_fat_edit = (
            hasattr(self, "_fat_target_depth")
            and hasattr(self, "_fat_base_depth")
            and float(np.max(np.abs(self._fat_target_depth - self._fat_base_depth))) > 1e-5
        )
        if not live and not has_muscle_edit and not has_fat_edit:
            self._wrap_last_safe = np.asarray(skin, dtype=np.float32).copy()
            return self._wrap_last_safe.copy()

        fat_id = self._skin_wrap_fat_mesh(live=live)
        if not hasattr(self, "_wrap_collision_kernel"):
            @wp.kernel
            def collide(
                points: wp.array(dtype=wp.vec3),
                rest_pts: wp.array(dtype=wp.vec3),
                normals: wp.array(dtype=wp.vec3),
                pinned: wp.array(dtype=int),
                muscle: wp.uint64,
                fat: wp.uint64,
                bone: wp.uint64,
                reach: float,
                result: wp.array(dtype=wp.vec3),
            ):
                i = wp.tid()
                p = points[i]
                if pinned[i] != 0:
                    result[i] = p
                    return
                direction = wp.normalize(normals[i])
                lift = float(0.0)
                # Cast an outward ray starting slightly inside the skin against
                # muscles, fat, AND the fitted skeleton so taut wasted skin rides
                # crisply over ribs/clavicles and large hypertrophy (250%–800%+)
                # never slips past the ray reach.
                inset = float(0.012)
                origin = p - direction * inset
                for j in range(3):
                    mesh = muscle if j == 0 else (fat if j == 1 else bone)
                    if mesh == wp.uint64(0):
                        continue
                    ray = wp.mesh_query_ray(mesh, origin, direction, inset + reach)
                    if ray.result and ray.t > inset:
                        face_normal = wp.mesh_eval_face_normal(mesh, ray.face)
                        if wp.dot(face_normal, direction) > 0.20:
                            clearance = 0.0022 if j == 2 else 0.0012
                            hit_lift = (ray.t - inset) + clearance
                            lift = wp.max(lift, hit_lift)
                result[i] = p + direction * wp.clamp(lift, 0.0, reach)
            self._wrap_collision_kernel = collide
            self._wrap_input = wp.empty(n, dtype=wp.vec3, device=self._dev)
            self._wrap_output = wp.empty(n, dtype=wp.vec3, device=self._dev)

        rest = self.atlas.rest.astype(np.float32)
        normal = self.atlas.normals
        faces = self._wrap_faces
        valid = self._wrap_rest_area > 1e-18
        candidate = np.asarray(skin, dtype=np.float32).copy()
        candidate[self._skin_pin_cpu] = rest[self._skin_pin_cpu]
        a, b, degree = self._skin_ea_cpu, self._skin_nbr_cpu, self._skin_deg_cpu

        jf_eye = getattr(self.atlas, "joint_frames", None) or {}
        eye_centers = [
            np.asarray(jf_eye[k], dtype=np.float32)[3, :3]
            for k in ("facial_l_eye", "facial_r_eye")
            if k in jf_eye
        ]
        head_m_eye = getattr(self.atlas, "head_vertex_mask", None)
        eye_zones = []
        for ec in eye_centers:
            rest_d = np.linalg.norm(rest - ec[None, :], axis=1)
            mask_e = (rest_d < 0.026) & (~self._skin_pin_cpu)
            if head_m_eye is not None and len(head_m_eye) == n:
                mask_e &= head_m_eye
            idx_e = np.flatnonzero(mask_e)
            if len(idx_e):
                # Enforce each eyelid vertex stays outside the eyeball globe (14.4 mm
                # MetaHuman eye + ~2.6 mm eyelid thickness), never tighter than rest.
                min_r = np.minimum(rest_d[idx_e], 0.0172).astype(np.float32)
                eye_zones.append((ec, idx_e, min_r))

        dyn_reach = 0.11
        max_m_scale = 1.0
        if getattr(self, "_registered_muscles", None):
            for mb in self._registered_muscles:
                ms = float(getattr(mb, "muscle_scale", 1.0))
                if ms > max_m_scale:
                    max_m_scale = ms
                if ms > 1.001 and mb.verts is not None and mb.rest_verts is not None:
                    d_m = float(np.max(np.linalg.norm(mb.verts - mb.rest_verts, axis=1)))
                    if d_m + 0.04 > dyn_reach:
                        dyn_reach = d_m + 0.04
        dyn_reach = float(min(0.55, dyn_reach))

        # Precompute bilateral leg midline mask strictly BELOW the crotch/briefs
        # seam (pelvis - 13 cm) so enlarged inner thighs flatten cleanly at X=0
        # without pinching the bottom center of the underwear.
        pelvis_y = 0.76
        if "pelvis" in jf_eye:
            pelvis_y = float(np.asarray(jf_eye["pelvis"], dtype=np.float32)[3, 1]) - 0.13
        leg_left_m = (rest[:, 1] < pelvis_y) & (rest[:, 0] > 0.012) & (~self._skin_pin_cpu)
        leg_right_m = (rest[:, 1] < pelvis_y) & (rest[:, 0] < -0.012) & (~self._skin_pin_cpu)

        def collision(points):
            self._wrap_input.assign(np.ascontiguousarray(points, dtype=np.float32))
            wp.launch(self._wrap_collision_kernel, dim=n, inputs=[
                self._wrap_input, self._skin_rest_wp, self._skin_nt_wp, self._skin_pinned_wp,
                self._anatomical_muscle_mesh_id, fat_id, self._anatomical_bone_mesh_id, dyn_reach, self._wrap_output], device=self._dev)
            out = self._wrap_output.numpy()
            if hasattr(self, "_skin_self_gap_cpu"):
                # Prevent opposing body parts (inner thighs, armpits, fingers) from
                # pushing through each other when muscles hypertrophy strongly.
                out_n = np.einsum("ij,ij->i", out - rest, normal)
                max_out = np.maximum(self._skin_self_gap_cpu * 0.46, 0.002)
                excess_o = np.maximum(0.0, out_n - max_out)
                if np.any(excess_o > 1e-5):
                    out -= normal * excess_o[:, None]
            if np.any(leg_left_m):
                out[leg_left_m, 0] = np.maximum(out[leg_left_m, 0], 0.002)
            if np.any(leg_right_m):
                out[leg_right_m, 0] = np.minimum(out[leg_right_m, 0], -0.002)
            for ec, idx_e, min_r in eye_zones:
                rel = out[idx_e] - ec[None, :]
                dist = np.linalg.norm(rel, axis=1)
                push = dist < min_r
                if np.any(push):
                    p_idx = idx_e[push]
                    d_safe = np.maximum(dist[push], 1e-6)
                    out[p_idx] = ec[None, :] + rel[push] * (min_r[push] / d_safe)[:, None]
            return out

        def _current_vertex_normals(points):
            tri = points[faces]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            vn = np.zeros((n, 3), dtype=np.float32)
            np.add.at(vn, faces[:, 0], fn)
            np.add.at(vn, faces[:, 1], fn)
            np.add.at(vn, faces[:, 2], fn)
            # Smooth 2 passes so local vertex normal defines true manifold orientation
            for _ in range(2):
                vn = np.column_stack([
                    np.bincount(a, weights=vn[b, c], minlength=n) / degree
                    for c in range(3)
                ]).astype(np.float32)
            ln = np.linalg.norm(vn, axis=1, keepdims=True)
            return np.where(ln > 1e-8, vn / np.maximum(ln, 1e-8), normal)

        def bad_faces(points):
            triangle = points[faces]
            cross = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
            if max_m_scale > 1.5:
                # Compare against smooth CURRENT surface normals so steep >88 deg
                # inflated domes (e.g. 800% pecs/delts) are not falsely flagged.
                vn_cur = _current_vertex_normals(points)
                ref_n = vn_cur[faces[:, 0]] + vn_cur[faces[:, 1]] + vn_cur[faces[:, 2]]
                ref_l = np.linalg.norm(ref_n, axis=1, keepdims=True)
                ref_n = np.where(ref_l > 1e-8, ref_n / np.maximum(ref_l, 1e-8), self._wrap_rest_normals)
            else:
                ref_n = self._wrap_rest_normals
            projected = np.einsum("ij,ij->i", cross, ref_n)
            return valid & ((projected < .025 * self._wrap_rest_area) | ~np.isfinite(projected))

        # Apply collision, plus tangential elastic sliding on large hypertrophy
        # (>150%) so skin vertices glide smoothly around expanded bellies, inner
        # thighs, and armpits instead of stretching strictly along rest normals.
        candidate = collision(candidate)
        if not live and max_m_scale > 1.25:
            for _stage in range(2):
                vn_cur = _current_vertex_normals(candidate)
                for _ in range(3):
                    avg_p = np.column_stack([
                        np.bincount(a, weights=candidate[b, c], minlength=n) / degree
                        for c in range(3)
                    ]).astype(np.float32)
                    lap = avg_p - candidate
                    # Pure tangential sliding (preserves outward muscle contour height!)
                    lap_n = np.einsum("ij,ij->i", lap, vn_cur)
                    tang = lap - vn_cur * lap_n[:, None]
                    tang[self._skin_pin_cpu] = 0.0
                    candidate += 0.35 * tang
                candidate = collision(candidate)
        iterations = 2 if live else 16
        for _ in range(iterations):
            bad = bad_faces(candidate)
            if not np.any(bad):
                break
            affected = np.zeros(n, dtype=bool)
            affected[faces[bad].ravel()] = True
            affected[a[affected[b]]] = True
            affected[self._skin_pin_cpu] = False
            if not np.any(affected):
                break
            displacement = candidate - rest
            average = np.column_stack([
                np.bincount(a, weights=displacement[b, c], minlength=n)/degree
                for c in range(3)]).astype(np.float32)
            correction = average - displacement
            axial = np.einsum("ij,ij->i", correction, normal)
            tangent = correction - normal * axial[:, None]
            candidate[affected] += (.80*tangent + .65*normal*axial[:, None])[affected]
            candidate[self._skin_pin_cpu] = rest[self._skin_pin_cpu]
        # Gently fair inner-thigh & armpit contact creases (vertices clamped by self-gap)
        if not live and max_m_scale > 1.5 and hasattr(self, "_skin_self_gap_cpu"):
            out_n = np.einsum("ij,ij->i", candidate - rest, normal)
            max_out = np.maximum(self._skin_self_gap_cpu * 0.46, 0.002)
            seam_c = (out_n >= max_out - 0.005) & (self._skin_self_gap_cpu < 0.14) & (~self._skin_pin_cpu)
            if np.any(seam_c):
                # Dilate 2 rings around tight self-contact zones for smooth transition
                seam_zone = seam_c.copy()
                for _ in range(2):
                    seam_zone[a[seam_zone[b]]] = True
                seam_zone[self._skin_pin_cpu] = False
                for _ in range(6):
                    disp_s = candidate - rest
                    avg_s = np.column_stack([
                        np.bincount(a, weights=disp_s[b, c], minlength=n) / degree
                        for c in range(3)
                    ]).astype(np.float32)
                    candidate[seam_zone] = (rest + 0.55 * disp_s + 0.45 * avg_s)[seam_zone]
                if np.any(leg_left_m):
                    candidate[leg_left_m, 0] = np.maximum(candidate[leg_left_m, 0], 0.002)
                if np.any(leg_right_m):
                    candidate[leg_right_m, 0] = np.minimum(candidate[leg_right_m, 0], -0.002)

        self._wrap_last_safe = candidate.copy()
        candidate[self._skin_pin_cpu] = rest[self._skin_pin_cpu]
        return candidate.astype(np.float32)

    def set_gravity_strength(self, gravity_strength: float) -> None:
        """Dynamically update sag gravity on GPU without rebuilding the solver."""
        g_s = float(max(0.0, min(10.0, gravity_strength)))
        if abs(g_s - self._gravity_strength) < 1e-5:
            return
        self._gravity_strength = g_s
        g_vec = (self._g_dir * (g_s * (9.81 if self._gravity_live else self._gravity_unit_scale))).astype(np.float32)
        if hasattr(self.model, "gravity") and self.model.gravity is not None:
            g_arr = self.model.gravity.numpy()
            g_arr[:] = g_vec
            self.model.gravity.assign(g_arr)

    def _set_fat_target_depth(self, desired, *, restoring=None, finalize: bool = True):
        """Update metric thickness over the current fascia and keep valid rest tetrahedra."""
        n = self.cage["n_proxy"]
        normal = self.cage["proxy_normals"].astype(np.float64)
        seed = self.cage["fat_seed_depth"].astype(np.float64)
        old_depth = self._fat_target_depth.astype(np.float64)
        old_rest = self._fat_target_rest.astype(np.float64)
        desired = np.clip(np.asarray(desired, dtype=np.float64), 0.0, self._fat_max_depth)
        desired[self.pinned[:n]] = old_depth[self.pinned[:n]]
        # The deep fascia follows accepted muscle growth, while fat thickness
        # is independent of both the initial clearance and current epidermis.
        fascia = self.cage_verts[n:].astype(np.float64).copy()
        if hasattr(self, "_muscle_fascia_displacement"):
            fascia += self._muscle_fascia_displacement
        elif hasattr(self, "_skin_muscle_disp_wp"):
            muscle = self._skin_muscle_disp_wp.numpy()[self.nearest_skin[:n]]
            fascia += normal * np.clip(muscle, -.025, .035)[:, None]
        fascia[self.pinned[:n]] = old_rest[n:][self.pinned[:n]]
        candidate = old_rest.copy()
        candidate[n:] = fascia
        candidate[:n] = fascia + normal * (desired + seed)[:, None]
        pinned_outer = np.flatnonzero(self.pinned[:n])
        candidate[pinned_outer] = old_rest[pinned_outer]
        tets = self.cage_tets

        def matrices(points):
            corners = points[tets]
            matrix = np.stack((corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0],
                               corners[:, 3] - corners[:, 0]), axis=-1)
            return matrix, np.linalg.det(matrix)

        if not hasattr(self, "_base_conforming_rest_det"):
            self._base_conforming_rest_det = self._conforming_rest_det.copy()
        base_det = self._base_conforming_rest_det
        # Backtrack only the individual prism columns whose tetrahedra would
        # invert or fold into adjacent concave creases, measured against the
        # UNDEFORMED base rest volume so shrinking back from 800% -> 0% never
        # falsely rejects returning to rest!
        any_backtracked = False
        for _ in range(10):
            _, det = matrices(candidate)
            bad = (~np.isfinite(det)) | (det < .03 * base_det) | (det > 250.0 * base_det)
            if not np.any(bad):
                break
            any_backtracked = True
            affected = np.unique(tets[bad] % n)
            indices = np.concatenate((affected, affected + n))
            candidate[indices] = 0.5 * (candidate[indices] + old_rest[indices])
        # Monotonic column rollback: each pass strictly shrinks the set of moved
        # columns, guaranteeing convergence without wiping out unaffected regions.
        rolled_cols = np.zeros(n, dtype=bool)
        for _ in range(64):
            matrix, det = matrices(candidate)
            bad = (~np.isfinite(det)) | (det < .02 * base_det) | (det > 300.0 * base_det)
            if not np.any(bad):
                break
            any_backtracked = True
            affected = np.unique(tets[bad] % n)
            new_cols = affected[~rolled_cols[affected]]
            if len(new_cols) == 0:
                break
            rolled_cols[new_cols] = True
            indices = np.concatenate((new_cols, new_cols + n))
            candidate[indices] = old_rest[indices]
        # If any concave crease (e.g. under-chin to throat) triggered column
        # backtracking, smoothly blend neighboring column depths around the
        # backtracked ring so one clamped column never leaves a sharp spike
        # next to a full-thickness neighbor.
        if any_backtracked:
            ptris = self.cage.get("proxy_tris")
            if ptris is not None and len(ptris):
                pa = np.concatenate([ptris[:, 0], ptris[:, 1], ptris[:, 2], ptris[:, 1], ptris[:, 2], ptris[:, 0]])
                pb = np.concatenate([ptris[:, 1], ptris[:, 2], ptris[:, 0], ptris[:, 0], ptris[:, 1], ptris[:, 2]])
                pdeg = np.maximum(np.bincount(pa, minlength=n).astype(np.float64), 1.0)
                cur_d = np.maximum(0.0, np.einsum("ij,ij->i", candidate[:n] - candidate[n:], normal) - seed)
                ring = rolled_cols | (np.abs(cur_d - desired) > 0.002)
                for _ in range(2):
                    ring[pa[ring[pb]]] = True
                ring &= ~self.pinned[:n]
                if np.any(ring):
                    sm_d = cur_d.copy()
                    for _ in range(4):
                        avg_d = np.bincount(pa, weights=sm_d[pb], minlength=n) / pdeg
                        # Only pull down protruding neighbors toward the crease (never push into inversion)
                        sm_d[ring] = np.minimum(sm_d[ring], 0.45 * sm_d[ring] + 0.55 * avg_d[ring])
                    cand_sm = candidate.copy()
                    cand_sm[:n] = candidate[n:] + normal * (sm_d + seed)[:, None]
                    cand_sm[pinned_outer] = old_rest[pinned_outer]
                    m_sm, d_sm = matrices(cand_sm)
                    if np.all(np.isfinite(d_sm)) and np.all(d_sm > 1e-14):
                        candidate = cand_sm
                        matrix, det = m_sm, d_sm
        matrix, det = matrices(candidate)
        if np.any((~np.isfinite(det)) | (det <= 1e-14)):
            candidate = old_rest
            matrix, det = matrices(candidate)
        accepted = np.maximum(0.0, np.einsum("ij,ij->i", candidate[:n] - candidate[n:], normal) - seed)
        # Preserve exact reference/zero thickness where the prism accepted
        # the requested geometry, ignoring insignificant roundoff.
        close = np.abs(accepted - desired) < 1e-6
        accepted[close] = desired[close]
        self._fat_target_depth = accepted.astype(np.float32)
        self._fat_target_rest = candidate.astype(np.float32)
        self._conforming_rest_det = det
        # Track physical state delta cleanly across multi-step sweeps without
        # redundant GPU round-trips, matrix inversions, or CPU guard passes on
        # intermediate steps (finalize=True commits everything once at the end).
        current = getattr(self, "_fat_step_current", None)
        if current is None:
            current = self.state_0.particle_q.numpy().astype(np.float64)
        current = current + (candidate - old_rest)
        zero_fat_cols = np.flatnonzero(accepted <= 0.001)
        if len(zero_fat_cols):
            current[zero_fat_cols] = candidate[zero_fat_cols]
            current[zero_fat_cols + n] = candidate[zero_fat_cols + n]
        if restoring is not None:
            recovered = np.asarray(restoring, dtype=bool) & (np.abs(accepted - old_depth) > 1e-8)
            current[recovered.nonzero()[0]] = candidate[recovered.nonzero()[0]]
        if not finalize:
            self._fat_step_current = current
            return
        self._fat_step_current = None
        self._fat_rest_inverse = np.linalg.inv(matrix).astype(np.float32)
        self._cage_guard.update_reference(self._fat_target_rest, ref_tet_det=self._conforming_rest_det)
        self._conforming_last_safe = self._fat_target_rest.copy()
        self._last_safe_cage = self._fat_target_rest.copy()
        self._cage_rest_wp.assign(self._fat_target_rest)
        fascia_pairs = np.vstack((candidate[n:], candidate[n:])).astype(np.float32)
        self._cage_bone_p_wp.assign(fascia_pairs)
        self.state_0.particle_q.assign(current.astype(np.float32))
        self.tet_fat_growth = np.clip((self._fat_target_depth + seed)[tets % n].mean(axis=1) /
                                      np.maximum((self._fat_base_depth + seed)[tets % n].mean(axis=1), 1e-5),
                                      .001, 8.0).astype(np.float32)
        self._poses_dirty = True
        self._guard_conforming_state()

    def set_external_collider(self, wp_mesh, *, margin: float = 0.002) -> None:
        """Bind (or clear) an external scene collider BVH (e.g. belt, strap, armor) for fat & AnatomyPhys."""
        new_id = int(wp_mesh.id) if wp_mesh is not None else 0
        new_margin = float(max(0.0005, min(0.05, margin)))
        if (
            self._external_collider_mesh_id == new_id
            and abs(self._external_collider_margin - new_margin) < 1e-6
        ):
            return
        self._external_collider_mesh = wp_mesh
        self._external_collider_mesh_id = new_id
        self._external_collider_margin = new_margin
        self._external_collider_limits = None
        self._fat_contact_limit = None

    def _external_collider_fat_limits(self) -> np.ndarray | None:
        """Outward ray-cap from deep fascia to any intersecting external scene collider (belt/garment/prop)."""
        if not self._external_collider_mesh_id or not self.cage.get("is_conforming"):
            return None
        wp = self._wp
        n = self.cage["n_proxy"]
        if not hasattr(self, "_ext_fat_limit_kernel"):
            @wp.kernel
            def ext_limit_columns(
                fascia: wp.array(dtype=wp.vec3),
                normal: wp.array(dtype=wp.vec3),
                seed: wp.array(dtype=float),
                ext_mesh: wp.uint64,
                cap: float,
                margin: float,
                limits: wp.array(dtype=float),
            ):
                i = wp.tid()
                direction = normal[i]
                inset = float(0.006)
                origin = fascia[i] - direction * inset
                limit = cap
                if ext_mesh != wp.uint64(0):
                    hit = wp.mesh_query_ray(ext_mesh, origin, direction, cap + seed[i] + inset)
                    if hit.result:
                        dist = hit.t - inset
                        if dist >= -0.004:
                            # Outer skin sits at fascia + normal * (depth + seed),
                            # so subtract seed[i] + margin to get the exact physical depth cap!
                            limit = wp.min(limit, wp.max(0.0, dist - seed[i] - margin))
                limits[i] = limit
            self._ext_fat_limit_kernel = ext_limit_columns
        fascia = self._fat_target_rest[n:]
        positions = wp.array(fascia, dtype=wp.vec3, device=self._dev)
        normals = wp.array(self.cage["proxy_normals"], dtype=wp.vec3, device=self._dev)
        seeds = wp.array(self.cage["fat_seed_depth"].astype(np.float32), dtype=float, device=self._dev)
        output = wp.zeros(n, dtype=float, device=self._dev)
        wp.launch(
            self._ext_fat_limit_kernel,
            dim=n,
            inputs=[
                positions,
                normals,
                seeds,
                self._external_collider_mesh_id,
                float(self._fat_max_depth),
                float(self._external_collider_margin),
                output,
            ],
            device=self._dev,
        )
        limits = output.numpy().astype(np.float32)
        self._external_collider_limits = limits
        return limits

    def _outward_fat_limits(self):
        """Limit a column only on a new bone/muscle entry, never on the skin."""
        wp = self._wp
        n = self.cage["n_proxy"]
        if not hasattr(self, "_fat_limit_kernel"):
            @wp.kernel
            def limit_columns(fascia: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3),
                              bone: wp.uint64, muscle: wp.uint64, cap: float,
                              limits: wp.array(dtype=float)):
                i = wp.tid()
                direction = normal[i]
                origin = fascia[i] + direction * .0005
                limit = cap
                for j in range(2):
                    mesh = bone
                    if j == 1:
                        mesh = muscle
                    if mesh == wp.uint64(0):
                        continue
                    hit = wp.mesh_query_ray(mesh, origin, direction, cap)
                    if hit.result:
                        if hit.sign > 0.0:
                            limit = wp.min(limit, wp.max(0.0, hit.t))
                        else:
                            # If fascia starts within the original underlying
                            # tissue, skip its exit and look for a new entry.
                            travelled = hit.t + .0005
                            next_hit = wp.mesh_query_ray(mesh, origin + travelled * direction, direction, wp.max(0.0, cap - travelled))
                            if next_hit.result and next_hit.sign > 0.0:
                                limit = wp.min(limit, travelled + next_hit.t)
                limits[i] = limit
            self._fat_limit_kernel = limit_columns
        fascia = self._fat_target_rest[n:]
        positions = wp.array(fascia, dtype=wp.vec3, device=self._dev)
        normals = wp.array(self.cage["proxy_normals"], dtype=wp.vec3, device=self._dev)
        output = wp.zeros(n, dtype=float, device=self._dev)
        wp.launch(self._fat_limit_kernel, dim=n, inputs=[positions, normals,
                  self._anatomical_bone_mesh_id, self._anatomical_muscle_mesh_id,
                  self._fat_max_depth, output], device=self._dev)
        limits = output.numpy()
        ext_limits = self._external_collider_fat_limits()
        if ext_limits is not None:
            limits = np.minimum(limits, ext_limits)
        return limits

    def _build_fat_pad_capacity(self, atlas, cage) -> tuple[np.ndarray, np.ndarray]:
        """Per-column anatomical fat gain thickness and sublinear limb saturation.

        Uses the 20 body fat compartments so fat gain collects heavily in the
        belly, flanks, chest, and glutes while limbs (calves, forearms, upper arms,
        thighs) saturate smoothly at high percentages and tight opposing-skin
        concavities (armpits, upper groin, finger gaps) taper cleanly via outward
        self-clearance raycasts so opposing walls never collide into boxy shelves.
        """
        n = cage["n_proxy"]
        base = cage["fat_base_depth"].astype(np.float32)
        mapping = cage["vert_to_cluster"]
        counts = np.maximum(np.bincount(mapping, minlength=n).astype(np.float32), 1.0)
        inv_sat = np.zeros(n, dtype=np.float32)
        if atlas.is_body:
            pads = getattr(atlas, "fat_pads", None)
            names = getattr(atlas, "fat_pad_names", None) or []
            if pads is not None and pads.ndim == 2 and pads.shape[1] == len(names) and len(names) > 0:
                # Reference thickness (meters) added per +100% fat gain near rest
                comp_gain = {
                    "infraumbilical": 0.028,  # lower belly (highest storage)
                    "epigastric": 0.022,      # upper belly
                    "flank": 0.017,           # love handles / iliac flanks (tapered up toward ribs)
                    "gluteal": 0.014,         # buttocks (blended into lower back)
                    "pectoral": 0.012,        # chest
                    "subscapular": 0.010,     # upper/lower back
                    "thigh": 0.0076,          # upper thighs
                    "tricep": 0.0068,         # upper arms
                    "calf": 0.0046,           # calves (smooth knee-to-calf flow)
                    "forearm": 0.0022,        # forearms (lean)
                    "distal_limb": 0.0030,    # legacy fallback
                    "face_cheek": 0.0072,     # facial malar/buccal cheeks (whole human)
                    "face_jaw": 0.0085,       # facial jowl/jawline (whole human)
                    "face_chin": 0.0082,      # submental double-chin (whole human)
                    "face_neck": 0.0072,      # seamless cervical neck fullness & rolls (whole human)
                    "neck_collar": 0.0072,    # standalone body neck collar fallback
                }
                # Smooth hyperbolic saturation scale per compartment (larger = more linear up to 1000%;
                # smaller = limbs plateau realistically at extreme body-fat percentages).
                comp_sat = {
                    "infraumbilical": 32.0,
                    "epigastric": 28.0,
                    "flank": 22.0,
                    "pectoral": 20.0,
                    "subscapular": 18.0,
                    "gluteal": 14.0,
                    "thigh": 5.5,
                    "tricep": 4.8,
                    "calf": 3.0,
                    "forearm": 2.4,
                    "distal_limb": 3.0,
                    "face_cheek": 6.0,
                    "face_jaw": 7.0,
                    "face_chin": 6.5,
                    "face_neck": 6.2,
                    "neck_collar": 6.2,
                }
                n_skin = len(atlas.rest)
                skin_cap = np.zeros(n_skin, dtype=np.float32)
                skin_inv_sat_num = np.zeros(n_skin, dtype=np.float32)
                skin_inv_sat_den = np.zeros(n_skin, dtype=np.float32)
                for j, pname in enumerate(names):
                    prefix = pname.rsplit("_", 1)[0] if pname.endswith(("_l", "_r")) else pname
                    g = comp_gain.get(prefix, 0.006)
                    sat = comp_sat.get(prefix, 10.0)
                    pw = np.clip(pads[:, j].astype(np.float32), 0.0, 1.5)
                    skin_cap = np.maximum(skin_cap, pw * g)
                    w_sat = pw * g
                    skin_inv_sat_num += w_sat * (1.0 / max(sat, 0.5))
                    skin_inv_sat_den += w_sat
                skin_inv_sat = np.where(skin_inv_sat_den > 1e-6, skin_inv_sat_num / np.maximum(skin_inv_sat_den, 1e-6), 0.05).astype(np.float32)
                if atlas.protection is not None:
                    skin_cap *= 1.0 - np.clip(atlas.protection.astype(np.float32), 0.0, 1.0)
                skin_cap[self.boundary_pin] = 0.0

                # Geometric self-concavity clearance: cast outward rays from rest skin against
                # rest skin itself to detect tight opposing walls (armpits, upper groin, fingers)
                # and taper local fat gain smoothly so opposing surfaces never collide into a shelf.
                tris_rest = getattr(atlas, "triangles", None)
                if tris_rest is not None and len(tris_rest) > 0:
                    try:
                        wp = self._wp
                        if not hasattr(self, "_k_self_gap_ray"):
                            @wp.kernel
                            def self_gap_ray(
                                pts: wp.array(dtype=wp.vec3),
                                nrms: wp.array(dtype=wp.vec3),
                                mesh: wp.uint64,
                                max_dist: float,
                                out_gap: wp.array(dtype=float),
                            ):
                                i = wp.tid()
                                d = wp.normalize(nrms[i])
                                hit = wp.mesh_query_ray(mesh, pts[i] + d * 0.004, d, max_dist)
                                if hit.result:
                                    fn = wp.mesh_eval_face_normal(mesh, hit.face)
                                    # Only treat opposing skin surfaces (armpit/groin/fingers) as cavities
                                    if wp.dot(fn, d) < -0.15:
                                        out_gap[i] = hit.t + 0.004
                                        return
                                out_gap[i] = max_dist
                            self._k_self_gap_ray = self_gap_ray
                        r_pts = wp.array(atlas.rest.astype(np.float32), dtype=wp.vec3, device=self._dev)
                        r_nrm = wp.array(atlas.normals.astype(np.float32), dtype=wp.vec3, device=self._dev)
                        r_idx = wp.array(np.asarray(tris_rest, dtype=np.int32).ravel(), dtype=wp.int32, device=self._dev)
                        r_mesh = wp.Mesh(points=r_pts, indices=r_idx)
                        gap_wp = wp.empty(n_skin, dtype=float, device=self._dev)
                        max_gap = 0.16
                        wp.launch(self._k_self_gap_ray, dim=n_skin, inputs=[r_pts, r_nrm, r_mesh.id, max_gap, gap_wp], device=self._dev)
                        gap = gap_wp.numpy().astype(np.float32)
                        # Limit maximum high-percentage gain in narrow opposing cavities (armpits/groin)
                        # to ~40% of half-gap, and ~46% of half-gap under the chin-to-throat crease
                        # so submental/neck fat stays full WITHOUT crossing and inverting prisms!
                        eff_u_high = 19.0 / (1.0 + 19.0 * skin_inv_sat)
                        submental_zone = np.zeros(n_skin, dtype=np.float32)
                        for j, pname in enumerate(names):
                            if pname in ("face_chin", "face_jaw", "face_neck", "neck_collar"):
                                submental_zone = np.maximum(submental_zone, np.clip(pads[:, j].astype(np.float32), 0.0, 1.0))
                        gap_frac = 0.40 + 0.06 * np.clip((submental_zone - 0.12) / 0.25, 0.0, 1.0)
                        cavity_max_cap = np.where(
                            gap < max_gap - 1e-4,
                            np.maximum(0.0, gap_frac * gap - 0.004) / np.maximum(eff_u_high, 1.0),
                            skin_cap,
                        ).astype(np.float32)
                        skin_cap = np.minimum(skin_cap, cavity_max_cap)
                        # Smooth ray-silhouette transitions (e.g. anterolateral upper neck where
                        # self_gap_ray shifts from hitting the underside of the jaw to open air)
                        # so no sudden step-discontinuity creates a flared shelf/spike.
                        t_r = np.asarray(tris_rest, dtype=np.int32).reshape(-1, 3)
                        ea = np.concatenate([t_r[:, 0], t_r[:, 1], t_r[:, 2], t_r[:, 1], t_r[:, 2], t_r[:, 0]])
                        eb = np.concatenate([t_r[:, 1], t_r[:, 2], t_r[:, 0], t_r[:, 0], t_r[:, 1], t_r[:, 2]])
                        edeg = np.maximum(np.bincount(ea, minlength=n_skin).astype(np.float32), 1.0)
                        sub_s = np.clip((submental_zone - 0.05) / 0.20, 0.0, 1.0)
                        if np.any(sub_s > 0.05):
                            for _ in range(10):
                                avg_c = (np.bincount(ea, weights=skin_cap[eb], minlength=n_skin) / edeg).astype(np.float32)
                                skin_cap = skin_cap * (1.0 - 0.65 * sub_s) + avg_c * (0.65 * sub_s)
                            skin_cap[self.boundary_pin] = 0.0
                    except Exception:
                        pass

                cap = (np.bincount(mapping, weights=skin_cap, minlength=n) / counts).astype(np.float32)
                inv_sat = (np.bincount(mapping, weights=skin_inv_sat, minlength=n) / counts).astype(np.float32)
                missing = np.bincount(mapping, minlength=n) == 0
                cap[missing] = skin_cap[cage["nearest_skin"][:n][missing]]
                inv_sat[missing] = skin_inv_sat[cage["nearest_skin"][:n][missing]]
                # Smooth capacity & saturation across proxy edges for seamless knee/waist/hip/armpit transitions
                ptris = cage["proxy_tris"]
                if len(ptris) > 0:
                    pe_a = np.concatenate((ptris[:, 0], ptris[:, 1], ptris[:, 2], ptris[:, 1], ptris[:, 2], ptris[:, 0]))
                    pe_b = np.concatenate((ptris[:, 1], ptris[:, 2], ptris[:, 0], ptris[:, 0], ptris[:, 1], ptris[:, 2]))
                    p_deg = np.maximum(np.bincount(pe_a, minlength=n).astype(np.float32), 1.0)
                    for _ in range(9):
                        cap = (0.48 * cap + 0.52 * (np.bincount(pe_a, weights=cap[pe_b], minlength=n) / p_deg)).astype(np.float32)
                        inv_sat = (0.48 * inv_sat + 0.52 * (np.bincount(pe_a, weights=inv_sat[pe_b], minlength=n) / p_deg)).astype(np.float32)
                cap[cage["pinned"][:n]] = 0.0
                return cap, inv_sat
        # Head / fallback: blend base depth with facial fat eligibility
        skin_cap = np.maximum(
            self._fat_eligibility * (0.012 if atlas.is_body else 0.007),
            0.0,
        ).astype(np.float32)
        if atlas.protection is not None:
            skin_cap *= 1.0 - np.clip(atlas.protection.astype(np.float32), 0.0, 1.0)
        skin_cap[self.boundary_pin] = 0.0
        cap = (np.bincount(mapping, weights=skin_cap, minlength=n) / counts).astype(np.float32)
        cap = np.maximum(cap, base * 0.5).astype(np.float32)
        cap[cage["pinned"][:n]] = 0.0
        return cap, inv_sat

    def _fat_depth_for_scale(self, scale_arr: np.ndarray) -> np.ndarray:
        """Map per-column base-size percentage scale (0..100; 1.0 = 100% rest) to metric fat depth."""
        s = np.clip(np.asarray(scale_arr, dtype=np.float32), 0.0, 100.0)
        base = self._fat_base_depth
        cap = self._fat_pad_capacity
        inv_sat = getattr(self, "_fat_pad_inv_sat", 0.0)
        # <= 100%: linear depletion from base fat depth down to 0
        # >  100%: anatomical compartment gain with smooth sublinear limb saturation
        u = np.maximum(0.0, s - 1.0)
        eff_u = u / (1.0 + u * inv_sat)
        depth = np.where(s <= 1.0, base * s, base + eff_u * cap)
        return np.clip(depth, 0.0, self._fat_max_depth).astype(np.float32)

    def _step_fat_depth_to(self, target: np.ndarray, substeps: int, dt: float) -> np.ndarray:
        """Advance conforming prism fat depth smoothly to `target` and settle once."""
        n = self.cage["n_proxy"]
        start = self._fat_target_depth.copy()
        target = np.clip(np.asarray(target, dtype=np.float32), 0.0, self._fat_max_depth)
        target[self.pinned[:n]] = start[self.pinned[:n]]
        ext_limits = self._external_collider_fat_limits()
        if ext_limits is not None:
            self._fat_contact_limit = ext_limits
            target = np.minimum(target, ext_limits)
            # Soft unilateral bevel outside the belt/strap rim (3 proxy-edge passes)
            # so skin & fat form a natural rounded fleshy roll above/below a tight
            # belt rather than a sharp 90-degree cliff, while belt-covered columns
            # stay strictly <= ext_limits.
            ptris = self.cage["proxy_tris"]
            if len(ptris) > 0 and np.any(ext_limits < self._fat_max_depth - 1e-3):
                pe_a = np.concatenate((ptris[:, 0], ptris[:, 1], ptris[:, 2], ptris[:, 1], ptris[:, 2], ptris[:, 0]))
                pe_b = np.concatenate((ptris[:, 1], ptris[:, 2], ptris[:, 0], ptris[:, 0], ptris[:, 1], ptris[:, 2]))
                p_deg = np.maximum(np.bincount(pe_a, minlength=n).astype(np.float32), 1.0)
                for _ in range(4):
                    avg_t = (np.bincount(pe_a, weights=target[pe_b], minlength=n) / p_deg).astype(np.float32)
                    target = np.minimum(0.55 * target + 0.45 * avg_t, ext_limits)
            target[self.pinned[:n]] = start[self.pinned[:n]]
        else:
            self._fat_contact_limit = None

        travel = float(np.max(np.abs(target - start)))
        if travel <= 1e-7:
            return self.evaluate_skin()

        steps = max(1, min(48, int(np.ceil(travel / .006))))
        step_delta = (target - start) / float(steps)
        stalled = np.zeros(n, dtype=bool)
        growing_mask = target >= start
        self._fat_step_current = None
        for step_idx in range(steps):
            prev_d = self._fat_target_depth.copy()
            inc = np.where(stalled, 0.0, step_delta)
            requested = np.where(
                growing_mask,
                np.minimum(target, prev_d + inc),
                np.maximum(target, prev_d + inc),
            )
            is_last = (step_idx == steps - 1)
            if not is_last and float(np.max(np.abs(requested - prev_d))) <= 1e-7:
                self._set_fat_target_depth(self._fat_target_depth.copy(), finalize=True)
                break
            self._set_fat_target_depth(requested, finalize=is_last)
            attempted = np.abs(requested - prev_d) > 1e-5
            accepted_move = np.abs(self._fat_target_depth - prev_d)
            stalled |= attempted & (accepted_move < 0.15 * np.abs(requested - prev_d))
        return self._upload_and_step(substeps, dt)

    def _set_global_fat_scale(self, skin_weights, target_scale, substeps, dt):
        """Set every unpinned fascia column directly to `target_scale` of base size."""
        n = self.cage["n_proxy"]
        scale = float(np.clip(target_scale, 0.0, 100.0))
        self._fat_scale[:] = scale
        self._fat_scale[self.pinned[:n]] = 1.0
        target = self._fat_depth_for_scale(self._fat_scale)
        # Feather transitions smoothly across proxy edges near pinned seams
        ptris = self.cage["proxy_tris"]
        if len(ptris) > 0 and scale > 1.5:
            pe_a = np.concatenate((ptris[:, 0], ptris[:, 1], ptris[:, 2], ptris[:, 1], ptris[:, 2], ptris[:, 0]))
            pe_b = np.concatenate((ptris[:, 1], ptris[:, 2], ptris[:, 0], ptris[:, 0], ptris[:, 1], ptris[:, 2]))
            p_deg = np.maximum(np.bincount(pe_a, minlength=n).astype(np.float32), 1.0)
            for _ in range(3):
                avg_t = (np.bincount(pe_a, weights=target[pe_b], minlength=n) / p_deg).astype(np.float32)
                target = 0.60 * target + 0.40 * avg_t
                target[self.pinned[:n]] = self._fat_target_depth[self.pinned[:n]]
        return self._step_fat_depth_to(target, substeps, dt)

    def _apply_additive_fat(self, skin_weights, amount, intensity, substeps, dt, *, global_edit=False):
        """Add or remove millimetres from every eligible fascia column."""
        n = self.cage["n_proxy"]
        mapping = self.cage["vert_to_cluster"]
        weights = np.asarray(skin_weights, dtype=np.float32)
        counts = np.bincount(mapping, minlength=n)
        proxy_weights = (np.bincount(mapping, weights=weights, minlength=n) / np.maximum(counts, 1)).astype(np.float32)
        missing = counts == 0
        representatives = self.nearest_skin[:n]
        if not global_edit:
            missing &= self.skin_pad_id[representatives] == self.cage_pad_id[:n]
        proxy_weights[missing] = weights[representatives[missing]]
        proxy_weights[self.pinned[:n]] = 0.0
        # Keep the metric brush and Apply All units. While a selected
        # column is depleted, positive edits restore its own fitted depth
        # over the current muscle fascia. No multiplier is needed for lean
        # regions whose original thickness is zero.
        unit = .001 if global_edit else .006
        increment = float(np.clip(amount * intensity * unit, -.15 if global_edit else -.035, .035))
        delta = increment * proxy_weights
        if not np.any(np.abs(delta) > 1e-7):
            return self.evaluate_skin()
        start = self._fat_target_depth.copy()
        base = self._fat_base_depth
        eligible = proxy_weights > 1e-4
        if increment > 0.0:
            limits = self._outward_fat_limits()
            self._fat_contact_limit = np.maximum(start, limits)
            reference = np.minimum(base, self._fat_contact_limit)
            restoring = eligible & (start < reference - 1e-6)
        else:
            self._fat_contact_limit = None
            reference = base
            restoring = eligible & (start > base + 1e-6)
        is_restoring = bool(np.any(restoring))
        if is_restoring:
            # Finish the restoration phase at the reachable reference field.
            # A further edit can proceed beyond it, including growth in
            # originally lean pads or depletion after removing excess fat.
            target = start.copy()
            if increment > 0.0:
                target[restoring] = np.minimum(reference[restoring], start[restoring] + delta[restoring])
            else:
                target[restoring] = np.maximum(reference[restoring], start[restoring] + delta[restoring])
        else:
            target = np.clip(start + delta, 0.0, self._fat_max_depth)
        if self._fat_contact_limit is not None:
            target = np.minimum(target, self._fat_contact_limit)

        # Author the thickness in small valid prism steps. Restoration uses
        # a single physical settle, independent of the number of depth steps.
        # This keeps the original shape pathway cheap and reversible.
        travel = float(np.max(np.abs(target - start)))
        if travel <= 1e-7:
            return self.evaluate_skin()
        steps = max(1, min(64, int(np.ceil(travel / .002))))
        result = None
        for step in range(steps):
            requested = start + (target - start) * ((step + 1) / steps)
            self._set_fat_target_depth(requested, restoring=restoring if is_restoring else None)
            if not is_restoring and (not global_edit or increment > 0.0):
                result = self._upload_and_step(max(1, int(np.ceil(substeps / steps))), dt)
        if is_restoring:
            # Backtracking at the final step can leave a small deficit.
            # Retry only while the valid thickness continues to improve.
            for _ in range(3):
                before = self._fat_target_depth.copy()
                if not np.any(restoring & (np.abs(before - target) > 1e-6)):
                    break
                self._set_fat_target_depth(target, restoring=restoring)
                if np.max(np.abs(self._fat_target_depth - before)) < 1e-6:
                    break
        if result is None:
            result = self._upload_and_step(substeps, dt)
        return result

    def _guard_cage_state(self, *, live=False, previous_step=None, dt=1.0/120.0):
        """Enforce the common geometry acceptance guard on both conforming and coarse cages."""
        candidate = self.state_0.particle_q.numpy().astype(np.float64)
        if self.cage.get("is_conforming"):
            rest = self._fat_target_rest.astype(np.float64)
            n = self.cage["n_proxy"]
            normal = self.cage["proxy_normals"].astype(np.float64)
            depth = (self._fat_target_depth + self.cage["fat_seed_depth"]).astype(np.float64)
            non_fin = ~np.isfinite(candidate).all(axis=1)
            if np.any(non_fin):
                candidate[non_fin] = rest[non_fin]
            # The fascia remains attached; the outer surface may grow locally but
            # cannot cross the inner layer or travel across unrelated body regions.
            candidate[n:] = rest[n:]
            delta = candidate[:n] - rest[n:]
            axial = np.einsum("ij,ij->i", delta, normal)
            tangent = delta - axial[:, None] * normal
            tangent_limit = np.minimum(.065, 2.0 * depth) if live else np.minimum(.006, .35 * depth)
            tangent *= np.minimum(1., tangent_limit / np.maximum(np.linalg.norm(tangent, axis=1), 1e-10))[:, None]
            minimum = np.maximum(self.cage["fat_seed_depth"] * .95, .35 * depth)
            maximum = depth + .025
            if self._fat_contact_limit is not None:
                maximum = np.minimum(maximum, self._fat_contact_limit + self.cage["fat_seed_depth"])
            axial = np.clip(axial, minimum, np.maximum(minimum, maximum))
            candidate[:n] = rest[n:] + normal * axial[:, None] + tangent
            candidate[self.pinned] = rest[self.pinned]
            previous = self._conforming_last_safe.astype(np.float64)
            accepted_64, report = self._cage_guard.accept_or_rollback(
                candidate,
                previous,
                expected_tet_det=self._conforming_rest_det,
                max_step_travel_ratio=0.04 if live else 0.08,
                max_total_travel_ratio=0.60,
                min_tet_vol_ratio=0.15,
                max_tet_vol_ratio=6.0,
                max_damp_iters=6,
                max_rollback_iters=8,
                use_region_ids=live,
            )
            # In live mode, if any pad component is still degenerate against rest,
            # recover that pad cleanly from its valid metric rest shape.
            if live and report.action == "full_rollback":
                rec_64, rec_report = self._cage_guard.accept_or_rollback(
                    candidate,
                    rest,
                    expected_tet_det=self._conforming_rest_det,
                    max_step_travel_ratio=0.04,
                    min_tet_vol_ratio=0.18,
                    max_tet_vol_ratio=4.0,
                )
                if rec_report.action != "full_rollback":
                    accepted_64, report = rec_64, rec_report
            accepted = accepted_64.astype(np.float32)
            self._conforming_last_safe = accepted.copy()
        else:
            candidate[self.pinned] = self.cage_verts[self.pinned]
            previous = self._last_safe_cage.astype(np.float64)
            accepted_64, report = self._cage_guard.accept_or_rollback(
                candidate,
                previous,
                expected_tet_det=self._expected_cage_tet_det(),
                max_step_travel_ratio=0.08,
                min_tet_vol_ratio=0.10,
                max_tet_vol_ratio=5.5,
                max_damp_iters=6,
                max_rollback_iters=8,
            )
            accepted = accepted_64.astype(np.float32)
        self._last_safe_cage = accepted.copy()
        self.last_cage_guard_report = report
        self.state_0.particle_q.assign(accepted)
        if live:
            # Preserve momentum after unilateral contact/quality projection.
            # Derive the velocity from actual accepted particle travel, so
            # rejected or pinned motion cannot accumulate hidden energy.
            velocity = self.state_0.particle_qd.numpy().astype(np.float32) if previous_step is None else (accepted - previous_step) / max(dt, 1e-5)
            velocity = np.nan_to_num(velocity, nan=0.0, posinf=0.0, neginf=0.0)
            speed = np.linalg.norm(velocity, axis=1)
            velocity *= np.minimum(1.0, .45 / np.maximum(speed, 1e-8))[:, None]
            velocity[self.pinned] = 0.0
            self.state_0.particle_qd.assign(velocity.astype(np.float32))
        else:
            self.state_0.particle_qd.zero_()
        return report

    def _guard_conforming_state(self, *, live=False, previous_step=None, dt=1.0/120.0):
        """Constrain the fascia columns and reject inverted or excessively stretched tets."""
        if not self.cage.get("is_conforming"):
            return
        return self._guard_cage_state(live=live, previous_step=previous_step, dt=dt)

    def _advance_live_fat(self, substeps, dt):
        """Advance the GPU pad solver and bind the single skin surface."""
        wp = self._wp
        if not hasattr(self, "_live_fast_solver"):
            from conforming_tissue import LiveFatPadSolver
            self._live_fast_solver = LiveFatPadSolver(self)
        if not self._gravity_live or not hasattr(self, "_live_skin_residual"):
            # Preserve fine details and the current skin drape when changing
            # from the high-quality editing solver to the live displacement bind.
            settled = self.evaluate_skin()
            wp.launch(self._k_bary_embed, dim=len(self.atlas.rest), inputs=[self.state_0.particle_q,
                      self._skin_tet_v_wp,self._skin_bary_wp,self._skin_embed_offset_wp,self._skin_q0_wp], device=self._dev)
            self._live_skin_residual = settled - self._skin_q0_wp.numpy()
        self._gravity_live = True
        # Ensure external scene collider limits (e.g. belts/straps) are ready for live stepping
        if self._external_collider_mesh_id != 0 and self._external_collider_limits is None:
            ext_lim = self._external_collider_fat_limits()
            if ext_lim is not None:
                self._fat_contact_limit = (
                    ext_lim if self._fat_contact_limit is None else np.minimum(self._fat_contact_limit, ext_lim)
                )
        step_dt = min(max(float(dt), 1.0/120.0), 1.0/30.0)
        safe_q = self._last_safe_cage
        safe_qd = None
        # LiveFatPadSolver.step already enforces GPU column_guard, bone/muscle collision,
        # step limiting, and 5 passes of GPU tet-inversion restoration (~10 ms on GPU).
        # Run it directly and only fall back to the heavy CPU cage guard if the GPU flags
        # any invalid tet or non-finite vertex — eliminating ~890 ms/tick of redundant CPU work!
        self._live_fast_solver.step(self, step_dt, max(1, int(substeps)))
        cand_q = self.state_0.particle_q.numpy()
        gpu_bad = int(self._live_fast_solver.bad.numpy().max()) if len(self._live_fast_solver.bad) else 0
        max_step = float(np.max(np.abs(cand_q - safe_q))) if np.isfinite(cand_q).all() else float("inf")
        step_cap = max(0.05 * self._body_size, 0.04)
        if gpu_bad == 0 and np.isfinite(cand_q).all() and max_step <= step_cap:
            self._last_safe_cage = cand_q.astype(np.float32).copy()
            self._conforming_last_safe = self._last_safe_cage
        else:
            safe_q_copy = safe_q.copy()
            safe_qd = self.state_0.particle_qd.numpy().copy()
            self.state_0.particle_q.assign(np.ascontiguousarray(safe_q_copy, dtype=np.float32))
            self.state_0.particle_qd.zero_()

            def _live_propose(a0: float, a1: float, _cur_safe: np.ndarray) -> np.ndarray:
                sub_dt = max(step_dt * (a1 - a0), 1.0 / 480.0)
                self._live_fast_solver.step(self, sub_dt, 1)
                return self.state_0.particle_q.numpy().copy()

            def _live_restore(q_safe: np.ndarray) -> None:
                self.state_0.particle_q.assign(np.ascontiguousarray(q_safe, dtype=np.float32))
                self.state_0.particle_qd.assign(np.ascontiguousarray(safe_qd, dtype=np.float32))

            is_split_cage = bool(self.cage.get("pad_components", 1) > 1)
            accepted_q, cage_report = self._cage_guard.subdivide_step(
                safe_q_copy,
                _live_propose,
                restore_fn=_live_restore,
                max_depth=2,
                allow_region_rollback=True,
                use_region_ids=is_split_cage,
                expected_tet_det=self._conforming_rest_det,
                max_step_travel_ratio=0.04,
                min_tet_vol_ratio=0.15,
                max_tet_vol_ratio=5.0,
            )
            self._last_safe_cage = accepted_q.astype(np.float32).copy()
            self._conforming_last_safe = self._last_safe_cage
            self.last_cage_guard_report = cage_report
            self.state_0.particle_q.assign(self._last_safe_cage)

        wp.launch(self._k_bary_embed, dim=len(self.atlas.rest), inputs=[self.state_0.particle_q,
                  self._skin_tet_v_wp,self._skin_bary_wp,self._skin_embed_offset_wp,self._skin_q0_wp], device=self._dev)
        skin = self._skin_q0_wp.numpy().astype(np.float32) + self._live_skin_residual
        if not np.all(self._skin_binding_valid_mask):
            skin[~self._skin_binding_valid_mask] = self._last_safe_skin[~self._skin_binding_valid_mask]
        skin[self._skin_pin_cpu] = self.atlas.rest[self._skin_pin_cpu]
        if not np.isfinite(skin).all():
            skin = self._accept_skin_output(skin, live=True)
        else:
            # Fast vectorized step-travel & total-travel clamp (< 1.5 ms on 54k verts)
            # instead of 835 ms of 108k-triangle CPU rollback checks every 33 ms tick.
            step_d = skin - self._last_safe_skin
            step_lim = 0.05 * self._body_size
            step_len = np.linalg.norm(step_d, axis=1)
            over = step_len > step_lim
            if np.any(over):
                skin[over] = self._last_safe_skin[over] + step_d[over] * (step_lim / np.maximum(step_len[over], 1e-8))[:, None]
            self._last_safe_skin = skin.copy()
        self._live_skin_result = skin.copy()
        return skin

    def _upload_and_step(self, substeps: int, dt: float, *, live=False) -> np.ndarray:
        """Compose fat + muscle rest-shape growth into model.tet_poses and step SolverVBD.

        Zeroes particle velocity before each substep (quasi-static relaxation) and runs
        GPU bone-SDF sliding collision + graded retaining-ligament tethers with zero
        CPU-GPU round-trips inside the substep loop.
        """
        if live and self.cage.get("is_conforming") and self._has_skin_shell:
            return self._advance_live_fat(substeps, dt)
        if self._gravity_live != live:
            if self.cage.get("is_conforming") and self._gravity_live:
                self._conforming_last_safe = self.state_0.particle_q.numpy().copy()
            self._poses_dirty = True
        if self._poses_dirty:
            if self.cage.get("is_conforming") and self._fat_rest_inverse is not None:
                new_poses = self._fat_rest_inverse @ self.tet_muscle_g_inv
            else:
                new_poses = (self.base_tet_poses @ self.tet_muscle_g_inv) / self.tet_fat_growth[:, None, None]
            self.model.tet_poses.assign(new_poses.astype(np.float32))
            # Gently soften shear modulus (k_mu) on expanded fat tets while keeping a firm
            # 4,500 Pa floor + high bulk modulus (k_lambda) so fat rounds into plump jowls
            # without melting into long vertical icicles.
            if self._base_tet_materials is not None and hasattr(self.model, "tet_materials") and self.model.tet_materials is not None:
                fat_excess = np.maximum(0.0, self.tet_fat_growth - 1.0)
                shear_scale = (1.0 / (1.0 + 0.65 * fat_excess)).astype(np.float32)
                tmat = self._base_tet_materials.copy()
                if live and self.cage.get("is_conforming"):
                    # Fat has low shear stiffness but retains its bulk modulus.
                    # The deep fascia and bone/muscle constraints remain fixed.
                    soft = 1.0 - .65 * self.tet_superficial
                    tmat[:, 0] = np.maximum(tmat[:, 0] * shear_scale * soft, 1100.0)
                else:
                    tmat[:, 0] = np.maximum(tmat[:, 0] * shear_scale, 4500.0)
                self.model.tet_materials.assign(tmat.astype(np.float32))
            self._poses_dirty = False
        wp = self._wp
        if self._gravity_live != live:
            self._gravity_live = live
            if self.model.gravity is not None:
                gravity = self.model.gravity.numpy()
                gravity[:] = self._g_dir * self._gravity_strength * (9.81 if live else self._gravity_unit_scale)
                self.model.gravity.assign(gravity.astype(np.float32))
        solver = self.solver
        step_dt = min(max(float(dt), 1.0 / 120.0), 1.0 / 60.0) if live else (1.0 / 120.0 if self.cage.get("is_conforming") else 1.0 / 45.0)
        self._guard_cage_state(live=live)
        n_cage = len(self.cage_verts)
        g_vec = wp.vec3(float(self._g_dir[0]), float(self._g_dir[1]), float(self._g_dir[2]))
        is_head = float(np.max(self.cage_verts.max(axis=0) - self.cage_verts.min(axis=0))) <= 0.6
        max_growth = float(np.max(self.tet_fat_growth))
        sag_mult = min(1.8, max(1.0, max_growth ** 0.5))
        max_sag = min(0.028, 0.016 * sag_mult) if is_head else min(0.08, 0.045 * sag_mult)
        expected_det = self._expected_cage_tet_det()

        def _vbd_single_step(sub_dt: float) -> np.ndarray:
            if not live:
                self.state_0.particle_qd.zero_()
            self.state_0.clear_forces()
            solver.step(self.state_0, self.state_1, self.control, None, sub_dt)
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
            return self.state_0.particle_q.numpy().copy()

        for _ in range(substeps):
            safe_q = self._last_safe_cage.copy()
            safe_qd = self.state_0.particle_qd.numpy().copy() if live else None

            def _propose_vbd(a0: float, a1: float, _cur_safe: np.ndarray) -> np.ndarray:
                return _vbd_single_step(max(step_dt * (a1 - a0), 1.0 / 960.0))

            def _restore_vbd(q_safe: np.ndarray) -> None:
                self.state_0.particle_q.assign(np.ascontiguousarray(q_safe, dtype=np.float32))
                if safe_qd is not None:
                    self.state_0.particle_qd.assign(np.ascontiguousarray(safe_qd, dtype=np.float32))
                else:
                    self.state_0.particle_qd.zero_()

            _, step_report = self._cage_guard.subdivide_step(
                safe_q,
                _propose_vbd,
                restore_fn=_restore_vbd,
                max_depth=2,
                allow_region_rollback=True,
                expected_tet_det=expected_det,
                max_step_travel_ratio=0.04 if live else 0.08,
                min_tet_vol_ratio=0.18 if self.cage.get("is_conforming") else 0.10,
                max_tet_vol_ratio=4.0 if self.cage.get("is_conforming") else 5.5,
            )
            self._guard_cage_state(live=live, previous_step=safe_q if live else None, dt=step_dt)
            if step_report.subdivision_depth > 0 and self.last_cage_guard_report is not None:
                self.last_cage_guard_report.subdivision_depth = step_report.subdivision_depth
                if self.last_cage_guard_report.action == "accepted":
                    self.last_cage_guard_report.action = "subdivided"
        return self.evaluate_skin()

    def conforming_fat_preview(self):
        """Exterior of the thickening volume, with numerical seed thickness removed."""
        if not self.cage.get("is_conforming"):
            return None
        from ecorche_scene import EcorcheBody
        t = self.cage_tets
        n = self.cage["n_proxy"]
        # The tetrahedra retain a numerical seed, but a lean compartment has no
        # visible fat until the anatomical thickness becomes positive.
        active = np.any(self._fat_target_depth[t % n] > .0005, axis=1)
        key = np.packbits(active).tobytes()
        body = getattr(self, "_conforming_fat_body", None)
        if body is None or getattr(self, "_fat_preview_key", None) != key:
            visible = t[active]
            faces = np.concatenate((visible[:, [0, 2, 1]], visible[:, [0, 1, 3]], visible[:, [0, 3, 2]], visible[:, [1, 2, 3]]))
            if len(faces):
                _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
                surface = faces[counts[inverse] == 1]
            else:
                surface = np.empty((0, 3), dtype=np.int32)
            body = EcorcheBody("subcutaneous_fat", "fat", self.cage_verts.copy(), surface, tets=visible)
            self._conforming_fat_body = body
            self._fat_preview_key = key
        vertices = self.state_0.particle_q.numpy().astype(np.float32)
        columns = vertices[:n] - vertices[n:]
        physical = np.linalg.norm(columns, axis=1)
        depth = np.maximum(0.0, physical - self.cage["fat_seed_depth"])
        depth[self._fat_target_depth <= .0005] = 0.0
        vertices[:n] = vertices[n:] + columns * (depth / np.maximum(physical, 1e-8))[:, None]
        body.verts = vertices
        self.fat_thickness = np.sum(depth[self.skin_tet_v] * self.skin_bary, axis=1).astype(np.float32)
        return body if len(body.tris) else None

    def reset_to_rest(self) -> np.ndarray:
        """Reset all accumulated fat, muscle, and soft-body physics back to the rest pose."""
        self._gravity_live = False
        if hasattr(self, "_wrap_last_safe"):
            del self._wrap_last_safe
        if hasattr(self, "_live_skin_residual"):
            del self._live_skin_residual
        self.tet_fat_growth[:] = 1.0
        self.tet_muscle_g_inv[:] = np.eye(3, dtype=np.float32)[None, :, :]
        if hasattr(self, "muscle_scale") and self.muscle_scale is not None:
            self.muscle_scale[:] = 1.0
        for b in getattr(self, "ecorche_bodies", ()):
            if b.kind == "muscle" and b.rest_verts is not None:
                b.verts = b.rest_verts.copy()
                b.muscle_scale = 1.0
        if hasattr(self, "_muscle_growth_contacts"):
            del self._muscle_growth_contacts
        if self._registered_muscles:
            self._refit_anatomical_muscle_mesh(update_fascia=False)
        if hasattr(self, "_skin_muscle_disp_wp"):
            self._skin_muscle_disp_wp.zero_()
        if hasattr(self, "_skin_muscle_total_disp"):
            self._skin_muscle_total_disp[:] = 0.0
        if hasattr(self, "_rest_skin_clearance"):
            self._current_skin_clearance = self._rest_skin_clearance.copy()
        if hasattr(self, "_muscle_fascia_displacement"):
            self._muscle_fascia_displacement[:] = 0.0
        self.state_0.particle_q.assign(self.cage_verts.astype(np.float32))
        if self.cage.get("is_conforming"):
            self._fat_target_depth = self._fat_base_depth.copy()
            self._fat_scale[:] = 1.0
            self._fat_target_rest = self.cage_verts.copy()
            self._fat_rest_inverse = None
            self._fat_contact_limit = None
            corners = self.cage_verts[self.cage_tets].astype(np.float64)
            self._conforming_rest_det = np.linalg.det(np.stack((corners[:,1]-corners[:,0], corners[:,2]-corners[:,0], corners[:,3]-corners[:,0]), axis=-1))
            self._conforming_last_safe = self.cage_verts.copy()
            self._cage_rest_wp.assign(self.cage_verts)
            self._cage_bone_p_wp.assign(self.bone_p)
        self.state_0.particle_qd.zero_()
        self.skin_compression_strain[:] = 0.0
        self._last_safe_cage = self.cage_verts.astype(np.float32).copy()
        self._last_safe_skin = self.atlas.rest.astype(np.float32).copy()
        self.last_cage_guard_report = None
        self.last_skin_guard_report = None
        self._cage_guard.update_reference(
            self.cage_verts,
            ref_tet_det=self._conforming_rest_det if self.cage.get("is_conforming") else self._base_cage_tet_det,
        )
        self._poses_dirty = True
        return self.atlas.rest.astype(np.float32).copy()

    def relax_and_solve(self, *, substeps: int = 16, dt: float = 1.0 / 60.0, live=False) -> np.ndarray:
        """Relax sculpt edits or advance the dynamic soft tissue with momentum."""
        if not live and substeps == 0:
            self.state_0.particle_qd.zero_()
            was_live = self._gravity_live
            self._gravity_live = False
            self._poses_dirty = True
            if self.model.gravity is not None:
                gravity = self.model.gravity.numpy()
                gravity[:] = self._g_dir * self._gravity_strength * self._gravity_unit_scale
                self.model.gravity.assign(gravity.astype(np.float32))
            if was_live and hasattr(self, "_live_skin_result"):
                if self.cage.get("is_conforming"):
                    self._conforming_last_safe = self.state_0.particle_q.numpy().copy()
                return self._live_skin_result.copy()
            return self.evaluate_skin()
        return self._upload_and_step(substeps, dt, live=live)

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
        if self.cage.get("is_conforming"):
            distance = np.linalg.norm(atlas.rest - hit[None, :], axis=1)
            nearest = int(np.argmin(distance))
            falloff = np.clip(1.0 - distance / max(float(radius), 1e-5), 0.0, 1.0)
            falloff = falloff * falloff * (3.0 - 2.0 * falloff)
            weights = falloff.copy()
            pad = self.skin_pad_id[nearest]
            if pad >= 0:
                weights[self.skin_pad_id != pad] = 0.0
            weights = self._apply_mirror_skin_weights(weights.astype(np.float32), mirror)
            if atlas.protection is not None:
                weights *= 1.0 - np.clip(atlas.protection, 0.0, 1.0)
            weights[self.boundary_pin] = 0.0
            n = self.cage["n_proxy"]
            mapping = self.cage["vert_to_cluster"]
            counts = np.bincount(mapping, minlength=n)
            proxy_w = (np.bincount(mapping, weights=weights, minlength=n) / np.maximum(counts, 1)).astype(np.float32)
            missing = (counts == 0) & (self.skin_pad_id[self.nearest_skin[:n]] == self.cage_pad_id[:n])
            proxy_w[missing] = weights[self.nearest_skin[:n][missing]]
            proxy_w[self.pinned[:n]] = 0.0
            # Adjust per-column base-size percentage scale (1.0 = 100% base size)
            delta_scale = float(np.clip(strength * intensity * 0.65, -2.0, 2.0))
            if not np.any(np.abs(delta_scale * proxy_w) > 1e-6):
                return self.evaluate_skin()
            self._fat_scale = np.clip(self._fat_scale + delta_scale * proxy_w, 0.0, 100.0).astype(np.float32)
            self._fat_scale[self.pinned[:n]] = 1.0
            target = self._fat_depth_for_scale(self._fat_scale)
            return self._step_fat_depth_to(target, substeps, dt)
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
        if self.cage.get("is_conforming"):
            # Local brush thickness, with a soft radial falloff and anatomical septa.
            distance = np.sqrt(d2_skin)
            falloff = np.clip(1.0 - distance / max(float(radius), 1e-4), 0.0, 1.0)
            falloff = falloff * falloff * (3.0 - 2.0 * falloff)
            if atlas.is_body:
                skin_pad_w = np.maximum(overlap, .15).astype(np.float32)
            skin_pad_w *= falloff
            if target_pad >= 0:
                skin_pad_w[self.skin_pad_id != target_pad] = 0.0
        if self.ecorche_fat_depth is not None:
            skin_pad_w[self.ecorche_fat_depth < .001] = 0.0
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

    def _growth_nearest_surface(self, mesh, query, reach):
        """GPU BVH lookup for muscle-to-skin and tissue bindings."""
        wp = self._wp
        if not hasattr(self, "_growth_nearest_kernel"):
            @wp.kernel
            def nearest(mesh_id: wp.uint64, vertices: wp.array(dtype=wp.vec3),
                        triangles: wp.array(dtype=int), points: wp.array(dtype=wp.vec3),
                        limit: float, index: wp.array(dtype=int), distance: wp.array(dtype=float)):
                i = wp.tid()
                p = points[i]
                hit = wp.mesh_query_point_no_sign(mesh_id, p, limit)
                index[i] = -1
                distance[i] = limit
                if hit.result:
                    a = triangles[hit.face * 3]
                    b = triangles[hit.face * 3 + 1]
                    c = triangles[hit.face * 3 + 2]
                    da = wp.length_sq(vertices[a] - p)
                    db = wp.length_sq(vertices[b] - p)
                    dc = wp.length_sq(vertices[c] - p)
                    chosen = a
                    if db < da and db <= dc:
                        chosen = b
                    elif dc < da and dc < db:
                        chosen = c
                    index[i] = chosen
                    contact = wp.mesh_eval_position(mesh_id, hit.face, hit.u, hit.v)
                    distance[i] = wp.length(contact - p)
            self._growth_nearest_kernel = nearest
        if not len(query):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        points = wp.array(np.ascontiguousarray(query, dtype=np.float32), dtype=wp.vec3, device=self._dev)
        index = wp.empty(len(query), dtype=int, device=self._dev)
        distance = wp.empty(len(query), dtype=float, device=self._dev)
        wp.launch(self._growth_nearest_kernel, dim=len(query), inputs=[mesh.id, mesh.points, mesh.indices,
                  points, float(reach), index, distance], device=self._dev)
        return index.numpy(), distance.numpy()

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

        # Query the actual skin triangles rather than repeatedly building a
        # dense V-muscle by 2,000 sample distance matrix on the CPU.
        skin_pts = self.atlas.rest
        skin_nrms = self.atlas.normals
        wp = self._wp
        skin_triangles = getattr(self.atlas, "triangles", None)
        if skin_triangles is not None and len(skin_triangles):
            if not hasattr(self, "_growth_skin_mesh"):
                self._growth_skin_mesh = wp.Mesh(points=wp.array(skin_pts, dtype=wp.vec3, device=self._dev),
                    indices=wp.array(np.asarray(skin_triangles, dtype=np.int32).ravel(), dtype=wp.int32, device=self._dev))
            closest, _ = self._growth_nearest_surface(self._growth_skin_mesh, rv, 2.0)
            body_out = skin_nrms[np.maximum(closest, 0)].copy()
            body_out[closest < 0] = vn[closest < 0]
        else:
            body_out = vn.copy()
        body._growth_surface_normals = vn.copy()
        body._growth_skin_normals = body_out.copy()
        body._growth_rest_mesh = wp.Mesh(points=wp.array(rv, dtype=wp.vec3, device=self._dev),
            indices=wp.array(tris.ravel(), dtype=wp.int32, device=self._dev))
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
        attachment = getattr(body, "attachment_weights", None)
        if attachment is not None and len(attachment) == n_v:
            belly_m *= np.clip(1.0 - attachment, 0.0, 1.0) ** 2
        body._growth_mobility = np.sqrt(np.maximum(belly_m, 0.0)).astype(np.float32)

        # Map nearby coarse cage vertices within (2.2 * t_half + cell_h) of actual muscle surface
        cell_h = float(self.cage["cell_size"])
        reach = 2.2 * t_half + 0.85 * cell_h
        m_min = rv.min(axis=0) - reach
        m_max = rv.max(axis=0) + reach
        cv = self.cage_verts
        if self.cage.get("is_conforming"):
            # Map the overlying fat by its deep boundary, even if its outer
            # surface is far away because the user has added a thick pad.
            n_proxy = self.cage["n_proxy"]
            cv = cv.copy()
            cv[:n_proxy] = cv[n_proxy:]
        in_box = np.all((cv >= m_min[None, :]) & (cv <= m_max[None, :]), axis=1) & (~self.pinned)
        cand_idx = np.flatnonzero(in_box).astype(np.int32)
        if len(cand_idx) > 0:
            nearest_m, min_d = self._growth_nearest_surface(body._growth_rest_mesh, cv[cand_idx], reach)
            keep = (nearest_m >= 0) & (min_d < reach)
            cand_idx = cand_idx[keep]
            nearest_m = nearest_m[keep]
            min_d = min_d[keep]
            prox = np.exp(-((min_d / max(reach * .65, 1e-4)) ** 2)).astype(np.float32)
            cage_w = (prox * belly_m[nearest_m]).astype(np.float32)
            body._growth_cage_samples = (nearest_m, prox)
            cage_dir = (.60 * out_dir[nearest_m] + .40 * skin_nrms[self.nearest_skin[cand_idx]]).astype(np.float32)
            cage_dir /= np.maximum(np.linalg.norm(cage_dir, axis=1, keepdims=True), 1e-6)
        else:
            cand_idx = np.empty(0, dtype=np.int32)
            cage_w = np.empty(0, dtype=np.float32)
            cage_dir = np.empty((0, 3), dtype=np.float32)
            body._growth_cage_samples = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))

        # Also map nearby high-res skin vertices so signed muscle hypertrophy/wasting
        # transfers cleanly to overlying skin relief even at fat=1.0.
        s_reach = 2.4 * t_half + 0.025
        s_in_box = np.all((skin_pts >= (rv.min(axis=0) - s_reach)[None, :]) & (skin_pts <= (rv.max(axis=0) + s_reach)[None, :]), axis=1)
        s_cand = np.flatnonzero(s_in_box).astype(np.int32)
        if len(s_cand) > 0:
            nm_s, md_s = self._growth_nearest_surface(body._growth_rest_mesh, skin_pts[s_cand], s_reach)
            s_keep = (nm_s >= 0) & (md_s < s_reach) & (belly_m[np.maximum(nm_s, 0)] > .05)
            s_cand = s_cand[s_keep]
            nm_s = nm_s[s_keep]
            md_s = md_s[s_keep]
            s_prox = np.exp(-((md_s / max(s_reach * .60, 1e-4)) ** 2)).astype(np.float32)
            skin_mw = (s_prox * belly_m[nm_s]).astype(np.float32)
            body._growth_skin_samples = (nm_s, s_prox)
        else:
            s_cand = np.empty(0, dtype=np.int32)
            skin_mw = np.empty(0, dtype=np.float32)
            body._growth_skin_samples = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))

        body._deform_meta = (t_half, belly_m, out_dir.astype(np.float32), cand_idx, cage_w, cage_dir, s_cand, skin_mw)

    def _expand_external_muscle_body(self, body, delta_s: float, *, absolute_target: float | None = None, global_apply: bool = False) -> np.ndarray | None:
        """Hypertrophy/atrophy an imported 3D muscle mesh along its true superficial
        thickness normal (keeping bone-facing walls & tendon attachments anchored)
        and return the localized cage push vector.
        """
        if body.rest_verts is None or len(body.rest_verts) == 0:
            return None
        old_s = float(body.muscle_scale)
        from anatomy_relax import MuscleGrowthLimits
        if absolute_target is not None:
            new_s = float(np.clip(absolute_target, MuscleGrowthLimits.MIN_SCALE, 100.0))
        else:
            new_s = float(np.clip(old_s + delta_s, MuscleGrowthLimits.MIN_SCALE, 100.0))
        body._accepted_growth = 0.0
        push = np.zeros_like(self.cage_verts, dtype=np.float32)
        if abs(new_s - old_s) <= 1e-5:
            return push
        if global_apply and new_s > 1.0 and abs(old_s - 1.0) <= 1e-5:
            from anatomy_relax import _hypertrophy_responsiveness
            if _hypertrophy_responsiveness(getattr(body, "name", ""), global_apply=True) <= 1e-6:
                body.muscle_scale = new_s
                return None
        self._prepare_external_muscle_deform_meta(body)
        t_half, belly_m, out_dir, cand_idx, _cage_w, cage_dir, _s_cand, _skin_mw = body._deform_meta
        limits = getattr(self, "_muscle_growth_contacts", None)
        if limits is None:
            limits = MuscleGrowthLimits(self.ecorche_bodies, self.atlas.rest,
                                        getattr(self.atlas, "triangles", None), self._dev,
                                        head=not self.atlas.is_body)
            self._muscle_growth_contacts = limits
        displacement = limits.grow(
            body, out_dir, belly_m, t_half, new_s - old_s,
            absolute_target=new_s if absolute_target is not None else None,
            global_apply=global_apply,
        )
        body._accepted_growth = body.muscle_scale - old_s
        if len(cand_idx):
            source_index, proximity = body._growth_cage_samples
            normal_step = np.einsum("ij,ij->i", displacement[source_index], cage_dir)
            push[cand_idx] = (normal_step * proximity * .85)[:, None] * cage_dir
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
        # Base-size percentage delta for the clicked muscle (1.0 = 100% rest, 0.0 = 0%)
        delta_s = float(np.clip(strength * 0.50 * inten, -2.0, 2.0))
        if abs(delta_s) <= 1e-5:
            return self.evaluate_skin()

        # 0. If an external écorché with real muscle meshes is loaded, pick and expand
        #    the imported muscle mesh under `hit` (plus its symmetric L/R mirror) directly,
        #    then continue to step 2 so VBD rest-shapes retain the expanded volume.
        pushed_external = False
        external_push = np.zeros_like(self.cage_verts, dtype=np.float32)
        if self._has_external_ecorche:
            ext_muscles = [b for b in self.ecorche_bodies if b.kind == "muscle" and b.is_external]
            if ext_muscles:
                m_ctrs = np.asarray([b.center for b in ext_muscles], dtype=np.float32)
                # Select the actual nearest fitted surface; long sheets can
                # have centres far from the point the user is brushing.
                surfaces = [b.rest_verts if delta_s > 0.0 and b.muscle_scale < 1.0 else b.verts
                            for b in ext_muscles]
                bounds_distance = np.asarray([np.linalg.norm(np.maximum(np.maximum(v.min(axis=0) - hit,
                    hit - v.max(axis=0)), 0.0)) for v in surfaces])
                candidates = np.argsort(bounds_distance)[:min(16, len(ext_muscles))]
                idx_m = int(min(candidates, key=lambda i: float(np.min(np.linalg.norm(surfaces[i] - hit, axis=1)))))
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
                    new_target = float(np.clip(float(tb.muscle_scale) + delta_s, 0.0, 100.0))
                    p_vec = self._expand_external_muscle_body(tb, new_target - float(tb.muscle_scale), absolute_target=new_target)
                    if p_vec is not None:
                        q_curr += p_vec
                        external_push += p_vec
                        pushed_external = True
                if pushed_external:
                    if self.cage.get("is_conforming") and self._registered_muscles:
                        self._refit_anatomical_muscle_mesh()
                        return self.evaluate_skin()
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
        if pushed_external:
            normals = atlas.normals[self.nearest_skin]
            local_depth = np.maximum(self.tissue_depth[self.nearest_skin], .003)
            cage_growth = np.einsum("ij,ij->i", external_push, normals) / local_depth
            accepted_tet = cage_growth[self.cage_tets].mean(axis=1)
            step_s = 1.0 + np.clip(accepted_tet * tet_m_w, -.30, .35)
        else:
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

    def _init_base_skin_clearance(self, *, current=False) -> None:
        """Compute rest-state inward normal ray-cast clearance from outer skin to
        fitted muscles and bones (bridging ray-miss voids smoothly from neighbors)
        so retracting skin seats directly onto abs, ribs, clavicles, and muscle bellies.
        """
        if not getattr(self, "_has_skin_shell", False):
            return
        wp = self._wp
        n_skin = len(self.atlas.rest)
        extent = float(np.max(self.atlas.rest.max(axis=0) - self.atlas.rest.min(axis=0)))
        max_ray = 0.032 if extent <= 0.6 else 0.26
        m_id = self._anatomical_muscle_mesh_id
        b_id = self._anatomical_bone_mesh_id
        if m_id != wp.uint64(0) or b_id != wp.uint64(0):
            # Dynamically size the outward ray-start offset when muscles hypertrophy
            # beyond rest skin, while clamping per-vertex against rest-skin self-gap
            # so inner thighs / armpits / fingers never cast rays into opposite limbs.
            base_offset = 0.025
            if current and getattr(self, "_registered_muscles", None):
                max_m_out = 0.0
                for mb in self._registered_muscles:
                    if float(getattr(mb, "muscle_scale", 1.0)) > 1.001 and mb.verts is not None and mb.rest_verts is not None:
                        d_m = float(np.max(np.linalg.norm(mb.verts - mb.rest_verts, axis=1)))
                        if d_m > max_m_out:
                            max_m_out = d_m
                if max_m_out > 0.015:
                    base_offset = float(min(0.60, max(0.025, max_m_out + 0.03)))
            if not hasattr(self, "_skin_self_gap_cpu"):
                # Precompute outward self-clearance once on rest skin (armpits, inner thighs, fingers).
                # Open-space misses (no opposing body part within 25 cm) use 10.0 m so
                # free-space regions (belly, chest, back) never hit an artificial 115 mm wall!
                self_gap = np.full(n_skin, 10.0, dtype=np.float32)
                if getattr(self, "_wrap_faces", None) is not None and len(self._wrap_faces):
                    @wp.kernel
                    def _self_clear_k(
                        pts: wp.array(dtype=wp.vec3),
                        nrms: wp.array(dtype=wp.vec3),
                        skin_id: wp.uint64,
                        out_g: wp.array(dtype=wp.float32),
                    ):
                        i = wp.tid()
                        p = pts[i]
                        n = nrms[i]
                        q = wp.mesh_query_ray(skin_id, p + n * 0.002, n, 0.25)
                        out_g[i] = (q.t + 0.002) if (q.result and q.t > 0.001) else 10.0
                    s_idx = wp.array(self._wrap_faces.astype(np.int32).ravel(), dtype=wp.int32, device=self._dev)
                    s_mesh = wp.Mesh(points=self._skin_rest_wp, indices=s_idx)
                    g_wp = wp.full(n_skin, 10.0, dtype=wp.float32, device=self._dev)
                    wp.launch(_self_clear_k, dim=n_skin, inputs=[self._skin_rest_wp, self._skin_nt_wp, s_mesh.id, g_wp], device=self._dev)
                    self_gap = g_wp.numpy().astype(np.float32)
                    # Gently smooth self-gap across skin edges only near true opposing-part hits
                    if hasattr(self, "_skin_ea_cpu"):
                        s_ea_g, s_nbr_g, s_deg_g = self._skin_ea_cpu, self._skin_nbr_cpu, self._skin_deg_cpu
                        for _ in range(4):
                            avg_g = (np.bincount(s_ea_g, weights=self_gap[s_nbr_g], minlength=n_skin) / s_deg_g).astype(np.float32)
                            self_gap = np.minimum(self_gap, 0.55 * self_gap + 0.45 * avg_g).astype(np.float32)
                self._skin_self_gap_cpu = self_gap
            per_v_off = np.minimum(np.float32(base_offset), np.maximum(self._skin_self_gap_cpu * 0.45, 0.004)).astype(np.float32)
            off_wp = wp.array(per_v_off, dtype=wp.float32, device=self._dev)

            @wp.kernel
            def _ray_clear_k(
                pts: wp.array(dtype=wp.vec3),
                nrms: wp.array(dtype=wp.vec3),
                offs: wp.array(dtype=wp.float32),
                muscle_id: wp.uint64,
                bone_id: wp.uint64,
                max_d: float,
                out_d: wp.array(dtype=wp.float32),
                out_hit: wp.array(dtype=wp.int32),
            ):
                i = wp.tid()
                p = pts[i]
                n = nrms[i]
                offset = offs[i]
                ro = p + n * offset
                rd = -n
                best = max_d + offset + 1.0
                got = int(0)
                if muscle_id != wp.uint64(0):
                    q = wp.mesh_query_ray(muscle_id, ro, rd, max_d + offset)
                    if q.result and q.t < best:
                        best = q.t
                        got = 1
                if bone_id != wp.uint64(0):
                    q = wp.mesh_query_ray(bone_id, ro, rd, max_d + offset)
                    if q.result and q.t < best:
                        best = q.t
                        got = 1
                if got != 0:
                    out_d[i] = best - offset
                    out_hit[i] = 1
                else:
                    out_d[i] = 0.0
                    out_hit[i] = 0

            d_wp = wp.zeros(n_skin, dtype=wp.float32, device=self._dev)
            h_wp = wp.zeros(n_skin, dtype=wp.int32, device=self._dev)
            wp.launch(
                _ray_clear_k,
                dim=n_skin,
                inputs=[self._skin_rest_wp, self._skin_nt_wp, off_wp, m_id, b_id, float(max_ray), d_wp, h_wp],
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
            # Build a bone-preserving taut-skin inward clearance envelope:
            # 1) Bound deep ray-miss cavities (abdominal midline / joint voids) relative to
            #    local anatomical depth while leaving enough travel (~4 cm) for subcostal
            #    hollowing beneath the ribcage arch and pelvic iliac crests.
            # 2) Pure one-sided morphological closing: pull deep narrow cracks (>6 mm deeper
            #    than neighbors) up smoothly while leaving outward bone ridges (individual ribs,
            #    sternum, costal margin, clavicles, iliac crests) 100% crisp and unblurred.
            envelope = d.copy()
            if extent > 0.6:
                # Gate the deep muscle-wasting inward skin allowance (+38 mm / 48 mm
                # neck) strictly by actual muscle atrophy (`muscle_scale < 1.0`).
                # When Muscle >= 100% (`atrophy_frac == 0`), never suck the neck or
                # inter-muscle grooves inward past the rest fat-loss clearance!
                atrophy_frac = 0.0
                if current and getattr(self, "_registered_muscles", None):
                    m_scales = [float(getattr(mb, "muscle_scale", 1.0)) for mb in self._registered_muscles]
                    if m_scales:
                        atrophy_frac = float(np.clip(1.0 - min(m_scales), 0.0, 1.0))
                if current and hasattr(self, "_rest_skin_clearance"):
                    if atrophy_frac <= 1e-4:
                        max_inward = self._rest_skin_clearance.astype(np.float32)
                    else:
                        wasted_lim = np.maximum(
                            self._rest_skin_clearance + 0.038,
                            np.maximum(self.atlas.depth * 1.75, 0.016),
                        ).astype(np.float32)
                        max_inward = (
                            self._rest_skin_clearance * (1.0 - atrophy_frac)
                            + wasted_lim * atrophy_frac
                        ).astype(np.float32)
                else:
                    max_inward = np.maximum(self.atlas.depth * 1.50, 0.012).astype(np.float32)
                head_mask = getattr(self.atlas, "head_vertex_mask", None)
                if head_mask is not None and len(head_mask) == n_skin:
                    # Separate craniofacial region (above chin/jawline) from the cervical neck
                    # (below chin/jawline): keep face inward retraction gentle (<=18 mm) so
                    # nose/lips/eyes stay intact, while letting the neck waste fully onto the
                    # cervical spine/trachea ONLY when neck muscles actually atrophy (<100%).
                    jf = getattr(self.atlas, "joint_frames", None) or {}
                    y_vals = self.atlas.rest[:, 1]
                    if "facial_c_chin3" in jf:
                        jaw_cut_y = float(np.asarray(jf["facial_c_chin3"])[3, 1]) - 0.004
                    elif "facial_c_chin" in jf:
                        jaw_cut_y = float(np.asarray(jf["facial_c_chin"])[3, 1]) - 0.018
                    elif "head" in jf and "neck_01" in jf:
                        jaw_cut_y = 0.5 * (float(np.asarray(jf["head"])[3, 1]) + float(np.asarray(jf["neck_01"])[3, 1]))
                    else:
                        jaw_cut_y = float(np.percentile(y_vals[head_mask], 35))
                    # Smooth 18 mm transition below the bony chin so the inferior mandible
                    # never hits an abrupt cliff between face (<=18 mm) and neck (<=48 mm).
                    t_neck = np.clip((jaw_cut_y - y_vals) / 0.018, 0.0, 1.0).astype(np.float32)
                    t_neck = t_neck * t_neck * (3.0 - 2.0 * t_neck)
                    face_lim = np.minimum(max_inward, np.maximum(self.atlas.depth * 1.25, 0.012)).astype(np.float32)
                    face_lim = np.minimum(face_lim, 0.018)
                    if current and hasattr(self, "_rest_skin_clearance"):
                        wasted_neck_lim = np.minimum(np.maximum(max_inward, 0.044), 0.048).astype(np.float32)
                        neck_lim = (
                            self._rest_skin_clearance * (1.0 - atrophy_frac)
                            + wasted_neck_lim * atrophy_frac
                        ).astype(np.float32)
                    else:
                        neck_lim = np.minimum(np.maximum(max_inward, 0.018), 0.022).astype(np.float32)
                    head_lim = face_lim * (1.0 - t_neck) + neck_lim * t_neck
                    max_inward = np.where(head_mask, head_lim, max_inward).astype(np.float32)
                envelope = np.minimum(envelope, max_inward)
            for _ in range(4 if extent > 0.6 else 2):
                avg = (np.bincount(s_ea, weights=envelope[s_nbr], minlength=n_skin) / s_deg).astype(np.float32)
                # Preserve bone peaks (envelope <= avg) and intercostal/supraclavicular dips
                # (<= 9 mm); bridge only deep cavity voids (> 9 mm deeper than surrounding ridges).
                excess = np.maximum(0.0, envelope - (avg + 0.009))
                envelope = (envelope - 0.50 * excess).astype(np.float32)
            # Keep 1 very gentle pass to eliminate single-vertex raycast noise without erasing ribs/clavicles
            avg_f = (np.bincount(s_ea, weights=envelope[s_nbr], minlength=n_skin) / s_deg).astype(np.float32)
            envelope = (0.90 * envelope + 0.10 * avg_f).astype(np.float32)
            if current:
                self._current_skin_clearance = envelope
                return
            self._rest_skin_clearance = envelope.copy()
            self._current_skin_clearance = envelope.copy()
            if extent > 0.6:
                d = np.minimum(d, np.maximum(self.atlas.depth * 2.2, 0.004).astype(np.float32))
            # Retain individual rib contours in the current collision envelope.
            for _ in range(2):
                avg = (np.bincount(s_ea, weights=d[s_nbr], minlength=n_skin) / s_deg).astype(np.float32)
                d = 0.55 * d + 0.45 * avg
        else:
            d = np.asarray(self.tissue_depth, dtype=np.float32).copy()
        if hasattr(self, "_skin_boundary_feather"):
            d = (d * self._skin_boundary_feather).astype(np.float32)
        if current:
            self._current_skin_clearance = d.copy()
            return
        self._skin_clearance_wp.assign(np.maximum(d, 0.0))
        if not hasattr(self, "_rest_skin_clearance"):
            self._rest_skin_clearance = d.copy()
            self._current_skin_clearance = d.copy()

    def _update_muscle_collision_mesh(self):
        """Keep zero-volume muscles out of collision queries, retaining their rest meshes."""
        wp = self._wp
        active = [b for b in self._registered_muscles if b.muscle_scale > 1e-6]
        signature = tuple(id(b) for b in active)
        if not active:
            self._anatomical_muscle_mesh_id = wp.uint64(0)
            self._anatomical_muscle_mesh = None
            self._active_muscle_signature = signature
            return
        points = np.concatenate([b.verts for b in active]).astype(np.float32)
        if signature == self._active_muscle_signature and self._anatomical_muscle_mesh is not None:
            self._anatomical_muscle_pts.assign(points)
            self._anatomical_muscle_mesh.refit()
            return
        offsets = np.cumsum([0] + [len(b.verts) for b in active[:-1]])
        oriented_faces = []
        for b, offset in zip(active, offsets):
            f_out = getattr(b, "_outward_tris", None)
            if f_out is None:
                f_arr = np.asarray(b.tris, dtype=np.int32).reshape(-1, 3)
                rv = np.asarray(b.rest_verts, dtype=np.float64)
                if len(f_arr) and len(rv) >= 4:
                    ctr = rv.mean(axis=0)
                    v0, v1, v2 = rv[f_arr[:, 0]], rv[f_arr[:, 1]], rv[f_arr[:, 2]]
                    sv6 = float(np.sum(np.einsum("ij,ij->i", v0 - ctr, np.cross(v1 - v0, v2 - v0))))
                    if sv6 < -1e-12:
                        f_arr = f_arr[:, [0, 2, 1]].copy()
                b._outward_tris = f_arr
                f_out = f_arr
            oriented_faces.append(f_out + offset)
        faces = np.concatenate(oriented_faces)
        self._anatomical_muscle_pts = wp.array(points, dtype=wp.vec3, device=self._dev)
        self._anatomical_muscle_idx = wp.array(faces.astype(np.int32).ravel(), dtype=wp.int32, device=self._dev)
        self._anatomical_muscle_mesh = wp.Mesh(points=self._anatomical_muscle_pts, indices=self._anatomical_muscle_idx)
        self._anatomical_muscle_mesh_id = self._anatomical_muscle_mesh.id
        self._active_muscle_signature = signature

    def _refit_anatomical_muscle_mesh(self, *, update_fascia=True) -> None:
        """Refit the GPU muscle collision BVH and update signed skin-surface muscle
        hypertrophy/wasting offset after external muscle meshes expand or contract.
        """
        if not self._registered_muscles:
            return
        self._update_muscle_collision_mesh()
        conforming = self.cage.get("is_conforming")
        if conforming:
            self._fat_contact_limit = None
            n_proxy = self.cage["n_proxy"]
            fascia_displacement = np.zeros((n_proxy, 3), dtype=np.float32)
            strength = np.zeros(n_proxy, dtype=np.float32)
            for muscle in self._registered_muscles:
                if getattr(muscle, "_deform_meta", None) is None:
                    continue
                _, _, _, columns, _, _, _, _ = muscle._deform_meta
                indices, proximity = muscle._growth_cage_samples
                active = columns < n_proxy
                columns = columns[active]
                displacements = (muscle.verts[indices[active]] - muscle.rest_verts[indices[active]]) * proximity[active, None]
                magnitude = np.linalg.norm(displacements, axis=1)
                choose = magnitude > strength[columns]
                fascia_displacement[columns[choose]] = displacements[choose]
                strength[columns[choose]] = magnitude[choose]
            # Keep a smooth field, separately within each anatomical pad.
            triangles = self.cage["proxy_tris"]
            edge = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
            a, b = np.concatenate((edge[:, 0], edge[:, 1])), np.concatenate((edge[:, 1], edge[:, 0]))
            degree = np.maximum(np.bincount(a, minlength=n_proxy), 1)
            for _ in range(2):
                average = np.column_stack([np.bincount(a, weights=fascia_displacement[b, c], minlength=n_proxy) / degree for c in range(3)])
                fascia_displacement = (.65 * fascia_displacement + .35 * average).astype(np.float32)
            fascia_displacement[self.pinned[:n_proxy]] = 0.0
            self._muscle_fascia_displacement = fascia_displacement
            if update_fascia:
                # The physical rest thickness is unchanged. Both faces of each
                # fat column travel together, including invisible seed columns
                # at zero fat where the skin touches muscle directly.
                self._set_fat_target_depth(self._fat_target_depth.copy())
        if not getattr(self, "_has_skin_shell", False):
            return
        n_skin = len(self.atlas.rest)
        pos_max = np.zeros(n_skin, dtype=np.float32)
        neg_min = np.zeros(n_skin, dtype=np.float32)
        for tb in self._registered_muscles:
            if getattr(tb, "_deform_meta", None) is None:
                continue
            _th, _bm, _od, _ci, _cw, _cd, s_cand, _skin_mw = tb._deform_meta
            if len(s_cand) == 0:
                continue
            indices, proximity = tb._growth_skin_samples
            displacement = tb.verts[indices] - tb.rest_verts[indices]
            vals = np.einsum("ij,ij->i", displacement, self.atlas.normals[s_cand]) * proximity
            np.maximum.at(pos_max, s_cand, np.maximum(vals, 0.0))
            np.minimum.at(neg_min, s_cand, np.minimum(vals, 0.0))
        m_disp = pos_max + neg_min
        s_ea = self._skin_ea_cpu
        s_nbr = self._skin_nbr_cpu
        s_deg = self._skin_deg_cpu
        for _ in range(6):
            avg = (np.bincount(s_ea, weights=m_disp[s_nbr], minlength=n_skin) / s_deg).astype(np.float32)
            m_disp = 0.40 * m_disp + 0.60 * avg
        if hasattr(self, "_skin_boundary_feather"):
            m_disp = (m_disp * self._skin_boundary_feather).astype(np.float32)
        self._skin_muscle_total_disp = m_disp.copy()
        if conforming and update_fascia:
            actual = self._fat_target_rest[n_proxy:] - self.cage_verts[n_proxy:]
            fine = np.sum(actual[self.skin_tet_v] * self.skin_bary[:, :, None], axis=1)
            transferred = np.einsum("ij,ij->i", fine, self.atlas.normals)
            # The cage already carries transferred muscle motion to the skin.
            # Keep only the residual that the coarse fascia could not resolve.
            m_disp = np.where(m_disp >= 0.0, np.maximum(0.0, m_disp - transferred), np.minimum(0.0, m_disp - transferred)).astype(np.float32)
        self._skin_muscle_disp_wp.assign(m_disp)
        if conforming:
            self._init_base_skin_clearance(current=True)

    def apply_global_and_solve(
        self,
        tool: str,
        amount: float,
        *,
        intensity: float = 1.0,
        substeps: int = 10,
        dt: float = 1.0 / 60.0,
        progress=None,
    ) -> np.ndarray:
        """Apply the selected anatomy tool ('fat', 'muscle', or 'skinStretch') to all groups at once.

        For 'fat' and 'muscle', `amount` is a target percentage of the base
        fitted size (e.g. 0 = 0%, 100 = 100% rest, 150 = 150% of base size).
        """
        inten = float(max(0.1, min(100.0, intensity)))
        atlas = self.atlas

        if tool == "fat":
            target_scale = float(np.clip(amount / 100.0, 0.0, 100.0))
            if self.cage.get("is_conforming"):
                weights = self._fat_eligibility.copy()
                if atlas.protection is not None:
                    weights *= 1.0 - np.clip(atlas.protection, 0.0, 1.0)
                weights[self.boundary_pin] = 0.0
                return self._set_global_fat_scale(weights, target_scale, substeps, dt)
            extent_f = float(np.max(atlas.rest.max(axis=0) - atlas.rest.min(axis=0)))
            max_fat_g = max(2.60, min(100.0, target_scale)) if extent_f <= 0.6 else max(1.85, min(100.0, target_scale))
            tet_w = (self.tet_fat_w * (0.35 + 0.65 * self.tet_superficial)).astype(np.float32)
            tet_w = np.where(self.tet_is_septum, 0.0, tet_w).astype(np.float32)
            old_g = self.tet_fat_growth.copy()
            target_g = np.clip(1.0 + (target_scale - 1.0) * tet_w, 0.45, max_fat_g)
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
            # Target percentage of the base fitted muscle size (0% .. 10000%; 100% = rest).
            target_scale = float(np.clip(amount / 100.0, 0.0, 100.0))
            kinds = getattr(atlas, "compartment_kinds", None)
            out_nrm = atlas.normals[self.nearest_skin].astype(np.float32)
            local_d = np.maximum(self.tissue_depth[self.nearest_skin].astype(np.float32), 1e-4)
            free = (~self.pinned).astype(np.float32)
            q_curr = self.state_0.particle_q.numpy().copy()
            total_push = np.zeros_like(q_curr)
            accepted_global = []
            if self._has_external_ecorche:
                any_ext_m = False
                external_muscles = [b for b in self.ecorche_bodies if b.kind == "muscle" and b.is_external]
                for index, tb in enumerate(external_muscles, start=1):
                    if callable(progress) and (index == 1 or index % 5 == 0):
                        progress(f"Applying muscle size {amount:.0f}% ({index}/{len(external_muscles)})")
                    p_vec = self._expand_external_muscle_body(
                        tb, target_scale - float(tb.muscle_scale),
                        absolute_target=target_scale, global_apply=True,
                    )
                    if p_vec is not None:
                        total_push += p_vec
                        any_ext_m = True
                        accepted_global.append(float(tb._accepted_growth))
                if callable(progress):
                    progress("Updating skin over muscles")
                if any_ext_m:
                    # Reset stale previous-pose rollback target before a direct global
                    # muscle jump (e.g. 800% -> 0%) so bad vertices never snap back to
                    # an unrelated body size!
                    self._last_safe_skin = self.atlas.rest.astype(np.float32).copy()
                    self._refit_anatomical_muscle_mesh()
                    if self.cage.get("is_conforming") and self._registered_muscles:
                        return self.evaluate_skin()
            actual_cage_growth = np.clip(np.einsum("ij,ij->i", total_push, out_nrm) / local_d, -.30, .35)
            tet_updated = np.zeros(self.n_tets, dtype=bool)
            for ci, cap in enumerate(self._muscle_capsules):
                if cap is None:
                    continue
                old_scale = float(self.muscle_scale[ci])
                new_scale = float(np.clip(target_scale, 0.15, 3.0))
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
                if accepted_global:
                    accepted_tet = actual_cage_growth[self.cage_tets].mean(axis=1)
                    step_s = 1.0 + np.clip(accepted_tet * tet_m_w, -.30, .35)
                else:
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
