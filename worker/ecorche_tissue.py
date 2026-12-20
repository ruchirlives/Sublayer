"""3-layer functional ecorche volumetric tissue solver for MetaHuman sculpting.

Models the soft tissue between an inner rig-derived bone shell and the outer
skin surface as a volumetric tetrahedral slab (prism-to-3-tet decomposition):

  Layer 1 (Bone):       Rigid inner boundary offset inward by anatomical tissue
                        depth; provides non-penetration and ligament/tendon pins.
  Layer 2 (Tissue):     Tetrahedral volume with Neo-Hookean XPBD elasticity
                        (hydrostatic volume preservation + deviatoric shear),
                        anisotropic muscle cross-section growth, isotropic fat
                        volume growth, and gravity sag.
  Layer 3 (Skin):       Outer surface of the tetrahedral slab, transferring
                        volumetric equilibrium directly to the visible mesh.
"""
from __future__ import annotations

import numpy as np


def _prism_to_tets(tris: np.ndarray, n_skin: int) -> np.ndarray:
    """Decompose each skin-to-bone triangular prism into 3 consistent tetrahedra.

    For each skin triangle (i, j, k), the corresponding bone-shell vertices are
    (i + n_skin, j + n_skin, k + n_skin). Rotating the triangle so its minimum
    vertex index is first guarantees that adjacent prisms split their shared
    quadrilateral side faces along the exact same diagonal.
    """
    t = np.asarray(tris, dtype=np.int32)
    if t.ndim != 2 or t.shape[1] != 3 or len(t) == 0:
        return np.empty((0, 4), dtype=np.int32)

    # Canonical rotation: smallest skin vertex index in column 0
    min_col = np.argmin(t, axis=1)
    a = np.where(min_col == 0, t[:, 0], np.where(min_col == 1, t[:, 1], t[:, 2]))
    b = np.where(min_col == 0, t[:, 1], np.where(min_col == 1, t[:, 2], t[:, 0]))
    c = np.where(min_col == 0, t[:, 2], np.where(min_col == 1, t[:, 0], t[:, 1]))

    a0, b0, c0 = a, b, c
    a1, b1, c1 = a + n_skin, b + n_skin, c + n_skin

    # Compare b and c to pick the shared diagonal on the (b, c, c1, b1) face.
    # Winding is chosen so (v1-v0) x (v2-v0) . (v3-v0) > 0 for outward normals.
    b_lt_c = b0 < c0
    tet1 = np.column_stack((a0, b0, c0, a1))
    tet2 = np.where(
        b_lt_c[:, None],
        np.column_stack((b0, c0, c1, a1)),
        np.column_stack((b0, c0, b1, a1)),
    )
    tet3 = np.where(
        b_lt_c[:, None],
        np.column_stack((b0, c1, b1, a1)),
        np.column_stack((c0, c1, b1, a1)),
    )
    return np.concatenate((tet1, tet2, tet3), axis=0)


def _compute_tet_rest_inverses(pos: np.ndarray, tets: np.ndarray):
    """Compute rest-shape inverse matrices Dm_inv and positive rest volumes."""
    p0 = pos[tets[:, 0]]
    p1 = pos[tets[:, 1]]
    p2 = pos[tets[:, 2]]
    p3 = pos[tets[:, 3]]

    # Columns of Dm are (p1-p0, p2-p0, p3-p0)
    e1 = p1 - p0
    e2 = p2 - p0
    e3 = p3 - p0
    dm = np.stack((e1, e2, e3), axis=-1)  # (T, 3, 3)
    det = np.linalg.det(dm)

    # Flip winding of any negatively-oriented tet so all rest volumes > 0
    neg = det < 0.0
    if np.any(neg):
        tets = tets.copy()
        tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
        e1 = pos[tets[:, 1]] - pos[tets[:, 0]]
        e2 = pos[tets[:, 2]] - pos[tets[:, 0]]
        e3 = pos[tets[:, 3]] - pos[tets[:, 0]]
        dm = np.stack((e1, e2, e3), axis=-1)
        det = np.linalg.det(dm)

    valid = np.isfinite(det) & (det > 1e-18)
    tets = tets[valid]
    dm = dm[valid]
    det = det[valid]
    vol = det / 6.0
    dm_inv = np.linalg.inv(dm)
    return tets, dm_inv.astype(np.float64), vol.astype(np.float64)


def _apply_growth_to_dm_inv(
    dm_inv: np.ndarray,
    tet_growth: np.ndarray,
    tet_aniso_axis: np.ndarray | None = None,
    tet_aniso_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Modulate rest-shape inverse Dm_inv by isotropic and/or anisotropic growth.

    If a tet grows by linear deformation G (so Dm_new = G @ Dm), then
    Dm_new^{-1} = Dm^{-1} @ G^{-1}.
    - Isotropic fat growth g > 0: G = g * I, G^{-1} = (1/g) * I.
    - Anisotropic muscle cross-section growth s > 0 perpendicular to unit axis u:
      G = u u^T + s (I - u u^T), so G^{-1} = u u^T + (1/s) (I - u u^T).
    """
    out = dm_inv.copy()
    if tet_growth is not None:
        inv_g = 1.0 / np.clip(tet_growth, 0.35, 2.5)
        out *= inv_g[:, None, None]
    if tet_aniso_axis is not None and tet_aniso_scale is not None:
        s = np.clip(tet_aniso_scale, 0.4, 2.5)
        active = np.abs(s - 1.0) > 1e-6
        if np.any(active):
            u = tet_aniso_axis[active]  # (K, 3)
            inv_s = 1.0 / s[active]
            eye = np.eye(3, dtype=np.float64)[None, :, :]
            uu = u[:, :, None] * u[:, None, :]
            g_inv = uu + inv_s[:, None, None] * (eye - uu)
            out[active] = out[active] @ g_inv
    return out


def solve_neohookean_xpbd(
    pos: np.ndarray,
    tets: np.ndarray,
    dm_inv: np.ndarray,
    rest_vol: np.ndarray,
    inv_mass: np.ndarray,
    *,
    bone_pos: np.ndarray | None = None,
    bone_normals: np.ndarray | None = None,
    min_thickness: np.ndarray | None = None,
    gravity_step: np.ndarray | None = None,
    compliance_hydro: float = 0.02,
    compliance_dev: float = 0.25,
    iterations: int = 12,
    damping: float = 0.55,
    relaxation: float = 0.65,
) -> np.ndarray:
    """Solve scale-invariant volumetric Neo-Hookean XPBD equilibrium on a tet patch.

    Uses dimensionless compliance ratios relative to each constraint's geometric
    gradient norm so stiffness is identical across meter, cm, and mm scenes.
    """
    x = pos.astype(np.float64).copy()
    n_verts = len(x)
    n_tets = len(tets)
    if n_tets == 0:
        return x.astype(pos.dtype)

    v = np.zeros_like(x)
    i0, i1, i2, i3 = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    w0 = inv_mass[i0]
    w1 = inv_mass[i1]
    w2 = inv_mass[i2]
    w3 = inv_mass[i3]

    # Precompute vertex valence in tets for Jacobi averaging
    tet_count = np.zeros(n_verts, dtype=np.float64)
    np.add.at(tet_count, i0, 1.0)
    np.add.at(tet_count, i1, 1.0)
    np.add.at(tet_count, i2, 1.0)
    np.add.at(tet_count, i3, 1.0)
    inv_count = np.where(tet_count > 0.0, relaxation / np.maximum(tet_count, 1.0), 0.0)

    free_mask = inv_mass > 0.0
    n_skin = len(bone_pos) if bone_pos is not None else 0

    for _ in range(iterations):
        x_prev = x.copy()
        if gravity_step is not None:
            v[free_mask] += gravity_step[free_mask]
        x[free_mask] += v[free_mask]

        # Deformation gradient F = Ds @ Dm_inv
        e1 = x[i1] - x[i0]
        e2 = x[i2] - x[i0]
        e3 = x[i3] - x[i0]
        ds = np.stack((e1, e2, e3), axis=-1)  # (T, 3, 3)
        F = ds @ dm_inv  # (T, 3, 3)

        # --- 1. Hydrostatic (volume) constraint: C_H = det(F) - 1 ---
        f0, f1, f2 = F[:, :, 0], F[:, :, 1], F[:, :, 2]
        c_h = np.einsum("ij,ij->i", f0, np.cross(f1, f2)) - 1.0

        cof = np.stack(
            (np.cross(f1, f2), np.cross(f2, f0), np.cross(f0, f1)),
            axis=-1,
        )  # (T, 3, 3)
        gh = cof @ np.swapaxes(dm_inv, 1, 2)  # (T, 3, 3)
        gh1, gh2, gh3 = gh[:, :, 0], gh[:, :, 1], gh[:, :, 2]
        gh0 = -(gh1 + gh2 + gh3)

        geom_h = (
            w0 * np.einsum("ij,ij->i", gh0, gh0)
            + w1 * np.einsum("ij,ij->i", gh1, gh1)
            + w2 * np.einsum("ij,ij->i", gh2, gh2)
            + w3 * np.einsum("ij,ij->i", gh3, gh3)
        )
        lam_h = -c_h / np.maximum(geom_h * (1.0 + compliance_hydro), 1e-18)

        # --- 2. Deviatoric (shape/shear) constraint: C_D = sqrt(||F||_F^2) - sqrt(3) ---
        f_norm2 = np.einsum("ijk,ijk->i", F, F)
        f_norm = np.sqrt(np.maximum(f_norm2, 1e-12))
        c_d = f_norm - np.sqrt(3.0)
        gd = (F / f_norm[:, None, None]) @ np.swapaxes(dm_inv, 1, 2)
        gd1, gd2, gd3 = gd[:, :, 0], gd[:, :, 1], gd[:, :, 2]
        gd0 = -(gd1 + gd2 + gd3)

        geom_d = (
            w0 * np.einsum("ij,ij->i", gd0, gd0)
            + w1 * np.einsum("ij,ij->i", gd1, gd1)
            + w2 * np.einsum("ij,ij->i", gd2, gd2)
            + w3 * np.einsum("ij,ij->i", gd3, gd3)
        )
        lam_d = -c_d / np.maximum(geom_d * (1.0 + compliance_dev), 1e-18)

        # Accumulate Jacobi corrections
        dx = np.zeros_like(x)
        np.add.at(dx, i0, (w0 * lam_h)[:, None] * gh0 + (w0 * lam_d)[:, None] * gd0)
        np.add.at(dx, i1, (w1 * lam_h)[:, None] * gh1 + (w1 * lam_d)[:, None] * gd1)
        np.add.at(dx, i2, (w2 * lam_h)[:, None] * gh2 + (w2 * lam_d)[:, None] * gd2)
        np.add.at(dx, i3, (w3 * lam_h)[:, None] * gh3 + (w3 * lam_d)[:, None] * gd3)
        x += dx * inv_count[:, None]

        # --- 3. Rigid bone-shell non-penetration for skin vertices ---
        if bone_pos is not None and bone_normals is not None and min_thickness is not None:
            rel = x[:n_skin] - bone_pos
            signed = np.einsum("ij,ij->i", rel, bone_normals)
            pen = min_thickness - signed
            hit_bone = (pen > 0.0) & free_mask[:n_skin]
            if np.any(hit_bone):
                x[:n_skin][hit_bone] += pen[hit_bone, None] * bone_normals[hit_bone]

        v = (x - x_prev) * damping

    return x.astype(pos.dtype)


def solve_ecorche_brush(
    tool: str,
    atlas,
    points: np.ndarray,
    tris: np.ndarray,
    normals: np.ndarray,
    hit: np.ndarray,
    radius: float,
    strength: float,
    mask: np.ndarray,
    backface: np.ndarray | None,
    *,
    gravity: np.ndarray | tuple[float, float, float] | None = None,
    iterations: int = 12,
) -> np.ndarray:
    """Compute a volumetric 3-layer ecorche displacement for an anatomy brush dab.

    Extracts a local volumetric tissue patch around `hit` (skin + inner rigid
    bone shell + prism-to-3-tet volume), modulates tet rest-shapes according to
    `tool` ('fat', 'muscle', 'bone', 'cartilage'), solves Neo-Hookean XPBD
    equilibrium with gravity and bone non-penetration, and returns the resulting
    skin-vertex delta array of shape (N, 3).
    """
    n_total = len(points)
    delta_out = np.zeros_like(points, dtype=np.float32)
    if tris is None or len(tris) == 0 or radius <= 1e-8 or abs(strength) <= 1e-8:
        return delta_out
    tris_arr = np.asarray(tris, dtype=np.int32)
    if tris_arr.ndim == 1:
        if len(tris_arr) < 3 or (len(tris_arr) % 3) != 0:
            return delta_out
        tris_arr = tris_arr.reshape(-1, 3)
    if tris_arr.ndim != 2 or tris_arr.shape[1] != 3 or len(tris_arr) == 0:
        return delta_out

    offsets = points - hit
    dist2 = np.einsum("ij,ij->i", offsets, offsets)
    nearest = int(dist2.argmin())
    patch_r = radius * 1.45
    in_patch_vert = dist2 < (patch_r * patch_r)
    if not np.any(in_patch_vert):
        return delta_out

    # Select triangles touching the patch
    tri_mask = in_patch_vert[tris_arr[:, 0]] | in_patch_vert[tris_arr[:, 1]] | in_patch_vert[tris_arr[:, 2]]
    patch_tris_global = tris_arr[tri_mask]
    if len(patch_tris_global) == 0:
        return delta_out

    # Remap global skin vertices to local patch indices [0 .. n_skin - 1]
    skin_verts = np.unique(patch_tris_global.ravel())
    n_skin = len(skin_verts)
    global_to_local = np.full(n_total, -1, dtype=np.int32)
    global_to_local[skin_verts] = np.arange(n_skin, dtype=np.int32)
    local_tris = global_to_local[patch_tris_global]

    # Layer 1: Inner rigid bone shell from atlas rest, normals, and depth
    skin_rest = atlas.rest[skin_verts].astype(np.float64)
    skin_curr = points[skin_verts].astype(np.float64)
    skin_nrm = atlas.normals[skin_verts].astype(np.float64)
    skin_depth = np.maximum(atlas.depth[skin_verts].astype(np.float64), 1e-4)
    bone_rest = skin_rest - skin_nrm * skin_depth[:, None]

    # Compute local brush falloff and mobility
    local_dist2 = dist2[skin_verts]
    t_rad = np.clip(local_dist2 / (radius * radius), 0.0, 1.0)
    u = 1.0 - t_rad
    falloff = u ** 3 * (1.0 + 3.0 * t_rad + 6.0 * t_rad ** 2)

    mobility = np.clip(1.0 - mask[skin_verts].astype(np.float64), 0.0, 1.0)
    if atlas.protection is not None:
        mobility *= (1.0 - atlas.protection[skin_verts].astype(np.float64)) ** 2
    if atlas.cartilage is not None and tool != "cartilage":
        support = 1.0 - atlas.cartilage[skin_verts].astype(np.float64)
        mobility *= support ** 2 if tool == "bone" else support
    if backface is not None:
        facing = np.clip((0.25 - normals[skin_verts] @ backface) / 0.5, 0.0, 1.0)
        mobility *= facing ** 2 * (3.0 - 2.0 * facing)

    # Outer ring of patch (beyond radius) is pinned so the edit blends seamlessly
    in_brush = local_dist2 < (radius * radius)
    skin_inv_mass = np.where(in_brush & (mobility > 1e-4), mobility, 0.0)
    if not np.any(skin_inv_mass > 0.0):
        return delta_out

    # Build Layer 2: prism-to-3-tet mesh from current sculpted surface to inner bone shell
    # so each brush dab accumulates incrementally on top of previous dabs.
    curr_pos = np.vstack((skin_curr, bone_rest.copy()))
    tets = _prism_to_tets(local_tris, n_skin)
    tets, dm_inv, rest_vol = _compute_tet_rest_inverses(curr_pos, tets)
    if len(tets) == 0:
        return delta_out

    # Map each tet back to its skin-side vertices to sample brush & anatomy fields
    tet_skin_idx = np.where(tets < n_skin, tets, tets - n_skin)
    tet_falloff = falloff[tet_skin_idx].mean(axis=1)
    tet_mobility = mobility[tet_skin_idx].mean(axis=1)

    # Default per-tet material parameters (dimensionless scale-invariant ratios)
    tet_iso_growth = np.ones(len(tets), dtype=np.float64)
    tet_aniso_axis = None
    tet_aniso_scale = None
    compliance_hydro = 0.02
    compliance_dev = 0.25
    gravity_step = None

    bone_inv_mass = np.zeros(n_skin, dtype=np.float64)
    bone_curr = curr_pos[n_skin:]
    min_thickness = skin_depth * 0.25

    cheek, jaw, chin = atlas.regions[skin_verts].T
    if tool == "fat":
        # Fat-pad region weight (cheek, jaw, chin, neck)
        influences = atlas.compartments[nearest]
        overlap = np.minimum(atlas.compartments[skin_verts], influences).sum(axis=1)
        facial_w = overlap * np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0.0, 1.0))
        neck = atlas.neck_fat[skin_verts] if atlas.neck_fat is not None else np.zeros(n_skin)
        neck_hit = float(atlas.neck_fat[nearest]) if atlas.neck_fat is not None else 0.0
        total_hit = float(influences.sum()) + neck_hit
        if total_hit > 0.0:
            neck_mix = neck_hit / total_hit
            fat_w = (1.0 - neck_mix) * facial_w + neck_mix * (neck * neck_hit if neck_hit > 0 else 0.0)
        else:
            fat_w = facial_w

        tet_fat = fat_w[tet_skin_idx].mean(axis=1)
        # Isotropic volume growth: positive strength adds fat volume, negative removes
        growth_delta = np.clip(strength * 1.15 * tet_falloff * tet_mobility * tet_fat, -0.55, 1.35)
        tet_iso_growth = 1.0 + growth_delta
        # Soft-body adipose bag: low deviatoric shear stiffness so fat sags downhill
        # under gravity while preserving volume against bone and retaining ligaments
        compliance_dev = 0.85
        compliance_hydro = 0.02

        if gravity is not None and strength > 0.0:
            g_vec = np.asarray(gravity, dtype=np.float64)
            g_norm = np.linalg.norm(g_vec)
            if g_norm > 1e-8:
                g_unit = g_vec / g_norm
                # Scale-invariant gravity step proportional to added fat fullness and local depth
                g_mag = (strength * 0.09 * falloff * mobility * fat_w * np.minimum(radius, 4.0 * skin_depth))
                gravity_step = np.zeros_like(curr_pos)
                gravity_step[:n_skin] = g_mag[:, None] * g_unit[None, :]

    elif tool == "muscle":
        # Pick dominant muscle compartment(s) across the brush footprint
        picked = (falloff * in_brush) @ atlas.compartments[skin_verts]
        total_p = float(picked.sum())
        if total_p <= 1e-8:
            return delta_out
        weights_p = picked / total_p
        # Dominant fiber axis at hit
        dom_idx = int(np.argmax(picked))
        fiber_axis = atlas.axes[dom_idx].astype(np.float64)
        f_len = np.linalg.norm(fiber_axis)
        if f_len > 1e-8:
            fiber_axis = fiber_axis / f_len
        else:
            fiber_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        coupling = atlas.compartments[skin_verts] @ weights_p
        if atlas.attachment_weights is not None:
            attach = atlas.attachment_weights[skin_verts, dom_idx].astype(np.float64)
            tendon_taper = attach ** 2 * (3.0 - 2.0 * attach)
            # Pin tendon origin/insertion vertices to bone
            skin_inv_mass = np.where(tendon_taper <= 1e-4, 0.0, skin_inv_mass * tendon_taper)
        else:
            tendon_taper = np.ones(n_skin, dtype=np.float64)

        tet_coup = (coupling * tendon_taper)[tet_skin_idx].mean(axis=1)
        scale_delta = np.clip(strength * 1.15 * tet_falloff * tet_mobility * tet_coup, -0.55, 1.35)
        tet_aniso_axis = np.broadcast_to(fiber_axis[None, :], (len(tets), 3)).copy()
        tet_aniso_scale = 1.0 + scale_delta
        # Muscle is stiffer than fat
        compliance_dev = 0.15
        compliance_hydro = 0.02

    elif tool == "bone":
        bone_w = atlas.bone[skin_verts].astype(np.float64) if atlas.bone is not None else np.clip(jaw + chin, 0.0, 1.0)
        hit_nrm = atlas.normals[nearest].astype(np.float64)
        dab_r = min(radius, 4.0 * float(atlas.depth[nearest]))
        bone_shift = (strength * dab_r * 0.05 * bone_w * falloff * mobility)[:, None] * hit_nrm[None, :]
        # Move the inner rigid bone shell; the tet solver carries the overlying tissue & skin
        bone_curr = bone_rest + bone_shift
        curr_pos[n_skin:] = bone_curr
        compliance_dev = 0.10
        compliance_hydro = 0.01

    elif tool == "cartilage":
        if atlas.cartilage is None:
            return delta_out
        cart_w = atlas.cartilage[skin_verts].astype(np.float64)
        hit_nrm = atlas.normals[nearest].astype(np.float64)
        direction = 0.65 * skin_nrm + 0.35 * hit_nrm[None, :]
        dab_r = min(radius, 4.0 * float(atlas.depth[nearest]))
        cart_shift = (strength * dab_r * 0.05 * cart_w * falloff * mobility)[:, None] * direction
        bone_curr = bone_rest + cart_shift
        curr_pos[n_skin:] = bone_curr
        compliance_dev = 0.15
        compliance_hydro = 0.02
    else:
        raise ValueError(f"Unknown anatomy brush {tool}")

    dm_inv_mod = _apply_growth_to_dm_inv(
        dm_inv,
        tet_iso_growth,
        tet_aniso_axis=tet_aniso_axis,
        tet_aniso_scale=tet_aniso_scale,
    )
    inv_mass = np.concatenate((skin_inv_mass, bone_inv_mass))

    solved = solve_neohookean_xpbd(
        curr_pos,
        tets,
        dm_inv_mod,
        rest_vol,
        inv_mass,
        bone_pos=bone_curr,
        bone_normals=skin_nrm,
        min_thickness=min_thickness,
        gravity_step=gravity_step,
        compliance_hydro=compliance_hydro,
        compliance_dev=compliance_dev,
        iterations=iterations,
    )

    local_delta = (solved[:n_skin] - skin_curr).astype(np.float32)
    # Zero out any numerical drift outside brush radius
    local_delta[~in_brush] = 0.0
    delta_out[skin_verts] = local_delta
    return delta_out
