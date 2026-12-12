"""GPU-accelerated Voxel Heat Mapping for Character clothing weight transfer.

Pipeline (all on CUDA via NVIDIA Warp):
1. Adaptive isotropic 3D voxel grid covering the posed body + clothing bounding box
   (e.g. ~48 x 128 x 36 = ~220k voxels for a standing human at res=128, ~14 MB VRAM).
2. Surface voxelization of the posed body triangles into exact seed voxels
   (closest triangle + barycentric interpolation -> top-8 normalized joint weights).
3. 3D Jump-Flooding Algorithm (JFA, ~7 passes) to propagate nearest body-surface
   weights to every voxel in the 3D volume (guarantees 100% coverage even for
   loose cloaks/dresses far from the body).
4. Dirichlet-boundary 3D Jacobi heat diffusion (body-surface seed voxels pinned,
   air/garment voxels smoothed over N iterations) to eliminate sharp Voronoi limb seams.
5. GPU trilinear sampling + top-8 normalization for all clothing vertices in O(1)
   per vertex (~1-2 ms for 200k+ verts).
"""

import math
import numpy as np

_KERNELS_BUILT = False
vec8i = None
vec8f = None
WeightSlot8 = None
_K_RASTER_DIST = None
_K_RASTER_WRITE = None
_K_SEED_WEIGHTS = None
_K_JFA_INIT = None
_K_JFA_STEP = None
_K_FILL_FROM_JFA = None
_K_DIFFUSE_STEP = None
_K_SAMPLE_CLOTH = None


def _ensure_kernels():
    global _KERNELS_BUILT, vec8i, vec8f, WeightSlot8
    global _K_RASTER_DIST, _K_RASTER_WRITE, _K_SEED_WEIGHTS
    global _K_JFA_INIT, _K_JFA_STEP, _K_FILL_FROM_JFA, _K_DIFFUSE_STEP, _K_SAMPLE_CLOTH

    import cloth_kernels as ck

    wp, dev = ck.get_warp()
    if wp is None or not str(dev).startswith("cuda"):
        return None, None

    if _KERNELS_BUILT:
        return wp, dev

    vec8i = wp.types.vector(8, wp.int32)
    vec8f = wp.types.vector(8, wp.float32)

    @wp.struct
    class _WeightSlot8:
        idx: vec8i
        w: vec8f

    WeightSlot8 = _WeightSlot8

    @wp.func
    def _empty_slot() -> WeightSlot8:
        s = WeightSlot8()
        s.idx = vec8i(0, 0, 0, 0, 0, 0, 0, 0)
        s.w = vec8f(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return s

    @wp.func
    def _add_weight(s: WeightSlot8, j: wp.int32, val: wp.float32) -> WeightSlot8:
        if val <= 1.0e-7:
            return s
        # Check if joint j already present or find minimum-weight slot
        min_k = wp.int32(0)
        min_w = s.w[0]
        for k in range(8):
            wk = s.w[k]
            if wk > 0.0 and s.idx[k] == j:
                s.w[k] = wk + val
                return s
            if wk < min_w:
                min_w = wk
                min_k = k
        if val > min_w:
            s.idx[min_k] = j
            s.w[min_k] = val
        return s

    @wp.func
    def _normalize_slot(s: WeightSlot8, limit: wp.int32) -> WeightSlot8:
        # Simple insertion-style descending sort of 8 elements by weight
        for i in range(7):
            best = i
            best_w = s.w[i]
            best_j = s.idx[i]
            for m in range(i + 1, 8):
                wm = s.w[m]
                jm = s.idx[m]
                if wm > best_w or (wm == best_w and wm > 0.0 and jm < best_j):
                    best = m
                    best_w = wm
                    best_j = jm
            if best != i:
                ti = s.idx[i]
                tw = s.w[i]
                s.idx[i] = best_j
                s.w[i] = best_w
                s.idx[best] = ti
                s.w[best] = tw
        total = wp.float32(0.0)
        for k in range(8):
            if k < limit and s.w[k] > 0.0:
                total = total + s.w[k]
            else:
                s.w[k] = 0.0
                s.idx[k] = 0
        if total > 1.0e-12:
            inv_t = 1.0 / total
            for k in range(8):
                if k < limit and s.w[k] > 0.0:
                    s.w[k] = s.w[k] * inv_t
        return s

    @wp.func
    def _closest_point_on_tri_bary(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec4:
        """Returns (b0, b1, b2, dist_sq) for closest point on triangle (a, b, c) to p."""
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = wp.dot(ab, ap)
        d2 = wp.dot(ac, ap)
        if d1 <= 0.0 and d2 <= 0.0:
            diff = p - a
            return wp.vec4(1.0, 0.0, 0.0, wp.dot(diff, diff))

        bp = p - b
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= 0.0 and d4 <= d3:
            diff = p - b
            return wp.vec4(0.0, 1.0, 0.0, wp.dot(diff, diff))

        vc = d1 * d4 - d3 * d2
        if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
            v = d1 / wp.max(d1 - d3, 1.0e-12)
            q = a + ab * v
            diff = p - q
            return wp.vec4(1.0 - v, v, 0.0, wp.dot(diff, diff))

        cp = p - c
        d5 = wp.dot(ab, cp)
        d6 = wp.dot(ac, cp)
        if d6 >= 0.0 and d5 <= d6:
            diff = p - c
            return wp.vec4(0.0, 0.0, 1.0, wp.dot(diff, diff))

        vb = d5 * d2 - d1 * d6
        if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
            w = d2 / wp.max(d2 - d6, 1.0e-12)
            q = a + ac * w
            diff = p - q
            return wp.vec4(1.0 - w, 0.0, w, wp.dot(diff, diff))

        va = d3 * d6 - d5 * d4
        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
            w = (d4 - d3) / wp.max((d4 - d3) + (d5 - d6), 1.0e-12)
            q = b + (c - b) * w
            diff = p - q
            return wp.vec4(0.0, 1.0 - w, w, wp.dot(diff, diff))

        denom = 1.0 / wp.max(va + vb + vc, 1.0e-12)
        v = vb * denom
        w = vc * denom
        u = 1.0 - v - w
        q = a * u + b * v + c * w
        diff = p - q
        return wp.vec4(u, v, w, wp.dot(diff, diff))

    @wp.kernel
    def _k_raster_dist(
        verts: wp.array(dtype=wp.vec3),
        tris: wp.array2d(dtype=wp.int32),
        origin: wp.vec3,
        inv_h: wp.float32,
        h: wp.float32,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        shell_rad_sq: wp.float32,
        best_dist_sq: wp.array(dtype=wp.float32),
    ):
        t = wp.tid()
        a = verts[tris[t, 0]]
        b = verts[tris[t, 1]]
        c = verts[tris[t, 2]]
        lo = wp.min(wp.min(a, b), c)
        hi = wp.max(wp.max(a, b), c)
        ix0 = wp.clamp(wp.int32(wp.floor((lo[0] - origin[0]) * inv_h)) - 1, 0, nx - 1)
        iy0 = wp.clamp(wp.int32(wp.floor((lo[1] - origin[1]) * inv_h)) - 1, 0, ny - 1)
        iz0 = wp.clamp(wp.int32(wp.floor((lo[2] - origin[2]) * inv_h)) - 1, 0, nz - 1)
        ix1 = wp.clamp(wp.int32(wp.floor((hi[0] - origin[0]) * inv_h)) + 1, 0, nx - 1)
        iy1 = wp.clamp(wp.int32(wp.floor((hi[1] - origin[1]) * inv_h)) + 1, 0, ny - 1)
        iz1 = wp.clamp(wp.int32(wp.floor((hi[2] - origin[2]) * inv_h)) + 1, 0, nz - 1)
        # Guard against gigantic degenerate triangles stalling a single thread
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > 262144:
            return
        for ix in range(ix0, ix1 + 1):
            px = origin[0] + (wp.float32(ix) + 0.5) * h
            for iy in range(iy0, iy1 + 1):
                py = origin[1] + (wp.float32(iy) + 0.5) * h
                for iz in range(iz0, iz1 + 1):
                    pz = origin[2] + (wp.float32(iz) + 0.5) * h
                    res = _closest_point_on_tri_bary(wp.vec3(px, py, pz), a, b, c)
                    d2 = res[3]
                    if d2 <= shell_rad_sq:
                        vid = (ix * ny + iy) * nz + iz
                        wp.atomic_min(best_dist_sq, vid, d2)

    @wp.kernel
    def _k_raster_write(
        verts: wp.array(dtype=wp.vec3),
        tris: wp.array2d(dtype=wp.int32),
        origin: wp.vec3,
        inv_h: wp.float32,
        h: wp.float32,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        shell_rad_sq: wp.float32,
        best_dist_sq: wp.array(dtype=wp.float32),
        seed_tri: wp.array(dtype=wp.int32),
        seed_bary: wp.array(dtype=wp.vec3),
        is_seed: wp.array(dtype=wp.int32),
    ):
        t = wp.tid()
        a = verts[tris[t, 0]]
        b = verts[tris[t, 1]]
        c = verts[tris[t, 2]]
        lo = wp.min(wp.min(a, b), c)
        hi = wp.max(wp.max(a, b), c)
        ix0 = wp.clamp(wp.int32(wp.floor((lo[0] - origin[0]) * inv_h)) - 1, 0, nx - 1)
        iy0 = wp.clamp(wp.int32(wp.floor((lo[1] - origin[1]) * inv_h)) - 1, 0, ny - 1)
        iz0 = wp.clamp(wp.int32(wp.floor((lo[2] - origin[2]) * inv_h)) - 1, 0, nz - 1)
        ix1 = wp.clamp(wp.int32(wp.floor((hi[0] - origin[0]) * inv_h)) + 1, 0, nx - 1)
        iy1 = wp.clamp(wp.int32(wp.floor((hi[1] - origin[1]) * inv_h)) + 1, 0, ny - 1)
        iz1 = wp.clamp(wp.int32(wp.floor((hi[2] - origin[2]) * inv_h)) + 1, 0, nz - 1)
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > 262144:
            return
        for ix in range(ix0, ix1 + 1):
            px = origin[0] + (wp.float32(ix) + 0.5) * h
            for iy in range(iy0, iy1 + 1):
                py = origin[1] + (wp.float32(iy) + 0.5) * h
                for iz in range(iz0, iz1 + 1):
                    pz = origin[2] + (wp.float32(iz) + 0.5) * h
                    res = _closest_point_on_tri_bary(wp.vec3(px, py, pz), a, b, c)
                    d2 = res[3]
                    if d2 <= shell_rad_sq:
                        vid = (ix * ny + iy) * nz + iz
                        if d2 <= best_dist_sq[vid] + 1.0e-9:
                            seed_tri[vid] = t
                            seed_bary[vid] = wp.vec3(res[0], res[1], res[2])
                            is_seed[vid] = 1

    @wp.kernel
    def _k_seed_weights(
        is_seed: wp.array(dtype=wp.int32),
        seed_tri: wp.array(dtype=wp.int32),
        seed_bary: wp.array(dtype=wp.vec3),
        tris: wp.array2d(dtype=wp.int32),
        body_idx: wp.array2d(dtype=wp.int32),
        body_w: wp.array2d(dtype=wp.float32),
        per_v: wp.int32,
        limit: wp.int32,
        vox_slots: wp.array(dtype=WeightSlot8),
    ):
        vid = wp.tid()
        if is_seed[vid] == 0:
            return
        t = seed_tri[vid]
        if t < 0:
            is_seed[vid] = 0
            return
        bary = seed_bary[vid]
        s = _empty_slot()
        for corner in range(3):
            bw = wp.max(bary[corner], 0.0)
            if bw > 1.0e-7:
                v_idx = tris[t, corner]
                for k in range(per_v):
                    s = _add_weight(s, body_idx[v_idx, k], body_w[v_idx, k] * bw)
        s = _normalize_slot(s, limit)
        vox_slots[vid] = s

    @wp.kernel
    def _k_jfa_init(
        is_seed: wp.array(dtype=wp.int32),
        jfa_out: wp.array(dtype=wp.int32),
    ):
        vid = wp.tid()
        if is_seed[vid] != 0:
            jfa_out[vid] = vid
        else:
            jfa_out[vid] = -1

    @wp.kernel
    def _k_jfa_step(
        jfa_in: wp.array(dtype=wp.int32),
        jfa_out: wp.array(dtype=wp.int32),
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        step: wp.int32,
    ):
        vid = wp.tid()
        iz = vid % nz
        tmp = vid // nz
        iy = tmp % ny
        ix = tmp // ny

        best_id = jfa_in[vid]
        best_d2 = wp.int32(2147483647)
        if best_id >= 0:
            sz = best_id % nz
            st = best_id // nz
            sy = st % ny
            sx = st // ny
            dx = ix - sx
            dy = iy - sy
            dz = iz - sz
            best_d2 = dx * dx + dy * dy + dz * dz

        for ox in range(-1, 2):
            qx = ix + ox * step
            if qx < 0 or qx >= nx:
                continue
            for oy in range(-1, 2):
                qy = iy + oy * step
                if qy < 0 or qy >= ny:
                    continue
                for oz in range(-1, 2):
                    if ox == 0 and oy == 0 and oz == 0:
                        continue
                    qz = iz + oz * step
                    if qz < 0 or qz >= nz:
                        continue
                    nid = (qx * ny + qy) * nz + qz
                    cand = jfa_in[nid]
                    if cand >= 0:
                        sz = cand % nz
                        st = cand // nz
                        sy = st % ny
                        sx = st // ny
                        dx = ix - sx
                        dy = iy - sy
                        dz = iz - sz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best_d2:
                            best_d2 = d2
                            best_id = cand
        jfa_out[vid] = best_id

    @wp.kernel
    def _k_fill_from_jfa(
        is_seed: wp.array(dtype=wp.int32),
        jfa_nearest: wp.array(dtype=wp.int32),
        vox_slots: wp.array(dtype=WeightSlot8),
        vox_out: wp.array(dtype=WeightSlot8),
    ):
        vid = wp.tid()
        if is_seed[vid] != 0:
            vox_out[vid] = vox_slots[vid]
        else:
            src = jfa_nearest[vid]
            if src >= 0:
                vox_out[vid] = vox_slots[src]
            else:
                vox_out[vid] = _empty_slot()

    @wp.kernel
    def _k_diffuse_step(
        is_seed: wp.array(dtype=wp.int32),
        vox_in: wp.array(dtype=WeightSlot8),
        vox_out: wp.array(dtype=WeightSlot8),
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        limit: wp.int32,
    ):
        vid = wp.tid()
        if is_seed[vid] != 0:
            vox_out[vid] = vox_in[vid]
            return
        iz = vid % nz
        tmp = vid // nz
        iy = tmp % ny
        ix = tmp // ny

        # 6-neighbor Jacobi heat diffusion: 0.25 * self + 0.125 * each valid neighbor
        s = _empty_slot()
        c_slot = vox_in[vid]
        for k in range(8):
            if c_slot.w[k] > 0.0:
                s = _add_weight(s, c_slot.idx[k], c_slot.w[k] * 0.25)

        if ix > 0:
            ns = vox_in[((ix - 1) * ny + iy) * nz + iz]
            for k in range(8):
                if ns.w[k] > 0.0:
                    s = _add_weight(s, ns.idx[k], ns.w[k] * 0.125)
        if ix + 1 < nx:
            ns = vox_in[((ix + 1) * ny + iy) * nz + iz]
            for k in range(8):
                if ns.w[k] > 0.0:
                    s = _add_weight(s, ns.idx[k], ns.w[k] * 0.125)
        if iy > 0:
            ns = vox_in[(ix * ny + (iy - 1)) * nz + iz]
            for k in range(8):
                if ns.w[k] > 0.0:
                    s = _add_weight(s, ns.idx[k], ns.w[k] * 0.125)
        if iy + 1 < ny:
            ns = vox_in[(ix * ny + (iy + 1)) * nz + iz]
            for k in range(8):
                if ns.w[k] > 0.0:
                    s = _add_weight(s, ns.idx[k], ns.w[k] * 0.125)
        if iz > 0:
            ns = vox_in[(ix * ny + iy) * nz + (iz - 1)]
            for k in range(8):
                if ns.w[k] > 0.0:
                    s = _add_weight(s, ns.idx[k], ns.w[k] * 0.125)
        if iz + 1 < nz:
            ns = vox_in[(ix * ny + iy) * nz + (iz + 1)]
            for k in range(8):
                if ns.w[k] > 0.0:
                    s = _add_weight(s, ns.idx[k], ns.w[k] * 0.125)

        vox_out[vid] = _normalize_slot(s, limit)

    @wp.kernel
    def _k_sample_cloth(
        cloth_pts: wp.array(dtype=wp.vec3),
        origin: wp.vec3,
        inv_h: wp.float32,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        vox_slots: wp.array(dtype=WeightSlot8),
        limit: wp.int32,
        out_idx: wp.array2d(dtype=wp.int32),
        out_w: wp.array2d(dtype=wp.float32),
    ):
        i = wp.tid()
        p = cloth_pts[i]
        fx = wp.clamp((p[0] - origin[0]) * inv_h - 0.5, 0.0, wp.float32(nx - 1))
        fy = wp.clamp((p[1] - origin[1]) * inv_h - 0.5, 0.0, wp.float32(ny - 1))
        fz = wp.clamp((p[2] - origin[2]) * inv_h - 0.5, 0.0, wp.float32(nz - 1))

        x0 = wp.min(wp.int32(wp.floor(fx)), nx - 1)
        y0 = wp.min(wp.int32(wp.floor(fy)), ny - 1)
        z0 = wp.min(wp.int32(wp.floor(fz)), nz - 1)
        x1 = wp.min(x0 + 1, nx - 1)
        y1 = wp.min(y0 + 1, ny - 1)
        z1 = wp.min(z0 + 1, nz - 1)

        tx = fx - wp.float32(x0)
        ty = fy - wp.float32(y0)
        tz = fz - wp.float32(z0)

        s = _empty_slot()
        for cx in range(2):
            ix = x0 if cx == 0 else x1
            wx = (1.0 - tx) if cx == 0 else tx
            for cy in range(2):
                iy = y0 if cy == 0 else y1
                wxy = wx * ((1.0 - ty) if cy == 0 else ty)
                for cz in range(2):
                    iz = z0 if cz == 0 else z1
                    wxyz = wxy * ((1.0 - tz) if cz == 0 else tz)
                    if wxyz > 1.0e-7:
                        vs = vox_slots[(ix * ny + iy) * nz + iz]
                        for k in range(8):
                            if vs.w[k] > 0.0:
                                s = _add_weight(s, vs.idx[k], vs.w[k] * wxyz)

        s = _normalize_slot(s, limit)
        for k in range(limit):
            out_idx[i, k] = s.idx[k]
            out_w[i, k] = s.w[k]

    _K_RASTER_DIST = _k_raster_dist
    _K_RASTER_WRITE = _k_raster_write
    _K_SEED_WEIGHTS = _k_seed_weights
    _K_JFA_INIT = _k_jfa_init
    _K_JFA_STEP = _k_jfa_step
    _K_FILL_FROM_JFA = _k_fill_from_jfa
    _K_DIFFUSE_STEP = _k_diffuse_step
    _K_SAMPLE_CLOTH = _k_sample_cloth
    _KERNELS_BUILT = True
    return wp, dev


def transfer_weights_voxel_heat_gpu(
    cloth_verts_f32: np.ndarray,
    body_verts_f32: np.ndarray,
    body_tris_i32: np.ndarray,
    body_indices_i32: np.ndarray,
    body_weights_f32: np.ndarray,
    influence_limit: int = 8,
    *,
    grid_res: int = 128,
    diffuse_iters: int = 16,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Transfer skinning weights from posed body to clothing using GPU Voxel Heat Mapping.

    Returns `(result_indices, result_weights)` of shapes `(N_cloth, influence_limit)`
    with dtypes `(int32, float32)`, or `None` if CUDA/Warp is unavailable or grid seeding fails.
    """
    try:
        wp, dev = _ensure_kernels()
        if wp is None:
            return None

        n_cloth = int(cloth_verts_f32.shape[0])
        n_tris = int(body_tris_i32.shape[0])
        limit = max(1, min(8, int(influence_limit)))
        if n_cloth == 0 or n_tris == 0:
            return np.zeros((n_cloth, limit), dtype=np.int32), np.zeros((n_cloth, limit), dtype=np.float32)

        # Compute adaptive isotropic bounding box around body + clothing
        bmin = np.minimum(body_verts_f32.min(axis=0), cloth_verts_f32.min(axis=0)).astype(np.float64)
        bmax = np.maximum(body_verts_f32.max(axis=0), cloth_verts_f32.max(axis=0)).astype(np.float64)
        ext = np.maximum(bmax - bmin, 1e-4)
        max_ext = float(ext.max())
        res = max(32, min(192, int(grid_res)))
        h = max_ext / float(res)
        pad = 2.0 * h
        origin = bmin - pad
        dims = np.ceil((ext + 2.0 * pad) / h).astype(np.int32) + 1
        nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
        # Cap total voxels to ~1.5M so extreme aspect ratios stay fast and VRAM-safe
        total_vox = nx * ny * nz
        if total_vox > 1_500_000:
            scale = (1_500_000.0 / float(total_vox)) ** (1.0 / 3.0)
            h = h / scale
            pad = 2.0 * h
            origin = bmin - pad
            dims = np.ceil((ext + 2.0 * pad) / h).astype(np.int32) + 1
            nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
            total_vox = nx * ny * nz

        origin_v3 = wp.vec3(float(origin[0]), float(origin[1]), float(origin[2]))
        inv_h = float(1.0 / h)
        # Capture all voxels within ~1.05 * voxel diagonal of body surface triangles
        shell_rad_sq = float((1.15 * h) ** 2)

        wp_bverts = wp.array(np.ascontiguousarray(body_verts_f32, dtype=np.float32), dtype=wp.vec3, device=dev)
        wp_tris = wp.array(np.ascontiguousarray(body_tris_i32, dtype=np.int32), dtype=wp.int32, device=dev)
        wp_bidx = wp.array(np.ascontiguousarray(body_indices_i32, dtype=np.int32), dtype=wp.int32, device=dev)
        wp_bw = wp.array(np.ascontiguousarray(body_weights_f32, dtype=np.float32), dtype=wp.float32, device=dev)
        per_v = int(body_indices_i32.shape[1])

        best_dist_sq = wp.full(total_vox, 1.0e30, dtype=wp.float32, device=dev)
        seed_tri = wp.full(total_vox, -1, dtype=wp.int32, device=dev)
        seed_bary = wp.zeros(total_vox, dtype=wp.vec3, device=dev)
        is_seed = wp.zeros(total_vox, dtype=wp.int32, device=dev)

        # Stage 1: Surface voxelization of body triangles -> seed voxels
        wp.launch(
            _K_RASTER_DIST,
            dim=n_tris,
            inputs=[wp_bverts, wp_tris, origin_v3, inv_h, float(h), nx, ny, nz, shell_rad_sq, best_dist_sq],
            device=dev,
        )
        wp.launch(
            _K_RASTER_WRITE,
            dim=n_tris,
            inputs=[
                wp_bverts, wp_tris, origin_v3, inv_h, float(h), nx, ny, nz, shell_rad_sq,
                best_dist_sq, seed_tri, seed_bary, is_seed,
            ],
            device=dev,
        )

        vox_a = wp.zeros(total_vox, dtype=WeightSlot8, device=dev)
        vox_b = wp.zeros(total_vox, dtype=WeightSlot8, device=dev)
        wp.launch(
            _K_SEED_WEIGHTS,
            dim=total_vox,
            inputs=[is_seed, seed_tri, seed_bary, wp_tris, wp_bidx, wp_bw, per_v, limit, vox_a],
            device=dev,
        )

        # Stage 2: 3D Jump-Flooding Algorithm (JFA) to fill every voxel with nearest body seed
        jfa_a = wp.empty(total_vox, dtype=wp.int32, device=dev)
        jfa_b = wp.empty(total_vox, dtype=wp.int32, device=dev)
        wp.launch(_K_JFA_INIT, dim=total_vox, inputs=[is_seed, jfa_a], device=dev)

        max_dim = max(nx, ny, nz)
        step = 1
        while step * 2 < max_dim:
            step *= 2
        jfa_src, jfa_dst = jfa_a, jfa_b
        while step >= 1:
            wp.launch(_K_JFA_STEP, dim=total_vox, inputs=[jfa_src, jfa_dst, nx, ny, nz, step], device=dev)
            jfa_src, jfa_dst = jfa_dst, jfa_src
            step //= 2
        # Extra step=1 pass for JFA+1 exactness
        wp.launch(_K_JFA_STEP, dim=total_vox, inputs=[jfa_src, jfa_dst, nx, ny, nz, 1], device=dev)
        jfa_nearest = jfa_dst

        wp.launch(_K_FILL_FROM_JFA, dim=total_vox, inputs=[is_seed, jfa_nearest, vox_a, vox_b], device=dev)

        # Stage 3: Dirichlet-boundary 3D Jacobi heat diffusion
        src_vox, dst_vox = vox_b, vox_a
        n_iters = max(0, int(diffuse_iters))
        for _ in range(n_iters):
            wp.launch(_K_DIFFUSE_STEP, dim=total_vox, inputs=[is_seed, src_vox, dst_vox, nx, ny, nz, limit], device=dev)
            src_vox, dst_vox = dst_vox, src_vox

        # Stage 4: GPU trilinear sampling + top-K normalization for all clothing vertices
        wp_cpts = wp.array(np.ascontiguousarray(cloth_verts_f32, dtype=np.float32), dtype=wp.vec3, device=dev)
        wp_out_idx = wp.zeros((n_cloth, limit), dtype=wp.int32, device=dev)
        wp_out_w = wp.zeros((n_cloth, limit), dtype=wp.float32, device=dev)
        wp.launch(
            _K_SAMPLE_CLOTH,
            dim=n_cloth,
            inputs=[wp_cpts, origin_v3, inv_h, nx, ny, nz, src_vox, limit, wp_out_idx, wp_out_w],
            device=dev,
        )

        res_idx = wp_out_idx.numpy().astype(np.int32, copy=False)
        res_w = wp_out_w.numpy().astype(np.float32, copy=False)
        if np.any(res_w.sum(axis=1) <= 1.0e-6):
            return None
        return res_idx, res_w
    except Exception:
        return None
