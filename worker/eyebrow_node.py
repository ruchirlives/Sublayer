"""Procedural single-spline Eyebrow groom node with barycentric surface binding,
anatomical 3-zone flow, two-layer (Main + Stray) generation, mirror-before-randomization,
and mesh collision push-out.
"""

from __future__ import annotations

import hashlib
import json as _json
import math
import os
import re
import sys
import numpy as np


def _normalize_cfg_for_hash(obj):
    """Normalize integral floats (e.g. 1.0 -> 1) so Rust-saved JSON hashes identically to JS JSON."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float) and math.isfinite(obj) and obj.is_integer():
        return int(obj)
    if isinstance(obj, dict):
        return {k: _normalize_cfg_for_hash(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_cfg_for_hash(v) for v in obj]
    if isinstance(obj, tuple):
        return [_normalize_cfg_for_hash(v) for v in obj]
    return obj


def _cfg_hash_tag(obj) -> str:
    return hashlib.md5(
        _json.dumps(_normalize_cfg_for_hash(obj), sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:8]


def _get_spatial_grid_cls():
    try:
        from spatial_grid import SpatialPointGrid
        return SpatialPointGrid
    except ImportError:
        try:
            from .spatial_grid import SpatialPointGrid
            return SpatialPointGrid
        except ImportError:
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            from spatial_grid import SpatialPointGrid
            return SpatialPointGrid


def _sanitize_name(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(text or "Eyebrow"))
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"E_{cleaned}"
    return cleaned


_MESH_EXTRACT_CACHE: dict[tuple, dict] = {}


def _extract_world_mesh(mesh_prim, time_code=None):
    """Extract triangulated world-space vertices (V, 3), triangles (T, 3), and face normals (T, 3)."""
    from pxr import Usd, UsdGeom, UsdSkel
    tc = Usd.TimeCode.Default() if time_code is None else time_code if isinstance(time_code, Usd.TimeCode) else Usd.TimeCode(float(time_code))
    binding = UsdSkel.BindingAPI(mesh_prim)
    skeleton = binding.GetInheritedSkeleton()
    if skeleton and tc.IsDefault():
        tc = Usd.TimeCode(0)
    mesh = UsdGeom.Mesh(mesh_prim)
    pts_attr = mesh.GetPointsAttr()
    fvc_attr = mesh.GetFaceVertexCountsAttr()
    fvi_attr = mesh.GetFaceVertexIndicesAttr()
    if not pts_attr or not fvc_attr or not fvi_attr:
        return None
    pts = pts_attr.Get(tc)
    fvc = fvc_attr.Get(tc)
    fvi = fvi_attr.Get(tc)
    if pts is None or fvc is None or fvi is None or len(pts) == 0 or len(fvc) == 0:
        return None

    pts_np = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    xform = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(tc)
    mat = np.asarray(xform, dtype=np.float64).reshape(4, 4)
    mirror_mat = mat

    pts_w = pts_np @ mat[:3, :3] + mat[3, :3]
    if skeleton:
        root = mesh_prim.GetParent()
        while root and not root.IsPseudoRoot() and not root.IsA(UsdSkel.Root):
            root = root.GetParent()
        if root and root.IsA(UsdSkel.Root):
            cache = UsdSkel.Cache()
            cache.Populate(UsdSkel.Root(root), Usd.TraverseInstanceProxies())
            skin = cache.GetSkinningQuery(mesh_prim)
            skel = cache.GetSkelQuery(skeleton)
            if skin and skel:
                from usd_graph import _evaluate_mesh_world_points, _find_head_joint_index
                blend = UsdSkel.BlendShapeQuery(binding) if binding.GetBlendShapeTargetsRel().GetTargets() else None
                pts_w = _evaluate_mesh_world_points(mesh_prim, tc, UsdGeom.XformCache(tc), (skin, skel, blend))
                head_index = _find_head_joint_index(skel.GetJointOrder(), "")
                skin_transforms = skel.ComputeSkinningTransforms(tc)
                if head_index is not None and skin_transforms and head_index < len(skin_transforms):
                    mirror_mat = np.asarray(
                        skin.GetGeomBindTransform(tc) * skin_transforms[head_index]
                        * UsdGeom.XformCache(tc).GetLocalToWorldTransform(skel.GetPrim()),
                        dtype=np.float64,
                    )

    # A posed scalp can retain the same authored points and transform while
    # its evaluated vertices move. Fingerprint the actual projection surface.
    fvc_np = np.asarray(fvc, dtype=np.int64)
    fvi_np = np.asarray(fvi, dtype=np.int64)
    cache_key = (
        str(mesh_prim.GetPath()),
        hashlib.sha256(pts_w.tobytes() + fvc_np.tobytes() + fvi_np.tobytes() + mat.tobytes() + mirror_mat.tobytes()).hexdigest(),
    )
    cached = _MESH_EXTRACT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Fast vectorized triangulation for common all-tri or all-quad meshes (e.g. MetaHuman)
    if np.all(fvc_np == 3):
        tris = fvi_np.reshape(-1, 3).astype(np.int32)
    elif np.all(fvc_np == 4):
        quads = fvi_np.reshape(-1, 4)
        t1 = quads[:, [0, 1, 2]]
        t2 = quads[:, [0, 2, 3]]
        tris = np.empty((len(quads) * 2, 3), dtype=np.int32)
        tris[0::2] = t1
        tris[1::2] = t2
    else:
        tris_list = []
        offset = 0
        for count in fvc_np:
            c = int(count)
            if c == 3:
                tris_list.append((fvi_np[offset], fvi_np[offset + 1], fvi_np[offset + 2]))
            elif c == 4:
                i0, i1, i2, i3 = fvi_np[offset : offset + 4]
                tris_list.append((i0, i1, i2))
                tris_list.append((i0, i2, i3))
            elif c > 4:
                i0 = fvi_np[offset]
                for k in range(1, c - 1):
                    tris_list.append((i0, fvi_np[offset + k], fvi_np[offset + k + 1]))
            offset += c
        if not tris_list:
            return None
        tris = np.asarray(tris_list, dtype=np.int32)
    v0 = pts_w[tris[:, 0]]
    v1 = pts_w[tris[:, 1]]
    v2 = pts_w[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), np.array([0.0, 1.0, 0.0]))

    # Smooth vertex normals by area-weighted face normal accumulation
    vn = np.zeros_like(pts_w)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(vn_len > 1e-12, vn / np.maximum(vn_len, 1e-12), np.array([0.0, 1.0, 0.0]))

    centroids = (v0 + v1 + v2) / 3.0
    inv_mat = np.linalg.inv(mat)
    result = {
        "verts": pts_w,
        "tris": tris,
        "face_normals": fn,
        "vert_normals": vn,
        "centroids": centroids,
        "local_to_world": mat,
        "world_to_local": inv_mat,
        "mirror_local_to_world": mirror_mat,
        "mirror_world_to_local": np.linalg.inv(mirror_mat),
        "sig": cache_key,
    }
    if len(_MESH_EXTRACT_CACHE) > 8:
        _MESH_EXTRACT_CACHE.clear()
    _MESH_EXTRACT_CACHE[cache_key] = result
    return result


def _closest_points_on_triangles(points: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray):
    """Vectorized closest point on triangle (v0, v1, v2) for each point in `points` (N, 3).
    Returns (closest_pts (N, 3), b0 (N,), b1 (N,), b2 (N,), dist_sq (N,)).
    """
    ab = v1 - v0
    ac = v2 - v0
    ap = points - v0

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    # Compute barycentric coordinates in triangle plane then clamp to simplex
    a = np.einsum("ij,ij->i", ab, ab)
    b = np.einsum("ij,ij->i", ab, ac)
    c = np.einsum("ij,ij->i", ac, ac)
    denom = a * c - b * b
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)

    u = (c * d1 - b * d2) / safe_denom
    v = (a * d2 - b * d1) / safe_denom

    # Project (u, v) onto the triangle {u >= 0, v >= 0, u + v <= 1}
    # Handle degenerate triangles gracefully
    u = np.where(np.abs(denom) > 1e-18, u, 0.0)
    v = np.where(np.abs(denom) > 1e-18, v, 0.0)

    # Clamp to edges if outside
    outside = (u < 0.0) | (v < 0.0) | (u + v > 1.0)
    if np.any(outside):
        # Edge AB: t in [0, 1], u=t, v=0
        t_ab = np.clip(d1 / np.maximum(a, 1e-18), 0.0, 1.0)
        p_ab = v0 + t_ab[:, None] * ab
        dist_ab = np.sum((points - p_ab) ** 2, axis=1)

        # Edge AC: t in [0, 1], u=0, v=t
        t_ac = np.clip(d2 / np.maximum(c, 1e-18), 0.0, 1.0)
        p_ac = v0 + t_ac[:, None] * ac
        dist_ac = np.sum((points - p_ac) ** 2, axis=1)

        # Edge BC: t in [0, 1], u=1-t, v=t
        bc = v2 - v1
        bp = points - v1
        bc_len2 = np.einsum("ij,ij->i", bc, bc)
        t_bc = np.clip(np.einsum("ij,ij->i", bc, bp) / np.maximum(bc_len2, 1e-18), 0.0, 1.0)
        p_bc = v1 + t_bc[:, None] * bc
        dist_bc = np.sum((points - p_bc) ** 2, axis=1)

        use_ab = outside & (dist_ab <= dist_ac) & (dist_ab <= dist_bc)
        use_ac = outside & (~use_ab) & (dist_ac <= dist_bc)
        use_bc = outside & (~use_ab) & (~use_ac)

        u = np.where(use_ab, t_ab, np.where(use_ac, 0.0, np.where(use_bc, 1.0 - t_bc, u)))
        v = np.where(use_ab, 0.0, np.where(use_ac, t_ac, np.where(use_bc, t_bc, v)))

    w = 1.0 - u - v
    closest = w[:, None] * v0 + u[:, None] * v1 + v[:, None] * v2
    dist_sq = np.sum((points - closest) ** 2, axis=1)
    return closest, w, u, v, dist_sq


def project_points_to_mesh(mesh_data: dict, query_pts: np.ndarray, k_candidates: int = 16):
    """Project (N, 3) world points onto the nearest surface triangle.
    Returns (pos (N, 3), normals (N, 3), tri_indices (N,), bary_uv (N, 2)).
    """
    verts = mesh_data["verts"]
    tris = mesh_data["tris"]
    centroids = mesh_data["centroids"]
    vn = mesh_data["vert_normals"]
    fn = mesh_data["face_normals"]

    n_pts = len(query_pts)
    n_tris = len(tris)
    k = min(k_candidates, n_tris)

    # Candidate triangle lookup by centroid distance
    tree = mesh_data.get("_projection_tree")
    if tree is None:
        SpatialPointGrid = _get_spatial_grid_cls()
        tree = SpatialPointGrid(centroids)
        mesh_data["_projection_tree"] = tree
    _, cand_idx = tree.query(query_pts, k=k, sort_results=False)

    # Evaluate closest point across all k candidate triangles
    flat_cands = cand_idx.reshape(-1)
    rep_pts = np.repeat(query_pts, k, axis=0)
    tri_verts = tris[flat_cands]
    v0 = verts[tri_verts[:, 0]]
    v1 = verts[tri_verts[:, 1]]
    v2 = verts[tri_verts[:, 2]]

    closest, b0, b1, b2, dist_sq = _closest_points_on_triangles(rep_pts, v0, v1, v2)
    dist_sq = dist_sq.reshape(n_pts, k)
    best_k = np.argmin(dist_sq, axis=1)
    row_idx = np.arange(n_pts)
    flat_best = row_idx * k + best_k

    best_tri = flat_cands[flat_best]
    best_pos = closest[flat_best]
    best_b0 = b0[flat_best]
    best_b1 = b1[flat_best]
    best_b2 = b2[flat_best]

    # Interpolate smooth vertex normal
    btv = tris[best_tri]
    best_n = (
        best_b0[:, None] * vn[btv[:, 0]]
        + best_b1[:, None] * vn[btv[:, 1]]
        + best_b2[:, None] * vn[btv[:, 2]]
    )
    n_len = np.linalg.norm(best_n, axis=1, keepdims=True)
    best_n = np.where(n_len > 1e-12, best_n / np.maximum(n_len, 1e-12), fn[best_tri])

    bary_uv = np.stack([best_b0, best_b1], axis=1)
    return best_pos, best_n, best_tri.astype(np.int32), bary_uv


def eval_barycentric(mesh_data: dict, tri_index: int, bary_uv) -> tuple[np.ndarray, np.ndarray] | None:
    tris = mesh_data["tris"]
    if tri_index < 0 or tri_index >= len(tris):
        return None
    b0 = float(bary_uv[0])
    b1 = float(bary_uv[1])
    b2 = 1.0 - b0 - b1
    i0, i1, i2 = tris[tri_index]
    verts = mesh_data["verts"]
    vn = mesh_data["vert_normals"]
    pos = b0 * verts[i0] + b1 * verts[i1] + b2 * verts[i2]
    nrm = b0 * vn[i0] + b1 * vn[i1] + b2 * vn[i2]
    n_len = float(np.linalg.norm(nrm))
    if n_len > 1e-12:
        nrm = nrm / n_len
    else:
        nrm = mesh_data["face_normals"][tri_index]
    return pos, nrm


def _catmull_rom_sample(pts: np.ndarray, widths: np.ndarray, n_samples: int = 40):
    """Evaluate a uniform-arc-length Catmull-Rom spline through pts (M, 3) and scalar widths (M,)."""
    m = len(pts)
    if m < 2:
        return pts.copy(), widths.copy()
    if m == 2:
        ts = np.linspace(0.0, 1.0, n_samples)
        out_p = pts[0][None, :] * (1.0 - ts[:, None]) + pts[1][None, :] * ts[:, None]
        out_w = widths[0] * (1.0 - ts) + widths[1] * ts
        return out_p, out_w

    # Pad endpoints by linear reflection
    p_ext = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    w_ext = np.concatenate([[2.0 * widths[0] - widths[1]], widths, [2.0 * widths[-1] - widths[-2]]])

    dense_per_seg = 16
    dense_p = []
    dense_w = []
    for i in range(m - 1):
        p0, p1, p2, p3 = p_ext[i], p_ext[i + 1], p_ext[i + 2], p_ext[i + 3]
        w0, w1, w2, w3 = w_ext[i], w_ext[i + 1], w_ext[i + 2], w_ext[i + 3]
        end = dense_per_seg + (1 if i == m - 2 else 0)
        ts = np.linspace(0.0, 1.0, dense_per_seg, endpoint=(i == m - 2))[:end]
        t2 = ts * ts
        t3 = t2 * ts
        c0 = -0.5 * t3 + t2 - 0.5 * ts
        c1 = 1.5 * t3 - 2.5 * t2 + 1.0
        c2 = -1.5 * t3 + 2.0 * t2 + 0.5 * ts
        c3 = 0.5 * t3 - 0.5 * t2
        seg_p = c0[:, None] * p0 + c1[:, None] * p1 + c2[:, None] * p2 + c3[:, None] * p3
        seg_w = c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3
        dense_p.append(seg_p)
        dense_w.append(seg_w)

    dp = np.vstack(dense_p)
    dw = np.concatenate(dense_w)

    # Arc-length parameterization
    segs = np.linalg.norm(np.diff(dp, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(arc[-1])
    if total <= 1e-12:
        return np.repeat(dp[:1], n_samples, axis=0), np.repeat(dw[:1], n_samples)

    target_s = np.linspace(0.0, total, n_samples)
    out_p = np.column_stack([np.interp(target_s, arc, dp[:, d]) for d in range(3)])
    out_w = np.interp(target_s, arc, dw)
    return out_p, out_w


def _width_envelope(t: np.ndarray, head_w: float, arch_w: float, tail_w: float, arch_pos: float) -> np.ndarray:
    """Smooth parametric width envelope along spline t in [0, 1]."""
    ap = float(np.clip(arch_pos, 0.15, 0.9))
    u1 = np.clip(t / ap, 0.0, 1.0)
    s1 = u1 * u1 * (3.0 - 2.0 * u1)
    w1 = head_w * (1.0 - s1) + arch_w * s1

    u2 = np.clip((t - ap) / max(1.0 - ap, 1e-6), 0.0, 1.0)
    s2 = u2 * u2 * (3.0 - 2.0 * u2)
    w2 = arch_w * (1.0 - s2) + tail_w * s2
    return np.where(t <= ap, w1, w2)


def _detect_up_axis(stage) -> np.ndarray:
    try:
        from pxr import UsdGeom

        axis = UsdGeom.GetStageUpAxis(stage)
        if axis == UsdGeom.Tokens.z:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    except Exception:
        pass
    return np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _stage_unit_scale(stage) -> float:
    """Return stage units per meter (e.g. 1.0 for meter stages, 100.0 for cm MetaHuman stages)."""
    try:
        from pxr import UsdGeom

        mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
        if math.isfinite(mpu) and mpu > 1e-6:
            return 1.0 / mpu
    except Exception:
        pass
    return 1.0


def _crop_mesh_to_bbox(mesh_data: dict, center_pts: np.ndarray, pad: float) -> dict:
    """Restrict mesh_data triangles to those whose centroids lie within the padded AABB of center_pts.
    On dense 50k+ triangle MetaHuman heads this shrinks projection/collision from ~50k tris to ~400 tris.
    """
    centroids = mesh_data["centroids"]
    if len(centroids) <= 800:
        return mesh_data
    p_min = np.min(center_pts, axis=0) - pad
    p_max = np.max(center_pts, axis=0) + pad
    mask = np.all((centroids >= p_min) & (centroids <= p_max), axis=1)
    if int(np.sum(mask)) < 8:
        return mesh_data
    return {
        "verts": mesh_data["verts"],
        "tris": mesh_data["tris"][mask],
        "face_normals": mesh_data["face_normals"][mask],
        "vert_normals": mesh_data["vert_normals"],
        "centroids": centroids[mask],
        "local_to_world": mesh_data["local_to_world"],
        "world_to_local": mesh_data["world_to_local"],
    }


def _generate_single_brow(
    mesh_data: dict,
    ctrl_pts: np.ndarray,
    ctrl_widths: np.ndarray,
    cfg: dict,
    up_vec: np.ndarray,
    seed: int,
    preview_mode: bool = False,
    unit_scale: float = 1.0,
):
    """Generate curve CVs, widths, factor, and strand IDs for one eyebrow."""
    rng = np.random.default_rng(int(seed))

    width_est = max(1e-5, float(cfg.get("width", 0.006))) * unit_scale
    length_est = max(1e-5, float(cfg.get("length", 0.009))) * unit_scale
    local_mesh = _crop_mesh_to_bbox(mesh_data, ctrl_pts, pad=max(width_est * 5.0 + length_est * 3.0, 0.04 * unit_scale))

    n_samples = 36
    spline_p, spline_ws = _catmull_rom_sample(ctrl_pts, ctrl_widths, n_samples=n_samples)
    # Snap spline samples to head mesh
    spline_p, spline_n, _, _ = project_points_to_mesh(local_mesh, spline_p)

    # Compute surface-aligned frame (T, N, B)
    tangents = np.zeros_like(spline_p)
    tangents[0] = spline_p[1] - spline_p[0]
    tangents[-1] = spline_p[-1] - spline_p[-2]
    if n_samples > 2:
        tangents[1:-1] = spline_p[2:] - spline_p[:-2]
    # Project tangent onto surface tangent plane
    tangents = tangents - np.einsum("ij,ij->i", tangents, spline_n)[:, None] * spline_n
    t_len = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = np.where(t_len > 1e-12, tangents / np.maximum(t_len, 1e-12), np.array([1.0, 0.0, 0.0]))

    # Across-brow axis B = N x T, oriented toward stage up_vec
    bitangents = np.cross(spline_n, tangents)
    b_len = np.linalg.norm(bitangents, axis=1, keepdims=True)
    bitangents = np.where(b_len > 1e-12, bitangents / np.maximum(b_len, 1e-12), up_vec[None, :])
    mean_up_dot = float(np.mean(bitangents @ up_vec))
    if mean_up_dot < 0.0:
        bitangents = -bitangents

    t_grid = np.linspace(0.0, 1.0, n_samples)

    width_base = max(1e-5, float(cfg.get("width", 0.006))) * unit_scale
    head_w = max(0.05, float(cfg.get("headWidth", 1.0)))
    arch_w = max(0.05, float(cfg.get("archWidth", 0.9)))
    tail_w = max(0.02, float(cfg.get("tailWidth", 0.22)))
    arch_pos = float(cfg.get("archPosition", 0.65))
    edge_feather = float(np.clip(cfg.get("edgeFeather", 0.35), 0.0, 1.0))

    profile_height = float(np.clip(cfg.get("profileHeight", 0.72), 0.05, 0.95))
    hair_focus = float(np.clip(cfg.get("hairFocus", 0.88), 0.0, 1.0))
    head_up_angle = float(np.clip(cfg.get("headUpAngle", 0.78), 0.0, 1.0))
    lay_flat = float(np.clip(cfg.get("layFlat", 0.82), 0.0, 0.98))
    curvature = float(np.clip(cfg.get("curvature", 0.45), 0.0, 1.5))

    density = int(cfg.get("density", 550))
    if preview_mode:
        density = max(40, int(density * 0.22))
    density = max(10, min(density, 12000))

    length_base = max(1e-5, float(cfg.get("length", 0.009))) * unit_scale
    length_rand = float(np.clip(cfg.get("lengthRandom", 0.22), 0.0, 0.9))
    hair_w_scale = max(0.05, float(cfg.get("widthScale", 1.0)))
    root_radius = max(1e-6, float(cfg.get("rootRadius", 0.00018))) * unit_scale * hair_w_scale
    tip_radius = max(1e-6, float(cfg.get("tipRadius", 0.00005))) * unit_scale * hair_w_scale
    clump_strength = float(np.clip(cfg.get("clump", 0.45), 0.0, 1.0))
    curl_amp = max(0.0, float(cfg.get("curlAmplitude", 0.00035))) * unit_scale
    curl_freq = max(0.1, float(cfg.get("curlFrequency", 1.8)))

    stray_enabled = bool(cfg.get("strayEnabled", True)) and not preview_mode
    stray_ratio = float(np.clip(cfg.get("strayRatio", 0.16), 0.0, 1.0)) if stray_enabled else 0.0
    stray_spread = max(1.0, float(cfg.get("straySpread", 1.45)))
    stray_clump = float(np.clip(cfg.get("strayClump", 0.15), 0.0, 1.0))
    stray_len_scale = float(np.clip(cfg.get("strayLengthScale", 0.72), 0.1, 1.5))

    n_stray = int(round(density * stray_ratio)) if stray_enabled else 0
    total_strands = density + n_stray
    is_stray = np.zeros(total_strands, dtype=bool)
    if n_stray > 0:
        is_stray[density:] = True

    # Stratified t in [0, 1], jittered; v in [-1, 1]
    t_vals = (np.arange(total_strands, dtype=np.float64) + rng.random(total_strands)) / total_strands
    rng.shuffle(t_vals)
    # Soft density feathering: pull v slightly toward center for main hairs, wider for strays
    v_raw = rng.uniform(-1.0, 1.0, size=total_strands)
    if edge_feather > 0.0:
        # Power shaping concentrates density slightly inside the ribbon
        p_exp = 1.0 + 0.65 * edge_feather
        v_main = np.sign(v_raw) * (np.abs(v_raw) ** p_exp)
    else:
        v_main = v_raw
    v_vals = np.where(is_stray, v_raw * stray_spread, v_main)

    # Interpolate spline frame at each root's t
    pos_c = np.column_stack([np.interp(t_vals, t_grid, spline_p[:, d]) for d in range(3)])
    nrm_c = np.column_stack([np.interp(t_vals, t_grid, spline_n[:, d]) for d in range(3)])
    nrm_c /= np.maximum(np.linalg.norm(nrm_c, axis=1, keepdims=True), 1e-12)
    tan_c = np.column_stack([np.interp(t_vals, t_grid, tangents[:, d]) for d in range(3)])
    tan_c /= np.maximum(np.linalg.norm(tan_c, axis=1, keepdims=True), 1e-12)
    bit_c = np.column_stack([np.interp(t_vals, t_grid, bitangents[:, d]) for d in range(3)])
    bit_c /= np.maximum(np.linalg.norm(bit_c, axis=1, keepdims=True), 1e-12)
    ws_c = np.interp(t_vals, t_grid, spline_ws)

    env = _width_envelope(t_vals, head_w, arch_w, tail_w, arch_pos) * np.maximum(ws_c, 0.1)
    half_w = width_base * env

    # Initial offset root positions -> snap to head mesh
    root_guess = pos_c + (v_vals * half_w)[:, None] * bit_c
    roots, root_n, _, _ = project_points_to_mesh(local_mesh, root_guess)

    # Re-orthogonalize tangent and bitangent at snapped root normal
    root_t = tan_c - np.einsum("ij,ij->i", tan_c, root_n)[:, None] * root_n
    root_t /= np.maximum(np.linalg.norm(root_t, axis=1, keepdims=True), 1e-12)
    root_b = np.cross(root_n, root_t)
    root_b /= np.maximum(np.linalg.norm(root_b, axis=1, keepdims=True), 1e-12)
    if float(np.mean(root_b @ up_vec)) < 0.0:
        root_b = -root_b

    # Anatomical 3-zone flow field
    # Zone 1: Inner head (t in [0, 0.22]) grows upward
    head_wgt = np.clip(1.0 - t_vals / 0.22, 0.0, 1.0)
    head_wgt = head_wgt * head_wgt * (3.0 - 2.0 * head_wgt)

    # Zone 2: Body convergence onto ridge v_ridge
    v_ridge = profile_height * 2.0 - 1.0
    v_clamped = np.clip(v_vals, -1.0, 1.0)
    # Upper hairs (v > v_ridge) angle down (-B), lower hairs (v < v_ridge) angle up (+B)
    conv_b = -(v_clamped - v_ridge) * hair_focus * 1.25

    # Zone 3: Tail (t > 0.7) tightens along +T
    tail_wgt = np.clip((t_vals - 0.68) / 0.32, 0.0, 1.0)
    tail_wgt = tail_wgt * tail_wgt * (3.0 - 2.0 * tail_wgt)

    # Combine tangent (T) and across-brow (B) flow weights
    b_weight = (1.0 - head_wgt) * conv_b * (1.0 - 0.6 * tail_wgt) + head_wgt * (head_up_angle * 1.4)
    t_weight = (1.0 - head_wgt * head_up_angle * 0.75) + 0.35 * tail_wgt

    # Small per-strand angular jitter (wider for strays)
    ang_jitter = rng.normal(0.0, 0.08, size=total_strands) * np.where(is_stray, 2.2, 1.0)
    flow_dir = t_weight[:, None] * root_t + (b_weight + ang_jitter)[:, None] * root_b
    flow_dir /= np.maximum(np.linalg.norm(flow_dir, axis=1, keepdims=True), 1e-12)

    # Strand length: shorter at head/tail and near outer edges
    edge_dist = np.clip(np.abs(v_vals), 0.0, 1.2)
    edge_scale = 1.0 - edge_feather * 0.45 * np.clip(edge_dist, 0.0, 1.0)
    zone_len_scale = (0.72 + 0.28 * (1.0 - head_wgt)) * (1.0 - 0.38 * tail_wgt)
    rand_len = 1.0 + rng.uniform(-length_rand, length_rand, size=total_strands)
    strand_len = length_base * zone_len_scale * edge_scale * rand_len
    strand_len = np.where(is_stray, strand_len * stray_len_scale, strand_len)
    strand_len = np.maximum(strand_len, length_base * 0.15)

    # Generate 6 CVs per strand with arch/curvature and lay-flat profile
    n_cvs = 6
    s_vals = np.linspace(0.0, 1.0, n_cvs)  # (C,)
    lift_base = (1.0 - lay_flat) * np.where(is_stray, 0.7, 1.0)

    # Arch lifts gently off the surface then curves back down along flow_dir
    cvs = np.zeros((total_strands, n_cvs, 3), dtype=np.float64)
    cvs[:, 0, :] = roots
    for ci in range(1, n_cvs):
        s = s_vals[ci]
        # Tangent progression
        along = s * strand_len
        # Normal arch: rises early, settles toward skin at tip
        arch_h = (lift_base * s + curvature * 0.25 * math.sin(math.pi * s) * (1.0 - 0.5 * lay_flat)) * strand_len
        # Slight downward/tangential droop near tip
        cvs[:, ci, :] = roots + along[:, None] * flow_dir + arch_h[:, None] * root_n

    # Clumping toward nearest guide strand (main vs stray clump strength)
    if clump_strength > 1e-4 or (stray_enabled and stray_clump > 1e-4):
        n_guides = max(8, min(36, total_strands // 12))
        guide_indices = np.linspace(0, density - 1, n_guides, dtype=np.int32)
        guide_roots = roots[guide_indices]
        # Assign each strand to its closest guide root
        diff = roots[:, None, :] - guide_roots[None, :, :]
        g_idx = np.argmin(np.sum(diff * diff, axis=2), axis=1)
        target_cvs = cvs[guide_indices[g_idx]]
        clump_w = np.where(is_stray, stray_clump, clump_strength)
        # Clump ramps from 0 at root to clump_w at tip
        ramp = (s_vals ** 1.4)[None, :, None] * clump_w[:, None, None]
        cvs = cvs * (1.0 - ramp) + target_cvs * ramp

    # Subtle micro-curl
    if curl_amp > 1e-7:
        phase = rng.uniform(0.0, 2.0 * math.pi, size=total_strands)
        curl_side = np.cross(root_n, flow_dir)
        curl_side /= np.maximum(np.linalg.norm(curl_side, axis=1, keepdims=True), 1e-12)
        for ci in range(1, n_cvs):
            s = s_vals[ci]
            amp = curl_amp * (s ** 1.2) * np.where(is_stray, 1.5, 1.0)
            wave = np.sin(phase + s * curl_freq * 2.0 * math.pi)
            cvs[:, ci, :] += (amp * wave)[:, None] * curl_side

    # Mesh collision push-out (skip in fast preview_mode)
    if bool(cfg.get("collisionPushOut", True)) and not preview_mode:
        col_off = max(0.0, float(cfg.get("collisionOffset", 0.00015))) * unit_scale
        flat_non_root = cvs[:, 1:, :].reshape(-1, 3)
        surf_p, surf_n, _, _ = project_points_to_mesh(local_mesh, flat_non_root, k_candidates=12)
        signed_d = np.einsum("ij,ij->i", flat_non_root - surf_p, surf_n)
        penetrating = signed_d < col_off
        if np.any(penetrating):
            pushed = np.where(
                penetrating[:, None],
                surf_p + col_off * surf_n,
                flat_non_root,
            )
            cvs[:, 1:, :] = pushed.reshape(total_strands, n_cvs - 1, 3)
            # 1-pass Laplacian smooth on interior CVs to keep curves silky
            if n_cvs >= 4:
                cvs[:, 1:-1, :] = 0.2 * cvs[:, :-2, :] + 0.6 * cvs[:, 1:-1, :] + 0.2 * cvs[:, 2:, :]

    # Per-vertex widths (USD BasisCurves widths are diameters = 2 * radius)
    r_profile = root_radius * (1.0 - s_vals) + tip_radius * s_vals
    strand_r_scale = (1.0 - edge_feather * 0.3 * np.clip(edge_dist, 0.0, 1.0)) * np.where(is_stray, 0.8, 1.0)
    widths = (2.0 * strand_r_scale[:, None] * r_profile[None, :]).astype(np.float32)

    factors = np.broadcast_to(s_vals.astype(np.float32)[None, :], (total_strands, n_cvs)).copy()
    strand_ids = rng.random(total_strands).astype(np.float32)

    return cvs.astype(np.float32), widths, factors, strand_ids


def _resolve_target_mesh(stage, target_prim: str, near_point=None):
    from pxr import UsdGeom

    if target_prim:
        prim = stage.GetPrimAtPath(target_prim)
        if prim and prim.IsValid() and prim.IsA(UsdGeom.Mesh):
            return prim
        # Suffix match fallback (e.g. head_lod0_mesh under a different parent)
        leaf = target_prim.rstrip("/").split("/")[-1]
        if leaf:
            for p in stage.Traverse():
                if p.IsA(UsdGeom.Mesh) and p.GetName() == leaf:
                    return p
    # Prefer the mesh whose bounding box is closest to near_point (avoids picking body_lod0_mesh instead of head_lod0_mesh)
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    if not meshes:
        return None
    if near_point is not None and len(meshes) > 1:
        q = np.asarray(near_point, dtype=np.float64)
        best_prim = None
        best_d2 = float("inf")
        bbox_cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for p in meshes:
            try:
                rng = bbox_cache.ComputeWorldBound(p).ComputeAlignedRange()
                if rng.IsEmpty():
                    continue
                bmin = np.array(rng.GetMin(), dtype=np.float64)
                bmax = np.array(rng.GetMax(), dtype=np.float64)
                clamped = np.clip(q, bmin, bmax)
                d2 = float(np.sum((q - clamped) ** 2))
                # Prefer head meshes on ties (inside multiple overlapping bboxes)
                if d2 < best_d2 or (d2 == best_d2 and "head" in p.GetName().lower()):
                    best_d2 = d2
                    best_prim = p
            except Exception:
                continue
        if best_prim is not None:
            return best_prim
    return meshes[0]


def project_eyebrow_point(stage, target_prim: str, world_pos) -> dict:
    """Project a single 3D world point onto the target mesh and return barycentric coordinates."""
    mesh_prim = _resolve_target_mesh(stage, target_prim)
    if mesh_prim is None:
        return {"error": "No target mesh found on stage"}
    mesh_data = _extract_world_mesh(mesh_prim)
    if mesh_data is None:
        return {"error": f"Mesh '{mesh_prim.GetPath()}' has no readable geometry"}

    q = np.asarray(world_pos, dtype=np.float64).reshape(1, 3)
    pos, nrm, tri, bary = project_points_to_mesh(mesh_data, q)
    return {
        "targetPrim": str(mesh_prim.GetPath()),
        "worldPos": [float(pos[0, 0]), float(pos[0, 1]), float(pos[0, 2])],
        "normal": [float(nrm[0, 0]), float(nrm[0, 1]), float(nrm[0, 2])],
        "triIndex": int(tri[0]),
        "barycentric": [float(bary[0, 0]), float(bary[0, 1])],
    }


def apply_eyebrow(stage, eyebrow_cfg: dict | None, node_id: str = "", time_code=None, mesh_stage=None, curves_name: str | None = None) -> dict:
    """Author procedural eyebrow UsdGeom.BasisCurves into the current edit target of `stage`."""
    if not isinstance(eyebrow_cfg, dict):
        return {"strandCount": 0}
    raw_points = eyebrow_cfg.get("points") or []
    if len(raw_points) < 2:
        return {"strandCount": 0}

    src_stage = mesh_stage if mesh_stage is not None else stage
    mesh_prim = _resolve_target_mesh(src_stage, str(eyebrow_cfg.get("targetPrim") or ""))
    if mesh_prim is None:
        return {"strandCount": 0, "warning": "No target mesh found for Eyebrow node"}

    mesh_data = _extract_world_mesh(mesh_prim, time_code=time_code)
    if mesh_data is None:
        return {"strandCount": 0, "warning": "Target mesh has no geometry"}

    # Resolve control points via barycentric coordinates (deformation-safe) with worldPos fallback
    ctrl_pts_list = []
    ctrl_w_list = []
    for pt in raw_points:
        if not isinstance(pt, dict):
            continue
        tri = pt.get("triIndex")
        bary = pt.get("barycentric")
        resolved = None
        if tri is not None and isinstance(bary, (list, tuple)) and len(bary) >= 2:
            resolved = eval_barycentric(mesh_data, int(tri), bary)
        if resolved is not None:
            pos = resolved[0]
        else:
            wp = pt.get("worldPos") or [0.0, 0.0, 0.0]
            p_proj, _, _, _ = project_points_to_mesh(mesh_data, np.asarray(wp, dtype=np.float64).reshape(1, 3))
            pos = p_proj[0]
        ctrl_pts_list.append(pos)
        ctrl_w_list.append(float(pt.get("widthScale", 1.0)))

    if len(ctrl_pts_list) < 2:
        return {"strandCount": 0}

    ctrl_pts = np.asarray(ctrl_pts_list, dtype=np.float64)
    ctrl_widths = np.asarray(ctrl_w_list, dtype=np.float64)
    up_vec = _detect_up_axis(src_stage)
    unit_scale = _stage_unit_scale(src_stage)
    seed = int(eyebrow_cfg.get("seed", 1))
    preview_mode = bool(eyebrow_cfg.get("_previewMode", False))

    all_cvs = []
    all_widths = []
    all_factors = []
    all_ids = []

    cvs_l, w_l, f_l, id_l = _generate_single_brow(
        mesh_data, ctrl_pts, ctrl_widths, eyebrow_cfg, up_vec, seed=seed, preview_mode=preview_mode, unit_scale=unit_scale
    )
    all_cvs.append(cvs_l)
    all_widths.append(w_l)
    all_factors.append(f_l)
    all_ids.append(id_l)

    if bool(eyebrow_cfg.get("mirrorEnabled", True)):
        axis = str(eyebrow_cfg.get("mirrorAxis", "x")).lower()
        axis_idx = {"x": 0, "y": 1, "z": 2}.get(axis, 0)
        # Mirror in head mesh local space across axis = 0
        w2l = mesh_data["world_to_local"]
        l2w = mesh_data["local_to_world"]
        local_pts = ctrl_pts @ w2l[:3, :3] + w2l[3, :3]
        local_pts[:, axis_idx] = -local_pts[:, axis_idx]
        mirrored_world = local_pts @ l2w[:3, :3] + l2w[3, :3]

        if bool(eyebrow_cfg.get("mirrorBeforeRandom", True)):
            cvs_r, w_r, f_r, id_r = _generate_single_brow(
                mesh_data, mirrored_world, ctrl_widths, eyebrow_cfg, up_vec, seed=seed + 1009, preview_mode=preview_mode, unit_scale=unit_scale
            )
            all_cvs.append(cvs_r)
            all_widths.append(w_r)
            all_factors.append(f_r)
            all_ids.append(id_r)
        else:
            # Exact mirror of generated CVs in head-local space
            flat = cvs_l.reshape(-1, 3).astype(np.float64)
            loc = flat @ w2l[:3, :3] + w2l[3, :3]
            loc[:, axis_idx] = -loc[:, axis_idx]
            mir = (loc @ l2w[:3, :3] + l2w[3, :3]).reshape(cvs_l.shape).astype(np.float32)
            all_cvs.append(mir)
            all_widths.append(w_l.copy())
            all_factors.append(f_l.copy())
            all_ids.append(id_l.copy())

    cvs_cat = np.concatenate(all_cvs, axis=0)
    widths_cat = np.concatenate(all_widths, axis=0)
    factors_cat = np.concatenate(all_factors, axis=0)
    ids_cat = np.concatenate(all_ids, axis=0)

    n_strands, n_cvs, _ = cvs_cat.shape

    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    scope_name = _sanitize_name(f"Eyebrow_{node_id or 'Groom'}")
    scope_path = f"/Scene/{scope_name}"
    UsdGeom.Scope.Define(stage, scope_path)

    cfg_tag = _cfg_hash_tag(eyebrow_cfg)
    leaf_name = _sanitize_name(curves_name) if curves_name else f"Curves_{cfg_tag}"
    curves_path = f"{scope_path}/{leaf_name}"
    curves = UsdGeom.BasisCurves.Define(stage, curves_path)
    curves.GetPrim().SetActive(True)
    flat_pts = cvs_cat.reshape(-1, 3)
    parent = curves.GetPrim().GetParent()
    parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(parent) if parent and parent.IsValid() else Gf.Matrix4d(1.0)
    if parent_world != Gf.Matrix4d(1.0):
        import usd_graph as _ug
        _ug.prepend_root_transform(curves.GetPrim(), parent_world.GetInverse(), 'local')
    curves.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
    curves.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
    curves.CreateWrapAttr().Set(UsdGeom.Tokens.pinned)
    curves.CreateCurveVertexCountsAttr().Set(Vt.IntArray([int(n_cvs)] * int(n_strands)))
    curves.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(flat_pts))
    curves.CreateWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths_cat.reshape(-1)))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    p_min = flat_pts.min(axis=0)
    p_max = flat_pts.max(axis=0)
    curves.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(float(p_min[0]), float(p_min[1]), float(p_min[2])), Gf.Vec3f(float(p_max[0]), float(p_max[1]), float(p_max[2]))]))

    # Per-vertex displayColor (root -> tip gradient + per-strand variation)
    c_root = np.asarray(eyebrow_cfg.get("colorRoot") or [0.08, 0.055, 0.04], dtype=np.float32)
    c_tip = np.asarray(eyebrow_cfg.get("colorTip") or [0.14, 0.10, 0.075], dtype=np.float32)
    c_var = float(np.clip(eyebrow_cfg.get("colorVariation", 0.15), 0.0, 0.8))
    var_scale = (1.0 + (ids_cat - 0.5) * 2.0 * c_var)[:, None, None]
    v_colors = (c_root[None, None, :] * (1.0 - factors_cat[:, :, None]) + c_tip[None, None, :] * factors_cat[:, :, None]) * var_scale
    v_colors = np.clip(v_colors, 0.0, 1.0).astype(np.float32)

    pv_api = UsdGeom.PrimvarsAPI(curves)
    dc_pv = pv_api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    dc_pv.Set(Vt.Vec3fArray.FromNumpy(v_colors.reshape(-1, 3)))

    fac_pv = pv_api.CreatePrimvar("eyebrow_factor", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
    fac_pv.Set(Vt.FloatArray.FromNumpy(factors_cat.reshape(-1)))

    id_pv = pv_api.CreatePrimvar("eyebrow_id", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform)
    id_pv.Set(Vt.FloatArray.FromNumpy(ids_cat))

    # Bind a clean UsdPreviewSurface material
    mat_path = f"{scope_path}/EyebrowMaterial"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    avg_c = (c_root * 0.6 + c_tip * 0.4)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(float(avg_c[0]), float(avg_c[1]), float(avg_c[2])))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(np.clip(eyebrow_cfg.get("roughness", 0.38), 0.05, 1.0)))
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.25, 0.25, 0.25))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(mat)

    return {
        "strandCount": int(n_strands),
        "curvesPath": curves_path,
        "targetPrim": str(mesh_prim.GetPath()),
    }


def _generate_single_lash_row(
    mesh_data: dict,
    ctrl_pts: np.ndarray,
    ctrl_widths: np.ndarray,
    count: int,
    length_base: float,
    curl_amount: float,
    is_upper: bool,
    cfg: dict,
    up_vec: np.ndarray,
    seed: int,
    unit_scale: float = 1.0,
):
    """Generate one eyelid row (upper or lower) of realistic multi-tier, clumped eyelashes."""
    rng = np.random.default_rng(int(seed))
    n_guides = max(8, min(int(count), 600))
    children_per_guide = max(1, min(int(cfg.get("childrenCount", 2)), 6))
    total_strands = n_guides * children_per_guide
    clump = float(np.clip(cfg.get("clump", 0.55), 0.0, 1.0))
    tilt_noise = float(np.clip(cfg.get("tiltNoise", 0.22), 0.0, 1.0))
    length_peak = float(np.clip(cfg.get("lengthPeak", 0.66), 0.2, 0.85))
    length_var = float(np.clip(cfg.get("lengthVariation", 0.55), 0.0, 1.0))
    base_clumps = max(3, min(40, int(cfg.get("clumpCount", 14))))
    length_base = max(1e-5, float(length_base)) * unit_scale
    hair_w_scale = max(0.05, float(cfg.get("widthScale", 1.0)))
    root_radius = max(1e-6, float(cfg.get("rootRadius", 0.0001))) * unit_scale * hair_w_scale
    tip_radius = max(1e-6, float(cfg.get("tipRadius", 0.000016))) * unit_scale * hair_w_scale

    local_mesh = _crop_mesh_to_bbox(mesh_data, ctrl_pts, pad=max(length_base * 4.0, 0.03 * unit_scale))
    dense_p, dense_ws = _catmull_rom_sample(ctrl_pts, ctrl_widths, n_samples=256)

    # Irregular stratified follicle placement along eyelid spline with mild inner-corner sparsity
    t_s = np.clip((np.arange(total_strands) + rng.uniform(0.08, 0.92, total_strands)) / total_strands, 0.0, 1.0)
    t_s = np.sort(np.power(t_s, 0.92))
    u_dense = t_s * (len(dense_p) - 1)
    i0 = np.floor(u_dense).astype(np.int32)
    i1 = np.minimum(len(dense_p) - 1, i0 + 1)
    frac = (u_dense - i0)[:, None]
    base_pts = dense_p[i0] * (1.0 - frac) + dense_p[i1] * frac
    base_ws = dense_ws[i0] * (1.0 - frac[:, 0]) + dense_ws[i1] * frac[:, 0]

    tan_dense = np.zeros_like(dense_p)
    tan_dense[0] = dense_p[1] - dense_p[0]
    tan_dense[-1] = dense_p[-1] - dense_p[-2]
    if len(dense_p) > 2:
        tan_dense[1:-1] = dense_p[2:] - dense_p[:-2]
    tan_s = tan_dense[i0] * (1.0 - frac) + tan_dense[i1] * frac

    _, nrm_base, _, _ = project_points_to_mesh(local_mesh, base_pts, k_candidates=10)
    tan_s = tan_s - np.einsum("ij,ij->i", tan_s, nrm_base)[:, None] * nrm_base
    tan_s /= np.maximum(np.linalg.norm(tan_s, axis=1, keepdims=True), 1e-12)

    curl_dir_base = up_vec if is_upper else -up_vec
    curl_axis_base = np.broadcast_to(curl_dir_base[None, :], (total_strands, 3)).copy()
    curl_axis_base = curl_axis_base - np.einsum("ij,ij->i", curl_axis_base, nrm_base)[:, None] * nrm_base
    curl_axis_base /= np.maximum(np.linalg.norm(curl_axis_base, axis=1, keepdims=True), 1e-12)

    # Multi-row staggered lash line (3 rows on upper lid, 2 on lower lid)
    if is_upper:
        row_val = rng.choice([-1.0, 0.0, 1.0], size=total_strands, p=[0.30, 0.42, 0.28]) + rng.normal(0.0, 0.18, total_strands)
        row_band = 0.00042 * unit_scale
    else:
        row_val = rng.choice([-0.5, 0.5], size=total_strands) + rng.normal(0.0, 0.15, total_strands)
        row_band = 0.00024 * unit_scale

    roots = (
        base_pts
        + (row_val * row_band)[:, None] * curl_axis_base
        + rng.normal(0.0, 0.00012 * unit_scale, total_strands)[:, None] * tan_s
    )
    roots, root_n, _, _ = project_points_to_mesh(local_mesh, roots, k_candidates=10)

    root_t = tan_s - np.einsum("ij,ij->i", tan_s, root_n)[:, None] * root_n
    root_t /= np.maximum(np.linalg.norm(root_t, axis=1, keepdims=True), 1e-12)
    root_u = np.broadcast_to(curl_dir_base[None, :], (total_strands, 3)).copy()
    root_u = root_u - np.einsum("ij,ij->i", root_u, root_n)[:, None] * root_n
    root_u /= np.maximum(np.linalg.norm(root_u, axis=1, keepdims=True), 1e-12)

    # Macro-clump / hero-spike structure with irregularly spaced clump centers
    n_clumps = max(3, min(max(3, total_strands // 2), int(round(base_clumps if is_upper else base_clumps * 0.72))))
    clump_t = np.sort(np.clip((np.arange(n_clumps) + rng.uniform(0.18, 0.82, n_clumps)) / n_clumps, 0.02, 0.98))
    clump_id = np.argmin(np.abs(t_s[:, None] - clump_t[None, :]), axis=1)
    prox = np.clip(1.0 - np.abs(t_s - clump_t[clump_id]) / max(0.68 / max(n_clumps, 1), 1e-4), 0.0, 1.0)

    perm = rng.permutation(n_clumps)
    n_hero = max(1, int(round(0.28 * n_clumps)))
    n_mid = min(max(1, int(round(0.44 * n_clumps))), max(0, n_clumps - n_hero))
    n_short = max(0, n_clumps - n_hero - n_mid)
    raw_clump_mult = np.empty(n_clumps, dtype=np.float64)
    raw_clump_mult[perm[:n_hero]] = rng.uniform(1.18, 1.42, size=n_hero)
    if n_mid > 0:
        raw_clump_mult[perm[n_hero : n_hero + n_mid]] = rng.uniform(0.84, 1.08, size=n_mid)
    if n_short > 0:
        raw_clump_mult[perm[n_hero + n_mid :]] = rng.uniform(0.58, 0.82, size=n_short)
    raw_clump_mult = np.where(clump_t < 0.18, raw_clump_mult * 0.5 + 0.95 * 0.5, raw_clump_mult)
    clump_len_mult = 1.0 + (raw_clump_mult - 1.0) * length_var

    clump_curl_mult = 1.0 + rng.uniform(-0.18, 0.20, n_clumps) * (0.4 + 0.6 * length_var)
    clump_lean = rng.normal(0.0, 0.14 * (0.4 + 0.6 * tilt_noise), n_clumps)

    # Asymmetric eyelid length envelope + biological growth-cycle length tiers
    left_env = np.sin(0.5 * math.pi * np.clip(t_s / max(length_peak, 1e-4), 0.0, 1.0)) ** 1.15
    right_env = np.sin(0.5 * math.pi * np.clip((1.0 - t_s) / max(1.0 - length_peak, 1e-4), 0.0, 1.0)) ** 0.75
    inner_floor = 0.20
    outer_floor = 0.44 if is_upper else 0.34
    peak_env = np.where(
        t_s <= length_peak,
        inner_floor + (1.0 - inner_floor) * left_env,
        outer_floor + (1.0 - outer_floor) * right_env,
    )
    len_profile = peak_env * np.maximum(base_ws, 0.2)

    cycle_u = rng.random(total_strands)
    raw_cycle = np.where(
        cycle_u < 0.22,
        rng.uniform(0.36, 0.64, total_strands),
        np.where(cycle_u < 0.78, rng.uniform(0.74, 1.02, total_strands), rng.uniform(1.02, 1.18, total_strands)),
    )
    cycle_mult = 1.0 + (raw_cycle - 1.0) * length_var
    core_taper = 1.0 + ((0.84 + 0.22 * prox) - 1.0) * clump
    strand_len = np.maximum(
        length_base * len_profile * clump_len_mult[clump_id] * cycle_mult * core_taper,
        length_base * 0.12,
    )

    # Natural J/C-curl, outward fan (scaled by flare), row pitch, and crisscrossing strays
    flare = float(np.clip(cfg.get("flare", 1.0), -2.5, 3.0))
    is_stray = rng.random(total_strands) < (0.06 + 0.14 * tilt_noise)
    fan_base = np.interp(t_s, [0.0, 0.25, 0.70, 1.0], [-0.20, 0.0, 0.28, 0.58]) * flare
    fan = (
        fan_base
        + clump_lean[clump_id]
        + rng.normal(0.0, tilt_noise * 0.30, total_strands)
        + np.where(is_stray, rng.normal(0.0, 0.26 * max(tilt_noise, 0.15), total_strands), 0.0)
    )
    pitch = ((-0.06 + 0.10 * row_val) if is_upper else (0.08 + 0.06 * row_val)) + rng.normal(0.0, 0.06, total_strands)
    out_dir = root_n + fan[:, None] * root_t + pitch[:, None] * root_u
    out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-12)

    strand_curl = np.maximum(
        0.0,
        curl_amount * clump_curl_mult[clump_id] * rng.uniform(0.86, 1.16, total_strands) * (1.0 - 0.10 * row_val),
    )
    tip_splay = rng.normal(0.0, 0.05 * (0.3 + 0.7 * tilt_noise), total_strands)

    n_cvs = 8
    s_vals = np.linspace(0.0, 1.0, n_cvs)
    cvs = np.zeros((total_strands, n_cvs, 3), dtype=np.float64)
    cvs[:, 0, :] = roots
    for ci in range(1, n_cvs):
        s = s_vals[ci]
        sweep_out = s * (1.0 - 0.42 * np.minimum(strand_curl, 1.4) * (s ** 1.35))
        sweep_curl = (s ** 1.95) * strand_curl * 0.92
        cvs[:, ci, :] = (
            roots
            + (sweep_out * strand_len)[:, None] * out_dir
            + (sweep_curl * strand_len)[:, None] * root_u
            + ((s ** 2.2) * tip_splay * strand_len)[:, None] * root_t
        )

    # Length-preserving A-frame clump convergence toward each clump's hero leader
    if clump > 1e-4:
        for k in range(n_clumps):
            members = np.flatnonzero(clump_id == k)
            if len(members) <= 1:
                continue
            non_stray = members[~is_stray[members]]
            pool = non_stray if len(non_stray) > 0 else members
            leader = int(pool[int(np.argmax(strand_len[pool]))])
            leader_len = max(float(strand_len[leader]), 1e-6)
            leader_cvs = cvs[leader]
            for i in members:
                if i == leader:
                    continue
                if is_stray[i]:
                    pull = clump * 0.12
                elif cycle_u[i] < 0.22:
                    pull = clump * 0.35
                else:
                    pull = clump * (0.45 + 0.50 * prox[i])
                ratio = float(np.clip(strand_len[i] / leader_len, 0.25, 1.0))
                u_match = (s_vals * ratio) * (n_cvs - 1)
                idx_lo = np.floor(u_match).astype(np.int32)
                idx_hi = np.minimum(n_cvs - 1, idx_lo + 1)
                alpha = (u_match - idx_lo)[:, None]
                target_cvs = leader_cvs[idx_lo] * (1.0 - alpha) + leader_cvs[idx_hi] * alpha
                ramp = ((s_vals ** 1.55) * pull)[:, None]
                cvs[i] = cvs[i] * (1.0 - ramp) + target_cvs * ramp

    # Bulb-to-needle width taper & length-correlated thickness
    rel_len = np.clip(strand_len / max(length_base, 1e-6), 0.25, 1.35)
    strand_w_mult = (0.58 + 0.48 * rel_len) * rng.uniform(0.88, 1.12, total_strands) * (1.0 if is_upper else 0.78)
    taper = (1.0 - s_vals) ** 1.65
    r_profile = tip_radius + (root_radius - tip_radius) * taper
    widths = (2.0 * r_profile[None, :] * strand_w_mult[:, None]).astype(np.float32)
    strand_ids = rng.random(total_strands).astype(np.float32)
    return cvs.astype(np.float32), widths, strand_ids


def apply_eyelash(stage, eyelash_cfg: dict | None, node_id: str = "", time_code=None, mesh_stage=None, curves_name: str | None = None) -> dict:
    """Author procedural upper & lower eyelash UsdGeom.BasisCurves into the current edit target."""
    if not isinstance(eyelash_cfg, dict):
        return {"strandCount": 0}

    upper_pts_raw = (eyelash_cfg.get("upperPoints") or []) if eyelash_cfg.get("upperEnabled", True) else []
    lower_pts_raw = (eyelash_cfg.get("lowerPoints") or []) if eyelash_cfg.get("lowerEnabled", True) else []
    if len(upper_pts_raw) < 2 and len(lower_pts_raw) < 2:
        return {"strandCount": 0}

    src_stage = mesh_stage if mesh_stage is not None else stage
    mesh_prim = _resolve_target_mesh(src_stage, str(eyelash_cfg.get("targetPrim") or ""))
    if mesh_prim is None:
        return {"strandCount": 0, "warning": "No target mesh found for Eyelash"}
    mesh_data = _extract_world_mesh(mesh_prim, time_code=time_code)
    if mesh_data is None:
        return {"strandCount": 0}

    def _resolve_pts(raw_list):
        pts, ws = [], []
        for pt in raw_list:
            if not isinstance(pt, dict):
                continue
            tri = pt.get("triIndex")
            bary = pt.get("barycentric")
            res = eval_barycentric(mesh_data, int(tri), bary) if (tri is not None and isinstance(bary, (list, tuple)) and len(bary) >= 2) else None
            if res is not None:
                pos = res[0]
            else:
                wp = pt.get("worldPos") or [0.0, 0.0, 0.0]
                p_proj, _, _, _ = project_points_to_mesh(mesh_data, np.asarray(wp, dtype=np.float64).reshape(1, 3))
                pos = p_proj[0]
            pts.append(pos)
            ws.append(float(pt.get("widthScale", 1.0)))
        return np.asarray(pts, dtype=np.float64), np.asarray(ws, dtype=np.float64)

    up_vec = _detect_up_axis(src_stage)
    unit_scale = _stage_unit_scale(src_stage)
    seed = int(eyelash_cfg.get("seed", 1))
    mirror_enabled = bool(eyelash_cfg.get("mirrorEnabled", True))
    mirror_before = bool(eyelash_cfg.get("mirrorBeforeRandom", True))
    axis = str(eyelash_cfg.get("mirrorAxis", "x")).lower()
    axis_idx = {"x": 0, "y": 1, "z": 2}.get(axis, 0)
    w2l = mesh_data["world_to_local"]
    l2w = mesh_data["local_to_world"]

    all_cvs = []
    all_widths = []
    all_ids = []

    rows = []
    if len(upper_pts_raw) >= 2:
        rows.append((True, upper_pts_raw, int(eyelash_cfg.get("upperCount", 120)), float(eyelash_cfg.get("upperLength", 0.0085)), float(eyelash_cfg.get("upperCurl", 0.65)), seed))
    if len(lower_pts_raw) >= 2:
        rows.append((False, lower_pts_raw, int(eyelash_cfg.get("lowerCount", 75)), float(eyelash_cfg.get("lowerLength", 0.0045)), float(eyelash_cfg.get("lowerCurl", 0.4)), seed + 307))

    for is_upper, raw_pts, cnt, length_val, curl_val, r_seed in rows:
        pts, ws = _resolve_pts(raw_pts)
        if len(pts) < 2:
            continue
        cvs_l, w_l, id_l = _generate_single_lash_row(mesh_data, pts, ws, cnt, length_val, curl_val, is_upper, eyelash_cfg, up_vec, r_seed, unit_scale=unit_scale)
        all_cvs.append(cvs_l)
        all_widths.append(w_l)
        all_ids.append(id_l)
        if mirror_enabled:
            loc = pts @ w2l[:3, :3] + w2l[3, :3]
            loc[:, axis_idx] = -loc[:, axis_idx]
            mir_pts = loc @ l2w[:3, :3] + l2w[3, :3]
            if mirror_before:
                cvs_r, w_r, id_r = _generate_single_lash_row(mesh_data, mir_pts, ws, cnt, length_val, curl_val, is_upper, eyelash_cfg, up_vec, r_seed + 1009, unit_scale=unit_scale)
                all_cvs.append(cvs_r)
                all_widths.append(w_r)
                all_ids.append(id_r)
            else:
                flat = cvs_l.reshape(-1, 3).astype(np.float64)
                floc = flat @ w2l[:3, :3] + w2l[3, :3]
                floc[:, axis_idx] = -floc[:, axis_idx]
                mir = (floc @ l2w[:3, :3] + l2w[3, :3]).reshape(cvs_l.shape).astype(np.float32)
                all_cvs.append(mir)
                all_widths.append(w_l.copy())
                all_ids.append(id_l.copy())

    if not all_cvs:
        return {"strandCount": 0}

    cvs_cat = np.concatenate(all_cvs, axis=0)
    widths_cat = np.concatenate(all_widths, axis=0)
    ids_cat = np.concatenate(all_ids, axis=0)
    n_strands, n_cvs, _ = cvs_cat.shape

    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    scope_name = _sanitize_name(f"Eyelash_{node_id or 'Groom'}")
    scope_path = f"/Scene/{scope_name}"
    UsdGeom.Scope.Define(stage, scope_path)

    cfg_tag = _cfg_hash_tag(eyelash_cfg)
    leaf_name = _sanitize_name(curves_name) if curves_name else f"Curves_{cfg_tag}"
    curves_path = f"{scope_path}/{leaf_name}"
    curves = UsdGeom.BasisCurves.Define(stage, curves_path)
    curves.GetPrim().SetActive(True)
    flat_pts = cvs_cat.reshape(-1, 3)
    parent = curves.GetPrim().GetParent()
    parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(parent) if parent and parent.IsValid() else Gf.Matrix4d(1.0)
    if parent_world != Gf.Matrix4d(1.0):
        import usd_graph as _ug
        _ug.prepend_root_transform(curves.GetPrim(), parent_world.GetInverse(), 'local')
    curves.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
    curves.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
    curves.CreateWrapAttr().Set(UsdGeom.Tokens.pinned)
    curves.CreateCurveVertexCountsAttr().Set(Vt.IntArray([int(n_cvs)] * int(n_strands)))
    curves.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(flat_pts))
    curves.CreateWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths_cat.reshape(-1)))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    p_min = flat_pts.min(axis=0)
    p_max = flat_pts.max(axis=0)
    curves.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(float(p_min[0]), float(p_min[1]), float(p_min[2])), Gf.Vec3f(float(p_max[0]), float(p_max[1]), float(p_max[2]))]))

    col = eyelash_cfg.get("color") or [0.03, 0.025, 0.02]
    c_root = np.asarray(col, dtype=np.float32)
    c_tip = np.clip(c_root * 1.35 + 0.015, 0.0, 1.0).astype(np.float32)
    s_grad = np.linspace(0.0, 1.0, n_cvs, dtype=np.float32) ** 1.4
    var_scale = (1.0 + (ids_cat - 0.5) * 0.24)[:, None, None]
    v_colors = (c_root[None, None, :] * (1.0 - s_grad[None, :, None]) + c_tip[None, None, :] * s_grad[None, :, None]) * var_scale
    v_colors = np.clip(v_colors, 0.0, 1.0).astype(np.float32)
    pv_api = UsdGeom.PrimvarsAPI(curves)
    dc_pv = pv_api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    dc_pv.Set(Vt.Vec3fArray.FromNumpy(v_colors.reshape(-1, 3)))
    mat_path = f"{scope_path}/EyelashMaterial"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(float(col[0]), float(col[1]), float(col[2])))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(np.clip(eyelash_cfg.get("roughness", 0.3), 0.05, 1.0)))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(mat)

    return {"strandCount": int(n_strands), "curvesPath": curves_path, "targetPrim": str(mesh_prim.GetPath())}


def _generate_single_hair_lock(
    ctrl_pts: np.ndarray,
    ctrl_widths: np.ndarray,
    lock_cfg: dict,
    seed: int,
    unit_scale: float = 1.0,
    mesh_data: dict | None = None,
    parting_axis: int | None = None,
    parting_side: float = 1.0,
    parting_normal: np.ndarray | None = None,
    parting_origin: np.ndarray | None = None,
):
    """Generate a tapered, clumped, micro-curled bundle of hair strands along a 3D Catmull-Rom spline."""
    rng = np.random.default_rng(int(seed))
    n_strands = max(4, min(int(lock_cfg.get("strandCount", 80)), 2000))
    n_cvs = 16
    lock_radius = max(1e-5, float(lock_cfg.get("lockRadius", 0.012))) * unit_scale
    tip_taper = float(np.clip(lock_cfg.get("tipTaper", 0.25), 0.02, 1.5))
    clump = float(np.clip(lock_cfg.get("clump", 0.55), 0.0, 1.0))
    curl_amp = max(0.0, float(lock_cfg.get("curlAmplitude", 0.0025))) * unit_scale
    curl_freq = max(0.1, float(lock_cfg.get("curlFrequency", 2.0)))
    root_jitter = float(np.clip(lock_cfg.get("rootJitter", 0.35), 0.0, 1.5))
    braid_enabled = bool(lock_cfg.get("braidEnabled", False))
    braid_twists = max(0.5, float(lock_cfg.get("braidTwists", 6.0)))
    hair_w_scale = max(0.05, float(lock_cfg.get("widthScale", 1.0)))
    root_radius = max(1e-6, float(lock_cfg.get("rootRadius", 0.00022))) * unit_scale * hair_w_scale
    tip_radius = max(1e-6, float(lock_cfg.get("tipRadius", 0.00006))) * unit_scale * hair_w_scale

    center, ws = _catmull_rom_sample(ctrl_pts, ctrl_widths, n_samples=n_cvs)
    local_mesh = None
    surf_n = None
    # Keep root snapped to the scalp and non-root centerline segments hugging just outside the skull
    if mesh_data is not None:
        local_mesh = _crop_mesh_to_bbox(mesh_data, ctrl_pts, pad=max(lock_radius * 6.0, 0.05 * unit_scale))
        surf_p, surf_n, _, _ = project_points_to_mesh(local_mesh, center, k_candidates=12)
        center[0] = surf_p[0]
        signed_d = np.einsum("ij,ij->i", center[1:] - surf_p[1:], surf_n[1:])
        min_clear = 0.0005 * unit_scale
        needs_lift = signed_d < min_clear
        if np.any(needs_lift):
            center[1:] = np.where(needs_lift[:, None], surf_p[1:] + min_clear * surf_n[1:], center[1:])
    s_vals = np.linspace(0.0, 1.0, n_cvs)

    parting_weight = 0.0
    if parting_axis is not None:
        if parting_normal is None:
            parting_normal = np.eye(3)[parting_axis]
        if parting_origin is None:
            parting_origin = np.zeros(3)
        root_width = lock_radius * max(float(ws[0]), 0.15)
        # Root ribbons meet when their spread reaches the mirror plane.
        proximity = np.clip(1.0 - abs(np.dot(center[0] - parting_origin, parting_normal)) / max(root_width, 1e-8), 0.0, 1.0)
        parting_weight = float(proximity * proximity * (3.0 - 2.0 * proximity))
        if parting_weight > 0.0:
            direction = parting_normal * parting_side
            if surf_n is not None:
                direction -= surf_n[0] * np.dot(direction, surf_n[0])
            direction_length = float(np.linalg.norm(direction))
            first_edge = center[1] - center[0]
            first_length = float(np.linalg.norm(first_edge))
            if direction_length > 1e-8 and first_length > 1e-8:
                desired_edge = direction * (first_length / direction_length)
                correction = (desired_edge - first_edge) * parting_weight
                # Match the outgoing root tangent and fade the change with
                # zero derivative into the authored lock.
                blend_end = min(5, n_cvs - 1)
                for ci in range(1, blend_end):
                    u = (ci - 1) / float(blend_end - 1)
                    center[ci] += correction * ci * (1.0 - u) ** 2

    # Orthonormal frame (T, U_across_surface, V_surface_normal) along centerline
    tangents = np.zeros_like(center)
    tangents[0] = center[1] - center[0]
    tangents[-1] = center[-1] - center[-2]
    if n_cvs > 2:
        tangents[1:-1] = center[2:] - center[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    u_axes = np.zeros_like(center)
    v_axes = np.zeros_like(center)
    if surf_n is not None:
        # Align V with outward surface normal and U across the surface
        v_raw = surf_n - np.einsum("ij,ij->i", surf_n, tangents)[:, None] * tangents
        v_len = np.linalg.norm(v_raw, axis=1, keepdims=True)
        v_axes = np.where(v_len > 1e-12, v_raw / np.maximum(v_len, 1e-12), surf_n)
        u_axes = np.cross(v_axes, tangents)
        u_axes /= np.maximum(np.linalg.norm(u_axes, axis=1, keepdims=True), 1e-12)
    else:
        ref = np.array([0.0, 1.0, 0.0]) if abs(tangents[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u0 = np.cross(tangents[0], ref)
        u0 /= max(float(np.linalg.norm(u0)), 1e-12)
        u_axes[0] = u0
        v_axes[0] = np.cross(tangents[0], u0)
        for i in range(1, n_cvs):
            u_prev = u_axes[i - 1]
            u_cur = u_prev - np.dot(u_prev, tangents[i]) * tangents[i]
            u_len = float(np.linalg.norm(u_cur))
            u_axes[i] = u_cur / u_len if u_len > 1e-12 else u_prev
            v_axes[i] = np.cross(tangents[i], u_axes[i])

    # Ribbon offsets: full lock_radius strictly across the surface (U), fixed thin skin-hug layer away from surface (V)
    ox = rng.uniform(-1.0, 1.0, size=n_strands)
    oy_fixed = rng.uniform(0.0, 0.0012 * unit_scale, size=n_strands)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=n_strands)
    # Optional random start jitter along tangent so hairline isn't a straight razor edge
    total_len = float(np.sum(np.linalg.norm(np.diff(center, axis=0), axis=1)))
    root_t_jitter = rng.uniform(-0.5, 0.5, size=n_strands) * (
        root_jitter * min(lock_radius * 1.4, total_len * 0.12)
    )
    braid_group = np.arange(n_strands) % 3 if braid_enabled else None

    # Cross-section width profile along s: tapers toward tip + clump pull
    taper_env = 1.0 - (1.0 - tip_taper) * (s_vals ** 1.3)
    clump_env = 1.0 - clump * 0.75 * (s_vals ** 1.4)
    rad_along = lock_radius * np.maximum(ws, 0.15) * taper_env * clump_env  # (C,)

    cvs = np.zeros((n_strands, n_cvs, 3), dtype=np.float64)
    for ci in range(n_cvs):
        s = s_vals[ci]
        r_c = rad_along[ci]
        if braid_enabled and braid_group is not None:
            # 3-strand Lissajous figure-8 braid: sin(theta) across U, sin(2*theta) over/under in V
            phi_b = braid_group.astype(np.float64) * (2.0 * math.pi / 3.0)
            theta_b = s * braid_twists * 2.0 * math.pi + phi_b
            braid_u = np.sin(theta_b) * (r_c * 0.72)
            braid_v = (np.sin(2.0 * theta_b) * 0.5 + 0.5) * (r_c * 0.42)
            sub_r = r_c * 0.28
            off_u = braid_u + ox * sub_r
            off_v = braid_v + oy_fixed * taper_env[ci]
        else:
            off_u = ox * r_c
            off_v = oy_fixed * taper_env[ci]
        if curl_amp > 1e-7 and ci > 0:
            # Taper curl amplitude with taper_env * clump_env so curl never flares the tip open
            w_amp = curl_amp * (s ** 1.1) * taper_env[ci] * clump_env[ci]
            theta = phase + s * curl_freq * 2.0 * math.pi
            off_u = off_u + w_amp * np.cos(theta)
            off_v = off_v + w_amp * 0.3 * np.abs(np.sin(theta))
        cvs[:, ci, :] = (
            center[ci][None, :]
            + off_u[:, None] * u_axes[ci][None, :]
            + off_v[:, None] * v_axes[ci][None, :]
        )

    if parting_weight > 0.0:
        # Keep the two banks of roots on their own side of the part. Apply
        # the root correction smoothly so it doesn't create an isolated kink.
        root_axis = (cvs[:, 0] - parting_origin) @ parting_normal
        clearance = root_radius
        corrected = parting_side * np.maximum(parting_side * root_axis, clearance)
        shift = (corrected - root_axis) * parting_weight
        envelope = np.maximum(0.0, 1.0 - s_vals / 0.25) ** 2
        cvs += shift[:, None, None] * envelope[None, :, None] * parting_normal

    # Snap every individual strand's root directly onto the scalp surface
    if local_mesh is not None:
        snapped_roots, root_normals, _, _ = project_points_to_mesh(local_mesh, cvs[:, 0, :], k_candidates=12)
        cvs[:, 0, :] = snapped_roots

    if parting_weight > 0.0:
        directions = np.broadcast_to(parting_normal * parting_side, (n_strands, 3)).copy()
        if local_mesh is not None:
            directions -= np.einsum("ij,ij->i", directions, root_normals)[:, None] * root_normals
        direction_lengths = np.linalg.norm(directions, axis=1, keepdims=True)
        first_edges = cvs[:, 1, :] - cvs[:, 0, :]
        first_lengths = np.linalg.norm(first_edges, axis=1, keepdims=True)
        desired = directions * first_lengths / np.maximum(direction_lengths, 1e-12)
        corrections = np.where(direction_lengths > 1e-8, desired - first_edges, 0.0) * parting_weight
        for ci in range(1, 5):
            u = (ci - 1) / 4.0
            cvs[:, ci, :] += corrections * ci * (1.0 - u) ** 2

    # Apply signed start jitter after aligning the parting so individual roots
    # can cross the seam while retaining the bank's outward strand direction.
    strand_tangents = np.zeros_like(cvs)
    strand_tangents[:, 0] = cvs[:, 1] - cvs[:, 0]
    strand_tangents[:, -1] = cvs[:, -1] - cvs[:, -2]
    strand_tangents[:, 1:-1] = cvs[:, 2:] - cvs[:, :-2]
    strand_tangents /= np.maximum(np.linalg.norm(strand_tangents, axis=2, keepdims=True), 1e-12)
    jitter_envelope = np.maximum(0.0, 1.0 - s_vals / 0.35) ** 2
    cvs += root_t_jitter[:, None, None] * jitter_envelope[None, :, None] * strand_tangents

    if local_mesh is not None:
        roots, root_normals, _, _ = project_points_to_mesh(local_mesh, cvs[:, 0], k_candidates=12)
        cvs[:, 0] = roots
    else:
        root_normals = np.broadcast_to(v_axes[0], (n_strands, 3))

    # Rise gently from the anchored root, crest over the next two CVs, and
    # return to the authored lock over the following few points.
    first_lengths = np.linalg.norm(cvs[:, 1] - cvs[:, 0], axis=1)
    lift = np.minimum(first_lengths * 0.25, min(lock_radius * 0.15, 0.002 * unit_scale))
    lift *= 0.8 + 0.2 * (oy_fixed / (0.0012 * unit_scale))
    lift_envelope = np.array([0.0, 0.8, 1.0, 0.6, 0.2], dtype=np.float64)
    cvs[:, :5] += lift[:, None, None] * lift_envelope[None, :, None] * root_normals[:, None, :]
    if local_mesh is not None:
        root_section = cvs[:, 1:5, :].reshape(-1, 3)
        surface, normals, _, _ = project_points_to_mesh(local_mesh, root_section, k_candidates=12)
        clearance = 0.0005 * unit_scale
        height = np.einsum("ij,ij->i", root_section - surface, normals)
        cvs[:, 1:5, :] = (
            root_section + np.maximum(clearance - height, 0.0)[:, None] * normals
        ).reshape(n_strands, 4, 3)

    r_profile = root_radius * (1.0 - s_vals) + tip_radius * s_vals
    widths = np.broadcast_to((2.0 * r_profile).astype(np.float32)[None, :], (n_strands, n_cvs)).copy()
    return cvs.astype(np.float32), widths


_LOCK_GEOM_CACHE: dict[tuple, tuple] = {}
_MAX_LOCK_GEOM_CACHE = 64


def _prepare_hair_lock_inputs(src_stage, hair_locks, time_code):
    import hashlib
    import json

    unit_scale = _stage_unit_scale(src_stage)
    meshes = {}
    prepared = []
    for idx, lock in enumerate(hair_locks):
        if not isinstance(lock, dict) or not lock.get("enabled", True):
            continue
        raw_pts = lock.get("points") or []
        if len(raw_pts) < 2:
            continue
        first_pt = raw_pts[0].get("worldPos") if isinstance(raw_pts[0], dict) else None
        mesh_prim = _resolve_target_mesh(src_stage, str(lock.get("targetPrim") or ""), near_point=first_pt)
        mesh_data = None
        if mesh_prim is not None:
            mesh_path = str(mesh_prim.GetPath())
            if mesh_path not in meshes:
                meshes[mesh_path] = _extract_world_mesh(mesh_prim, time_code=time_code)
            mesh_data = meshes[mesh_path]
        mesh_sig = mesh_data.get("sig") if isinstance(mesh_data, dict) else None
        seed = int(lock.get("seed", idx + 1))
        lock_key_str = json.dumps(
            ["v4", _normalize_cfg_for_hash(lock), seed, round(float(unit_scale), 6), mesh_sig],
            sort_keys=True, default=str,
        )
        lock_digest = hashlib.sha256(lock_key_str.encode("utf-8")).hexdigest()[:24]
        prepared.append((idx, lock, raw_pts, mesh_data, seed, lock_digest))
    return unit_scale, prepared


def apply_cached_hair_locks(stage, hair_locks, node_id, time_code, keepalive):
    """Reuse the generated USD groom independently of mutable brush sessions."""
    import time
    import prim_item_cache
    from pxr import Sdf, Usd, UsdGeom

    if keepalive is None:
        apply_hair_locks(stage, hair_locks, node_id=node_id, time_code=time_code)
        return
    started = time.perf_counter()
    prepared = _prepare_hair_lock_inputs(stage, hair_locks, time_code)
    scope_name = _sanitize_name(f"HairLocks_{node_id or 'Groom'}")
    scope_path = f"/Scene/{scope_name}"
    parent = stage.GetPrimAtPath("/Scene")
    parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(parent) if parent else None
    key = prim_item_cache.make_item_key(
        "hair_locks", scope_path,
        {"version": 1, "locks": [(idx, digest) for idx, _, _, _, _, digest in prepared[1]],
         "parentWorld": np.asarray(parent_world).tolist() if parent_world is not None else None},
        "evaluated-scalp",
    )
    cached = prim_item_cache.get_cached_layer("hair_locks", key)
    if cached is not None:
        prim_item_cache.attach_cached_layer(stage, cached, keepalive)
        from usd_graph import report_status
        report_status("Reusing cached Hair Lock curves...")
        return
    layer = Sdf.Layer.CreateAnonymous(f"hair_locks_{key[:8]}.usda")
    prim_item_cache.attach_cached_layer(stage, layer, keepalive)
    previous_target = stage.GetEditTarget()
    stage.SetEditTarget(Usd.EditTarget(layer))
    try:
        apply_hair_locks(stage, hair_locks, node_id=node_id, time_code=time_code, _prepared=prepared)
    finally:
        stage.SetEditTarget(previous_target)
    prim_item_cache.put_cached_layer("hair_locks", key, layer, elapsed_s=time.perf_counter() - started)


def apply_hair_locks(stage, hair_locks: list | None, node_id: str = "", mesh_stage=None, curves_name: str | None = None, time_code=None, _prepared=None) -> dict:
    """Author procedural spline-based Hair Locks as UsdGeom.BasisCurves."""
    if not isinstance(hair_locks, list) or not hair_locks:
        return {"strandCount": 0}

    src_stage = mesh_stage if mesh_stage is not None else stage
    unit_scale, prepared = _prepared if _prepared is not None else _prepare_hair_lock_inputs(src_stage, hair_locks, time_code)
    all_cvs = []
    all_widths = []
    lock_meta = []
    color_root = [0.08, 0.055, 0.04]
    color_tip = [0.14, 0.1, 0.075]
    roughness = 0.38

    import os as _os, tempfile as _tempfile
    lock_cache_dir = _os.path.join(_tempfile.gettempdir(), "sublayer_hair_lock_cache")
    for idx, lock, raw_pts, mesh_data, seed, lock_digest in prepared:
        mirror_enabled = bool(lock.get("mirrorEnabled", False))
        lock_key = (lock_digest,)
        cached_lock = _LOCK_GEOM_CACHE.get(lock_key)
        if cached_lock is None:
            disk_path = _os.path.join(lock_cache_dir, f"lock_{lock_digest}.npz")
            if _os.path.isfile(disk_path):
                try:
                    with np.load(disk_path) as data:
                        n_parts = int(data["n_parts"][0])
                        parts = tuple((data[f"c{i}"], data[f"w{i}"]) for i in range(n_parts))
                    if len(_LOCK_GEOM_CACHE) >= _MAX_LOCK_GEOM_CACHE:
                        _LOCK_GEOM_CACHE.pop(next(iter(_LOCK_GEOM_CACHE)), None)
                    _LOCK_GEOM_CACHE[lock_key] = parts
                    cached_lock = parts
                except Exception:
                    cached_lock = None
        if cached_lock is not None:
            _LOCK_GEOM_CACHE[lock_key] = _LOCK_GEOM_CACHE.pop(lock_key)
            lock_strands = 0
            for c_arr, w_arr in cached_lock:
                all_cvs.append(c_arr)
                all_widths.append(w_arr)
                lock_strands += int(c_arr.shape[0])
            lock_meta.append((str(lock.get("id") or f"lock_{idx}"), lock_strands))
            color_root = lock.get("colorRoot") or color_root
            color_tip = lock.get("colorTip") or color_tip
            roughness = float(lock.get("roughness", roughness))
            continue
        pts = np.asarray([p.get("worldPos") or [0.0, 0.0, 0.0] for p in raw_pts if isinstance(p, dict)], dtype=np.float64)
        ws = np.asarray([float(p.get("widthScale", 1.0)) for p in raw_pts if isinstance(p, dict)], dtype=np.float64)
        if len(pts) < 2:
            continue
        axis_idx = {"x": 0, "y": 1, "z": 2}.get(str(lock.get("mirrorAxis", "x")).lower(), 0)
        mirror_origin = mesh_data["mirror_local_to_world"][3, :3] if mesh_data is not None else np.zeros(3)
        mirror_normal = mesh_data["mirror_world_to_local"][:3, axis_idx] if mesh_data is not None else np.eye(3)[axis_idx]
        mirror_normal = mirror_normal / max(float(np.linalg.norm(mirror_normal)), 1e-12)
        # The outgoing controls identify the bank when the root is on the seam.
        side_values = (pts - mirror_origin) @ mirror_normal
        side_value = side_values[int(np.argmax(np.abs(side_values)))]
        parting_side = -1.0 if side_value < 0.0 else 1.0
        cvs_l, w_l = _generate_single_hair_lock(
            pts, ws, lock, seed=seed, unit_scale=unit_scale, mesh_data=mesh_data,
            parting_axis=axis_idx if mirror_enabled else None, parting_side=parting_side,
            parting_normal=mirror_normal, parting_origin=mirror_origin,
        )
        lock_parts = [(cvs_l, w_l)]
        all_cvs.append(cvs_l)
        all_widths.append(w_l)
        color_root = lock.get("colorRoot") or color_root
        color_tip = lock.get("colorTip") or color_tip
        roughness = float(lock.get("roughness", roughness))

        if mirror_enabled:
            mir_pts = pts - 2.0 * side_values[:, None] * mirror_normal
            cvs_r, w_r = _generate_single_hair_lock(
                mir_pts, ws, lock, seed=seed + 1009, unit_scale=unit_scale, mesh_data=mesh_data,
                parting_axis=axis_idx, parting_side=-parting_side,
                parting_normal=mirror_normal, parting_origin=mirror_origin,
            )
            lock_parts.append((cvs_r, w_r))
            all_cvs.append(cvs_r)
            all_widths.append(w_r)
        lock_meta.append((str(lock.get("id") or f"lock_{idx}"), sum(int(c_arr.shape[0]) for c_arr, _ in lock_parts)))
        if len(_LOCK_GEOM_CACHE) >= _MAX_LOCK_GEOM_CACHE:
            _LOCK_GEOM_CACHE.pop(next(iter(_LOCK_GEOM_CACHE)), None)
        _LOCK_GEOM_CACHE[lock_key] = tuple(lock_parts)
        try:
            _os.makedirs(lock_cache_dir, exist_ok=True)
            disk_path = _os.path.join(lock_cache_dir, f"lock_{lock_digest}.npz")
            tmp_path = f"{disk_path}.{_os.getpid()}.tmp.npz"
            payload = {"n_parts": np.asarray([len(lock_parts)], dtype=np.int32)}
            for i_p, (c_arr, w_arr) in enumerate(lock_parts):
                payload[f"c{i_p}"] = c_arr
                payload[f"w{i_p}"] = w_arr
            np.savez(tmp_path, **payload)
            _os.replace(tmp_path, disk_path)
        except Exception:
            pass

    if not all_cvs:
        return {"strandCount": 0}

    cvs_cat = np.concatenate(all_cvs, axis=0)
    widths_cat = np.concatenate(all_widths, axis=0)
    n_strands, n_cvs, _ = cvs_cat.shape

    import hashlib, json as _json
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    scope_name = _sanitize_name(f"HairLocks_{node_id or 'Groom'}")
    scope_path = f"/Scene/{scope_name}"
    UsdGeom.Scope.Define(stage, scope_path)

    # The renderer needs a new allocation when curve topology changes.
    # Shape, styling and material edits do not change the generated prim identity.
    cfg_tag = _cfg_hash_tag({"locks": lock_meta, "verticesPerStrand": int(n_cvs)})
    leaf_name = _sanitize_name(curves_name) if curves_name else f"Curves_{cfg_tag}"
    curves_path = f"{scope_path}/{leaf_name}"
    curves = UsdGeom.BasisCurves.Define(stage, curves_path)
    curves.GetPrim().SetActive(True)
    flat_pts = cvs_cat.reshape(-1, 3)
    parent = curves.GetPrim().GetParent()
    parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(parent) if parent and parent.IsValid() else Gf.Matrix4d(1.0)
    if parent_world != Gf.Matrix4d(1.0):
        import usd_graph as _ug
        _ug.prepend_root_transform(curves.GetPrim(), parent_world.GetInverse(), 'local')
    curves.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
    curves.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
    curves.CreateWrapAttr().Set(UsdGeom.Tokens.pinned)
    curves.CreateCurveVertexCountsAttr().Set(Vt.IntArray([int(n_cvs)] * int(n_strands)))
    curves.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(flat_pts))
    curves.CreateWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths_cat.reshape(-1)))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    p_min = flat_pts.min(axis=0)
    p_max = flat_pts.max(axis=0)
    curves.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(float(p_min[0]), float(p_min[1]), float(p_min[2])), Gf.Vec3f(float(p_max[0]), float(p_max[1]), float(p_max[2]))]))
    if lock_meta:
        curves.GetPrim().CreateAttribute("sublayer:hairLockIds", Sdf.ValueTypeNames.StringArray).Set(
            Vt.StringArray([lid for lid, _ in lock_meta])
        )
        curves.GetPrim().CreateAttribute("sublayer:hairLockStrandCounts", Sdf.ValueTypeNames.IntArray).Set(
            Vt.IntArray([cnt for _, cnt in lock_meta])
        )

    mat_path = f"{scope_path}/HairLocksMaterial"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    avg_c = [float(color_root[i]) * 0.6 + float(color_tip[i]) * 0.4 for i in range(3)]
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(avg_c[0], avg_c[1], avg_c[2]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(np.clip(roughness, 0.05, 1.0)))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(mat)

    return {"strandCount": int(n_strands), "curvesPath": curves_path}


def raycast_mesh_points(mesh_data: dict, ray_origins: np.ndarray, ray_dirs: np.ndarray):
    """Möller-Trumbore ray-triangle intersection for (K, 3) rays against triangulated mesh_data.
    Returns list of (hit_world_pos [3], tri_idx, bary_uv [2]) for rays that hit, skipping misses.
    """
    verts = mesh_data["verts"]
    tris = mesh_data["tris"]
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    hits = []
    for ro, rd in zip(ray_origins, ray_dirs):
        rd_n = rd / max(float(np.linalg.norm(rd)), 1e-12)
        h = np.cross(rd_n[None, :], e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-9
        if not np.any(valid):
            continue
        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        s = ro[None, :] - v0
        u = f * np.einsum("ij,ij->i", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)
        if not np.any(valid):
            continue
        q = np.cross(s[valid], e1[valid])
        v = f[valid] * np.einsum("ij,j->i", q, rd_n)
        u_v = u[valid]
        ok = (v >= 0.0) & (u_v + v <= 1.0)
        if not np.any(ok):
            continue
        idx_v = np.nonzero(valid)[0][ok]
        t = f[idx_v] * np.einsum("ij,ij->i", e2[idx_v], q[ok])
        pos_t = t > 1e-5
        if not np.any(pos_t):
            continue
        idx_hit = idx_v[pos_t]
        t_hit = t[pos_t]
        u_hit = u_v[ok][pos_t]
        v_hit = v[ok][pos_t]
        best = int(np.argmin(t_hit))
        tri_i = int(idx_hit[best])
        p_hit = ro + float(t_hit[best]) * rd_n
        b1 = float(u_hit[best])
        b2 = float(v_hit[best])
        b0 = 1.0 - b1 - b2
        hits.append({
            "worldPos": [float(p_hit[0]), float(p_hit[1]), float(p_hit[2])],
            "triIndex": tri_i,
            "barycentric": [b0, b1],
            "widthScale": 1.0,
        })
    return hits
