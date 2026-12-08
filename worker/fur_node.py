"""Procedural & existing-groom Fur node with barycentric surface binding and 3D-to-UV external texture mask painting."""

from __future__ import annotations

import os
import sys
import tempfile
import numpy as np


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


# In-memory live painted UV masks keyed by (node_id, assignment_id):
# {"img": float32 (H, W) in [0, 1], "undo": list[ndarray], "dirty": bool, "source_path": str}
_LIVE_FUR_MASKS: dict[tuple[str, str], dict] = {}
_TEXTURE_LOAD_CACHE: dict[tuple[str, float, int], np.ndarray] = {}
_INLINE_MASK_CACHE: dict[str, np.ndarray] = {}


def reset_fur_mask_cache():
    _LIVE_FUR_MASKS.clear()
    _TEXTURE_LOAD_CACHE.clear()
    _INLINE_MASK_CACHE.clear()


def _encode_inline_mask_png(arr: np.ndarray) -> str:
    """Encode a 2D float32 [0,1] mask as a compact base64 8-bit grayscale PNG for .sublayer JSON persistence."""
    import base64
    import io
    from PIL import Image

    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_inline_mask_png(b64_str: str) -> np.ndarray | None:
    """Decode a base64 grayscale PNG stored on FurTextureAssignment.inlineMaskPng into float32 [0,1]."""
    if not b64_str or not isinstance(b64_str, str):
        return None
    import hashlib
    key = hashlib.md5(b64_str.encode("ascii", errors="ignore")).hexdigest()
    cached = _INLINE_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import base64
        import io
        from PIL import Image

        raw = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(raw)).convert("L")
        arr = (np.asarray(img, dtype=np.float32) / 255.0).copy()
        if len(_INLINE_MASK_CACHE) > 32:
            _INLINE_MASK_CACHE.clear()
        _INLINE_MASK_CACHE[key] = arr
        return arr
    except Exception:
        return None


def _load_image_rgba_float(path: str) -> np.ndarray | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        st = os.stat(path)
        key = (os.path.abspath(path), float(st.st_mtime), int(st.st_size))
        cached = _TEXTURE_LOAD_CACHE.get(key)
        if cached is not None:
            return cached
        from PIL import Image

        with Image.open(path) as im:
            rgba = im.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.float32) / 255.0
        _TEXTURE_LOAD_CACHE[key] = arr
        return arr
    except Exception:
        return None


def _extract_channel(rgba: np.ndarray, channel: str) -> np.ndarray:
    ch = str(channel or "luma").lower()
    if rgba.ndim == 2:
        return rgba
    if ch == "r":
        return rgba[:, :, 0]
    if ch == "g":
        return rgba[:, :, 1]
    if ch == "b":
        return rgba[:, :, 2]
    if ch == "a" and rgba.shape[2] >= 4:
        return rgba[:, :, 3]
    return (0.2126 * rgba[:, :, 0] + 0.7152 * rgba[:, :, 1] + 0.0722 * rgba[:, :, 2]).astype(np.float32)


def _sample_uv_image(img_2d: np.ndarray, uvs: np.ndarray) -> np.ndarray:
    """Bilinearly sample a 2D float32 image (H, W) at USD UVs (u in [0,1], v=0 at bottom -> row H-1)."""
    h, w = img_2d.shape[:2]
    if h == 0 or w == 0 or len(uvs) == 0:
        return np.ones((len(uvs),), dtype=np.float32)
    u = np.mod(uvs[:, 0], 1.0)
    v = np.mod(uvs[:, 1], 1.0)
    fx = u * (w - 1)
    fy = (1.0 - v) * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)
    v00 = img_2d[y0, x0]
    v10 = img_2d[y0, x1]
    v01 = img_2d[y1, x0]
    v11 = img_2d[y1, x1]
    return (
        v00 * (1.0 - tx) * (1.0 - ty)
        + v10 * tx * (1.0 - ty)
        + v01 * (1.0 - tx) * ty
        + v11 * tx * ty
    ).astype(np.float32)


def _read_mesh_tri_uvs(mesh_prim, tris: np.ndarray) -> np.ndarray | None:
    """Return per-triangle-corner UVs shaped (num_tris, 3, 2) float32, or None if mesh has no UVs."""
    from pxr import UsdGeom

    pv_api = UsdGeom.PrimvarsAPI(mesh_prim)
    chosen = None
    for name in ("st", "st0", "UVMap", "uv", "map1"):
        pv = pv_api.GetPrimvar(name)
        if pv and pv.HasValue():
            chosen = pv
            break
    if chosen is None:
        for pv in pv_api.GetPrimvars():
            tname = str(pv.GetTypeName())
            if ("texCoord2" in tname or "float2" in tname) and pv.HasValue():
                chosen = pv
                break
    if chosen is None:
        return None

    vals = chosen.ComputeFlattened()
    if not vals:
        pv_ts = chosen.GetTimeSamples()
        if pv_ts:
            from pxr import Usd
            vals = chosen.ComputeFlattened(Usd.TimeCode(pv_ts[0]))
    if not vals:
        return None
    uv_np = np.asarray(vals, dtype=np.float32)
    if uv_np.ndim != 2 or uv_np.shape[1] < 2:
        return None
    uv_np = uv_np[:, :2]

    interp = chosen.GetInterpolation()
    mesh = UsdGeom.Mesh(mesh_prim)
    fvc_attr = mesh.GetFaceVertexCountsAttr()
    fvc_raw = fvc_attr.Get() if fvc_attr else None
    if not fvc_raw and fvc_attr:
        fvc_ts = fvc_attr.GetTimeSamples()
        if fvc_ts:
            from pxr import Usd
            fvc_raw = fvc_attr.Get(Usd.TimeCode(fvc_ts[0]))
    fvc = np.asarray(fvc_raw or [], dtype=np.int32)
    if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        if int(tris.max()) < len(uv_np):
            return uv_np[tris]
        return None
    if interp == UsdGeom.Tokens.faceVarying:
        tri_uvs = []
        offset = 0
        for c in fvc:
            if c >= 3:
                for k in range(1, c - 1):
                    tri_uvs.append([offset, offset + k, offset + k + 1])
            offset += int(c)
        if not tri_uvs:
            return None
        tri_fv = np.asarray(tri_uvs, dtype=np.int32)
        if len(tri_fv) == len(tris) and int(tri_fv.max()) < len(uv_np):
            return uv_np[tri_fv]
        return None
    if interp == UsdGeom.Tokens.uniform:
        tri_faces = []
        for fi, c in enumerate(fvc):
            if c >= 3:
                for _ in range(c - 2):
                    tri_faces.append(fi)
        if len(tri_faces) == len(tris) and max(tri_faces, default=0) < len(uv_np):
            per_tri = uv_np[np.asarray(tri_faces, dtype=np.int32)]
            return np.repeat(per_tri[:, None, :], 3, axis=1)
    return None


def _is_supported_surface_prim(prim) -> bool:
    from pxr import UsdGeom

    return bool(
        prim
        and prim.IsValid()
        and any(
            prim.IsA(t)
            for t in (UsdGeom.Mesh, UsdGeom.Sphere, UsdGeom.Cube, UsdGeom.Cylinder, UsdGeom.Capsule, UsdGeom.Cone)
        )
    )


def _tessellate_procedural_prim(prim, tc, xform_cache):
    """Tessellate a USD Sphere/Cube/Cylinder/Capsule/Cone into (verts_world float64, tris int32, tri_uvs float32)."""
    from pxr import UsdGeom

    xform_cache.SetTime(tc)
    l2w = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)

    if prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get(tc) or 1.0)
        n_lat, n_lon = 24, 36
        pts = []
        uvs = []
        for i in range(n_lat + 1):
            v = i / float(n_lat)
            phi = np.pi * v
            for j in range(n_lon + 1):
                u = j / float(n_lon)
                theta = 2.0 * np.pi * u
                pts.append([r * np.sin(phi) * np.cos(theta), r * np.cos(phi), r * np.sin(phi) * np.sin(theta)])
                uvs.append([u, 1.0 - v])
        pts_np = np.asarray(pts, dtype=np.float64)
        uvs_np = np.asarray(uvs, dtype=np.float32)
        tris = []
        stride = n_lon + 1
        for i in range(n_lat):
            for j in range(n_lon):
                a = i * stride + j
                b = a + 1
                c = a + stride + 1
                d = a + stride
                tris.append([a, b, c])
                tris.append([a, c, d])
        tris_np = np.asarray(tris, dtype=np.int32)
        verts_w = pts_np @ l2w[:3, :3] + l2w[3, :3]
        return verts_w, tris_np, uvs_np[tris_np]

    if prim.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get(tc) or 2.0) * 0.5
        faces = [
            ([[-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]]),
            ([[s, -s, -s], [-s, -s, -s], [-s, s, -s], [s, s, -s]]),
            ([[s, -s, s], [s, -s, -s], [s, s, -s], [s, s, s]]),
            ([[-s, -s, -s], [-s, -s, s], [-s, s, s], [-s, s, -s]]),
            ([[-s, s, s], [s, s, s], [s, s, -s], [-s, s, -s]]),
            ([[-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s]]),
        ]
        pts, uvs, tris = [], [], []
        for f in faces:
            base = len(pts)
            pts.extend(f)
            uvs.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
            tris.append([base, base + 1, base + 2])
            tris.append([base, base + 2, base + 3])
        pts_np = np.asarray(pts, dtype=np.float64)
        uvs_np = np.asarray(uvs, dtype=np.float32)
        tris_np = np.asarray(tris, dtype=np.int32)
        verts_w = pts_np @ l2w[:3, :3] + l2w[3, :3]
        return verts_w, tris_np, uvs_np[tris_np]

    # Cylinder / Capsule / Cone fallback: tessellate cylinder of matching radius & height
    r = float(prim.GetAttribute("radius").Get(tc) or 1.0) if prim.HasAttribute("radius") else 1.0
    h = float(prim.GetAttribute("height").Get(tc) or 2.0) if prim.HasAttribute("height") else 2.0
    n_lon = 32
    pts, uvs, tris = [], [], []
    for i, y in enumerate((-0.5 * h, 0.5 * h)):
        for j in range(n_lon + 1):
            u = j / float(n_lon)
            th = 2.0 * np.pi * u
            pts.append([r * np.cos(th), y, r * np.sin(th)])
            uvs.append([u, float(i)])
    stride = n_lon + 1
    for j in range(n_lon):
        a = j
        b = j + 1
        c = stride + j + 1
        d = stride + j
        tris.append([a, b, c])
        tris.append([a, c, d])
    pts_np = np.asarray(pts, dtype=np.float64)
    uvs_np = np.asarray(uvs, dtype=np.float32)
    tris_np = np.asarray(tris, dtype=np.int32)
    verts_w = pts_np @ l2w[:3, :3] + l2w[3, :3]
    return verts_w, tris_np, uvs_np[tris_np]


def _resolve_mesh_prim(stage, surface_path: str):
    import usd_graph

    surface_path = str(surface_path or "").strip()
    if not surface_path:
        return None
    p = stage.GetPrimAtPath(surface_path)
    if _is_supported_surface_prim(p):
        return p
    found = usd_graph._find_head_mesh_prim(stage, surface_path)
    if _is_supported_surface_prim(found):
        return found
    # Also match suffix against procedural primitives (Sphere/Cube/etc.)
    low = surface_path.lower()
    for cand in stage.Traverse():
        if _is_supported_surface_prim(cand) and str(cand.GetPath()).lower().endswith(low):
            return cand
    return None


def _get_skin_entry_for_mesh(stage, mesh_prim):
    from pxr import Usd, UsdSkel

    skel_cache = UsdSkel.Cache()
    for p in stage.Traverse():
        if p.IsA(UsdSkel.Root):
            skel_cache.Populate(UsdSkel.Root(p), Usd.TraverseInstanceProxies())
    try:
        binding = UsdSkel.BindingAPI(mesh_prim)
        skel_targets = binding.GetSkeletonRel().GetTargets()
        if skel_targets:
            skel_prim = stage.GetPrimAtPath(skel_targets[0])
            if skel_prim and skel_prim.IsValid() and skel_prim.IsA(UsdSkel.Skeleton):
                sq_skin = UsdSkel.SkinningQuery(mesh_prim)
                sq = skel_cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
                bs_query = None
                try:
                    if binding.GetBlendShapeTargetsRel().GetTargets():
                        bs_query = UsdSkel.BlendShapeQuery(binding)
                except Exception:
                    bs_query = None
                if sq_skin.IsValid() and sq and sq.IsValid():
                    return (sq_skin, sq, bs_query)
    except Exception:
        return None
    return None


def _collect_mesh_timecodes(stage, mesh_prim, skin_entry):
    from pxr import Usd, UsdGeom

    tc_set = set()
    for s in (UsdGeom.Mesh(mesh_prim).GetPointsAttr().GetTimeSamples() or []):
        tc_set.add(float(s))
    if skin_entry is not None:
        try:
            anim_q = skin_entry[1].GetAnimQuery()
            if anim_q:
                for s in (anim_q.GetJointTransformTimeSamples() or []):
                    tc_set.add(float(s))
                for s in (anim_q.GetBlendShapeWeightTimeSamples() or []):
                    tc_set.add(float(s))
        except Exception:
            pass
    if not tc_set and stage.HasAuthoredTimeCodeRange():
        sf = int(round(float(stage.GetStartTimeCode())))
        ef = int(round(float(stage.GetEndTimeCode())))
        if ef >= sf and (ef - sf) <= 2000:
            for f in range(sf, ef + 1):
                tc_set.add(float(f))
    return [Usd.TimeCode(t) for t in sorted(tc_set)]


def _eval_parameter_masks(
    node_id: str,
    groom_id: str,
    assignments: list[dict],
    dep_paths: dict[str, str],
    root_uvs: np.ndarray | None,
    n_roots: int,
) -> dict[str, np.ndarray]:
    """Evaluate per-root float32 multipliers for each parameter driven by textureAssignments."""
    out: dict[str, np.ndarray] = {}
    if not assignments or n_roots == 0:
        return out
    for a in assignments:
        if not isinstance(a, dict) or not a.get("enabled", True):
            continue
        target_gid = str(a.get("groomId") or "").strip()
        if target_gid and target_gid != groom_id:
            continue
        param = str(a.get("parameter") or "density").strip().lower()
        aid = str(a.get("id") or "")
        dep_id = str(a.get("textureDependencyId") or "").strip()
        tex_path = dep_paths.get(dep_id, "") if dep_id else ""
        live = _LIVE_FUR_MASKS.get((node_id, aid))
        if live is not None and tex_path and live.get("source_path") != tex_path:
            _LIVE_FUR_MASKS.pop((node_id, aid), None)
            live = None
        img_2d = None
        if live is not None and live.get("img") is not None:
            img_2d = live["img"]
        else:
            inline_b64 = str(a.get("inlineMaskPng") or "").strip()
            if inline_b64:
                img_2d = _decode_inline_mask_png(inline_b64)
        if img_2d is None:
            if tex_path:
                rgba = _load_image_rgba_float(tex_path)
                if rgba is not None:
                    img_2d = _extract_channel(rgba, str(a.get("channel") or "luma"))
        if img_2d is None:
            continue
        if root_uvs is not None and len(root_uvs) == n_roots:
            vals = _sample_uv_image(img_2d, root_uvs)
        else:
            vals = np.full((n_roots,), float(np.mean(img_2d)), dtype=np.float32)
        if bool(a.get("invert", False)):
            vals = 1.0 - vals
        strength = float(a.get("strength", 1.0))
        vals = np.clip(vals * strength, 0.0, 4.0).astype(np.float32)
        if param in out:
            out[param] = out[param] * vals
        else:
            out[param] = vals
    return out


def _ensure_fur_material(stage):
    from pxr import Gf, Sdf, UsdShade

    mat_path = "/Scene/_OrchFlowFurMat"
    existing = stage.GetPrimAtPath(mat_path)
    if existing and existing.IsValid():
        return UsdShade.Material(existing)
    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.16, 0.11, 0.07))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _generate_procedural_fur_curves(
    stage,
    entry: dict,
    mesh_prim,
    verts_rest: np.ndarray,
    tris: np.ndarray,
    tri_uvs: np.ndarray | None,
    node_id: str,
    assignments: list[dict],
    dep_paths: dict[str, str],
    up_axis_vec: np.ndarray,
    bind_tc=None,
    hide: bool = False,
    src_stage=None,
    output_suffix: str = "",
):
    """Generate procedural area-weighted BasisCurves on mesh_prim at rest, driven by texture masks and optional guides."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    import usd_graph

    metric_stage = src_stage if src_stage is not None else stage
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(metric_stage) or 1.0)
    unit_scale = 1.0 / max(meters_per_unit, 1e-6)

    density = max(1, min(2000000, int(entry.get("density", 2000))))
    base_len = max(1e-4, float(entry.get("length", 0.03))) * unit_scale
    len_jitter = max(0.0, min(0.95, float(entry.get("lengthJitter", 0.2))))
    segments = max(2, min(32, int(entry.get("segments", 6))))
    base_width = max(1e-5, float(entry.get("width", 0.0008))) * unit_scale
    taper = max(0.0, min(1.0, float(entry.get("taper", 0.75))))
    root_scale = max(0.05, min(10.0, float(entry.get("rootScale", 1.0))))
    clump_strength = max(0.0, min(1.0, float(entry.get("clumpStrength", 0.35))))
    clump_count = max(1, min(50000, int(entry.get("clumpCount", 64))))
    frizz = max(0.0, min(2.0, float(entry.get("frizz", 0.1))))
    frizz_freq = max(0.1, min(20.0, float(entry.get("frizzFreq", 2.5))))
    bend = max(0.0, min(2.0, float(entry.get("bend", 0.25))))
    seed = int(entry.get("seed", 1)) & 0xFFFFFFFF
    if bind_tc is None:
        bind_tc = Usd.TimeCode.Default()

    v0 = verts_rest[tris[:, 0]]
    v1 = verts_rest[tris[:, 1]]
    v2 = verts_rest[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(np.sum(tri_areas))
    if total_area <= 1e-12:
        return None
    probs = tri_areas / total_area

    tri_normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    if mesh_prim.IsA(UsdGeom.Mesh):
        orient = UsdGeom.Mesh(mesh_prim).GetOrientationAttr().Get()
        if orient == UsdGeom.Tokens.leftHanded:
            tri_normals = -tri_normals
    rng = np.random.default_rng(seed)

    # Oversample slightly when a density mask is present so masked regions stay lush
    has_density_mask = any(
        a.get("enabled", True)
        and str(a.get("parameter", "")).lower() == "density"
        and (not a.get("groomId") or a.get("groomId") == entry.get("id"))
        and (
            (node_id, str(a.get("id") or "")) in _LIVE_FUR_MASKS
            or bool(str(a.get("inlineMaskPng") or "").strip())
            or bool(dep_paths.get(str(a.get("textureDependencyId") or "")))
        )
        for a in (assignments or [])
    )
    n_cand = min(2000000, density * (3 if has_density_mask else 1))
    tri_idx = rng.choice(len(tris), size=n_cand, replace=True, p=probs).astype(np.int32)
    r1 = np.sqrt(rng.random(n_cand, dtype=np.float32))
    r2 = rng.random(n_cand, dtype=np.float32)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2
    bary = np.stack([b0, b1, b2], axis=1).astype(np.float64)

    root_uvs = None
    if tri_uvs is not None:
        uv_sel = tri_uvs[tri_idx]
        root_uvs = (
            bary[:, 0:1] * uv_sel[:, 0, :]
            + bary[:, 1:2] * uv_sel[:, 1, :]
            + bary[:, 2:3] * uv_sel[:, 2, :]
        ).astype(np.float32)

    masks = _eval_parameter_masks(node_id, str(entry.get("id") or ""), assignments, dep_paths, root_uvs, n_cand)
    if "density" in masks:
        dm = np.clip(masks["density"], 0.0, 1.0)
        keep = rng.random(n_cand, dtype=np.float32) < dm
        keep_idx = np.flatnonzero(keep)
        if len(keep_idx) > density:
            keep_idx = keep_idx[:density]
        if len(keep_idx) == 0:
            # Remove stale prim if mask is completely empty
            out_path = str(entry.get("outputPrimPath") or "").strip() or f"/Scene/Fur_{entry.get('id', '0')[:8]}"
            if stage.GetPrimAtPath(out_path).IsValid():
                stage.RemovePrim(out_path)
            return None
        tri_idx = tri_idx[keep_idx]
        bary = bary[keep_idx]
        if root_uvs is not None:
            root_uvs = root_uvs[keep_idx]
        masks = {k: v[keep_idx] for k, v in masks.items()}

    n_strands = len(tri_idx)
    roots = (
        bary[:, 0:1] * verts_rest[tris[tri_idx, 0]]
        + bary[:, 1:2] * verts_rest[tris[tri_idx, 1]]
        + bary[:, 2:3] * verts_rest[tris[tri_idx, 2]]
    ).astype(np.float32)
    nrms = tri_normals[tri_idx].astype(np.float32)

    # Tangent basis per root for frizz/curl
    ref = np.where(np.abs(nrms[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]], dtype=np.float32), np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    t1 = np.cross(ref, nrms)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-6)
    t2 = np.cross(nrms, t1)

    strand_lens = base_len * (1.0 + rng.uniform(-len_jitter, len_jitter, size=n_strands).astype(np.float32))
    if "length" in masks:
        strand_lens = strand_lens * masks["length"]
    strand_lens = np.maximum(strand_lens, 1e-5)

    bend_per = np.full(n_strands, bend, dtype=np.float32)
    if "bend" in masks:
        bend_per = bend_per * masks["bend"]

    frizz_per = np.full(n_strands, frizz, dtype=np.float32)
    if "frizz" in masks:
        frizz_per = frizz_per * masks["frizz"]

    clump_per = np.full(n_strands, clump_strength, dtype=np.float32)
    if "clump" in masks:
        clump_per = np.clip(clump_per * masks["clump"], 0.0, 1.0)

    width_per = np.full(n_strands, base_width, dtype=np.float32)
    if "width" in masks:
        width_per = np.maximum(width_per * masks["width"], 1e-5)

    # Build strand vertices: (n_strands, segments, 3)
    u_t = np.linspace(0.0, 1.0, segments, dtype=np.float32)
    profile = (root_scale * (1.0 - taper * (u_t ** 1.25))).astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_strands).astype(np.float32)
    pts = np.empty((n_strands, segments, 3), dtype=np.float32)
    widths_2d = (width_per[:, None] * profile[None, :]).astype(np.float32)

    out_path = str(entry.get("outputPrimPath") or "").strip()
    if not out_path or not out_path.startswith("/"):
        safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(entry.get("name") or "Fur"))
        out_path = f"/Scene/{safe_name or 'Fur'}"
    if output_suffix:
        out_path = f"{out_path}{output_suffix}"

    # Optional smooth per-strand guide-curve interpolation (normal-aware k=8 IDW)
    guide_query = str(entry.get("guideQuery") or "").strip()
    hide_guides = bool(entry.get("hideGuides", False))
    inherited_mat = None
    used_guides = False
    if guide_query:
        flip_nrm = bool(mesh_prim.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(mesh_prim).GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded)
        g_roots_list, g_dirs_list, g_nrms_list, g_lens_list, g_local_list, g_wprof_list = [], [], [], [], [], []
        xc_g = UsdGeom.XformCache(bind_tc)
        for gp in stage.Traverse():
            if gp.IsInstanceProxy() or not gp.IsA(UsdGeom.BasisCurves):
                continue
            gp_path = str(gp.GetPath())
            if gp_path == out_path or not usd_graph._hair_query_matches(guide_query, gp_path):
                continue
            gbc = UsdGeom.BasisCurves(gp)
            gc = np.asarray(gbc.GetCurveVertexCountsAttr().Get() or [], dtype=np.int32)
            gpt = gbc.GetPointsAttr().Get(bind_tc) or gbc.GetPointsAttr().Get()
            if len(gc) == 0 or not gpt:
                continue
            if inherited_mat is None:
                bound_m = UsdShade.MaterialBindingAPI(gp).ComputeBoundMaterial()[0]
                if bound_m and bound_m.GetPrim().IsValid():
                    inherited_mat = bound_m
            if hide_guides:
                UsdGeom.Imageable(gp).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            g_arr = np.asarray(gpt, dtype=np.float32)
            l2w_g = np.asarray(xc_g.GetLocalToWorldTransform(gp), dtype=np.float32)
            g_w = g_arr @ l2w_g[:3, :3] + l2w_g[3, :3]
            w_raw = gbc.GetWidthsAttr().Get(bind_tc) or gbc.GetWidthsAttr().Get()
            w_arr = np.asarray(w_raw, dtype=np.float32) if w_raw else None
            w_interp = gbc.GetWidthsInterpolation()
            l2w_scale = float(np.cbrt(max(abs(np.linalg.det(l2w_g[:3, :3])), 1e-12)))

            starts_g = np.zeros(len(gc), dtype=np.int32)
            if len(gc) > 1:
                starts_g[1:] = np.cumsum(gc[:-1])
            roots_g = g_w[starts_g]
            g_tri_idx, _ = usd_graph._bind_roots_to_triangles(roots_g.astype(np.float64), verts_rest, tris)
            _, _, _, gt_r, gb_r, gn_r = usd_graph._triangle_frames(verts_rest.astype(np.float32), tris[g_tri_idx])
            if flip_nrm:
                gn_r = -gn_r

            for si in range(len(gc)):
                c_s = int(gc[si])
                if c_s < 2:
                    continue
                v_s = int(starts_g[si])
                s_pts_w = g_w[v_s : v_s + c_s]
                seg_d = np.linalg.norm(s_pts_w[1:] - s_pts_w[:-1], axis=1)
                arc = float(np.sum(seg_d))
                if arc <= 1e-6:
                    continue
                cum_s = np.concatenate(([0.0], np.cumsum(seg_d))) / arc
                res_w = np.stack([np.interp(u_t, cum_s, s_pts_w[:, ax]) for ax in range(3)], axis=1).astype(np.float32)
                root_p = res_w[0]
                chord = res_w[-1] - root_p
                n_s = gn_r[si]
                if float(np.dot(chord, n_s)) < 0.0:
                    n_s = -n_s
                z_s = chord - n_s * float(np.dot(chord, n_s))
                z_len = float(np.linalg.norm(z_s))
                z_s = (z_s / z_len) if z_len > 1e-6 else gb_r[si]
                x_s = np.cross(n_s, z_s)
                x_len = float(np.linalg.norm(x_s))
                x_s = (x_s / x_len) if x_len > 1e-6 else gt_r[si]
                z_s = np.cross(x_s, n_s)
                rel = (res_w - root_p[None, :]) / arc
                loc = np.stack([rel @ x_s, rel @ n_s, rel @ z_s], axis=1).astype(np.float32)

                if w_arr is not None and len(w_arr) > 0:
                    if w_interp == UsdGeom.Tokens.constant or len(w_arr) == 1:
                        wp_s = np.full(segments, float(w_arr[0]) * l2w_scale, dtype=np.float32)
                    elif w_interp == UsdGeom.Tokens.uniform and si < len(w_arr):
                        wp_s = np.full(segments, float(w_arr[si]) * l2w_scale, dtype=np.float32)
                    elif v_s + c_s <= len(w_arr):
                        wp_s = np.interp(u_t, cum_s, w_arr[v_s : v_s + c_s]).astype(np.float32) * l2w_scale
                    else:
                        wp_s = np.full(segments, float(np.median(w_arr)) * l2w_scale, dtype=np.float32)
                else:
                    wp_s = (base_width * profile).astype(np.float32)

                g_roots_list.append(root_p)
                g_dirs_list.append(z_s)
                g_nrms_list.append(n_s)
                g_lens_list.append(arc)
                g_local_list.append(loc)
                g_wprof_list.append(wp_s)

        if g_roots_list:
            g_roots = np.asarray(g_roots_list, dtype=np.float32)
            g_dirs = np.asarray(g_dirs_list, dtype=np.float32)
            g_nrms = np.asarray(g_nrms_list, dtype=np.float32)
            g_lens = np.asarray(g_lens_list, dtype=np.float32)
            g_locals = np.asarray(g_local_list, dtype=np.float32)  # (M, segments, 3)
            g_wprofs = np.asarray(g_wprof_list, dtype=np.float32)  # (M, segments)
            n_g = len(g_roots)
            k_nn = min(8, n_g)
            len_jit_mult = (1.0 + rng.uniform(-len_jitter, len_jitter, size=n_strands)).astype(np.float32)
            if "length" in masks:
                len_jit_mult = len_jit_mult * masks["length"]
            wid_mask = masks["width"] if "width" in masks else None

            SpatialPointGrid = _get_spatial_grid_cls()
            kd_tree = SpatialPointGrid(g_roots)

            chunk = 16384
            for s0 in range(0, n_strands, chunk):
                s1 = min(n_strands, s0 + chunk)
                r_c = roots[s0:s1]
                n_c = nrms[s0:s1]
                d_c, gi_c = kd_tree.query(r_c, k=k_nn, sort_results=True)

                d_ref = np.maximum(d_c[:, 0:1], 1e-4)
                w_d = 1.0 / ((d_c / d_ref) ** 2 + 0.08)
                ndot = np.sum(n_c[:, None, :] * g_nrms[gi_c], axis=2)
                w_n = np.where(ndot > 0.25, ndot * ndot, 0.005).astype(np.float32)
                W = (w_d * w_n).astype(np.float32)
                W /= np.maximum(np.sum(W, axis=1, keepdims=True), 1e-8)

                # Smoothly blended flow tangent, 3D local curve, length, and width profile per strand
                flow_c = np.sum(W[:, :, None] * g_dirs[gi_c], axis=1)
                z_ax = flow_c - n_c * np.sum(flow_c * n_c, axis=1, keepdims=True)
                z_l = np.linalg.norm(z_ax, axis=1, keepdims=True)
                z_ax = np.where(z_l > 1e-5, z_ax / np.maximum(z_l, 1e-5), t1[s0:s1])
                x_ax = np.cross(n_c, z_ax)
                x_ax /= np.maximum(np.linalg.norm(x_ax, axis=1, keepdims=True), 1e-6)
                z_ax = np.cross(x_ax, n_c)

                eff_len = np.maximum(np.sum(W * g_lens[gi_c], axis=1) * len_jit_mult[s0:s1], 1e-5).astype(np.float32)
                strand_lens[s0:s1] = eff_len
                interp_loc = np.sum(W[:, :, None, None] * g_locals[gi_c], axis=1)  # (chunk, segments, 3)
                pts_c = (
                    r_c[:, None, :]
                    + (
                        interp_loc[:, :, 0:1] * x_ax[:, None, :]
                        + interp_loc[:, :, 1:2] * n_c[:, None, :]
                        + interp_loc[:, :, 2:3] * z_ax[:, None, :]
                    )
                    * eff_len[:, None, None]
                )
                if frizz > 1e-5:
                    amp = (eff_len[:, None] * frizz_per[s0:s1, None] * 0.18 * u_t[None, :])[:, :, None]
                    ang = u_t[None, :] * frizz_freq * 2.0 * np.pi + phase[s0:s1, None]
                    frizz_off = (x_ax[:, None, :] * np.cos(ang)[:, :, None] + z_ax[:, None, :] * np.sin(ang)[:, :, None]) * amp
                    frizz_off[:, 0, :] = 0.0
                    pts_c = pts_c + frizz_off
                pts[s0:s1] = pts_c

                w_c = np.sum(W[:, :, None] * g_wprofs[gi_c], axis=1)
                if wid_mask is not None:
                    w_c = w_c * wid_mask[s0:s1, None]
                widths_2d[s0:s1] = np.maximum(w_c, 1e-5)
            used_guides = True

    if not used_guides:
        down = (-up_axis_vec).astype(np.float32)
        # Remove inward normal component from droop so fur lays along the surface rather than diving into it
        down_dot_n = np.sum(down[None, :] * nrms, axis=1, keepdims=True)
        droop_dir = down[None, :] - np.minimum(0.0, down_dot_n) * nrms
        droop_len = np.linalg.norm(droop_dir, axis=1, keepdims=True)
        droop_dir = np.where(droop_len > 1e-5, droop_dir / np.maximum(droop_len, 1e-5), t1)

        for k in range(segments):
            tk = float(u_t[k])
            # Parabolic droop along surface + outward growth along normal
            out_dist = strand_lens * tk * (1.0 - 0.35 * np.minimum(1.0, bend_per) * tk)
            droop_dist = strand_lens * bend_per * (tk * tk) * 0.65
            p = roots + nrms * out_dist[:, None] + droop_dir * droop_dist[:, None]
            if frizz > 1e-5 and k > 0:
                amp = strand_lens * frizz_per * 0.18 * tk
                ang = tk * frizz_freq * 2.0 * np.pi + phase
                p = p + (t1 * np.cos(ang)[:, None] + t2 * np.sin(ang)[:, None]) * amp[:, None]
            pts[:, k, :] = p

    # Clumping toward nearest clump guide strands (distance- and normal-gated so clumping
    # never pulls strands across wide patches or through curved cloth surfaces)
    if clump_strength > 1e-5 and n_strands >= 4:
        k_clumps = min(clump_count, max(1, n_strands // 2))
        guide_indices = rng.choice(n_strands, size=k_clumps, replace=False)
        guide_roots = roots[guide_indices]
        SpatialPointGrid = _get_spatial_grid_cls()
        dists_2d, nearest_2d = SpatialPointGrid(guide_roots).query(roots, k=1, sort_results=False)
        dists = dists_2d[:, 0]
        nearest = nearest_2d[:, 0]
        matched_guides = guide_indices[nearest]
        guide_pts = pts[matched_guides]
        # Gate clump pull by max radius (~0.85 * strand length) and matching surface normal
        max_clump_r = np.maximum(strand_lens * 0.85, 1e-4)
        dist_fall = np.clip(1.0 - dists / max_clump_r, 0.0, 1.0).astype(np.float32)
        nrm_dot = np.sum(nrms * nrms[matched_guides], axis=1)
        nrm_gate = np.where(nrm_dot > 0.35, 1.0, 0.0).astype(np.float32)
        eff_clump = clump_per * dist_fall * nrm_gate
        for k in range(1, segments):
            tk = float(u_t[k])
            w_c = (eff_clump * (tk ** 1.35))[:, None]
            pts[:, k, :] = pts[:, k, :] * (1.0 - w_c) + guide_pts[:, k, :] * w_c

    # Per-vertex tapered widths (or smoothly interpolated guide width profiles)
    widths = np.ascontiguousarray(widths_2d.reshape(-1), dtype=np.float32)
    flat_pts = np.ascontiguousarray(pts.reshape(-1, 3), dtype=np.float32)
    counts = np.full(n_strands, segments, dtype=np.int32)

    if src_stage is None and not stage.GetPrimAtPath("/Scene").IsValid():
        UsdGeom.Xform.Define(stage, "/Scene")
    prim = UsdGeom.BasisCurves.Define(stage, out_path).GetPrim()
    prim.SetActive(True)
    parent = prim.GetParent()
    parent_world = (
        UsdGeom.XformCache().GetLocalToWorldTransform(parent)
        if parent and parent.IsValid() and parent.GetPath() != Sdf.Path.absoluteRootPath
        else Gf.Matrix4d(1.0)
    )
    if parent_world != Gf.Matrix4d(1.0):
        import usd_graph as _ug
        _ug.prepend_root_transform(prim, parent_world.GetInverse(), 'local')
    curves = UsdGeom.BasisCurves(prim)
    curves.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
    curves.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
    curves.CreateWrapAttr().Set(UsdGeom.Tokens.pinned)
    curves.CreateCurveVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts))
    curves.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(flat_pts))
    curves.CreateWidthsAttr().Set(Vt.FloatArray.FromNumpy(widths))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    p_min = flat_pts.min(axis=0)
    p_max = flat_pts.max(axis=0)
    curves.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p_min.tolist()), Gf.Vec3f(*p_max.tolist())]))
    dc = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant)
    dc.Set(Vt.Vec3fArray([Gf.Vec3f(0.16, 0.11, 0.07)]))
    if root_uvs is not None and len(root_uvs) == n_strands:
        pv_api = UsdGeom.PrimvarsAPI(prim)
        uv_vt = Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(root_uvs, dtype=np.float32))
        pv_api.CreatePrimvar("groom_root_uv", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.uniform).Set(uv_vt)
        pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.uniform).Set(uv_vt)
    if inherited_mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(inherited_mat)
    elif not UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(_ensure_fur_material(stage))
    if hide:
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    else:
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
    return prim, tri_idx, bary


def _fur_bake_times(timecodes, vertex_count):
    max_kf = max(2, min(64, int(18_000_000 // max(1, vertex_count))))
    if len(timecodes) <= max_kf:
        return timecodes
    indices = np.unique(np.linspace(0, len(timecodes) - 1, max_kf).round().astype(np.int32))
    return [timecodes[int(i)] for i in indices]


def _bind_curves_prim_to_mesh(
    stage,
    curves_prim,
    mesh_prim,
    verts_rest,
    tris,
    bind_tc,
    timecodes,
    skin_entry,
    prebound: tuple[np.ndarray, np.ndarray] | None = None,
    identity_xform: bool = False,
):
    """Bind a BasisCurves prim to mesh_prim via barycentric triangle frames across all timecodes."""
    from pxr import Usd, UsdGeom, Vt
    import usd_graph

    if not timecodes:
        return
    curves = UsdGeom.BasisCurves(curves_prim)
    counts = curves.GetCurveVertexCountsAttr().Get()
    pts_rest_vt = curves.GetPointsAttr().Get(Usd.TimeCode.Default())
    if not pts_rest_vt:
        pts_rest_vt = curves.GetPointsAttr().Get(bind_tc)
    if not counts or not pts_rest_vt:
        return
    counts_np = np.asarray(counts, dtype=np.int32)
    total_verts = int(np.sum(counts_np))
    pts_rest_local = np.asarray(pts_rest_vt, dtype=np.float32)
    if pts_rest_local.shape[0] < total_verts or len(counts_np) == 0:
        return
    pts_rest_local = pts_rest_local[:total_verts]

    xform_cache = UsdGeom.XformCache(bind_tc)
    usd_graph._clear_curve_reset_xform_stack(curves_prim, xform_cache)
    curves_world = xform_cache.GetLocalToWorldTransform(curves_prim)
    from pxr import Gf
    use_identity = identity_xform and curves_world == Gf.Matrix4d(1.0)
    if use_identity:
        pts_world_rest = pts_rest_local
    else:
        rest_mat = np.asarray(curves_world, dtype=np.float32)
        pts_world_rest = pts_rest_local @ rest_mat[:3, :3] + rest_mat[3, :3]

    if prebound is not None and len(prebound[0]) == len(counts_np):
        tri_idx, bary = prebound[0], prebound[1].astype(np.float32)
    else:
        root_offsets = np.zeros(len(counts_np), dtype=np.int32)
        if len(counts_np) > 1:
            root_offsets[1:] = np.cumsum(counts_np[:-1])
        roots_rest = pts_world_rest[root_offsets].astype(np.float64)
        tri_idx, bary_64 = usd_graph._bind_roots_to_triangles(roots_rest, verts_rest, tris)
        bary = bary_64.astype(np.float32)
    tris_sel = tris[tri_idx]

    v0_r, v1_r, v2_r, t_r, b_r, n_r = usd_graph._triangle_frames(verts_rest.astype(np.float32), tris_sel)
    attach_rest = bary[:, 0:1] * v0_r + bary[:, 1:2] * v1_r + bary[:, 2:3] * v2_r

    uniform_segs = int(counts_np[0]) if len(counts_np) > 0 and bool(np.all(counts_np == counts_np[0])) else 0
    if uniform_segs > 0:
        pts_3d = pts_world_rest.reshape(len(counts_np), uniform_segs, 3)
        rel_rest = pts_3d - attach_rest[:, None, :]
        c_t = np.sum(rel_rest * t_r[:, None, :], axis=-1, keepdims=True)
        c_b = np.sum(rel_rest * b_r[:, None, :], axis=-1, keepdims=True)
        c_n = np.sum(rel_rest * n_r[:, None, :], axis=-1, keepdims=True)
        strand_of_vert = None
    else:
        strand_of_vert = np.repeat(np.arange(len(counts_np), dtype=np.int32), counts_np)
        rel_rest = pts_world_rest - attach_rest[strand_of_vert]
        c_t = np.sum(rel_rest * t_r[strand_of_vert], axis=-1, keepdims=True)
        c_b = np.sum(rel_rest * b_r[strand_of_vert], axis=-1, keepdims=True)
        c_n = np.sum(rel_rest * n_r[strand_of_vert], axis=-1, keepdims=True)

    usd_graph.persist_surface_binding(curves_prim, mesh_prim, tris_sel, bary, c_t, c_b, c_n)
    pts_attr = curves.CreatePointsAttr()
    # Keep interactive preview baking memory-bounded and fast on huge caches/densities
    eval_tcs = _fur_bake_times(timecodes, total_verts)

    for tc in eval_tcs:
        verts_def = usd_graph._evaluate_mesh_world_points(mesh_prim, tc, xform_cache, skin_entry, rest_only=False)
        if verts_def.shape[0] != verts_rest.shape[0]:
            continue
        v0_d, v1_d, v2_d, t_d, b_d, n_d = usd_graph._triangle_frames(verts_def.astype(np.float32), tris_sel)
        attach_def = bary[:, 0:1] * v0_d + bary[:, 1:2] * v1_d + bary[:, 2:3] * v2_d
        if uniform_segs > 0:
            pts_world_def = (
                attach_def[:, None, :]
                + c_t * t_d[:, None, :]
                + c_b * b_d[:, None, :]
                + c_n * n_d[:, None, :]
            ).reshape(-1, 3)
        else:
            pts_world_def = (
                attach_def[strand_of_vert]
                + c_t * t_d[strand_of_vert]
                + c_b * b_d[strand_of_vert]
                + c_n * n_d[strand_of_vert]
            )
        if use_identity:
            pts_local_def = pts_world_def
        else:
            xform_cache.SetTime(tc)
            inv_curves_world = np.asarray(xform_cache.GetLocalToWorldTransform(curves_prim).GetInverse(), dtype=np.float32)
            pts_local_def = pts_world_def @ inv_curves_world[:3, :3] + inv_curves_world[3, :3]
        pts_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts_local_def, dtype=np.float32)), tc)


def apply_fur_bounds(stage, fur_cfg):
    """Author extents for unguided, unmasked mesh Fur with no skeletal binding."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt
    from usd_graph import _evaluate_mesh_world_points

    cfg = fur_cfg if isinstance(fur_cfg, dict) else {}
    if cfg.get("textureAssignments") or cfg.get("_paintingActive"):
        return False
    if any(prim.IsA(UsdSkel.Root) for prim in stage.Traverse()):
        return False

    pending = {}
    for entry in cfg.get("grooms") or []:
        if not isinstance(entry, dict) or not entry.get("enabled", True):
            continue
        if ((entry.get("mode") or "generate").strip().lower() != "generate"
                or entry.get("guideQuery") or entry.get("hideGuides")):
            return False
        surface = _resolve_mesh_prim(stage, entry.get("surfaceMeshPath", ""))
        if surface is None or not surface.IsA(UsdGeom.Mesh):
            return False
        if UsdSkel.BindingAPI(surface).GetInheritedSkeleton():
            return False
        path_text = entry.get("outputPrimPath")
        if not isinstance(path_text, str) or not path_text.startswith("/Scene/"):
            return False
        out_path = Sdf.Path(path_text)
        if (not out_path.IsPrimPath() or out_path.GetParentPath() != Sdf.Path("/Scene")
                or out_path in pending or stage.GetPrimAtPath(out_path)):
            return False

        mesh = UsdGeom.Mesh(surface)
        timecodes = _collect_mesh_timecodes(stage, surface, None)
        has_default = bool(mesh.GetPointsAttr().Get(Usd.TimeCode.Default()))
        bind_time = Usd.TimeCode.Default() if has_default or not timecodes else timecodes[0]
        xforms = UsdGeom.XformCache()
        rest = _evaluate_mesh_world_points(surface, bind_time, xforms, None, rest_only=has_default)
        if rest.size == 0 or not np.isfinite(rest).all():
            return False

        unit_scale = 1.0 / max(UsdGeom.GetStageMetersPerUnit(stage), 1e-6)
        length = max(1e-4, float(entry.get("length", 0.03))) * unit_scale
        length *= 1 + max(0.0, min(0.95, float(entry.get("lengthJitter", 0.2))))
        bend = max(0.0, min(2.0, float(entry.get("bend", 0.25))))
        frizz = max(0.0, min(2.0, float(entry.get("frizz", 0.1))))
        reach = length * (1 + 0.65 * bend + 0.18 * frizz)
        if float(entry.get("clumpStrength", 0.35)) > 1e-5:
            # Clumping blends positions from a guide whose root is within this radius.
            reach += max(0.85 * length, 1e-4)
        width = max(1e-5, float(entry.get("width", 0.0008))) * unit_scale
        padding = reach + width * max(0.05, min(10.0, float(entry.get("rootScale", 1.0))))
        density = max(1, min(2_000_000, int(entry.get("density", 2000))))
        segments = max(2, min(32, int(entry.get("segments", 6))))
        lo, hi = rest.min(axis=0), rest.max(axis=0)
        # A union over the same baked frames also encloses interpolated curve points.
        for time in _fur_bake_times(timecodes, density * segments):
            points = _evaluate_mesh_world_points(surface, time, xforms, None, rest_only=False)
            if points.shape != rest.shape or not np.isfinite(points).all():
                return False
            lo = np.minimum(lo, points.min(axis=0))
            hi = np.maximum(hi, points.max(axis=0))
        # Allow for rounding during strand generation, deformation and extent storage.
        padding += 8 * np.finfo(np.float32).eps * np.maximum(1, np.maximum(abs(lo), abs(hi)))
        low = np.asarray(lo - padding, dtype=np.float32)
        high = np.asarray(hi + padding, dtype=np.float32)
        pending[out_path] = Vt.Vec3fArray([Gf.Vec3f(*low.tolist()), Gf.Vec3f(*high.tolist())])

    for path, extent in pending.items():
        proxy = UsdGeom.BasisCurves.Define(stage, path)
        parent = proxy.GetPrim().GetParent()
        parent_world = (
            UsdGeom.XformCache().GetLocalToWorldTransform(parent)
            if parent and parent.IsValid() and parent.GetPath() != Sdf.Path.absoluteRootPath
            else Gf.Matrix4d(1.0)
        )
        if parent_world != Gf.Matrix4d(1.0):
            rng = Gf.BBox3d(
                Gf.Range3d(Gf.Vec3d(*extent[0]), Gf.Vec3d(*extent[1])),
                parent_world.GetInverse(),
            ).ComputeAlignedRange()
            extent = Vt.Vec3fArray([Gf.Vec3f(*rng.GetMin()), Gf.Vec3f(*rng.GetMax())])
        proxy.CreateExtentAttr().Set(extent)
    return True


def apply_fur(stage, fur_cfg, dep_paths=None, node_id="", painting_active=False, mesh_stage=None, output_suffix=""):
    """Evaluate a Fur node: generate procedural fur and/or bind existing grooms to deforming surface meshes."""
    from pxr import Usd, UsdGeom
    import usd_graph

    cfg = fur_cfg if isinstance(fur_cfg, dict) else {}
    grooms = cfg.get("grooms") or []
    assignments = cfg.get("textureAssignments") or []
    if not grooms:
        return

    src_stage = mesh_stage if mesh_stage is not None else stage
    deps = dep_paths if isinstance(dep_paths, dict) else {}
    hide_fur = bool((painting_active or cfg.get("_paintingActive", False)) and cfg.get("hideFurWhilePainting", False))
    up_tok = UsdGeom.GetStageUpAxis(src_stage)
    up_axis_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32) if up_tok == UsdGeom.Tokens.z else np.array([0.0, 1.0, 0.0], dtype=np.float32)

    xform_cache = UsdGeom.XformCache()
    min_tc = None
    max_tc = None

    for entry in grooms:
        if not isinstance(entry, dict) or not entry.get("enabled", True):
            continue
        mode = str(entry.get("mode") or "generate").strip().lower()
        surface_path = str(entry.get("surfaceMeshPath") or "").strip()
        mesh_prim = _resolve_mesh_prim(src_stage, surface_path) if surface_path else None
        if mesh_prim is None:
            continue

        if mesh_prim.IsA(UsdGeom.Mesh):
            tris = usd_graph._triangulate_mesh_indices(mesh_prim)
            if tris.shape[0] == 0:
                continue
            skin_entry = _get_skin_entry_for_mesh(src_stage, mesh_prim)
            timecodes = _collect_mesh_timecodes(src_stage, mesh_prim, skin_entry)
            has_default_pts = bool(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get(Usd.TimeCode.Default()))
            bind_tc = Usd.TimeCode.Default() if has_default_pts else (timecodes[0] if timecodes else Usd.TimeCode.Default())
            if has_default_pts:
                verts_rest = usd_graph._evaluate_mesh_world_points(mesh_prim, Usd.TimeCode.Default(), xform_cache, skin_entry, rest_only=True)
            else:
                verts_rest = usd_graph._evaluate_mesh_world_points(mesh_prim, bind_tc, xform_cache, skin_entry, rest_only=False)
            if verts_rest.shape[0] == 0:
                continue
            tri_uvs = _read_mesh_tri_uvs(mesh_prim, tris)
        else:
            skin_entry = None
            timecodes = []
            bind_tc = Usd.TimeCode.Default()
            verts_rest, tris, tri_uvs = _tessellate_procedural_prim(mesh_prim, bind_tc, xform_cache)
            if tris.shape[0] == 0 or verts_rest.shape[0] == 0:
                continue

        target_curve_prims = []
        if mode != "existing":
            gen_res = _generate_procedural_fur_curves(
                stage, entry, mesh_prim, verts_rest, tris, tri_uvs,
                node_id, assignments, deps, up_axis_vec, bind_tc=bind_tc, hide=hide_fur,
                src_stage=src_stage, output_suffix=output_suffix,
            )
            if gen_res is not None:
                gen_prim, gen_tri_idx, gen_bary = gen_res
                target_curve_prims.append((gen_prim, (gen_tri_idx, gen_bary), True))
        else:
            query = str(entry.get("groomQuery") or "").strip()
            for p in stage.Traverse():
                if p.IsInstanceProxy() or not p.IsA(UsdGeom.BasisCurves):
                    continue
                if usd_graph._hair_query_matches(query, str(p.GetPath())):
                    if hide_fur:
                        UsdGeom.Imageable(p).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                    target_curve_prims.append((p, None, False))

        if timecodes and target_curve_prims:
            for cp, prebound, is_ident in target_curve_prims:
                _bind_curves_prim_to_mesh(
                    stage, cp, mesh_prim, verts_rest, tris, bind_tc, timecodes, skin_entry,
                    prebound=prebound, identity_xform=is_ident,
                )
            t0, t1 = timecodes[0].GetValue(), timecodes[-1].GetValue()
            min_tc = t0 if min_tc is None else min(min_tc, t0)
            max_tc = t1 if max_tc is None else max(max_tc, t1)

    if min_tc is not None and max_tc is not None:
        if not stage.HasAuthoredTimeCodeRange() or stage.GetStartTimeCode() > min_tc:
            stage.SetStartTimeCode(min_tc)
        if not stage.HasAuthoredTimeCodeRange() or stage.GetEndTimeCode() < max_tc:
            stage.SetEndTimeCode(max_tc)


# ---------------------------------------------------------------------------
# Interactive 3D-to-UV External Texture Mask Painting
# ---------------------------------------------------------------------------

def _get_or_init_live_mask(node_id: str, assignment: dict, dep_paths: dict[str, str]) -> dict:
    aid = str(assignment.get("id") or "")
    key = (node_id, aid)
    dep_id = str(assignment.get("textureDependencyId") or "").strip()
    tex_path = dep_paths.get(dep_id, "") if dep_id else ""
    existing = _LIVE_FUR_MASKS.get(key)
    if existing is not None and (not tex_path or existing.get("source_path") == tex_path):
        return existing
    res = max(128, min(4096, int(assignment.get("resolution", 1024) or 1024)))
    img = None
    inline_b64 = str(assignment.get("inlineMaskPng") or "").strip()
    if inline_b64:
        decoded = _decode_inline_mask_png(inline_b64)
        if decoded is not None:
            img = decoded.copy()
    if img is None and tex_path and os.path.isfile(tex_path):
        rgba = _load_image_rgba_float(tex_path)
        if rgba is not None:
            img = _extract_channel(rgba, str(assignment.get("channel") or "luma")).copy()
    if img is None:
        img = np.zeros((res, res), dtype=np.float32)
    rec = {"img": img, "undo": [], "dirty": False, "source_path": tex_path}
    _LIVE_FUR_MASKS[key] = rec
    return rec


def _raycast_triangles_numpy(ro: np.ndarray, rd: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray):
    """Vectorized Moller-Trumbore ray-triangle intersection returning (best_tri_idx, best_t, hit_pt) or None."""
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(rd[None, :], e2)
    a = np.sum(e1 * h, axis=1)
    valid = np.abs(a) > 1e-8
    if not np.any(valid):
        return None
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = ro[None, :] - v0
    u = f * np.sum(s * h, axis=1)
    q = np.cross(s, e1)
    v = f * np.sum(rd[None, :] * q, axis=1)
    t = f * np.sum(e2 * q, axis=1)
    hit = valid & (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.0 + 1e-5) & (t > 1e-5)
    if not np.any(hit):
        return None
    idxs = np.flatnonzero(hit)
    best_local = int(np.argmin(t[idxs]))
    best_i = int(idxs[best_local])
    best_t = float(t[best_i])
    return best_i, best_t, (ro + rd * best_t).astype(np.float64)


def step_fur_mask_brush(
    stage,
    fur_cfg: dict,
    dep_paths: dict[str, str],
    node_id: str,
    brush: dict,
    cam_basis: dict,
    frame: float = 0.0,
):
    """Paint, erase, smooth, fill, clear, invert, or undo a 2D UV mask directly from a 3D viewport brush."""
    from pxr import Usd, UsdGeom
    import usd_graph

    assignments = fur_cfg.get("textureAssignments") or []
    aid = str(brush.get("assignmentId") or "")
    assignment = next((a for a in assignments if str(a.get("id") or "") == aid), None)
    if assignment is None:
        return {"ok": False, "reason": "assignment not found"}

    rec = _get_or_init_live_mask(node_id, assignment, dep_paths)
    img = rec["img"]
    h, w = img.shape[:2]
    action = str(brush.get("action") or "paint").lower()

    def _push_undo():
        if len(rec["undo"]) >= 12:
            rec["undo"].pop(0)
        rec["undo"].append(img.copy())

    def _preview_url(arr) -> str:
        try:
            import base64, io
            from PIL import Image
            u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            pil = Image.fromarray(u8, mode="L").resize((128, 128), Image.BILINEAR)
            buf = io.BytesIO()
            pil.save(buf, format="PNG", optimize=True)
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return ""

    if action == "preview":
        out_prev = {"ok": True, "changed": False, "dirty": rec["dirty"], "previewDataUrl": _preview_url(rec["img"])}
        if bool(brush.get("forceOverlay")) or bool(brush.get("includeInline")):
            out_prev["inlineMaskPng"] = _encode_inline_mask_png(rec["img"])
        return out_prev
    if action == "undo":
        if rec["undo"]:
            rec["img"] = rec["undo"].pop()
            rec["dirty"] = True
        return {"ok": True, "changed": True, "dirty": rec["dirty"], "previewDataUrl": _preview_url(rec["img"]), "inlineMaskPng": _encode_inline_mask_png(rec["img"])}
    if action == "clear":
        _push_undo()
        img.fill(0.0)
        rec["dirty"] = True
        return {"ok": True, "changed": True, "dirty": True, "previewDataUrl": _preview_url(rec["img"]), "inlineMaskPng": _encode_inline_mask_png(rec["img"])}
    if action == "invert":
        _push_undo()
        rec["img"] = np.clip(1.0 - img, 0.0, 1.0).astype(np.float32)
        rec["dirty"] = True
        return {"ok": True, "changed": True, "dirty": True, "previewDataUrl": _preview_url(rec["img"]), "inlineMaskPng": _encode_inline_mask_png(rec["img"])}
    if action == "fill":
        _push_undo()
        val = float(np.clip(float(brush.get("value", 1.0)), 0.0, 1.0))
        img.fill(val)
        rec["dirty"] = True
        return {"ok": True, "changed": True, "dirty": True, "previewDataUrl": _preview_url(rec["img"]), "inlineMaskPng": _encode_inline_mask_png(rec["img"])}

    # Resolve target surface mesh from the assignment's groomId or first enabled groom
    grooms = fur_cfg.get("grooms") or []
    target_gid = str(assignment.get("groomId") or "").strip()
    groom = next((g for g in grooms if g.get("id") == target_gid), None) if target_gid else None
    if groom is None:
        groom = next((g for g in grooms if g.get("enabled", True) and g.get("surfaceMeshPath")), None)
    if groom is None:
        return {"ok": False, "reason": "no bound surface mesh"}
    mesh_prim = _resolve_mesh_prim(stage, str(groom.get("surfaceMeshPath") or ""))
    if mesh_prim is None:
        return {"ok": False, "reason": "surface mesh not found"}

    xform_cache = UsdGeom.XformCache()
    tc = Usd.TimeCode(float(frame)) if float(frame) > 0 else Usd.TimeCode.Default()
    if mesh_prim.IsA(UsdGeom.Mesh):
        tris = usd_graph._triangulate_mesh_indices(mesh_prim)
        tri_uvs = _read_mesh_tri_uvs(mesh_prim, tris)
        if tris.shape[0] == 0 or tri_uvs is None:
            return {"ok": False, "reason": "surface mesh missing UVs"}
        skin_entry = _get_skin_entry_for_mesh(stage, mesh_prim)
        verts = usd_graph._evaluate_mesh_world_points(mesh_prim, tc, xform_cache, skin_entry, rest_only=False)
        if verts.shape[0] == 0:
            verts = usd_graph._evaluate_mesh_world_points(mesh_prim, Usd.TimeCode.Default(), xform_cache, skin_entry, rest_only=True)
        if verts.shape[0] == 0:
            return {"ok": False, "reason": "empty mesh"}
    else:
        verts, tris, tri_uvs = _tessellate_procedural_prim(mesh_prim, tc, xform_cache)
        if tris.shape[0] == 0 or verts.shape[0] == 0:
            return {"ok": False, "reason": "empty procedural surface"}

    # Build camera ray from (nx, ny)
    eye = np.asarray(cam_basis["origin"], dtype=np.float64)
    fwd = np.asarray(cam_basis["forward"], dtype=np.float64)
    right = np.asarray(cam_basis["right"], dtype=np.float64)
    up = np.asarray(cam_basis["up"], dtype=np.float64)
    nx = float(brush.get("nx", 0.5))
    ny = float(brush.get("ny", 0.5))
    aspect = float(cam_basis.get("aspect", 1.3333))
    if cam_basis.get("orthographic"):
        hh = max(1e-6, float(cam_basis.get("ortho_half_height", 1.0)))
        ro = eye + right * ((nx * 2.0 - 1.0) * hh * aspect) + up * ((1.0 - ny * 2.0) * hh)
        rd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    else:
        tan_hf = float(cam_basis.get("tan_half_fov", 0.4142))
        sx = (nx * 2.0 - 1.0) * tan_hf * aspect
        sy = (1.0 - ny * 2.0) * tan_hf
        ro = eye
        rd = fwd + right * sx + up * sy
        rd = rd / max(float(np.linalg.norm(rd)), 1e-12)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    hit = _raycast_triangles_numpy(ro, rd, v0, v1, v2)
    if hit is None:
        return {"ok": True, "changed": False, "dirty": rec["dirty"]}
    _, _, hit_pt = hit

    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    unit_scale = 1.0 / max(meters_per_unit, 1e-6)
    radius = max(1e-4, float(brush.get("radius", 0.05))) * unit_scale
    strength = max(0.01, min(1.0, float(brush.get("strength", 0.65))))
    falloff = max(0.0, min(1.0, float(brush.get("falloff", 0.5))))
    target_val = 0.0 if action == "erase" else float(np.clip(float(brush.get("value", 1.0)), 0.0, 1.0))

    if bool(brush.get("newStroke")):
        _push_undo()

    # Find triangles within brush sphere(s) (hit_pt and optional X-mirrored hit_pt)
    mirror_x = bool(brush.get("mirrorX", False))
    hit_points = [hit_pt]
    if mirror_x:
        mir_pt = np.array([-hit_pt[0], hit_pt[1], hit_pt[2]], dtype=np.float64)
        hit_points.append(mir_pt)

    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    near_mask = np.zeros(len(tris), dtype=bool)
    for hp in hit_points:
        near_mask |= (
            (tri_max[:, 0] >= hp[0] - radius) & (tri_min[:, 0] <= hp[0] + radius)
            & (tri_max[:, 1] >= hp[1] - radius) & (tri_min[:, 1] <= hp[1] + radius)
            & (tri_max[:, 2] >= hp[2] - radius) & (tri_min[:, 2] <= hp[2] + radius)
        )
    near_tris = np.flatnonzero(near_mask)
    if len(near_tris) == 0:
        return {"ok": True, "changed": False, "dirty": rec["dirty"]}

    changed = False
    r2 = radius * radius
    for ti in near_tris:
        t_uv = tri_uvs[ti]
        uv_tile = np.floor(np.min(t_uv, axis=0))
        uv0 = t_uv[0] - uv_tile
        uv1 = t_uv[1] - uv_tile
        uv2 = t_uv[2] - uv_tile
        # Convert UVs to pixel coordinates
        px0 = np.array([uv0[0] * (w - 1), (1.0 - uv0[1]) * (h - 1)], dtype=np.float64)
        px1 = np.array([uv1[0] * (w - 1), (1.0 - uv1[1]) * (h - 1)], dtype=np.float64)
        px2 = np.array([uv2[0] * (w - 1), (1.0 - uv2[1]) * (h - 1)], dtype=np.float64)
        x_lo = max(0, int(np.floor(min(px0[0], px1[0], px2[0]))) - 1)
        x_hi = min(w - 1, int(np.ceil(max(px0[0], px1[0], px2[0]))) + 1)
        y_lo = max(0, int(np.floor(min(px0[1], px1[1], px2[1]))) - 1)
        y_hi = min(h - 1, int(np.ceil(max(px0[1], px1[1], px2[1]))) + 1)
        if x_hi < x_lo or y_hi < y_lo:
            continue
        denom = (px1[1] - px2[1]) * (px0[0] - px2[0]) + (px2[0] - px1[0]) * (px0[1] - px2[1])
        if abs(denom) < 1e-8:
            continue
        xs = np.arange(x_lo, x_hi + 1, dtype=np.float64)
        ys = np.arange(y_lo, y_hi + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((px1[1] - px2[1]) * (gx - px2[0]) + (px2[0] - px1[0]) * (gy - px2[1])) / denom
        w1 = ((px2[1] - px0[1]) * (gx - px2[0]) + (px0[0] - px2[0]) * (gy - px2[1])) / denom
        w2 = 1.0 - w0 - w1
        # Allow tiny 1-texel seam bleed outside triangle edges
        inside = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
        if not np.any(inside):
            continue
        bw0 = np.clip(w0[inside], 0.0, 1.0)
        bw1 = np.clip(w1[inside], 0.0, 1.0)
        bw2 = np.clip(w2[inside], 0.0, 1.0)
        bsum = np.maximum(bw0 + bw1 + bw2, 1e-8)
        bw0 /= bsum
        bw1 /= bsum
        bw2 /= bsum
        world_p = bw0[:, None] * v0[ti] + bw1[:, None] * v1[ti] + bw2[:, None] * v2[ti]
        d2 = np.sum((world_p - hit_points[0][None, :]) ** 2, axis=1)
        for hp in hit_points[1:]:
            d2 = np.minimum(d2, np.sum((world_p - hp[None, :]) ** 2, axis=1))
        in_rad = d2 <= r2
        if not np.any(in_rad):
            continue
        iy = gy[inside][in_rad].astype(np.int32)
        ix = gx[inside][in_rad].astype(np.int32)
        dist_n = np.sqrt(d2[in_rad]) / radius
        inner = max(0.0, 1.0 - falloff)
        w_fall = np.where(dist_n <= inner, 1.0, np.clip((1.0 - dist_n) / max(falloff, 1e-4), 0.0, 1.0))
        alpha = (w_fall * strength).astype(np.float32)
        cur = img[iy, ix]
        if action == "smooth":
            y_up = np.maximum(0, iy - 1)
            y_dn = np.minimum(h - 1, iy + 1)
            x_lt = np.maximum(0, ix - 1)
            x_rt = np.minimum(w - 1, ix + 1)
            avg = 0.25 * (img[y_up, ix] + img[y_dn, ix] + img[iy, x_lt] + img[iy, x_rt])
            img[iy, ix] = cur + (avg - cur) * alpha
        else:
            img[iy, ix] = np.clip(cur + (target_val - cur) * alpha, 0.0, 1.0)
        changed = True

    if changed:
        rec["dirty"] = True
    return {
        "ok": True,
        "changed": changed,
        "dirty": rec["dirty"],
        "meshPath": str(mesh_prim.GetPath()),
        "previewDataUrl": _preview_url(rec["img"]) if changed else "",
    }


def save_fur_mask_png(node_id: str, assignment_id: str, dest_path: str, resolution: int = 1024) -> dict:
    """Explicitly save the in-memory painted UV mask as an external 8-bit PNG at user-selected dest_path."""
    from PIL import Image

    if not dest_path:
        raise ValueError("Destination path is required to save fur mask texture")
    key = (node_id, assignment_id)
    rec = _LIVE_FUR_MASKS.get(key)
    if rec is not None and rec.get("img") is not None:
        img = rec["img"]
    else:
        res = max(128, min(4096, int(resolution or 1024)))
        img = np.zeros((res, res), dtype=np.float32)

    u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    parent = os.path.dirname(os.path.abspath(dest_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".fur_mask_", suffix=".png", dir=parent or None)
    os.close(fd)
    try:
        Image.fromarray(u8, mode="L").save(tmp_path, format="PNG")
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    if rec is not None:
        rec["dirty"] = False
        rec["source_path"] = dest_path
    _TEXTURE_LOAD_CACHE.clear()
    return {"savedPath": dest_path, "width": int(u8.shape[1]), "height": int(u8.shape[0])}
