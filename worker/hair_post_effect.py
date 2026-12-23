"""Generate renderable strands from the evaluated Hair node guide curves."""

import hashlib
import json
import math


PREFIX = "SublayerHairPost_"
SETTINGS_ATTR = "sublayer:hairPostEffect"
SURFACE_ATTR = "sublayer:hairPostSurface"


def is_generated_path(path):
    return any(part.startswith(PREFIX) for part in str(path).split("/"))


def validate_settings(settings):
    if not isinstance(settings, dict) or settings.get("preset") not in ("dreads", "waves", "curls", "fill"):
        raise ValueError("Unknown Hair guided strands preset")
    for name, minimum, maximum in (("strandsPerGuide", 1, 64), ("guideStep", 1, 1000), ("seed", 0, 4294967295)):
        value = settings.get(name)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"Invalid Hair guided strands {name}")
    for name, minimum, maximum in (("radius", 0.00001, 1.0), ("width", 0.000001, 0.1), ("turns", 0.0, 20.0)):
        value = settings.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"Invalid Hair guided strands {name}")


def _normalize(vectors, np):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def _resample(points, indices, offsets, t, np):
    centers = np.empty((len(indices), len(t), 3), dtype=np.float64)
    for row, index in enumerate(indices):
        guide = points[offsets[index]:offsets[index + 1]]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
        for axis in range(3):
            centers[row, :, axis] = np.interp(t * distance[-1], distance, guide[:, axis])
    return centers


def _frames(centers, np):
    """Transport a perpendicular frame along each resampled polyline."""
    tangent = _normalize(np.gradient(centers, axis=1), np)
    tangent[:, 0] = np.where(np.linalg.norm(tangent[:, 0], axis=1)[:, None] > 0.5,
                             tangent[:, 0], [0., 1., 0.])
    normal = np.empty_like(centers)
    axes = np.eye(3)[np.argmin(np.abs(tangent[:, 0]), axis=1)]
    normal[:, 0] = _normalize(np.cross(tangent[:, 0], axes), np)
    for i in range(1, centers.shape[1]):
        previous = tangent[:, i - 1]
        current = tangent[:, i]
        current = np.where(np.linalg.norm(current, axis=1)[:, None] > 0.5, current, previous)
        tangent[:, i] = current
        # Minimal rotation from the previous tangent to the current tangent.
        cross = np.cross(previous, current)
        dot = np.sum(previous * current, axis=1, keepdims=True)
        old = normal[:, i - 1]
        rotated = old + np.cross(cross, old) + np.cross(cross, np.cross(cross, old)) / np.maximum(1. + dot, 1e-8)
        normal[:, i] = _normalize(rotated - current * np.sum(rotated * current, axis=1, keepdims=True), np)
    return normal, np.cross(tangent, normal)


def _resolve_root_surface_mesh(stage, cfg, guide_prim):
    """Find the target scalp/skin UsdGeom.Mesh prim for surface-conforming child roots."""
    from pxr import UsdGeom

    candidates = []
    if isinstance(cfg, dict):
        sm = str(cfg.get("surfaceMeshPath") or "").strip()
        if sm:
            candidates.append(sm)
        for row in (cfg.get("surfaceBindings") or []):
            if isinstance(row, dict):
                tp = str(row.get("targetMeshPath") or "").strip()
                if tp:
                    candidates.append(tp)
        for lock in (cfg.get("hairLocks") or []):
            if isinstance(lock, dict) and lock.get("enabled", True):
                tp = str(lock.get("targetPrim") or "").strip()
                if tp:
                    candidates.append(tp)
        cq = str(cfg.get("colliderQuery") or "").strip()
        if cq and cq != "__none__":
            candidates.append(cq)

    seen = set()
    for raw in candidates:
        if raw in seen:
            continue
        seen.add(raw)
        if raw.startswith("/"):
            p = stage.GetPrimAtPath(raw)
            if p and p.IsValid() and p.IsActive() and p.IsA(UsdGeom.Mesh):
                return p
    return None


def _project_points_to_surface(points_world, mesh_data, max_dist, np):
    """Project (N, 3) world-space points onto the closest triangles of `mesh_data`.

    Returns (closest_pts (N, 3), face_normals (N, 3), valid_mask (N,)).
    """
    verts, tris, face_normals = mesh_data
    n_pts = len(points_world)
    best_pt = points_world.copy()
    best_n = np.zeros((n_pts, 3), dtype=np.float64)
    valid = np.zeros(n_pts, dtype=bool)
    if n_pts == 0 or len(tris) == 0:
        return best_pt, best_n, valid

    from eyebrow_node import _closest_points_on_triangles

    tri_v0 = verts[tris[:, 0]]
    tri_v1 = verts[tris[:, 1]]
    tri_v2 = verts[tris[:, 2]]
    centroids = (tri_v0 + tri_v1 + tri_v2) * (1.0 / 3.0)

    k = min(16, len(tris))
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(centroids)
        _, knn = tree.query(points_world, k=k)
        if k == 1:
            knn = knn[:, None]
    except Exception:
        diff = points_world[:, None, :] - centroids[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        knn = np.argpartition(d2, k - 1, axis=1)[:, :k]

    best_d2 = np.full(n_pts, np.inf, dtype=np.float64)
    for j in range(k):
        ti = knn[:, j]
        cp, _, _, _, d2 = _closest_points_on_triangles(points_world, tri_v0[ti], tri_v1[ti], tri_v2[ti])
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            best_pt[better] = cp[better]
            best_n[better] = face_normals[ti[better]]

    valid = best_d2 <= (max_dist * max_dist)
    return best_pt, best_n, valid


def _tangent_frame(normals, ref_dirs, np):
    """Build an orthonormal tangent basis (u, v) on the surface plane perpendicular to `normals`."""
    n = _normalize(normals, np)
    proj = ref_dirs - n * np.sum(ref_dirs * n, axis=-1, keepdims=True)
    proj_len = np.linalg.norm(proj, axis=-1, keepdims=True)
    fallback = np.eye(3)[np.argmin(np.abs(n), axis=-1)]
    fallback = fallback - n * np.sum(fallback * n, axis=-1, keepdims=True)
    u = _normalize(np.where(proj_len > 1e-4, proj, fallback), np)
    v = _normalize(np.cross(n, u), np)
    return u, v


def _generate(points, counts, settings, meters_per_unit, matrix, surface_mesh_data=None):
    import numpy as np

    if np.any(counts < 2) or int(counts.sum()) != len(points) or not np.all(np.isfinite(points)):
        raise ValueError("Hair post effect requires valid open guide curves with at least two points each")
    linear = matrix[:3, :3]
    trans = matrix[3, :3]
    # Work in physical scene units so the radius is independent of guide transforms.
    inv = np.linalg.inv(linear)
    points_world = np.asarray(points, dtype=np.float64) @ linear
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    indices = np.arange(0, len(counts), settings["guideStep"])
    strands = settings["strandsPerGuide"]
    turns = settings["turns"] if settings["preset"] != "fill" else 0.
    samples = max(33, min(int(counts.max()), 128), int(math.ceil(turns * 16)) + 1)
    total_curves = len(indices) * strands
    if total_curves * samples > 8_000_000:
        raise ValueError("Hair guided strands exceed 8 million points per groom sample; increase Use every Nth guide or reduce Hairs per guide")
    output = np.empty((total_curves, samples, 3), dtype=np.float32)
    t = np.linspace(0., 1., samples)
    rng = np.random.default_rng(settings["seed"])
    radius = settings["radius"] / meters_per_unit
    preset = settings["preset"]
    # Smooth C1 decay for blending scalp-surface follicle fan into the guide shaft
    u_surf = np.clip(t / 0.24, 0.0, 1.0)
    surf_w = 1.0 - (u_surf * u_surf * (3.0 - 2.0 * u_surf))
    max_snap_dist = max(radius * 8.0, 0.06 / max(meters_per_unit, 1e-6))
    embed_depth = 0.0025 / max(meters_per_unit, 1e-6)
    mesh_center = surface_mesh_data[0].mean(axis=0) if surface_mesh_data is not None else None
    # Limit transient arrays while processing a dense combed groom.
    for first in range(0, len(indices), 128):
        group = indices[first:first + 128]
        centers = _resample(points_world, group, offsets, t, np)
        normal, binormal = _frames(centers, np)
        shape = (len(group), strands, 1)
        phase = (2. * np.pi * (np.arange(strands)[None, :, None] / strands
                              + rng.uniform(-0.12, 0.12, shape))
                 + rng.uniform(0., 2. * np.pi, (len(group), 1, 1)))
        base_r = np.sqrt(rng.uniform(0.06, 1., shape)) * radius
        base_x = base_r * np.cos(phase)
        base_y = base_r * np.sin(phase)
        # Smooth C1 ramp (0 slope at t=0) so strands leave follicles smoothly with no angular elbow
        u_ramp = np.clip(t / 0.24, 0.0, 1.0)
        osc_ramp = u_ramp * u_ramp * (3.0 - 2.0 * u_ramp)
        twist_angle = phase + 2. * np.pi * turns * (t * osc_ramp)
        if preset == "dreads":
            # Real locs fan out from a wide parted scalp section (~2.2x shaft radius),
            # smoothly gather inward into the twisted shaft, and end softly rounded.
            root_gather = 1.0 + 1.2 * (1.0 - osc_ramp)
            tip_taper = np.minimum(1.0, 0.35 + 4.5 * (1.0 - t))
            radial = base_r * root_gather * tip_taper * (1.0 + 0.12 * osc_ramp * np.sin(2.0 * twist_angle + phase))
            x, y = radial * np.cos(twist_angle), radial * np.sin(twist_angle)
        elif preset == "waves":
            x = base_x + (radius * 0.85) * osc_ramp * np.sin(2.0 * np.pi * turns * t + phase * 0.35)
            y = base_y + (radius * 0.22) * osc_ramp * np.sin(phase)
        elif preset == "curls":
            curl_r = base_r * 0.85 * osc_ramp
            x = base_x * (1.0 - 0.35 * osc_ramp) + curl_r * np.cos(twist_angle)
            y = base_y * (1.0 - 0.35 * osc_ramp) + curl_r * np.sin(twist_angle)
        else:
            x = np.broadcast_to(base_x, (*shape[:2], samples))
            y = np.broadcast_to(base_y, (*shape[:2], samples))
        nonzero = (np.linalg.norm(centers[:, -1] - centers[:, 0], axis=1)
                   + np.linalg.norm(np.diff(centers, axis=1), axis=2).sum(axis=1)) > 1e-10
        result = centers[:, None] + nonzero[:, None, None, None] * (
            normal[:, None] * x[..., None] + binormal[:, None] * y[..., None])
        if surface_mesh_data is not None:
            # Spread child follicles on the ACTUAL scalp tangent plane around each guide's
            # closest scalp point (instead of a vertical circle perpendicular to a hanging strand),
            # project each follicle onto the curved mesh, and embed into the skin along -normal.
            guide_roots_w = centers[:, 0, :] + trans
            scalp_c, scalp_n, g_valid = _project_points_to_surface(
                guide_roots_w, surface_mesh_data, max_snap_dist, np
            )
            g_dir = _normalize(centers[:, 1, :] - centers[:, 0, :], np)
            # Orient scalp normal outward away from mesh center (or along guide_dir for flat planes)
            out_ref = scalp_c - mesh_center
            out_ref_len = np.linalg.norm(out_ref, axis=-1, keepdims=True)
            out_ref = np.where(out_ref_len > 1e-4, out_ref, g_dir)
            scalp_n_out = np.where(np.sum(scalp_n * out_ref, axis=-1, keepdims=True) >= 0.0, scalp_n, -scalp_n)
            surf_u, surf_v = _tangent_frame(scalp_n_out, g_dir, np)

            patch_mult = 2.4 if preset == "dreads" else 1.35
            patch_r = base_r * patch_mult  # (G, S, 1)
            follicle_cands = (
                scalp_c[:, None, :]
                + surf_u[:, None, :] * (patch_r * np.cos(phase))
                + surf_v[:, None, :] * (patch_r * np.sin(phase))
            )
            f_pts, f_norms, f_valid = _project_points_to_surface(
                follicle_cands.reshape(-1, 3), surface_mesh_data, max_snap_dist, np
            )
            f_pts = f_pts.reshape(len(group), strands, 3)
            f_norms = f_norms.reshape(len(group), strands, 3)
            f_valid = (f_valid.reshape(len(group), strands) & g_valid[:, None])
            # Orient each follicle normal consistently with its guide's outward scalp normal
            f_out = np.where(
                np.sum(f_norms * scalp_n_out[:, None, :], axis=-1, keepdims=True) >= 0.0,
                f_norms,
                -f_norms,
            )
            embedded_roots = f_pts - f_out * embed_depth
            snap_deltas = np.where(
                f_valid[:, :, None],
                (embedded_roots - trans) - result[:, :, 0, :],
                0.0,
            )[:, :, None, :]
            result = result + nonzero[:, None, None, None] * snap_deltas * surf_w[None, None, :, None]
        output[first * strands:(first + len(group)) * strands] = (result @ inv).reshape(-1, samples, 3)
    return output, samples, indices


_GUIDED_GEN_CACHE = {}
_MAX_GUIDED_GEN_CACHE = 32


def _report_post_fx_status(message: str):
    try:
        from usd_worker import report_status
        report_status(message)
    except Exception:
        pass


def _write_sample(stage, guide, generated, settings, tc, override_points=None, surface_mesh_prim=None):
    import numpy as np
    from pxr import UsdGeom, Vt

    source = UsdGeom.BasisCurves(guide)
    points = source.GetPointsAttr().Get(tc) if override_points is None else override_points
    counts = source.GetCurveVertexCountsAttr().Get(tc)
    if points is None or counts is None or not len(counts):
        return None
    meters = float(UsdGeom.GetStageMetersPerUnit(stage))
    matrix = np.asarray(UsdGeom.XformCache(tc).GetLocalToWorldTransform(guide), dtype=np.float64)
    surface_mesh_data = None
    surface_mesh_sig = None
    if surface_mesh_prim is not None and surface_mesh_prim.IsValid():
        try:
            from eyebrow_node import _extract_world_mesh
            mesh_info = _extract_world_mesh(surface_mesh_prim, time_code=tc)
            if isinstance(mesh_info, dict) and len(mesh_info.get("tris", ())) > 0:
                surface_mesh_data = (
                    mesh_info["verts"],
                    mesh_info["tris"],
                    mesh_info["face_normals"],
                )
                surface_mesh_sig = mesh_info.get("sig")
        except Exception:
            surface_mesh_data = None
            surface_mesh_sig = None
    pts_np = np.ascontiguousarray(points, dtype=np.float32)
    cnts_np = np.ascontiguousarray(counts, dtype=np.int32)
    h = hashlib.blake2b(digest_size=16)
    h.update(pts_np.tobytes())
    h.update(cnts_np.tobytes())
    h.update(np.ascontiguousarray(matrix, dtype=np.float64).tobytes())
    cache_key = (
        h.digest(),
        json.dumps(settings, sort_keys=True),
        round(meters, 8),
        surface_mesh_sig,
    )
    cached = _GUIDED_GEN_CACHE.get(cache_key)
    if cached is not None:
        _GUIDED_GEN_CACHE[cache_key] = _GUIDED_GEN_CACHE.pop(cache_key)
        result, samples, indices = cached
    else:
        try:
            result, samples, indices = _generate(
                pts_np, cnts_np, settings, meters, matrix,
                surface_mesh_data=surface_mesh_data,
            )
        except np.linalg.LinAlgError as error:
            raise ValueError(f"Hair guide {guide.GetPath()} has a singular transform") from error
        if len(_GUIDED_GEN_CACHE) >= _MAX_GUIDED_GEN_CACHE:
            _GUIDED_GEN_CACHE.pop(next(iter(_GUIDED_GEN_CACHE)), None)
        _GUIDED_GEN_CACHE[cache_key] = (result, samples, indices)
    flat = np.ascontiguousarray(result.reshape(-1, 3))
    generated.CreateCurveVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(result), samples, dtype=np.int32)), tc)
    generated.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(flat), tc)
    scale = float(np.linalg.norm(matrix[:3, :3], axis=1).mean())
    width = settings["width"] / (meters * scale)
    generated.CreateWidthsAttr().Set(Vt.FloatArray([width]), tc)
    extent = np.asarray([flat.min(axis=0) - width / 2., flat.max(axis=0) + width / 2.], dtype=np.float32)
    generated.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent), tc)
    # Preserve per-strand color and root UVs, including guide vertex data.
    source_pv = UsdGeom.PrimvarsAPI(guide)
    dest_pv = UsdGeom.PrimvarsAPI(generated.GetPrim())
    for name in ("displayColor", "displayOpacity", "st"):
        pv = source_pv.FindPrimvarWithInheritance(name)
        if not pv:
            continue
        values = pv.ComputeFlattened(tc)
        if values is None:
            continue
        if pv.GetInterpolation() == UsdGeom.Tokens.uniform and len(values) == len(counts):
            selected = indices
        elif pv.GetInterpolation() == UsdGeom.Tokens.vertex and len(values) == len(points):
            selected = np.r_[0, np.cumsum(np.asarray(counts), dtype=np.int64)][indices]
        else:
            continue
        inherited = [values[int(i)] for i in np.repeat(selected, settings["strandsPerGuide"])]
        dest_pv.CreatePrimvar(name, pv.GetTypeName(), UsdGeom.Tokens.uniform).Set(type(values)(inherited), tc)
    return flat


def apply_guided_strands(stage, cfg, query_matcher, node_id, skip_path):
    from pxr import Sdf, Usd, UsdGeom
    from hair_sim import _hair_matches_or_created
    from usd_graph import resolve_hair_lock_query

    settings = cfg.get("postEffect")
    validate_settings(settings)
    query = resolve_hair_lock_query(stage, cfg.get("targetQuery"))
    owner = hashlib.sha256(str(node_id).encode()).hexdigest()[:16]
    guides = [p for p in stage.Traverse() if p.IsA(UsdGeom.BasisCurves)
              and not p.IsInstanceProxy() and not p.IsInstance() and not is_generated_path(p.GetPath())
              and not skip_path(str(p.GetPath()))
              and _hair_matches_or_created(query_matcher, query, str(p.GetPath()), stage, cfg)]
    if guides:
        _report_post_fx_status(f"Generating Hair Post FX ({settings.get('preset', 'strands')})...")
    for guide in guides:
        source = UsdGeom.BasisCurves(guide)
        if source.GetWrapAttr().Get() == UsdGeom.Tokens.periodic:
            continue
        path = guide.GetPath().AppendChild(PREFIX + owner)
        if skip_path(str(path)):
            continue
        existing = stage.GetPrimAtPath(path)
        if existing and not existing.HasAttribute(SETTINGS_ATTR):
            raise ValueError(f"Hair post effect path already exists: {path}")
        points_attr = source.GetPointsAttr()
        counts_attr = source.GetCurveVertexCountsAttr()
        times = sorted(set(points_attr.GetTimeSamples()) | set(counts_attr.GetTimeSamples()))
        samples = [Usd.TimeCode(time) for time in times]
        if points_attr.Get(Usd.TimeCode.Default()) is not None and counts_attr.Get(Usd.TimeCode.Default()) is not None:
            samples.insert(0, Usd.TimeCode.Default())
        if not samples:
            continue
        generated = UsdGeom.BasisCurves.Define(stage, path)
        generated.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
        generated.CreateWrapAttr().Set(UsdGeom.Tokens.nonperiodic)
        generated.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        generated.GetPrim().CreateAttribute(SETTINGS_ATTR, Sdf.ValueTypeNames.String, custom=True).Set(json.dumps(settings, sort_keys=True))
        surf_mesh = _resolve_root_surface_mesh(stage, cfg, guide)
        if surf_mesh is not None:
            generated.GetPrim().CreateAttribute(SURFACE_ATTR, Sdf.ValueTypeNames.String, custom=True).Set(str(surf_mesh.GetPath()))
        for tc in samples:
            _write_sample(stage, guide, generated, settings, tc, surface_mesh_prim=surf_mesh)


def refresh_guided_children(stage, guide, tc, override_points=None):
    """Re-evaluate derived geometry when a surface-bound guide follows a pose."""
    from pxr import UsdGeom

    updates = []
    for child in guide.GetChildren():
        attr = child.GetAttribute(SETTINGS_ATTR)
        if not child.IsA(UsdGeom.BasisCurves) or not attr:
            continue
        settings = json.loads(attr.Get())
        validate_settings(settings)
        surf_attr = child.GetAttribute(SURFACE_ATTR)
        surf_path = str(surf_attr.Get() or "").strip() if surf_attr else ""
        surf_mesh = stage.GetPrimAtPath(surf_path) if surf_path.startswith("/") else None
        if surf_mesh is not None and (not surf_mesh.IsValid() or not surf_mesh.IsA(UsdGeom.Mesh)):
            surf_mesh = None
        points = _write_sample(stage, guide, UsdGeom.BasisCurves(child), settings, tc, override_points, surface_mesh_prim=surf_mesh)
        if points is not None:
            updates.append((str(child.GetPath()), points))
    return updates
