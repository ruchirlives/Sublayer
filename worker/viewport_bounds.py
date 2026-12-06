"""Shared USD viewport geometry bounds and selection framing helpers."""

import math


def transform_gizmo_translation(graph, node_id=None):
    """Resolve the active gizmo in the evaluated graph, including pinned previews."""
    if not isinstance(graph, dict):
        return None, None
    target_id = node_id if node_id is not None else graph.get("targetNodeId")
    if not target_id:
        return None, None
    if isinstance(target_id, str) and target_id.startswith("groom:"):
        parts = target_id.split(":", 2)
        if len(parts) == 3:
            char_node_id, groom_id = parts[1], parts[2]
            for node in graph.get("nodes") or []:
                if isinstance(node, dict) and node.get("id") == char_node_id and node.get("operation") == "character":
                    for hg in (node.get("character") or {}).get("headGrooms") or []:
                        if isinstance(hg, dict) and hg.get("id") == groom_id and hg.get("enabled", True):
                            translation = hg.get("offsetTranslation")
                            if isinstance(translation, list) and len(translation) == 3 and all(
                                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                for v in translation
                            ):
                                return target_id, [float(v) for v in translation]
                            return target_id, [0.0, 0.0, 0.0]
        return None, None
    for node in graph.get("nodes") or []:
        if isinstance(node, dict) and node.get("id") == target_id and node.get("operation") == "transform":
            translation = (node.get("transform") or {}).get("translation")
            if isinstance(translation, list) and len(translation) == 3 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in translation
            ):
                return target_id, [float(v) for v in translation]
            return target_id, [0.0, 0.0, 0.0]
    return None, None

def transform_gizmo_offset(stage, graph, anchor_target, live_transforms, live_grooms, anchor_center, view_conversion=None, frame=0.0):
    """Return `[dx, dy, dz]` offset from `anchor_center` to the active gizmo's pivot, or None."""
    if not anchor_target:
        return None
    if isinstance(anchor_target, str) and anchor_target.startswith("groom:"):
        parts = anchor_target.split(":", 2)
        if len(parts) == 3:
            g_entry = (live_grooms or {}).get((parts[1], parts[2]))
            if g_entry and g_entry.get("head_world_pos"):
                hp = g_entry["head_world_pos"]
                return [
                    float(hp[0] - anchor_center[0]),
                    float(hp[1] - anchor_center[1]),
                    float(hp[2] - anchor_center[2]),
                ]
        return None
    if not stage or not isinstance(graph, dict):
        return None
    node = next(
        (
            n for n in (graph.get("nodes") or [])
            if isinstance(n, dict) and n.get("id") == anchor_target and n.get("operation") == "transform"
        ),
        None,
    )
    if not node:
        return None
    from pxr import Gf, Usd, UsdGeom
    from usd_graph import composed_transform_prim_paths

    attrs = (live_transforms or {}).get(anchor_target) or []
    transform = node.get('transform') or {}
    if 'pivot' in transform:
        pivot = Gf.Vec3d(*transform['pivot']) + Gf.Vec3d(*transform.get('translation', [0, 0, 0]))
        if graph.get('targetNodeId') != anchor_target:
            cache = UsdGeom.XformCache(Usd.TimeCode(float(frame)))
            for attr in attrs:
                prim = attr.GetPrim()
                local_to_world = cache.GetLocalToWorldTransform(prim)
                if abs(local_to_world.GetDeterminant()) <= 1e-12:
                    continue
                for path in composed_transform_prim_paths(graph, anchor_target, prim.GetPath()):
                    composed = stage.GetPrimAtPath(path)
                    if composed:
                        pivot = (local_to_world.GetInverse() * cache.GetLocalToWorldTransform(composed)).Transform(pivot)
                        break
                else:
                    continue
                break
        if view_conversion is not None:
            pivot = view_conversion.Transform(pivot)
        return list(pivot - Gf.Vec3d(*anchor_center))

    targets = node.get("transformTargets") or []
    has_enabled_filter = any(
        isinstance(r, dict) and r.get("enabled", True) and str(r.get("pattern") or "").strip()
        for r in targets
    )
    if not has_enabled_filter:
        return None
    cpaths = []
    for attr in attrs:
        prim = attr.GetPrim() if (attr and attr.IsValid()) else None
        if prim and prim.IsValid():
            for cp in composed_transform_prim_paths(graph, anchor_target, str(prim.GetPath())):
                if cp not in cpaths:
                    cpaths.append(cp)
    if not cpaths:
        return None
    sel_range = compute_selection_bounds(stage, cpaths, Usd.TimeCode(float(frame)))
    if sel_range is None or sel_range.IsEmpty():
        return None
    if view_conversion is not None and view_conversion != Gf.Matrix4d(1):
        sel_range = Gf.BBox3d(sel_range, view_conversion).ComputeAlignedRange()
    mid = sel_range.GetMidpoint()
    return [
        float(mid[0] - anchor_center[0]),
        float(mid[1] - anchor_center[1]),
        float(mid[2] - anchor_center[2]),
    ]


def compute_visible_geometry_bounds(stage, time_code):
    """Compute aligned bounding box for all visible renderable geometry.
    
    Excludes synthetic helper prims under /Render (cameras, render products,
    lights) so framing focuses strictly on actual user assets.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom
    bbox_cache = UsdGeom.BBoxCache(
        time_code,
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    )
    total_range = Gf.Range3d()
    found_geometry = False
    render_path = Sdf.Path("/Render")
    for prim in stage.Traverse():
        if prim.GetPath().HasPrefix(render_path):
            continue
        if prim.IsInstance() or prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.PointInstancer):
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility(time_code) != UsdGeom.Tokens.invisible:
                prim_range = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not prim_range.IsEmpty():
                    total_range.UnionWith(prim_range)
                    found_geometry = True
    if not found_geometry:
        for child in stage.GetPseudoRoot().GetChildren():
            if child.GetName() != "Render":
                r = bbox_cache.ComputeWorldBound(child).ComputeAlignedRange()
                if not r.IsEmpty():
                    total_range.UnionWith(r)
    return total_range

def compute_selection_bounds(stage, selection_paths, time_code):
    """Compute aligned bounding box for the specified selected prim paths."""
    if not selection_paths:
        return None
    from pxr import Gf, Sdf, Usd, UsdGeom
    bbox_cache = UsdGeom.BBoxCache(
        time_code,
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    )
    total_range = Gf.Range3d()
    found = False
    for p in selection_paths:
        if not p:
            continue
        prim = stage.GetPrimAtPath(Sdf.Path(str(p)))
        if prim:
            r = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not r.IsEmpty():
                total_range.UnionWith(r)
                found = True
    return total_range if found else None


def apply_viewport_visibility(stage, isolated_path_str, hidden_paths=None):
    """Apply viewport-only isolation and hidden-prim visibility on the session layer."""
    from pxr import Sdf, Usd, UsdGeom

    isolate_prim_in_stage(stage, isolated_path_str)
    if not hidden_paths:
        return
    session = stage.GetSessionLayer()
    with Usd.EditContext(stage, session):
        for raw_path in hidden_paths:
            try:
                path = Sdf.Path(str(raw_path))
            except Exception:
                continue
            if not path.IsPrimPath():
                continue
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            if prim.IsInstanceProxy():
                parent = path.GetParentPath()
                while parent != Sdf.Path.absoluteRootPath:
                    parent_prim = stage.GetPrimAtPath(parent)
                    if parent_prim and not parent_prim.IsInstanceProxy():
                        prim = parent_prim
                        break
                    parent = parent.GetParentPath()
            if prim and prim.IsValid() and not prim.IsInstanceProxy() and prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)


def isolate_prim_in_stage(stage, isolated_path_str):
    """Isolate the given prim path in the stage, keeping it, its descendants,
    all lights, and /Render visible, while setting other sibling branches to invisible.
    Authors on the session layer so underlying stage opinions and external files are preserved.
    If isolated_path_str is None or empty, clears the session layer.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdLux

    session = stage.GetSessionLayer()

    def _clear_vis(prim_spec):
        if 'visibility' in prim_spec.properties:
            prim_spec.RemoveProperty(prim_spec.properties['visibility'])
        for child in list(prim_spec.nameChildren):
            _clear_vis(child)

    for root_spec in list(session.rootPrims):
        _clear_vis(root_spec)

    if not isolated_path_str:
        return

    try:
        isolated_path = Sdf.Path(str(isolated_path_str))
    except Exception:
        return
    if not isolated_path.IsPrimPath():
        return
    prim = stage.GetPrimAtPath(isolated_path)
    if not prim or not prim.IsValid():
        return

    # If the user selected an instance proxy, map to the nearest instance root
    if prim.IsInstanceProxy():
        p = isolated_path.GetParentPath()
        while p != Sdf.Path.absoluteRootPath:
            parent_prim = stage.GetPrimAtPath(p)
            if parent_prim and not parent_prim.IsInstanceProxy():
                isolated_path = p
                break
            p = p.GetParentPath()

    keep_ancestors = set()
    render_root = Sdf.Path('/Render')

    curr = isolated_path
    while curr != Sdf.Path.absoluteRootPath:
        keep_ancestors.add(curr)
        curr = curr.GetParentPath()

    for p in stage.Traverse(Usd.TraverseInstanceProxies()):
        path = p.GetPath()
        if path.HasPrefix(render_root):
            curr = path
            while curr != Sdf.Path.absoluteRootPath:
                keep_ancestors.add(curr)
                curr = curr.GetParentPath()
            continue

        type_name = p.GetTypeName()
        is_light = (
            p.HasAPI(UsdLux.LightAPI) or
            type_name.endswith('Light') or
            'Light' in type_name
        )
        if is_light:
            curr = path
            while curr != Sdf.Path.absoluteRootPath:
                keep_ancestors.add(curr)
                curr = curr.GetParentPath()

    with Usd.EditContext(stage, session):
        def _apply(item):
            if item.IsInstanceProxy():
                return
            path = item.GetPath()
            if path in keep_ancestors:
                if item.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(item).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
                if path == isolated_path:
                    return
                for child in item.GetFilteredChildren(Usd.TraverseInstanceProxies()):
                    _apply(child)
            else:
                if item.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(item).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                else:
                    for child in item.GetFilteredChildren(Usd.TraverseInstanceProxies()):
                        _apply(child)

        for child in stage.GetPseudoRoot().GetChildren():
            _apply(child)


def _ray_hits_aabb(ro, rd, bmin, bmax, max_t: float) -> bool:
    """Slab intersection test against axis-aligned bounding box [bmin, bmax] for t in (1e-5, max_t]."""
    tmin = 1e-5
    tmax = max_t
    for i in range(3):
        origin = float(ro[i])
        direction = float(rd[i])
        lo = float(bmin[i]) - 1e-5
        hi = float(bmax[i]) + 1e-5
        if abs(direction) < 1e-12:
            if origin < lo or origin > hi:
                return False
        else:
            inv = 1.0 / direction
            t1 = (lo - origin) * inv
            t2 = (hi - origin) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return tmax > 1e-5


def _raycast_single_mesh_prim(p, ro_w, rd_w, time_code, xform_cache, *, check_visibility: bool = False):
    """Raycast a single UsdGeom.Mesh prim; returns (t_world, hit_dict) or None."""
    import numpy as np
    from pxr import Gf, UsdGeom

    if not p or not p.IsValid() or not p.IsActive() or not p.IsA(UsdGeom.Mesh):
        return None
    if check_visibility:
        try:
            if UsdGeom.Imageable(p).ComputeVisibility(time_code) == UsdGeom.Tokens.invisible:
                return None
        except Exception:
            pass

    mesh = UsdGeom.Mesh(p)
    pts_vt = mesh.GetPointsAttr().Get(time_code)
    counts_vt = mesh.GetFaceVertexCountsAttr().Get(time_code)
    indices_vt = mesh.GetFaceVertexIndicesAttr().Get(time_code)
    if not pts_vt or not counts_vt or not indices_vt:
        return None
    pts = np.asarray(pts_vt, dtype=np.float64)
    if len(pts) == 0:
        return None

    l2w = xform_cache.GetLocalToWorldTransform(p)
    w2l = l2w.GetInverse()
    ro_l = w2l.Transform(ro_w)
    rd_l = w2l.TransformDir(rd_w)
    ro = np.array([ro_l[0], ro_l[1], ro_l[2]], dtype=np.float64)
    rd = np.array([rd_l[0], rd_l[1], rd_l[2]], dtype=np.float64)

    if not _ray_hits_aabb(ro, rd, pts.min(axis=0), pts.max(axis=0), float("inf")):
        return None

    counts = np.asarray(counts_vt, dtype=np.int32)
    indices = np.asarray(indices_vt, dtype=np.int32)
    tris = []
    tri_faces = []
    offset = 0
    for face_idx, c in enumerate(counts):
        if c >= 3 and offset + c <= len(indices):
            i0 = indices[offset]
            for k in range(1, c - 1):
                tris.append((i0, indices[offset + k], indices[offset + k + 1]))
                tri_faces.append(face_idx)
        offset += int(c)
    if not tris:
        return None
    tri_arr = np.asarray(tris, dtype=np.int32)

    v0 = pts[tri_arr[:, 0]]
    v1 = pts[tri_arr[:, 1]]
    v2 = pts[tri_arr[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(rd[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-10
    if not np.any(valid):
        return None
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = ro[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= -1e-5) & (u <= 1.0 + 1e-5)
    if not np.any(valid):
        return None
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", rd[None, :], q)
    valid &= (v >= -1e-5) & (u + v <= 1.0 + 1e-5)
    if not np.any(valid):
        return None
    t = f * np.einsum("ij,ij->i", e2, q)
    valid &= t > 1e-5
    if not np.any(valid):
        return None
    valid_indices = np.flatnonzero(valid)
    best_local = int(valid_indices[int(np.argmin(t[valid_indices]))])
    t_min = float(t[best_local])
    hit_l = ro + rd * t_min
    hit_w = l2w.Transform(Gf.Vec3d(float(hit_l[0]), float(hit_l[1]), float(hit_l[2])))
    t_world = float(Gf.Dot(hit_w - ro_w, rd_w))
    if t_world <= 1e-5:
        return None
    return t_world, {
        "point": [float(hit_w[0]), float(hit_w[1]), float(hit_w[2])],
        "meshPath": str(p.GetPath()),
        "faceIndex": int(tri_faces[best_local]),
    }


def is_excluded_mesh_pick(stage, prim_path, exclude_substrings=("_groom", "light", "hdri")) -> bool:
    """Return True if prim_path is missing, matches excluded substrings, or is not a valid UsdGeom.Mesh."""
    if not stage or not prim_path:
        return True
    path_str = str(prim_path)
    low = path_str.lower()
    if any(sub in low for sub in exclude_substrings):
        return True
    from pxr import Sdf, UsdGeom

    prim = stage.GetPrimAtPath(Sdf.Path(path_str))
    if not prim or not prim.IsValid() or not prim.IsActive():
        return True
    if prim.IsA(UsdGeom.BasisCurves):
        return True
    return not prim.IsA(UsdGeom.Mesh)


def raycast_stage_mesh_hit(
    stage,
    ray_origin,
    ray_dir,
    time_code,
    preferred_prim=None,
    exclude_substrings=("_groom", "light", "hdri"),
):
    """Return closest hit dict {point, meshPath, faceIndex} across visible UsdGeom.Mesh prims on stage."""
    if not stage:
        return None
    from pxr import Gf, Sdf, Usd, UsdGeom

    ro_w = Gf.Vec3d(float(ray_origin[0]), float(ray_origin[1]), float(ray_origin[2]))
    rd_w = Gf.Vec3d(float(ray_dir[0]), float(ray_dir[1]), float(ray_dir[2])).GetNormalized()
    xform_cache = UsdGeom.XformCache(time_code)

    def _excluded(path_str: str) -> bool:
        low = path_str.lower()
        return any(sub in low for sub in exclude_substrings)

    best_t = float("inf")
    best_hit = None
    tested_path = None

    if preferred_prim:
        pref_str = str(preferred_prim)
        if not _excluded(pref_str):
            pref = stage.GetPrimAtPath(Sdf.Path(pref_str))
            res = _raycast_single_mesh_prim(pref, ro_w, rd_w, time_code, xform_cache, check_visibility=True)
            if res is not None:
                best_t, best_hit = res
            tested_path = str(pref.GetPath()) if pref and pref.IsValid() else pref_str

    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):
            continue
        p_path = str(p.GetPath())
        if p_path == tested_path or _excluded(p_path):
            continue
        res = _raycast_single_mesh_prim(p, ro_w, rd_w, time_code, xform_cache, check_visibility=True)
        if res is not None and res[0] < best_t:
            best_t, best_hit = res

    return best_hit


def raycast_prim_hit(stage, prim_path, ray_origin, ray_dir, time_code):
    """Return closest hit dict {point, meshPath, faceIndex} on prim_path (or descendants), or None."""
    if not stage or not prim_path:
        return None
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom

    root_prim = stage.GetPrimAtPath(Sdf.Path(str(prim_path)))
    if not root_prim or not root_prim.IsValid():
        return None

    ro_w = Gf.Vec3d(float(ray_origin[0]), float(ray_origin[1]), float(ray_origin[2]))
    rd_w = Gf.Vec3d(float(ray_dir[0]), float(ray_dir[1]), float(ray_dir[2])).GetNormalized()
    xform_cache = UsdGeom.XformCache(time_code)

    best_t = float("inf")
    best_hit = None

    for p in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            res = _raycast_single_mesh_prim(p, ro_w, rd_w, time_code, xform_cache, check_visibility=False)
            if res is not None and res[0] < best_t:
                best_t, best_hit = res

        elif p.IsA(UsdGeom.BasisCurves):
            curves = UsdGeom.BasisCurves(p)
            pts_vt = curves.GetPointsAttr().Get(time_code)
            if not pts_vt:
                continue
            pts = np.asarray(pts_vt, dtype=np.float64)
            l2w = xform_cache.GetLocalToWorldTransform(p)
            w2l = l2w.GetInverse()
            ro_l = w2l.Transform(ro_w)
            rd_l = w2l.TransformDir(rd_w)
            rd_l_len = rd_l.GetLength()
            if rd_l_len <= 1e-8:
                continue
            rd_l_n = rd_l / rd_l_len
            ro = np.array([ro_l[0], ro_l[1], ro_l[2]], dtype=np.float64)
            rd = np.array([rd_l_n[0], rd_l_n[1], rd_l_n[2]], dtype=np.float64)
            rel = pts - ro[None, :]
            proj = rel @ rd
            mask = proj > 1e-5
            if not np.any(mask):
                continue
            perp = rel[mask] - proj[mask, None] * rd[None, :]
            dist2 = np.einsum("ij,ij->i", perp, perp)
            idx = int(np.argmin(dist2))
            hit_l = pts[mask][idx]
            hit_w = l2w.Transform(Gf.Vec3d(float(hit_l[0]), float(hit_l[1]), float(hit_l[2])))
            t_world = float(Gf.Dot(hit_w - ro_w, rd_w))
            if t_world > 1e-5 and t_world < best_t:
                best_t = t_world
                best_hit = {
                    "point": [float(hit_w[0]), float(hit_w[1]), float(hit_w[2])],
                    "meshPath": str(p.GetPath()),
                    "faceIndex": None,
                }

    return best_hit


def raycast_prim_world_point(stage, prim_path, ray_origin, ray_dir, time_code):
    """Return closest [x, y, z] world hit on prim_path (or its descendants) along ray, or None."""
    hit = raycast_prim_hit(stage, prim_path, ray_origin, ray_dir, time_code)
    return hit["point"] if hit else None



