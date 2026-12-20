"""Shared USD viewport geometry bounds and selection framing helpers."""

import math


def transform_gizmo_translation(graph, node_id=None, edit=None):
    """Resolve the active gizmo in the evaluated graph, including pinned previews."""
    if not isinstance(graph, dict):
        return None, None
    target_id = node_id if node_id is not None else graph.get("targetNodeId")
    if not target_id:
        return None, None
    if isinstance(target_id, str) and target_id.startswith("joint:"):
        parts = target_id.split(":", 2)
        if len(parts) == 3:
            char_node_id, rule_id = parts[1], parts[2]
            for node in graph.get("nodes") or []:
                if isinstance(node, dict) and node.get("id") == char_node_id and node.get("operation") == "character":
                    for ja in (node.get("character") or {}).get("jointAttachments") or []:
                        if isinstance(ja, dict) and ja.get("id") == rule_id and ja.get("enabled", True):
                            # Joint offsets are in joint-local space, not world space; keep camera anchor translation
                            # fixed at origin so joint-local drags never shift the world camera orbit pivot.
                            return target_id, [0.0, 0.0, 0.0]
        return None, None
    for node in graph.get("nodes") or []:
        if isinstance(node, dict) and node.get("id") == target_id and node.get("operation") in ("transform", "backgroundPlane"):
            from usd_graph import transform_scene_value
            value = transform_scene_value(node) if edit or node.get('sceneTransform') else node.get('transform') or {}
            translation = value.get("translation")
            if isinstance(translation, list) and len(translation) == 3 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in translation
            ):
                return target_id, [float(v) for v in translation]
            return target_id, [0.0, 0.0, 0.0]
    return None, None


def transform_edit_view(stage, graph, node_id, edit, frame=0.0, view_conversion=None, anchor_center=None):
    """Resolve the selection against the displayed USD stage for outline and gizmo."""
    if not (stage and graph and isinstance(edit, dict) and graph.get('targetNodeId') == node_id):
        return None
    from pxr import Gf, Usd
    from usd_graph import _build_transform_matrix, transform_selection_paths, transform_paths_pivot, transform_scene_value

    node = next((n for n in graph['nodes'] if n['id'] == node_id and n['operation'] == 'transform'), None)
    if node is None:
        return None
    rows = node.get('transformTargets') or []
    row_ids = edit.get('rowIds') or []
    paths = []
    basis = None
    view = view_conversion if view_conversion is not None else Gf.Matrix4d(1)
    if row_ids or edit.get('prim'):
        paths = transform_selection_paths(stage, rows, edit)
        if not paths:
            return {'key': edit['key'], 'paths': []}
        pivot = transform_paths_pivot(stage, paths, Usd.TimeCode(float(frame)))
        row = next((r for r in rows if r['id'] == edit.get('editRowId')), None)
        value = (row.get('transform') or {}) if row and row.get('enabled', True) else {}
        scene = _build_transform_matrix(transform_scene_value(node))
        if 'pivot' in value:
            pivot = scene.Transform(Gf.Vec3d(*value['pivot']) + Gf.Vec3d(*value['translation']))
        world = scene * view
        basis = [[float(world[col][axis]) for col in range(3)] for axis in range(3)]
    else:
        value = transform_scene_value(node)
        if 'pivot' not in value and anchor_center is not None:
            return {'key': edit['key'], 'paths': [], 'pivot': list(anchor_center),
                    'translation': value.get('translation', [0, 0, 0])}
        pivot = Gf.Vec3d(*value.get('pivot', [0, 0, 0])) + Gf.Vec3d(*value.get('translation', [0, 0, 0]))
    return {'key': edit['key'], 'paths': [str(path) for path in paths],
            'pivot': list(view.Transform(pivot)), 'translation': value.get('translation', [0, 0, 0]), 'parentBasis': basis}

def _resolve_joint_world(live_grooms, char_node_id, rule_id, frame=0.0, view_conversion=None):
    """Return the sampled joint_world Matrix4d closest to `frame` (with optional view_conversion)."""
    entry = (live_grooms or {}).get(("joint", char_node_id, rule_id))
    if not entry:
        return None
    samples = entry.get("joint_world_samples") or []
    if not samples:
        return None
    chosen = samples[0][1]
    if len(samples) > 1:
        f = float(frame)
        best_dist = float("inf")
        for tc, mat in samples:
            if hasattr(tc, "IsDefault"):
                if tc.IsDefault():
                    continue
                val = float(tc.GetValue())
            else:
                val = float(tc)
            d = abs(val - f)
            if d < best_dist:
                best_dist = d
                chosen = mat
    if view_conversion is not None:
        return chosen * view_conversion
    return chosen


def transform_gizmo_parent_basis(anchor_target, live_grooms, view_conversion=None, frame=0.0):
    """Return column-vector 3x3 linear basis mapping joint-local vectors to world space, or None."""
    if not isinstance(anchor_target, str) or not anchor_target.startswith("joint:"):
        return None
    parts = anchor_target.split(":", 2)
    if len(parts) != 3:
        return None
    jw = _resolve_joint_world(live_grooms, parts[1], parts[2], frame=frame, view_conversion=view_conversion)
    if jw is None:
        return None
    # USD Gf.Matrix4d is row-vector (rows 0..2 are local X/Y/Z axes in world space).
    # TransformGizmo uses column-vector Mat3, so transpose the upper-left 3x3.
    return [
        [float(jw[0][0]), float(jw[1][0]), float(jw[2][0])],
        [float(jw[0][1]), float(jw[1][1]), float(jw[2][1])],
        [float(jw[0][2]), float(jw[1][2]), float(jw[2][2])],
    ]


def transform_gizmo_offset(stage, graph, anchor_target, live_transforms, live_grooms, anchor_center, view_conversion=None, frame=0.0):
    """Return `[dx, dy, dz]` offset from `anchor_center` to the active gizmo's pivot, or None."""
    if not anchor_target:
        return None
    if isinstance(anchor_target, str) and anchor_target.startswith("joint:"):
        parts = anchor_target.split(":", 2)
        if len(parts) == 3:
            jw = _resolve_joint_world(live_grooms, parts[1], parts[2], frame=frame, view_conversion=view_conversion)
            if jw is not None:
                jp = jw.ExtractTranslation()
                return [
                    float(jp[0] - anchor_center[0]),
                    float(jp[1] - anchor_center[1]),
                    float(jp[2] - anchor_center[2]),
                ]
        return None
    if not stage or not isinstance(graph, dict):
        return None
    node = next(
        (
            n for n in (graph.get("nodes") or [])
            if isinstance(n, dict) and n.get("id") == anchor_target and n.get("operation") in ("transform", "backgroundPlane")
        ),
        None,
    )
    if not node:
        return None
    from pxr import Gf, Usd, UsdGeom
    from usd_graph import composed_transform_prim_paths

    attrs = (live_transforms or {}).get(anchor_target) or []
    transform = node.get('transform') or {}
    if node['operation'] == 'backgroundPlane':
        # Keep the gizmo aligned to the backdrop's transform even when the preview is pinned downstream.
        paths = composed_transform_prim_paths(graph, anchor_target, '/Scene/BackgroundPlane')
        cache = UsdGeom.XformCache(Usd.TimeCode(float(frame)))
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if prim:
                pivot = cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(*transform.get('pivot', [0, 0, 0])))
                if view_conversion is not None:
                    pivot = view_conversion.Transform(pivot)
                return list(pivot - Gf.Vec3d(*anchor_center))
        return None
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


def apply_viewport_visibility(stage, isolated_path_str, hidden_paths=None, frame=0):
    """Apply viewport-only isolation and hidden-prim visibility on the session layer."""
    from pxr import Sdf, Usd, UsdGeom

    isolate_prim_in_stage(stage, isolated_path_str)
    if not isolated_path_str and not hidden_paths:
        return
    session = stage.GetSessionLayer()
    with Usd.EditContext(stage, session):
        for raw_path in (hidden_paths or ()):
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
        # Keep Fog RTX preview boundary meshes (/__FogRTX_*) in sync with their
        # source UsdVol.Volume prims after viewport hiding and isolation.
        for prim in stage.GetPseudoRoot().GetChildren():
            source = prim.GetAttribute('sublayer:fog:sourceVolume')
            if source and source.Get():
                volume = stage.GetPrimAtPath(source.Get())
                visibility = (
                    UsdGeom.Imageable(volume).ComputeVisibility(Usd.TimeCode(frame))
                    if volume and volume.IsValid()
                    else UsdGeom.Tokens.invisible
                )
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(visibility)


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
    from pxr import Gf, UsdGeom, UsdSkel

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
    mirror_mat = np.asarray(l2w, dtype=np.float64)
    if UsdSkel.BindingAPI(p).GetInheritedSkeleton():
        # The rendered mesh is skinned. Intersect its evaluated vertices
        # instead of its authored rest-space mesh.
        from eyebrow_node import _extract_world_mesh
        evaluated = _extract_world_mesh(p, time_code)
        if evaluated is not None:
            pts = evaluated["verts"]
            mirror_mat = evaluated["mirror_local_to_world"]
            l2w = Gf.Matrix4d(1)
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
    mirror_frame = None
    try:
        normals = np.linalg.inv(mirror_mat)[:3, :3].T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        mirror_frame = {"origin": mirror_mat[3, :3].tolist(), "axes": normals.tolist()}
    except np.linalg.LinAlgError:
        pass
    return t_world, {
        "point": [float(hit_w[0]), float(hit_w[1]), float(hit_w[2])],
        "meshPath": str(p.GetPath()),
        "faceIndex": int(tri_faces[best_local]),
        "mirrorFrame": mirror_frame,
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


def is_volume_pick(stage, path):
    """Identify raw USD volumes and the preview geometry used to render Fog."""
    from pxr import UsdVol

    prim = stage.GetPrimAtPath(path) if stage and path else None
    while prim and not prim.IsPseudoRoot():
        if prim.IsA(UsdVol.Volume) or prim.GetAttribute('sublayer:fog:sourceVolume'):
            return True
        prim = prim.GetParent()
    return False


def raycast_through_volume(stage, ray_origin, ray_dir, time_code):
    """Find the nearest visible mesh, cube or sphere when a volume intercepts a pick."""
    from pxr import Gf, Usd, UsdGeom

    origin = Gf.Vec3d(*ray_origin)
    direction = Gf.Vec3d(*ray_dir).GetNormalized()
    cache = UsdGeom.XformCache(time_code)
    nearest = float('inf')
    pick = None
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Sphere)):
            continue
        path = prim.GetPath()
        imageable = UsdGeom.Imageable(prim)
        if (is_volume_pick(stage, path) or imageable.ComputeVisibility(time_code) == UsdGeom.Tokens.invisible
                or imageable.ComputePurpose() == UsdGeom.Tokens.guide):
            continue
        if prim.IsA(UsdGeom.Mesh):
            hit = _raycast_single_mesh_prim(prim, origin, direction, time_code, cache)
            if hit is None:
                continue
            distance, result = hit
        else:
            world = cache.GetLocalToWorldTransform(prim)
            if abs(world.GetDeterminant()) < 1e-12:
                continue
            local = world.GetInverse()
            ray = Gf.Ray(local.Transform(origin), local.TransformDir(direction))
            if prim.IsA(UsdGeom.Cube):
                half_size = UsdGeom.Cube(prim).GetSizeAttr().Get(time_code) / 2
                hit, near, far = ray.Intersect(Gf.Range3d(Gf.Vec3d(-half_size), Gf.Vec3d(half_size)))
            else:
                radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get(time_code)
                hit, near, far = ray.Intersect(Gf.Vec3d(0), radius)
            if not hit:
                continue
            world_point = world.Transform(ray.GetPoint(near if near > 1e-5 else far))
            distance = Gf.Dot(world_point - origin, direction)
            result = {'point': list(world_point)}
        if 1e-5 < distance < nearest:
            nearest = distance
            pick = {'prim': str(path), **result}
    return pick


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


def raycast_stroke_polygons(
    stage,
    ray_origins,
    ray_dirs,
    time_code,
    *,
    screen_dir_world=None,
    camera_forward=None,
    view_conversion=None,
    exclude_substrings=("_groom", "light", "hdri"),
):
    """Evaluate polygons encountered closest to camera along a 2D stroke line.

    Returns `{center, basis, polygonCount, hitCount}` where:
      - `center`: average world-space centroid of the unique encountered polygons
      - `basis`: 3x3 column-vector rotation matrix `[X, Y, Z]` with `Y` aligned to the
        3D stroke direction and `Z` aligned with the average encountered surface normal.
    """
    if not stage or not ray_origins or not ray_dirs:
        return None
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdSkel
    import usd_graph

    tc = time_code if isinstance(time_code, Usd.TimeCode) else Usd.TimeCode(float(time_code))
    ro_arr = np.asarray(ray_origins, dtype=np.float64).reshape(-1, 3)
    rd_arr = np.asarray(ray_dirs, dtype=np.float64).reshape(-1, 3)
    n_rays = len(ro_arr)
    if n_rays == 0 or len(rd_arr) != n_rays:
        return None
    rd_norms = np.linalg.norm(rd_arr, axis=1, keepdims=True)
    rd_arr = rd_arr / np.maximum(rd_norms, 1e-12)

    xform_cache = UsdGeom.XformCache(tc)
    skel_cache = UsdSkel.Cache()
    for prim in stage.Traverse():
        if prim.IsA(UsdSkel.Root):
            skel_cache.Populate(UsdSkel.Root(prim), Usd.TraverseInstanceProxies())

    def _excluded(path_str: str) -> bool:
        low = path_str.lower()
        return any(sub in low for sub in exclude_substrings)

    best_t = np.full(n_rays, np.inf, dtype=np.float64)
    best_hits = [None] * n_rays

    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):
            continue
        path_str = str(p.GetPath())
        if _excluded(path_str) or not p.IsActive():
            continue
        try:
            if UsdGeom.Imageable(p).ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                continue
        except Exception:
            pass

        mesh = UsdGeom.Mesh(p)
        counts_vt = mesh.GetFaceVertexCountsAttr().Get(tc) or mesh.GetFaceVertexCountsAttr().Get()
        indices_vt = mesh.GetFaceVertexIndicesAttr().Get(tc) or mesh.GetFaceVertexIndicesAttr().Get()
        if not counts_vt or not indices_vt:
            continue

        skin_entry = None
        if p.HasAPI(UsdSkel.BindingAPI):
            binding = UsdSkel.BindingAPI(p)
            skeleton = binding.GetInheritedSkeleton()
            skin = skel_cache.GetSkinningQuery(p)
            skel = skel_cache.GetSkelQuery(skeleton) if skeleton else None
            if skin and skel:
                bs = UsdSkel.BlendShapeQuery(binding) if binding.GetBlendShapeTargetsRel().GetTargets() else None
                skin_entry = (skin, skel, bs)

        if skin_entry is not None:
            verts_w = usd_graph._evaluate_mesh_world_points(p, tc, xform_cache, skin_entry)
        else:
            pts_vt = mesh.GetPointsAttr().Get(tc) or mesh.GetPointsAttr().Get()
            if not pts_vt:
                continue
            pts_l = np.asarray(pts_vt, dtype=np.float64)
            if len(pts_l) == 0:
                continue
            l2w = np.asarray(xform_cache.GetLocalToWorldTransform(p), dtype=np.float64)
            verts_w = pts_l @ l2w[:3, :3] + l2w[3, :3]

        if verts_w is None or len(verts_w) == 0:
            continue
        bb_min = verts_w.min(axis=0)
        bb_max = verts_w.max(axis=0)
        candidate_rays = [
            i for i in range(n_rays)
            if _ray_hits_aabb(ro_arr[i], rd_arr[i], bb_min, bb_max, float(best_t[i]))
        ]
        if not candidate_rays:
            continue

        counts = np.asarray(counts_vt, dtype=np.int32)
        indices = np.asarray(indices_vt, dtype=np.int32)
        tris = []
        tri_faces = []
        face_spans = []
        offset = 0
        n_verts = len(verts_w)
        for face_idx, c in enumerate(counts):
            c_int = int(c)
            face_spans.append((offset, c_int))
            if c_int >= 3 and offset + c_int <= len(indices):
                i0 = int(indices[offset])
                for k in range(1, c_int - 1):
                    i1 = int(indices[offset + k])
                    i2 = int(indices[offset + k + 1])
                    if 0 <= i0 < n_verts and 0 <= i1 < n_verts and 0 <= i2 < n_verts:
                        tris.append((i0, i1, i2))
                        tri_faces.append(face_idx)
            offset += c_int
        if not tris:
            continue

        tri_arr = np.asarray(tris, dtype=np.int32)
        v0 = verts_w[tri_arr[:, 0]]
        v1 = verts_w[tri_arr[:, 1]]
        v2 = verts_w[tri_arr[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0

        for i in candidate_rays:
            ro = ro_arr[i]
            rd = rd_arr[i]
            h = np.cross(rd[None, :], e2)
            a = np.einsum("ij,ij->i", e1, h)
            valid = np.abs(a) > 1e-10
            if not np.any(valid):
                continue
            f = np.zeros_like(a)
            f[valid] = 1.0 / a[valid]
            s = ro[None, :] - v0
            u = f * np.einsum("ij,ij->i", s, h)
            valid &= (u >= -1e-5) & (u <= 1.0 + 1e-5)
            if not np.any(valid):
                continue
            q = np.cross(s, e1)
            v = f * np.einsum("ij,ij->i", rd[None, :], q)
            valid &= (v >= -1e-5) & (u + v <= 1.0 + 1e-5)
            if not np.any(valid):
                continue
            t = f * np.einsum("ij,ij->i", e2, q)
            valid &= (t > 1e-5) & (t < best_t[i])
            if not np.any(valid):
                continue
            valid_idx = np.flatnonzero(valid)
            t_valid = t[valid_idx]
            best_pos = int(np.argmin(t_valid))
            best_local = int(valid_idx[best_pos])
            t_min = float(t_valid[best_pos])
            hit_w = ro + rd * t_min
            face_idx = int(tri_faces[best_local])
            f_off, f_cnt = face_spans[face_idx]
            poly_verts = verts_w[indices[f_off:f_off + f_cnt]]
            poly_center = poly_verts.mean(axis=0)
            tri_n = np.cross(e1[best_local], e2[best_local])
            n_len = float(np.linalg.norm(tri_n))
            if n_len > 1e-10:
                tri_n = tri_n / n_len
                if float(np.dot(tri_n, -rd)) < 0.0:
                    tri_n = -tri_n
            else:
                tri_n = -rd

            # Look for the first back-side exit hit on the same mesh so dragging across a
            # closed limb/volume (e.g. an arm or hand) centers inside the volume.
            exit_center = None
            exit_hit = None
            exit_thickness = None
            deeper_mask = t_valid > (t_min + 1e-4)
            if np.any(deeper_mask):
                deeper_idx = valid_idx[deeper_mask]
                deeper_t = t_valid[deeper_mask]
                exit_pos = int(np.argmin(deeper_t))
                exit_local = int(deeper_idx[exit_pos])
                t_exit = float(deeper_t[exit_pos])
                thickness = t_exit - t_min
                if thickness < 2.0:
                    exit_hit = ro + rd * t_exit
                    exit_face = int(tri_faces[exit_local])
                    ef_off, ef_cnt = face_spans[exit_face]
                    exit_verts = verts_w[indices[ef_off:ef_off + ef_cnt]]
                    exit_center = exit_verts.mean(axis=0)
                    exit_thickness = thickness

            best_t[i] = t_min
            best_hits[i] = (
                path_str,
                face_idx,
                hit_w,
                poly_center,
                tri_n,
                exit_hit,
                exit_center,
                exit_thickness,
            )

    ray_hits = [(i, h) for i, h in enumerate(best_hits) if h is not None]
    if not ray_hits:
        return None

    # Filter outlier thicknesses (e.g., a ray grazing an open edge and hitting a distant wall)
    thicknesses = [h[7] for _, h in ray_hits if h[7] is not None]
    max_allowed_thickness = float(np.median(thicknesses) * 3.0) if thicknesses else 0.0

    unique_polys = {}
    ordered_pts = []
    for i, (m_path, f_idx, hit_w, p_center, p_norm, exit_hit, exit_center, thickness) in ray_hits:
        use_volume = (
            exit_hit is not None
            and exit_center is not None
            and thickness is not None
            and thickness <= max(max_allowed_thickness, 1e-4)
        )
        eff_center = 0.5 * (p_center + exit_center) if use_volume else p_center
        eff_hit = 0.5 * (hit_w + exit_hit) if use_volume else hit_w
        ordered_pts.append((i, eff_hit))
        key = (m_path, f_idx)
        if key not in unique_polys:
            unique_polys[key] = (eff_center, p_norm)

    poly_centers = np.asarray([v[0] for v in unique_polys.values()], dtype=np.float64)
    poly_normals = np.asarray([v[1] for v in unique_polys.values()], dtype=np.float64)
    center = poly_centers.mean(axis=0)

    avg_n = poly_normals.mean(axis=0)
    avg_n_len = float(np.linalg.norm(avg_n))
    if avg_n_len > 1e-6:
        avg_n = avg_n / avg_n_len
    elif camera_forward is not None:
        cf = np.asarray(camera_forward, dtype=np.float64)
        cf_len = float(np.linalg.norm(cf))
        avg_n = (-cf / cf_len) if cf_len > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        avg_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Compute 3D stroke direction along the ordered ray hits (target Y axis)
    stroke_dir = None
    if len(ordered_pts) >= 2:
        s_vals = np.asarray([i / max(1, n_rays - 1) for i, _ in ordered_pts], dtype=np.float64)
        pts = np.asarray([pt for _, pt in ordered_pts], dtype=np.float64)
        span_vec = pts[-1] - pts[0]
        if float(np.linalg.norm(span_vec)) > 1e-5:
            s_centered = s_vals - s_vals.mean()
            p_centered = pts - pts.mean(axis=0)
            d = np.einsum("i,ij->j", s_centered, p_centered)
            d_len = float(np.linalg.norm(d))
            if d_len > 1e-7:
                d = d / d_len
                if float(np.dot(d, span_vec)) < 0.0:
                    d = -d
                stroke_dir = d

    if stroke_dir is None and screen_dir_world is not None:
        sd = np.asarray(screen_dir_world, dtype=np.float64)
        sd_proj = sd - avg_n * float(np.dot(sd, avg_n))
        sd_len = float(np.linalg.norm(sd_proj))
        if sd_len > 1e-6:
            stroke_dir = sd_proj / sd_len
        else:
            raw_len = float(np.linalg.norm(sd))
            if raw_len > 1e-6:
                stroke_dir = sd / raw_len

    if stroke_dir is None:
        stroke_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    if view_conversion is not None and view_conversion != Gf.Matrix4d(1.0):
        c_v = view_conversion.Transform(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        y_v = view_conversion.TransformDir(Gf.Vec3d(float(stroke_dir[0]), float(stroke_dir[1]), float(stroke_dir[2])))
        n_v = view_conversion.TransformDir(Gf.Vec3d(float(avg_n[0]), float(avg_n[1]), float(avg_n[2])))
        center = np.array([c_v[0], c_v[1], c_v[2]], dtype=np.float64)
        stroke_dir = np.array([y_v[0], y_v[1], y_v[2]], dtype=np.float64)
        avg_n = np.array([n_v[0], n_v[1], n_v[2]], dtype=np.float64)
        stroke_dir /= max(1e-12, float(np.linalg.norm(stroke_dir)))
        avg_n /= max(1e-12, float(np.linalg.norm(avg_n)))

    # Build right-handed orthonormal frame [X, Y, Z] with Y = stroke_dir and Z aligned with surface normal
    y_axis = stroke_dir / max(1e-12, float(np.linalg.norm(stroke_dir)))
    z_raw = avg_n - y_axis * float(np.dot(avg_n, y_axis))
    if float(np.linalg.norm(z_raw)) < 1e-4 and camera_forward is not None:
        cf = np.asarray(camera_forward, dtype=np.float64)
        if view_conversion is not None and view_conversion != Gf.Matrix4d(1.0):
            cf_v = view_conversion.TransformDir(Gf.Vec3d(float(cf[0]), float(cf[1]), float(cf[2])))
            cf = np.array([cf_v[0], cf_v[1], cf_v[2]], dtype=np.float64)
        z_raw = (-cf) - y_axis * float(np.dot(-cf, y_axis))
    if float(np.linalg.norm(z_raw)) < 1e-4:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(y_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        z_raw = ref - y_axis * float(np.dot(ref, y_axis))
    z_axis = z_raw / max(1e-12, float(np.linalg.norm(z_raw)))
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / max(1e-12, float(np.linalg.norm(x_axis)))
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / max(1e-12, float(np.linalg.norm(z_axis)))

    # Column-vector 3x3 matrix [X, Y, Z] matching TransformGizmo Mat3
    basis = [
        [float(x_axis[0]), float(y_axis[0]), float(z_axis[0])],
        [float(x_axis[1]), float(y_axis[1]), float(z_axis[1])],
        [float(x_axis[2]), float(y_axis[2]), float(z_axis[2])],
    ]
    return {
        "center": [float(center[0]), float(center[1]), float(center[2])],
        "basis": basis,
        "polygonCount": len(unique_polys),
        "hitCount": len(ray_hits),
    }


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



