"""Compose Marvelous Designer Alembic garments and existing material bindings."""
import hashlib
import math
import re
from pathlib import Path

_BRANCH_SEGMENT_RE = re.compile(r'^Branch_[0-9a-f]{16}$')


def _strip_branch_segments(path, *, strip_input=False):
    parts = [part for part in str(path).split('/') if part]
    return tuple(
        part for part in parts
        if not _BRANCH_SEGMENT_RE.match(part) and not (strip_input and part == 'Input')
    )


def _common_suffix_len(path_a, path_b):
    parts_a = [part for part in str(path_a).split('/') if part]
    parts_b = [part for part in str(path_b).split('/') if part]
    matched = 0
    for a, b in zip(reversed(parts_a), reversed(parts_b)):
        if a != b:
            break
        matched += 1
    return matched


def _resolve_upstream_prim(upstream, target_path, predicate, kind_label):
    from pxr import Usd

    prim = upstream.GetPrimAtPath(target_path)
    if prim and prim.IsValid() and predicate(prim):
        return prim

    for strip_input in (False, True):
        stripped_target = _strip_branch_segments(target_path, strip_input=strip_input)
        if not stripped_target:
            return None
        candidates = [
            candidate for candidate in upstream.Traverse(Usd.TraverseInstanceProxies())
            if predicate(candidate)
            and _strip_branch_segments(candidate.GetPath(), strip_input=strip_input) == stripped_target
        ]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            scored = sorted(
                ((_common_suffix_len(target_path, cand.GetPath()), str(cand.GetPath()), cand) for cand in candidates),
                key=lambda item: item[0],
                reverse=True,
            )
            if scored[0][0] > scored[1][0]:
                return scored[0][2]
            matched_paths = ', '.join(item[1] for item in scored[:3])
            raise ValueError(
                f'{kind_label} is ambiguous after upstream graph changes: {target_path} '
                f'(matches {matched_paths})'
            )
    return None


def _scene_prim_path(raw):
    from pxr import Sdf

    if isinstance(raw, str) and len(raw) <= 4096 and Sdf.Path.IsValidPathString(raw):
        path = Sdf.Path(raw)
        if path.IsAbsolutePath() and path.IsPrimPath() and not path.ContainsPrimVariantSelection():
            return path
    raise ValueError('Garment replacement requires an absolute prim path')


def _unique_scene_names(prims):
    names = {}
    for prim in prims:
        name = prim.GetName().casefold()
        names[name] = prim if name not in names else None
    return names


def _garment_material_plan(upstream, targets, meshes, material_path):
    from pxr import UsdGeom, UsdShade

    purposes = (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full)

    def bound_paths(prim):
        api = UsdShade.MaterialBindingAPI(prim)
        return tuple(
            material.GetPath() if material else None
            for material, _ in (api.ComputeBoundMaterial(purpose) for purpose in purposes)
        )

    if material_path is not None:
        path = _scene_prim_path(material_path)
        resolved = _resolve_upstream_prim(
            upstream,
            path,
            lambda prim: prim.IsActive() and bool(UsdShade.Material(prim)),
            'Material matching target',
        )
        if not resolved:
            raise ValueError(f'Material matching requires an existing USD material: {path}')
        resolved_path = resolved.GetPath()
        return {mesh.GetPath(): [(mesh.GetPath(), (resolved_path, resolved_path, resolved_path))] for mesh in meshes}

    bindings = {}
    regions = {}
    for prim in targets:
        path = prim.GetPath()
        bindings[path] = bound_paths(prim)
        regions[path] = [
            (subset.GetPrim(), subset_paths)
            for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
            if any(subset_paths := bound_paths(subset.GetPrim())) and subset_paths != bindings[path]
        ]
    shared = len(set(bindings.values())) == 1 and not any(regions.values())
    old_names = _unique_scene_names(targets)
    new_names = _unique_scene_names(meshes)
    named_regions = _unique_scene_names([
        subset for assigned in regions.values() for subset, _ in assigned
    ])
    region_bindings = {subset.GetPath(): binding for assigned in regions.values() for subset, binding in assigned}
    plan = {}
    for mesh in meshes:
        path = mesh.GetPath()
        name = mesh.GetName().casefold()
        if shared:
            plan[path] = [(path, next(iter(bindings.values())))]
            continue

        donor = old_names.get(name) if new_names.get(name) else None
        if len(targets) == len(meshes) == 1:
            donor = targets[0]
        if not donor:
            subset = named_regions.get(name) if new_names.get(name) else None
            if subset:
                plan[path] = [(path, region_bindings[subset.GetPath()])]
                continue
            raise ValueError(f'Material matching found no unique target mesh or material face set named "{mesh.GetName()}" for {path}.')

        donor_path = donor.GetPath()
        assignments = [(path, bindings[donor_path])]
        face_sets = _unique_scene_names([
            subset.GetPrim() for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(mesh))
            if subset.GetElementTypeAttr().Get() == UsdGeom.Tokens.face
        ])
        for subset, binding in regions[donor_path]:
            face_set = face_sets.get(subset.GetName().casefold())
            if not face_set:
                raise ValueError(
                    f'Material matching requires a unique face set named "{subset.GetName()}" on {path} '
                    f'to carry over its material from {donor_path}.'
                )
            assignments.append((face_set.GetPath(), binding))
        plan[path] = assignments
    return plan


def replace_garment(upstream, path, settings, meters_per_unit, node_id, *, reload=False, apply_shading=True):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    from usd_graph import _open_alembic_source_stage, editable_instance_path, inherit_stage_metrics

    if Path(path).suffix.lower() != '.abc':
        raise ValueError('Choose a Marvelous Designer Alembic (.abc) garment')
    targets = settings.get('targetMeshPaths')
    if not isinstance(targets, list) or not 1 <= len(targets) <= 1000:
        raise ValueError('Choose one or more garment meshes to replace')
    paths = sorted({_scene_prim_path(target) for target in targets})
    if len(paths) != len(targets):
        raise ValueError('Garment replacement mesh paths must be unique')
    start = settings.get('startFrame', 0)
    if type(start) not in (int, float) or not -1e9 <= start <= 1e9:
        raise ValueError('Invalid garment cache start frame')
    if type(meters_per_unit) not in (int, float) or not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('Invalid Marvelous Designer cache units')

    target_prims = []
    resolved_paths = []
    seen_resolved = set()
    for target in paths:
        prim = _resolve_upstream_prim(
            upstream,
            target,
            lambda candidate: candidate.IsActive() and candidate.IsA(UsdGeom.Mesh),
            'Garment replacement target',
        )
        if not prim:
            raise ValueError(f'Garment replacement target is not an active mesh: {target}')
        resolved_path = prim.GetPath()
        if resolved_path in seen_resolved:
            raise ValueError('Garment replacement mesh paths must be unique')
        seen_resolved.add(resolved_path)
        resolved_paths.append(resolved_path)
        target_prims.append(prim)

    archive = _open_alembic_source_stage(path, reload=reload)
    meshes = [prim for prim in archive.Traverse(Usd.TraverseInstanceProxies()) if prim.IsA(UsdGeom.Mesh)]
    if not meshes:
        raise ValueError('The Alembic archive contains no garment meshes')
    plan = _garment_material_plan(upstream, target_prims, meshes, settings.get('materialPath'))
    roots = {mesh.GetPath().GetPrefixes()[0] for mesh in meshes}
    archive_times = {sample for root in roots for prim in Usd.PrimRange(archive.GetPrimAtPath(root), Usd.TraverseInstanceProxies())
                     for attr in prim.GetAttributes() for sample in attr.GetTimeSamples()}
    first = min(archive_times, default=archive.GetStartTimeCode())
    last = max(archive_times, default=first)
    rate = upstream.GetTimeCodesPerSecond() / archive.GetTimeCodesPerSecond()
    layer_offset = Sdf.LayerOffset(offset=start - first * rate)

    layer = Sdf.Layer.CreateAnonymous('md-garment-replacement.usda')
    layer.subLayerPaths = [upstream.GetRootLayer().identifier]
    stage = Usd.Stage.Open(layer)
    inherit_stage_metrics(stage, upstream)
    root = upstream.GetDefaultPrim()
    parent = root.GetPath() if root else Sdf.Path('/Scene')
    stage.SetDefaultPrim(stage.GetPrimAtPath(parent))
    mount_path = parent.AppendChild('MD_Alembic')
    if stage.GetPrimAtPath(mount_path):
        mount_path = parent.AppendChild('MD_Alembic_' + hashlib.sha256(node_id.encode()).hexdigest()[:16])
    if stage.GetPrimAtPath(mount_path):
        raise ValueError(f'Garment replacement path is already occupied: {mount_path}')
    mount = UsdGeom.Xform.Define(stage, mount_path)
    placement = mount.AddTransformOp(opSuffix='garmentUnits')
    scale = Gf.Matrix4d().SetScale(meters_per_unit / UsdGeom.GetStageMetersPerUnit(upstream))
    parent_prim = upstream.GetPrimAtPath(parent)
    times = [Usd.TimeCode.Default(), *(Usd.TimeCode(sample) for sample in sorted(_xform_samples(parent_prim)))]
    for time in times:
        transform = UsdGeom.XformCache(time).GetLocalToWorldTransform(parent_prim) if parent_prim else Gf.Matrix4d(1)
        if abs(transform.GetDeterminant()) < 1e-15:
            raise ValueError(f'Garment replacement parent has a singular transform: {parent}')
        placement.Set(scale * transform.GetInverse(), time)
    for archive_root in sorted(roots):
        new_root = stage.OverridePrim(mount_path.AppendChild(archive_root.name))
        new_root.GetReferences().AddReference(archive.GetRootLayer().identifier, archive_root, layer_offset)

    purposes = (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full)
    subdivide = bool(settings.get('subdivide', False))
    smooth_normals = bool(settings.get('smoothNormals', False))
    for mesh_path, assignments in plan.items():
        new_mesh = stage.GetPrimAtPath(mount_path.AppendPath(mesh_path.MakeRelativePath(Sdf.Path.absoluteRootPath)))
        for source_path, materials in assignments:
            dest_path = mount_path.AppendPath(source_path.MakeRelativePath(Sdf.Path.absoluteRootPath))
            prim = stage.GetPrimAtPath(dest_path)
            if not prim:
                raise ValueError(f'Alembic material target was not composed: {dest_path}')
            if prim.IsInstanceProxy():
                prim = editable_instance_path(stage, dest_path)
            if source_path != mesh_path:
                UsdGeom.Subset(prim).CreateFamilyNameAttr().Set(UsdShade.Tokens.materialBind)
            if any(materials):
                api = UsdShade.MaterialBindingAPI.Apply(prim)
                for purpose, material_path in zip(purposes, materials):
                    if material_path:
                        api.Bind(UsdShade.Material.Get(stage, material_path), materialPurpose=purpose)
        if len(assignments) > 1:
            UsdShade.MaterialBindingAPI(new_mesh).SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.nonOverlapping)
            valid, reason = UsdGeom.Subset.ValidateFamily(
                UsdGeom.Imageable(new_mesh), UsdGeom.Tokens.face, UsdShade.Tokens.materialBind,
            )
            if not valid:
                raise ValueError(f'Material matching found invalid face sets on {new_mesh.GetPath()}: {reason}')
        if apply_shading and (subdivide or smooth_normals):
            if new_mesh.IsInstanceProxy():
                new_mesh = editable_instance_path(stage, new_mesh.GetPath())
            _apply_mesh_shading(UsdGeom.Mesh(new_mesh), subdivide=subdivide, smooth_normals=smooth_normals)

    for target in resolved_paths:
        prim = editable_instance_path(stage, target)
        if target == parent or any(not child.IsA(UsdGeom.Subset) for child in prim.GetChildren()):
            # Retain child materials or other independent prims under a removed mesh.
            stage.OverridePrim(target).SetTypeName('Xform')
        else:
            stage.OverridePrim(target).SetActive(False)
    stage.SetStartTimeCode(min(upstream.GetStartTimeCode(), start))
    stage.SetEndTimeCode(max(upstream.GetEndTimeCode(), start + (last - first) * rate))
    return stage, [upstream, archive, layer, stage], mount_path


def _xform_samples(prim):
    from pxr import UsdGeom

    samples = set()
    while prim and not prim.IsPseudoRoot():
        xform = UsdGeom.Xformable(prim)
        if xform:
            samples.update(xform.GetTimeSamples())
            if xform.GetResetXformStack():
                break
        prim = prim.GetParent()
    return samples


def _topology(mesh, frame):
    from pxr import Usd, UsdGeom, Vt

    tc = Usd.TimeCode(frame)
    points = mesh.GetPointsAttr().Get(tc)
    counts = mesh.GetFaceVertexCountsAttr().Get(tc)
    indices = mesh.GetFaceVertexIndicesAttr().Get(tc)
    if not points or not counts or not indices:
        return None
    if sum(counts) != len(indices) or min(counts) < 3 or min(indices) < 0 or max(indices) >= len(points):
        return None
    if mesh.GetOrientationAttr().Get(tc) == UsdGeom.Tokens.leftHanded:
        # usdAbc represents Alembic winding as left-handed. Compare face
        # connectivity in USD's usual right-handed winding without remapping vertices.
        corners = list(indices)
        first = 0
        for count in counts:
            end = first + count
            corners[first:end] = reversed(corners[first:end])
            first = end
        indices = Vt.IntArray(corners)
    return len(points), counts, indices


def _md_file_stamp(path):
    import os
    norm = os.path.normcase(os.path.realpath(str(path)))
    if not os.path.isfile(norm):
        return None
    try:
        return (norm, os.path.getmtime(norm), os.path.getsize(norm))
    except OSError:
        return None


def _md_cache_compose_hit(upstream, cached_delta):
    from pxr import Sdf, Usd
    from usd_graph import inherit_stage_metrics

    out_layer = Sdf.Layer.CreateAnonymous('md-garment-cache.usda')
    out_layer.subLayerPaths = [cached_delta.identifier, upstream.GetRootLayer().identifier]
    stage = Usd.Stage.Open(out_layer)
    inherit_stage_metrics(stage, upstream)
    if upstream.GetDefaultPrim():
        stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
    c_start = cached_delta.startTimeCode
    c_end = cached_delta.endTimeCode
    if c_start is not None:
        stage.SetStartTimeCode(min(upstream.GetStartTimeCode(), float(c_start)))
    if c_end is not None:
        stage.SetEndTimeCode(max(upstream.GetEndTimeCode(), float(c_end)))
    return stage, out_layer


def _md_cache_store(kind, cache_key, layer, stage, elapsed_s):
    from pxr import Sdf
    import prim_item_cache as _pic

    delta = Sdf.Layer.CreateAnonymous(f'{kind}_item.usdc')
    delta.TransferContent(layer)
    delta.subLayerPaths.clear()
    delta.startTimeCode = float(stage.GetStartTimeCode())
    delta.endTimeCode = float(stage.GetEndTimeCode())
    _pic.put_cached_layer(kind, cache_key, delta, elapsed_s=elapsed_s)


def animate_garment(upstream, path, settings, meters_per_unit, *, reload=False):
    import time as _time
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt
    from usd_graph import _open_alembic_source_stage, editable_instance_path, inherit_stage_metrics

    t0 = _time.perf_counter()

    if not isinstance(settings, dict) or Path(path).suffix.lower() != '.abc':
        raise ValueError('Choose a Marvelous Designer Alembic (.abc) garment cache')
    start = settings.get('startFrame', 0)
    if type(start) not in (int, float) or not -1e9 <= start <= 1e9:
        raise ValueError('Invalid garment cache start frame')
    if type(meters_per_unit) not in (int, float) or not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('Invalid Marvelous Designer cache units')
    target_path = settings.get('targetMeshPath')
    if not isinstance(target_path, str) or not Sdf.Path.IsValidPathString(target_path):
        raise ValueError('Choose an existing target garment mesh')
    target_path = Sdf.Path(target_path)
    if not target_path.IsAbsolutePath() or not target_path.IsPrimPath() or target_path.ContainsPrimVariantSelection():
        raise ValueError('Garment cache target must be an absolute mesh prim path')
    target = _resolve_upstream_prim(
        upstream,
        target_path,
        lambda candidate: candidate.IsActive() and candidate.IsA(UsdGeom.Mesh),
        'Garment cache target',
    )
    if not target:
        raise ValueError(f'Garment cache target is not an active mesh: {target_path}')
    target_path = target.GetPath()
    binding = UsdSkel.BindingAPI(target)
    if binding.GetInheritedSkeleton() or binding.GetBlendShapesAttr().HasAuthoredValueOpinion():
        raise ValueError('Choose a baked garment mesh without a skeleton or blend shapes for the Alembic cache')
    base_mesh = UsdGeom.Mesh(target)
    expected = _topology(base_mesh, start)
    if not expected:
        raise ValueError(f'Garment cache target has invalid polygon topology: {target_path}')
    target_topology_attrs = (base_mesh.GetFaceVertexCountsAttr(), base_mesh.GetFaceVertexIndicesAttr())
    if any(attr.ValueMightBeTimeVarying() for attr in target_topology_attrs):
        raise ValueError('Garment cache target must have fixed polygon topology')

    anim_cache_key = None
    abc_stamp = _md_file_stamp(path)
    if abc_stamp is not None:
        try:
            import prim_item_cache as _pic
            dep_fp = _pic.fingerprint_prims(upstream, [str(target_path)], include_skel=False)
            anim_cache_key = _pic.make_item_key(
                'md_animate',
                str(target_path),
                {
                    'abc': abc_stamp,
                    'settings': settings,
                    'mpu_in': float(meters_per_unit),
                    'mpu_stage': float(UsdGeom.GetStageMetersPerUnit(upstream)),
                    'up': str(UsdGeom.GetStageUpAxis(upstream)),
                    'pre_start': float(upstream.GetStartTimeCode()) if upstream.GetStartTimeCode() < start else None,
                    'xf_samples': len(_xform_samples(target)),
                },
                dep_fp,
            )
            if not reload:
                cached_delta = _pic.get_cached_layer('md_animate', anim_cache_key)
                if cached_delta is not None:
                    stage, out_layer = _md_cache_compose_hit(upstream, cached_delta)
                    return stage, [upstream, cached_delta, out_layer, stage]
        except Exception:
            anim_cache_key = None

    cache = _open_alembic_source_stage(path, reload=reload)
    matches = []
    cache_meshes = []
    for prim in cache.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        times = set(mesh.GetPointsAttr().GetTimeSamples())
        times.update(_xform_samples(prim))
        topology = _topology(mesh, min(times) if times else 0)
        if topology and len(cache_meshes) < 5:
            cache_meshes.append(f'{mesh.GetPath()} ({topology[0]:,} vertices, {len(times)} samples)')
        if len(times) > 1 and topology == expected:
            matches.append((mesh, sorted(times)))
    if not matches:
        details = f' Cache meshes: {", ".join(cache_meshes)}.' if cache_meshes else ''
        raise ValueError(
            f'No animated Alembic mesh matches the topology and vertex order of '
            f'{target_path} ({expected[0]:,} vertices).{details}'
        )
    if len(matches) > 1:
        raise ValueError('Alembic contains multiple meshes matching the target topology. Export just the intended garment.')
    source_mesh, times = matches[0]
    source_topology_attrs = (source_mesh.GetFaceVertexCountsAttr(), source_mesh.GetFaceVertexIndicesAttr())
    topology_times = {t for attr in source_topology_attrs for t in attr.GetTimeSamples()}
    if any(_topology(source_mesh, time) != expected for time in topology_times):
        raise ValueError('Alembic garment cache must have fixed polygon topology')

    ratio = upstream.GetTimeCodesPerSecond() / cache.GetTimeCodesPerSecond()
    first, last = times[0], times[-1]
    end = start + (last - first) * ratio
    sample_pairs = {start + (time - first) * ratio: time for time in times}
    for time in _xform_samples(target):
        if start < time < end:
            sample_pairs.setdefault(time, first + (time - start) / ratio)

    layer = Sdf.Layer.CreateAnonymous('md-garment-cache.usda')
    layer.subLayerPaths = [upstream.GetRootLayer().identifier]
    stage = Usd.Stage.Open(layer)
    inherit_stage_metrics(stage, upstream)
    default_prim = upstream.GetDefaultPrim()
    if default_prim:
        stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))
    stage.SetStartTimeCode(min(upstream.GetStartTimeCode(), start))
    stage.SetEndTimeCode(max(upstream.GetEndTimeCode(), end))
    mesh = UsdGeom.Mesh(editable_instance_path(stage, target_path))
    points_attr = mesh.GetPointsAttr()
    extent_attr = mesh.GetExtentAttr()
    # Normals authored for the rest mesh are invalid after point deformation.
    mesh.GetNormalsAttr().Block()
    normals = UsdGeom.PrimvarsAPI(mesh).FindPrimvarWithInheritance('normals')
    if normals:
        UsdGeom.PrimvarsAPI(mesh).BlockPrimvar('normals')

    def set_points(time, values):
        if values.shape != (expected[0], 3) or not np.isfinite(values).all():
            raise ValueError(f'Garment has invalid point coordinates at frame {time:g}')
        points_attr.Set(Vt.Vec3fArray.FromNumpy(values), time)
        extent_attr.Set(Vt.Vec3fArray.FromNumpy(np.stack([values.min(axis=0), values.max(axis=0)])), time)

    if upstream.GetStartTimeCode() < start:
        # Hold the upstream shape right up to the first cache sample.
        pre_start = start - Usd.TimeCode.SafeStep(max(1, abs(start)))
        pre_times = {time for time in base_mesh.GetPointsAttr().GetTimeSamples() if time < pre_start}
        pre_times.update((min(upstream.GetStartTimeCode(), pre_start), pre_start))
        for time in sorted(pre_times):
            set_points(time, np.asarray(base_mesh.GetPointsAttr().Get(time), dtype=np.float32))

    conversion = Gf.Matrix4d().SetScale(meters_per_unit / UsdGeom.GetStageMetersPerUnit(upstream))
    for target_time, source_time in sorted(sample_pairs.items()):
        source_points = source_mesh.GetPointsAttr().Get(source_time)
        if source_points is None or len(source_points) != expected[0]:
            raise ValueError('Alembic garment vertex count changes during playback')
        source_world = UsdGeom.XformCache(source_time).GetLocalToWorldTransform(source_mesh.GetPrim())
        target_world = UsdGeom.XformCache(target_time).GetLocalToWorldTransform(target)
        if abs(target_world.GetDeterminant()) < 1e-15:
            raise ValueError(f'Garment cache target has a singular transform at frame {target_time:g}')
        matrix = np.asarray(source_world * conversion * target_world.GetInverse())
        values = (np.asarray(source_points) @ matrix[:3, :3] + matrix[3, :3]).astype(np.float32)
        set_points(target_time, values)
    if anim_cache_key is not None:
        try:
            _md_cache_store('md_animate', anim_cache_key, layer, stage, _time.perf_counter() - t0)
        except Exception:
            pass
    return stage, [upstream, layer, stage]


def _extract_corner_uvs(mesh, point_count, corner_count, corners, time_code):
    import numpy as np
    from pxr import UsdGeom

    primvars = UsdGeom.PrimvarsAPI(mesh)
    uv_pv = None
    for name in ('st', 'uv', 'UVMap', 'map1'):
        candidate = primvars.GetPrimvar(name)
        if candidate and candidate.HasValue():
            uv_pv = candidate
            break
    if uv_pv is None:
        return None
    interp = uv_pv.GetInterpolation()
    if interp not in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        return None
    raw = uv_pv.ComputeFlattened(time_code)
    if raw is None or not len(raw):
        uv_times = uv_pv.GetAttr().GetTimeSamples()
        if uv_times:
            raw = uv_pv.ComputeFlattened(uv_times[0])
    if raw is None or not len(raw):
        return None
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or not np.isfinite(arr[:, :2]).all():
        return None
    arr = arr[:, :2]
    if interp == UsdGeom.Tokens.faceVarying:
        if len(arr) != corner_count:
            return None
        return arr
    if len(arr) != point_count:
        return None
    return arr[corners]


def _barycentric_2d(px, py, a, b, c):
    v0x, v0y = b[0] - a[0], b[1] - a[1]
    v1x, v1y = c[0] - a[0], c[1] - a[1]
    v2x, v2y = px - a[0], py - a[1]
    denom = v0x * v1y - v1x * v0y
    if abs(denom) < 1e-18:
        return None
    inv = 1.0 / denom
    w1 = (v2x * v1y - v1x * v2y) * inv
    w2 = (v0x * v2y - v2x * v0y) * inv
    w0 = 1.0 - w1 - w2
    return (w0, w1, w2)


def _closest_point_on_triangle_3d(p, a, b, c):
    """Return clamped barycentric (w0, w1, w2) and squared 3D distance from p to triangle (a, b, c)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2])
    d2 = float(ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2])
    if d1 <= 0.0 and d2 <= 0.0:
        d = p - a
        return (1.0, 0.0, 0.0), float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    bp = p - b
    d3 = float(ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2])
    d4 = float(ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2])
    if d3 >= 0.0 and d4 <= d3:
        d = p - b
        return (0.0, 1.0, 0.0), float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3) if (d1 - d3) != 0.0 else 0.0
        q = a + v * ab
        d = p - q
        return (1.0 - v, v, 0.0), float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    cp = p - c
    d5 = float(ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2])
    d6 = float(ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2])
    if d6 >= 0.0 and d5 <= d6:
        d = p - c
        return (0.0, 0.0, 1.0), float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6) if (d2 - d6) != 0.0 else 0.0
        q = a + w * ac
        d = p - q
        return (1.0 - w, 0.0, w), float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom != 0.0 else 0.0
        q = b + w * (c - b)
        d = p - q
        return (0.0, 1.0 - w, w), float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    q = u * a + v * b + w * c
    d = p - q
    return (u, v, w), float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])


def _triangle_frames(p0, p1, p2):
    """Compute vectorized orthonormal local frames (T, B, N) for triangles (p0, p1, p2)."""
    import numpy as np

    e1 = p1 - p0
    e2 = p2 - p0
    e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
    t_axis = np.divide(e1, e1_len, out=np.zeros_like(e1), where=e1_len > 1e-12)
    n_raw = np.cross(e1, e2)
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    n_axis = np.divide(n_raw, n_len, out=np.zeros_like(n_raw), where=n_len > 1e-12)
    b_axis = np.cross(n_axis, t_axis)
    valid = (e1_len[:, 0] > 1e-12) & (n_len[:, 0] > 1e-12)
    return t_axis, b_axis, n_axis, valid


def _bind_target_to_source(target_world_pts, target_vert_uvs, src_world_pts_t0, src_tri_v, src_tri_uv):
    """Bind each target vertex to the best source triangle using UV+3D hybrid lookup with 3D fallback."""
    import numpy as np

    n_target = len(target_world_pts)
    n_src_tris = len(src_tri_v)
    if n_src_tris == 0:
        raise ValueError('Alembic garment cache contains no valid triangles for wrap transfer')

    bound_tri = np.full(n_target, -1, dtype=np.int64)
    bound_w = np.zeros((n_target, 3), dtype=np.float64)

    # 1. Primary UV + 3D hybrid lookup (handles thin folded layers AND overlapping UV islands).
    # Reject UV hits whose 3D rest distance is too large so repacked/different target UVs fall back to 3D.
    tri_pts = src_world_pts_t0[src_tri_v]  # (M, 3, 3)
    e3d = np.linalg.norm(tri_pts[:, 1] - tri_pts[:, 0], axis=1)
    med_3d = float(np.median(e3d[e3d > 1e-9])) if np.any(e3d > 1e-9) else 0.01
    uv_max_d2 = max(med_3d * 3.0, 0.01) ** 2

    if target_vert_uvs is not None and src_tri_uv is not None:
        valid_uv_mask = np.isfinite(src_tri_uv).all(axis=(1, 2))
        valid_uv_tris = np.flatnonzero(valid_uv_mask)
        if len(valid_uv_tris):
            uv_valid = src_tri_uv[valid_uv_tris]
            u_min = float(uv_valid[:, :, 0].min())
            u_max = float(uv_valid[:, :, 0].max())
            v_min = float(uv_valid[:, :, 1].min())
            v_max = float(uv_valid[:, :, 1].max())
            span_u = max(u_max - u_min, 1e-6)
            span_v = max(v_max - v_min, 1e-6)
            edge_lens = np.linalg.norm(uv_valid[:, 1] - uv_valid[:, 0], axis=1)
            med_uv = float(np.median(edge_lens[edge_lens > 1e-9])) if np.any(edge_lens > 1e-9) else 0.05
            cell_uv = max(med_uv * 2.0, max(span_u, span_v) / 256.0, 1e-4)
            inv_cell = 1.0 / cell_uv

            uv_bins = {}
            tu_min = uv_valid[:, :, 0].min(axis=1)
            tu_max = uv_valid[:, :, 0].max(axis=1)
            tv_min = uv_valid[:, :, 1].min(axis=1)
            tv_max = uv_valid[:, :, 1].max(axis=1)
            for idx, tri_id in enumerate(valid_uv_tris):
                ix0 = int(math.floor((tu_min[idx] - u_min) * inv_cell))
                ix1 = int(math.floor((tu_max[idx] - u_min) * inv_cell))
                iy0 = int(math.floor((tv_min[idx] - v_min) * inv_cell))
                iy1 = int(math.floor((tv_max[idx] - v_min) * inv_cell))
                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        uv_bins.setdefault((ix, iy), []).append(int(tri_id))

            eps = -1e-4
            for vid in range(n_target):
                uv_list = target_vert_uvs[vid]
                if not uv_list:
                    continue
                tp = target_world_pts[vid]
                best_d2 = float('inf')
                best_t = -1
                best_bary = None
                for u, v in uv_list:
                    ix = int(math.floor((u - u_min) * inv_cell))
                    iy = int(math.floor((v - v_min) * inv_cell))
                    cands = uv_bins.get((ix, iy))
                    if not cands:
                        continue
                    for tri_id in cands:
                        tuv = src_tri_uv[tri_id]
                        bary = _barycentric_2d(u, v, tuv[0], tuv[1], tuv[2])
                        if bary is None or bary[0] < eps or bary[1] < eps or bary[2] < eps:
                            continue
                        w0 = max(0.0, bary[0])
                        w1 = max(0.0, bary[1])
                        w2 = max(0.0, bary[2])
                        s = w0 + w1 + w2
                        if s <= 0.0:
                            continue
                        w0, w1, w2 = w0 / s, w1 / s, w2 / s
                        tv = src_tri_v[tri_id]
                        p_bary = (
                            w0 * src_world_pts_t0[tv[0]]
                            + w1 * src_world_pts_t0[tv[1]]
                            + w2 * src_world_pts_t0[tv[2]]
                        )
                        diff = tp - p_bary
                        d2 = float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
                        if d2 < best_d2:
                            best_d2 = d2
                            best_t = tri_id
                            best_bary = (w0, w1, w2)
                if best_t >= 0 and best_d2 <= uv_max_d2:
                    bound_tri[vid] = best_t
                    bound_w[vid] = best_bary

    # 2. 3D closest-surface fallback for any unbound vertices (e.g., curved UV edges, repacked or missing UVs).
    unbound = np.flatnonzero(bound_tri < 0)
    if len(unbound):
        bb_min = tri_pts.min(axis=(0, 1))
        bb_max = tri_pts.max(axis=(0, 1))
        max_span = float(np.max(bb_max - bb_min))
        cell_3d = max(med_3d * 2.0, max_span / 128.0, 1e-4)
        inv_3d = 1.0 / cell_3d

        voxels = {}
        t_min = tri_pts.min(axis=1)
        t_max = tri_pts.max(axis=1)
        for tri_id in range(n_src_tris):
            x0 = int(math.floor((t_min[tri_id, 0] - bb_min[0]) * inv_3d))
            x1 = int(math.floor((t_max[tri_id, 0] - bb_min[0]) * inv_3d))
            y0 = int(math.floor((t_min[tri_id, 1] - bb_min[1]) * inv_3d))
            y1 = int(math.floor((t_max[tri_id, 1] - bb_min[1]) * inv_3d))
            z0 = int(math.floor((t_min[tri_id, 2] - bb_min[2]) * inv_3d))
            z1 = int(math.floor((t_max[tri_id, 2] - bb_min[2]) * inv_3d))
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    for iz in range(z0, z1 + 1):
                        voxels.setdefault((ix, iy, iz), []).append(tri_id)

        centroids = tri_pts.mean(axis=1)
        for vid in unbound:
            tp = target_world_pts[vid]
            cx = int(math.floor((tp[0] - bb_min[0]) * inv_3d))
            cy = int(math.floor((tp[1] - bb_min[1]) * inv_3d))
            cz = int(math.floor((tp[2] - bb_min[2]) * inv_3d))
            cands = set()
            for radius in (1, 2, 4):
                for ix in range(cx - radius, cx + radius + 1):
                    for iy in range(cy - radius, cy + radius + 1):
                        for iz in range(cz - radius, cz + radius + 1):
                            bucket = voxels.get((ix, iy, iz))
                            if bucket:
                                cands.update(bucket)
                if cands:
                    break
            if not cands:
                # Fallback: pick nearest 16 triangle centroids globally.
                d2_cent = np.sum((centroids - tp) ** 2, axis=1)
                k = min(16, n_src_tris)
                cands = np.argpartition(d2_cent, k - 1)[:k].tolist()

            best_d2 = float('inf')
            best_t = -1
            best_bary = (1.0, 0.0, 0.0)
            for tri_id in cands:
                a, b, c = tri_pts[tri_id]
                bary, d2 = _closest_point_on_triangle_3d(tp, a, b, c)
                if d2 < best_d2:
                    best_d2 = d2
                    best_t = int(tri_id)
                    best_bary = bary
            bound_tri[vid] = best_t
            bound_w[vid] = best_bary

    # Compute local-frame rest offsets at t0 so rest pose matches target 100% identically.
    bound_verts = src_tri_v[bound_tri]  # (V_target, 3)
    p0 = src_world_pts_t0[bound_verts[:, 0]]
    p1 = src_world_pts_t0[bound_verts[:, 1]]
    p2 = src_world_pts_t0[bound_verts[:, 2]]
    p_bary_t0 = (
        bound_w[:, 0:1] * p0
        + bound_w[:, 1:2] * p1
        + bound_w[:, 2:3] * p2
    )
    delta0 = target_world_pts - p_bary_t0
    t0, b0, n0, valid0 = _triangle_frames(p0, p1, p2)
    c_t = np.where(valid0, np.sum(delta0 * t0, axis=1), 0.0)
    c_b = np.where(valid0, np.sum(delta0 * b0, axis=1), 0.0)
    c_n = np.where(valid0, np.sum(delta0 * n0, axis=1), 0.0)
    return bound_verts, bound_w, c_t[:, None], c_b[:, None], c_n[:, None]


def wrap_garment(upstream, path, settings, meters_per_unit, *, reload=False, apply_shading=True):
    """Transfer an animated Alembic garment cache onto target retopologized mesh(es) via UV+3D wrap."""
    import time as _time
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt
    from usd_graph import _open_alembic_source_stage, editable_instance_path, inherit_stage_metrics

    t0 = _time.perf_counter()

    if not isinstance(settings, dict) or Path(path).suffix.lower() != '.abc':
        raise ValueError('Choose a Marvelous Designer Alembic (.abc) garment cache')
    targets = settings.get('targetMeshPaths')
    if not isinstance(targets, list) or not 1 <= len(targets) <= 1000:
        raise ValueError('Choose one or more target garment meshes to deform')
    paths = sorted({_scene_prim_path(target) for target in targets})
    if len(paths) != len(targets):
        raise ValueError('Garment target mesh paths must be unique')
    start = settings.get('startFrame', 0)
    if type(start) not in (int, float) or not -1e9 <= start <= 1e9:
        raise ValueError('Invalid garment cache start frame')
    if type(meters_per_unit) not in (int, float) or not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError('Invalid Marvelous Designer cache units')
    subdivide = bool(settings.get('subdivide', False))
    smooth_normals = bool(settings.get('smoothNormals', False))

    target_entries = []
    seen_resolved = set()
    for target_path in paths:
        prim = _resolve_upstream_prim(
            upstream,
            target_path,
            lambda candidate: candidate.IsActive() and candidate.IsA(UsdGeom.Mesh),
            'Garment wrap target',
        )
        if not prim:
            raise ValueError(f'Garment wrap target is not an active mesh: {target_path}')
        resolved_path = prim.GetPath()
        if resolved_path in seen_resolved:
            raise ValueError('Garment target mesh paths must be unique')
        seen_resolved.add(resolved_path)
        binding = UsdSkel.BindingAPI(prim)
        if binding.GetInheritedSkeleton() or binding.GetBlendShapesAttr().HasAuthoredValueOpinion():
            raise ValueError('Choose a baked garment mesh without a skeleton or blend shapes for Alembic wrap transfer')
        mesh = UsdGeom.Mesh(prim)
        topo = _topology(mesh, start)
        if not topo:
            raise ValueError(f'Garment wrap target has invalid polygon topology: {resolved_path}')
        if any(attr.ValueMightBeTimeVarying() for attr in (mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr())):
            raise ValueError('Garment wrap target must have fixed polygon topology')
        target_entries.append((resolved_path, prim, mesh, topo))

    resolved_paths = [entry[0] for entry in target_entries]
    wrap_cache_key = None
    abc_stamp = _md_file_stamp(path)
    if abc_stamp is not None:
        try:
            import prim_item_cache as _pic
            dep_fp = _pic.fingerprint_prims(upstream, [str(p) for p in resolved_paths], include_skel=False)
            uv_sig = []
            for _, prim, mesh, _ in target_entries:
                pvs = UsdGeom.PrimvarsAPI(mesh)
                uv_found = None
                for pv_name in ('st', 'uv', 'UVMap', 'map1'):
                    cand = pvs.GetPrimvar(pv_name)
                    if cand and cand.HasValue():
                        raw_uv = cand.ComputeFlattened(start)
                        if raw_uv is not None and len(raw_uv):
                            arr_uv = np.asarray(raw_uv, dtype=np.float32)
                            uv_found = (pv_name, len(arr_uv), hashlib.sha256(arr_uv.tobytes()).hexdigest()[:16])
                            break
                uv_sig.append((uv_found, len(_xform_samples(prim))))
            wrap_cache_key = _pic.make_item_key(
                'md_wrap',
                ','.join(str(p) for p in resolved_paths[:8]) + (f'+{len(resolved_paths)}' if len(resolved_paths) > 8 else ''),
                {
                    'abc': abc_stamp,
                    'settings': settings,
                    'mpu_in': float(meters_per_unit),
                    'mpu_stage': float(UsdGeom.GetStageMetersPerUnit(upstream)),
                    'up': str(UsdGeom.GetStageUpAxis(upstream)),
                    'apply_shading': bool(apply_shading),
                    'pre_start': float(upstream.GetStartTimeCode()) if upstream.GetStartTimeCode() < start else None,
                    'uvs': uv_sig,
                },
                dep_fp,
            )
            if not reload:
                cached_delta = _pic.get_cached_layer('md_wrap', wrap_cache_key)
                if cached_delta is not None:
                    stage, out_layer = _md_cache_compose_hit(upstream, cached_delta)
                    return stage, [upstream, cached_delta, out_layer, stage], resolved_paths
        except Exception:
            wrap_cache_key = None

    archive = _open_alembic_source_stage(path, reload=reload)
    src_meshes = []
    all_times = set()
    for prim in archive.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        times = set(mesh.GetPointsAttr().GetTimeSamples())
        times.update(_xform_samples(prim))
        all_times.update(times)
        src_meshes.append(mesh)
    if not src_meshes:
        raise ValueError('The Alembic archive contains no garment meshes')

    first = min(all_times) if all_times else archive.GetStartTimeCode()
    last = max(all_times) if all_times else first
    sorted_times = sorted(all_times) if all_times else [first]

    # Build unified source triangle pool across all Alembic meshes at frame `first`.
    conversion = Gf.Matrix4d().SetScale(meters_per_unit / UsdGeom.GetStageMetersPerUnit(upstream))
    src_point_counts = []
    src_world_t0_parts = []
    src_tri_v_parts = []
    src_tri_uv_parts = []
    any_src_uv = False
    vert_offset = 0

    for mesh in src_meshes:
        tc_first = Usd.TimeCode(first)
        pts = mesh.GetPointsAttr().Get(tc_first)
        counts = mesh.GetFaceVertexCountsAttr().Get(tc_first)
        indices = mesh.GetFaceVertexIndicesAttr().Get(tc_first)
        if not pts or not counts or not indices:
            src_point_counts.append(0)
            continue
        pts_arr = np.asarray(pts, dtype=np.float64)
        counts_arr = np.asarray(counts, dtype=np.int64)
        indices_arr = np.asarray(indices, dtype=np.int64)
        if int(counts_arr.sum()) != len(indices_arr) or np.any(counts_arr < 3):
            raise ValueError(f'Invalid Alembic polygon topology: {mesh.GetPath()}')
        src_world = UsdGeom.XformCache(tc_first).GetLocalToWorldTransform(mesh.GetPrim())
        mat = np.asarray(src_world * conversion, dtype=np.float64)
        world_pts = pts_arr @ mat[:3, :3] + mat[3, :3]
        src_world_t0_parts.append(world_pts)
        src_point_counts.append(len(pts_arr))

        corner_uvs = _extract_corner_uvs(mesh, len(pts_arr), len(indices_arr), indices_arr, tc_first)
        if corner_uvs is not None:
            any_src_uv = True

        # Fan-triangulate source polygons.
        tri_v = []
        tri_uv = []
        off = 0
        for c in counts_arr:
            c0 = off
            for k in range(1, c - 1):
                c1 = off + k
                c2 = off + k + 1
                tri_v.append((indices_arr[c0] + vert_offset, indices_arr[c1] + vert_offset, indices_arr[c2] + vert_offset))
                if corner_uvs is not None:
                    tri_uv.append((corner_uvs[c0], corner_uvs[c1], corner_uvs[c2]))
                else:
                    tri_uv.append(((math.nan, math.nan), (math.nan, math.nan), (math.nan, math.nan)))
            off += c
        if tri_v:
            src_tri_v_parts.append(np.asarray(tri_v, dtype=np.int64))
            src_tri_uv_parts.append(np.asarray(tri_uv, dtype=np.float64))
        vert_offset += len(pts_arr)

    if not src_tri_v_parts:
        raise ValueError('The Alembic archive contains no valid garment triangles')
    src_world_pts_t0 = np.concatenate(src_world_t0_parts, axis=0)
    src_tri_v = np.concatenate(src_tri_v_parts, axis=0)
    src_tri_uv = np.concatenate(src_tri_uv_parts, axis=0) if any_src_uv else None

    # Bind each target mesh to the unified source triangle pool at rest frame (start <-> first).
    bindings = []
    for target_path, target_prim, target_mesh, (pt_count, t_counts, t_indices) in target_entries:
        tc_start = Usd.TimeCode(start)
        rest_pts = np.asarray(target_mesh.GetPointsAttr().Get(tc_start), dtype=np.float64)
        target_world = UsdGeom.XformCache(tc_start).GetLocalToWorldTransform(target_prim)
        t_mat = np.asarray(target_world, dtype=np.float64)
        target_world_pts = rest_pts @ t_mat[:3, :3] + t_mat[3, :3]

        t_corners = np.asarray(target_mesh.GetFaceVertexIndicesAttr().Get(tc_start), dtype=np.int64)
        corner_uvs = _extract_corner_uvs(target_mesh, pt_count, len(t_corners), t_corners, tc_start)
        vert_uvs = None
        if corner_uvs is not None:
            vert_uvs = [[] for _ in range(pt_count)]
            seen = [set() for _ in range(pt_count)]
            for c_idx, vid in enumerate(t_corners):
                u, v = float(corner_uvs[c_idx, 0]), float(corner_uvs[c_idx, 1])
                key = (round(u, 5), round(v, 5))
                if key not in seen[vid]:
                    seen[vid].add(key)
                    vert_uvs[vid].append((u, v))

        bound = _bind_target_to_source(target_world_pts, vert_uvs, src_world_pts_t0, src_tri_v, src_tri_uv)
        bindings.append((target_path, target_prim, target_mesh, pt_count, bound))

    ratio = upstream.GetTimeCodesPerSecond() / archive.GetTimeCodesPerSecond()
    end = start + (last - first) * ratio
    sample_pairs = {start + (t - first) * ratio: t for t in sorted_times}
    for _, target_prim, _, _, _ in bindings:
        for t in _xform_samples(target_prim):
            if start < t < end:
                sample_pairs.setdefault(t, first + (t - start) / ratio)

    layer = Sdf.Layer.CreateAnonymous('md-garment-wrap.usda')
    layer.subLayerPaths = [upstream.GetRootLayer().identifier]
    stage = Usd.Stage.Open(layer)
    inherit_stage_metrics(stage, upstream)
    default_prim = upstream.GetDefaultPrim()
    if default_prim:
        stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))
    stage.SetStartTimeCode(min(upstream.GetStartTimeCode(), start))
    stage.SetEndTimeCode(max(upstream.GetEndTimeCode(), end))

    out_targets = []
    for target_path, target_prim, target_mesh, pt_count, bound in bindings:
        out_mesh = UsdGeom.Mesh(editable_instance_path(stage, target_path))
        # Normals authored for the rest mesh are invalid after point deformation.
        out_mesh.GetNormalsAttr().Block()
        if UsdGeom.PrimvarsAPI(out_mesh).FindPrimvarWithInheritance('normals'):
            UsdGeom.PrimvarsAPI(out_mesh).BlockPrimvar('normals')
        if apply_shading and subdivide:
            out_mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.catmullClark)
            out_mesh.CreateInterpolateBoundaryAttr().Set(UsdGeom.Tokens.edgeAndCorner)
            out_mesh.CreateFaceVaryingLinearInterpolationAttr().Set(UsdGeom.Tokens.cornersPlus1)
        else:
            out_mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

        points_attr = out_mesh.GetPointsAttr()
        extent_attr = out_mesh.GetExtentAttr()
        if upstream.GetStartTimeCode() < start:
            pre_start = start - Usd.TimeCode.SafeStep(max(1, abs(start)))
            pre_times = {t for t in target_mesh.GetPointsAttr().GetTimeSamples() if t < pre_start}
            pre_times.update((min(upstream.GetStartTimeCode(), pre_start), pre_start))
            for t in sorted(pre_times):
                pre_pts = np.asarray(target_mesh.GetPointsAttr().Get(t), dtype=np.float32)
                points_attr.Set(Vt.Vec3fArray.FromNumpy(pre_pts), t)
                extent_attr.Set(Vt.Vec3fArray.FromNumpy(np.stack([pre_pts.min(axis=0), pre_pts.max(axis=0)])), t)
        out_targets.append((target_prim, pt_count, bound, points_attr, extent_attr))

    for target_time, source_time in sorted(sample_pairs.items()):
        tc_src = Usd.TimeCode(source_time)
        frame_parts = []
        for mesh, expected_count in zip(src_meshes, src_point_counts):
            if expected_count == 0:
                continue
            pts = mesh.GetPointsAttr().Get(tc_src)
            if pts is None or len(pts) != expected_count:
                raise ValueError('Alembic garment vertex count changes during playback')
            src_world = UsdGeom.XformCache(tc_src).GetLocalToWorldTransform(mesh.GetPrim())
            mat = np.asarray(src_world * conversion, dtype=np.float64)
            frame_parts.append(np.asarray(pts, dtype=np.float64) @ mat[:3, :3] + mat[3, :3])
        src_world_pts = np.concatenate(frame_parts, axis=0)

        tc_dst = Usd.TimeCode(target_time)
        for target_prim, pt_count, (bound_verts, bound_w, c_t, c_b, c_n), points_attr, extent_attr in out_targets:
            p0 = src_world_pts[bound_verts[:, 0]]
            p1 = src_world_pts[bound_verts[:, 1]]
            p2 = src_world_pts[bound_verts[:, 2]]
            p_bary = bound_w[:, 0:1] * p0 + bound_w[:, 1:2] * p1 + bound_w[:, 2:3] * p2
            t_ax, b_ax, n_ax, valid = _triangle_frames(p0, p1, p2)
            offset_world = np.where(valid[:, None], c_t * t_ax + c_b * b_ax + c_n * n_ax, 0.0)
            world_out = p_bary + offset_world

            target_world = UsdGeom.XformCache(tc_dst).GetLocalToWorldTransform(target_prim)
            if abs(target_world.GetDeterminant()) < 1e-15:
                raise ValueError(f'Garment wrap target has a singular transform at frame {target_time:g}')
            inv_mat = np.asarray(target_world.GetInverse(), dtype=np.float64)
            local_out = (world_out @ inv_mat[:3, :3] + inv_mat[3, :3]).astype(np.float32)
            if local_out.shape != (pt_count, 3) or not np.isfinite(local_out).all():
                raise ValueError(f'Garment wrap produced invalid point coordinates at frame {target_time:g}')
            points_attr.Set(Vt.Vec3fArray.FromNumpy(local_out), target_time)
            extent_attr.Set(Vt.Vec3fArray.FromNumpy(np.stack([local_out.min(axis=0), local_out.max(axis=0)])), target_time)

    if apply_shading and smooth_normals and not subdivide:
        for target_path in resolved_paths:
            _apply_mesh_shading(UsdGeom.Mesh.Get(stage, target_path), subdivide=False, smooth_normals=True)

    if wrap_cache_key is not None:
        try:
            _md_cache_store('md_wrap', wrap_cache_key, layer, stage, _time.perf_counter() - t0)
        except Exception:
            pass
    return stage, [upstream, archive, layer, stage], resolved_paths


def apply_garment_shading(stage, settings, *, root_paths=None):
    """Apply Catmull-Clark or hemisphere-safe smooth normals to meshes under root_paths."""
    from pxr import Sdf, Usd, UsdGeom
    from usd_graph import editable_instance_path, inherit_stage_metrics

    subdivide = bool(settings.get('subdivide', False))
    smooth_normals = bool(settings.get('smoothNormals', False))
    if not subdivide and not smooth_normals:
        return stage

    layer = Sdf.Layer.CreateAnonymous('md-garment-shading.usda')
    layer.subLayerPaths = [stage.GetRootLayer().identifier]
    result = Usd.Stage.Open(layer)
    inherit_stage_metrics(result, stage)
    if stage.GetDefaultPrim():
        result.SetDefaultPrim(result.GetPrimAtPath(stage.GetDefaultPrim().GetPath()))

    roots = list(root_paths) if root_paths else [None]
    visited = set()
    for root in roots:
        if root is None:
            prims = result.Traverse(Usd.TraverseInstanceProxies())
        else:
            root_prim = result.GetPrimAtPath(root)
            prims = Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()) if root_prim else []
        for prim in prims:
            if not prim.IsA(UsdGeom.Mesh) or prim.GetPath() in visited:
                continue
            visited.add(prim.GetPath())
            if prim.IsInstanceProxy():
                prim = editable_instance_path(result, prim.GetPath())
            _apply_mesh_shading(UsdGeom.Mesh(prim), subdivide=subdivide, smooth_normals=smooth_normals)
    return result


def _prepare_normal_topology(counts, corners):
    import numpy as np

    counts_arr = np.asarray(counts, dtype=np.int64)
    corners_arr = np.asarray(corners, dtype=np.int64)
    face_starts = np.cumsum(counts_arr) - counts_arr
    corner_starts = np.repeat(face_starts, counts_arr)
    corner_ends = np.repeat(face_starts + counts_arr - 1, counts_arr)
    corner_ids = np.arange(len(corners_arr), dtype=np.int64)
    next_corners = np.where(corner_ids == corner_ends, corner_starts, corner_ids + 1)
    return counts_arr, corners_arr, face_starts, corner_starts, next_corners


def _compute_smooth_face_varying_normals(
    points, counts_arr, corners_arr, face_starts, corner_starts, next_corners, sign, cos_threshold=0.25,
):
    """Compute hemisphere-safe auto-smooth faceVarying normals (welding coincident positions)."""
    import numpy as np

    anchored = points[corners_arr] - points[corners_arr[corner_starts]]
    face_normals = np.add.reduceat(
        np.cross(anchored, anchored[next_corners]), face_starts,
    ) * sign
    fn_len = np.linalg.norm(face_normals, axis=1, keepdims=True)
    unit_fn = np.divide(face_normals, fn_len, out=np.zeros_like(face_normals), where=fn_len > 1e-12)

    # Weld coincident 3D positions so unwelded MD quad strips shade smoothly across seams.
    bbox_span = float(np.max(points.max(axis=0) - points.min(axis=0))) if len(points) else 0.0
    eps = max(bbox_span * 1e-5, 1e-6)
    quantized = np.round(points / eps).astype(np.int64)
    _, welded_ids = np.unique(quantized, axis=0, return_inverse=True)
    welded_count = int(welded_ids.max()) + 1 if len(welded_ids) else 0
    welded_corners = welded_ids[corners_arr]
    face_of_corner = np.repeat(np.arange(len(counts_arr), dtype=np.int64), counts_arr)

    welded_normals = np.column_stack([
        np.bincount(welded_corners, weights=face_normals[face_of_corner, ch], minlength=welded_count)
        for ch in range(3)
    ])
    w_len = np.linalg.norm(welded_normals, axis=1, keepdims=True)
    unit_welded = np.divide(welded_normals, w_len, out=np.zeros_like(welded_normals), where=w_len > 1e-12)

    # Fast path: corners whose welded vertex has all incident faces within the smooth angle threshold.
    corner_normals = unit_welded[welded_corners].copy()
    corner_dots = np.sum(unit_fn[face_of_corner] * corner_normals, axis=1)
    bad_corners = (corner_dots < cos_threshold) | (w_len[welded_corners, 0] <= 1e-12)

    if np.any(bad_corners):
        split_welded = np.zeros(welded_count, dtype=bool)
        split_welded[welded_corners[bad_corners]] = True
        affected = np.flatnonzero(split_welded[welded_corners])
        aff_w = welded_corners[affected]
        order = np.argsort(aff_w, kind='mergesort')
        sorted_corners = affected[order]
        sorted_w = aff_w[order]
        _, group_starts, group_counts = np.unique(sorted_w, return_index=True, return_counts=True)

        for start, count in zip(group_starts, group_counts):
            c_idx = sorted_corners[start:start + count]
            f_idx = face_of_corner[c_idx]
            u_f = unit_fn[f_idx]      # (k, 3)
            w_f = face_normals[f_idx] # (k, 3)
            # Pairwise dot products among faces incident to this welded vertex.
            mask = (u_f @ u_f.T) >= cos_threshold
            accum = mask @ w_f        # (k, 3)
            a_len = np.linalg.norm(accum, axis=1, keepdims=True)
            unit_accum = np.divide(accum, a_len, out=u_f.copy(), where=a_len > 1e-12)
            corner_normals[c_idx] = unit_accum

    return corner_normals.astype(np.float32)


def _apply_mesh_shading(mesh, *, subdivide=False, smooth_normals=False):
    import numpy as np
    from pxr import Usd, UsdGeom, Vt

    primvars = UsdGeom.PrimvarsAPI(mesh)
    if subdivide:
        mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.catmullClark)
        mesh.CreateInterpolateBoundaryAttr().Set(UsdGeom.Tokens.edgeAndCorner)
        mesh.CreateFaceVaryingLinearInterpolationAttr().Set(UsdGeom.Tokens.cornersPlus1)
        mesh.GetNormalsAttr().Block()
        if primvars.FindPrimvarWithInheritance('normals'):
            primvars.BlockPrimvar('normals')
        return

    if not smooth_normals:
        return

    mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    if primvars.FindPrimvarWithInheritance('normals'):
        primvars.BlockPrimvar('normals')
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    normals_attr = mesh.GetNormalsAttr()
    normals_attr.ClearDefault()

    points_attr = mesh.GetPointsAttr()
    counts_attr = mesh.GetFaceVertexCountsAttr()
    indices_attr = mesh.GetFaceVertexIndicesAttr()
    orient_attr = mesh.GetOrientationAttr()

    point_times = points_attr.GetTimeSamples()
    default_pts = points_attr.Get()
    samples = [Usd.TimeCode.Default()] if default_pts is not None else []
    samples.extend(Usd.TimeCode(t) for t in point_times)
    if not samples:
        return

    # Cache static topology preparation when topology is not time-varying.
    topo_varying = counts_attr.ValueMightBeTimeVarying() or indices_attr.ValueMightBeTimeVarying()
    cached_topo = None
    if not topo_varying:
        counts = counts_attr.Get(samples[0])
        indices = indices_attr.Get(samples[0])
        if not counts or not indices:
            return
        cached_topo = _prepare_normal_topology(counts, indices)

    for time in samples:
        pts = points_attr.Get(time)
        if pts is None or not len(pts):
            continue
        if topo_varying:
            counts = counts_attr.Get(time)
            indices = indices_attr.Get(time)
            if not counts or not indices:
                continue
            topo = _prepare_normal_topology(counts, indices)
        else:
            topo = cached_topo
        counts_arr, corners_arr, face_starts, corner_starts, next_corners = topo
        pts_arr = np.asarray(pts, dtype=np.float64)
        if int(counts_arr.sum()) != len(corners_arr) or (len(corners_arr) and corners_arr.max() >= len(pts_arr)):
            continue
        sign = -1.0 if orient_attr.Get(time) == UsdGeom.Tokens.leftHanded else 1.0
        smooth = _compute_smooth_face_varying_normals(
            pts_arr, counts_arr, corners_arr, face_starts, corner_starts, next_corners, sign,
        )
        normals_attr.Set(Vt.Vec3fArray.FromNumpy(smooth), time)
