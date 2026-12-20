"""Add a polygon shell to a pulled garment in a private USD layer."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt


@dataclass
class RimTopology:
    rings: np.ndarray
    starts: np.ndarray
    ends: np.ndarray


@dataclass
class ShellTopology:
    counts: np.ndarray
    indices: np.ndarray
    source_points: np.ndarray
    source_faces: np.ndarray
    source_corners: np.ndarray
    point_offsets: np.ndarray
    face_starts: np.ndarray
    corner_starts: np.ndarray
    next_corners: np.ndarray
    skin_corners: int
    rim: RimTopology | None


def _setting_number(settings, name, minimum, maximum):
    value = settings.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Garment solidify {name} must be numeric.")
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"Garment solidify {name} must be between {minimum} and {maximum}.")
    return value


def _static_topology(attribute):
    times = attribute.GetTimeSamples()
    values = attribute.Get()
    if values is None and times:
        values = attribute.Get(times[0])
    if any(attribute.Get(time) != values for time in times):
        raise ValueError("Garment solidify requires fixed mesh topology across frames.")
    return values


def _length_normalized(vectors):
    lengths = np.linalg.norm(vectors, axis=1)
    return np.divide(vectors, lengths[:, None], out=np.zeros_like(vectors), where=lengths[:, None] > 0)


def _shell_topology(counts, corners, point_count, thickness, offset, edge_mode, segments):
    faces = np.arange(len(counts), dtype=np.int64)
    points = np.arange(point_count, dtype=np.int64)
    source_corners = np.arange(len(corners), dtype=np.int64)
    face_start = np.cumsum(counts) - counts
    corner_start = np.repeat(face_start, counts)
    corner_end = np.repeat(face_start + counts - 1, counts)
    next_corners = np.where(source_corners == corner_end, corner_start, source_corners + 1)
    front = thickness * (offset + 1) / 2
    back = front - thickness
    count_parts = [counts]
    index_parts = [corners]
    point_parts = [points]
    face_parts = [faces]
    corner_parts = [source_corners]
    offset_parts = [np.full(point_count, front)]
    has_back = edge_mode != "rimOnly"
    if has_back:
        reversed_corners = corner_start + corner_end - source_corners
        count_parts.append(counts)
        index_parts.append(corners[reversed_corners] + point_count)
        point_parts.append(points)
        face_parts.append(faces)
        corner_parts.append(reversed_corners)
        offset_parts.append(np.full(point_count, back))

    rim = None
    if edge_mode != "open":
        edge_end = corners[next_corners]
        edge_keys = np.minimum(corners, edge_end) * point_count + np.maximum(corners, edge_end)
        _, first_edges, uses = np.unique(edge_keys, return_index=True, return_counts=True)
        boundary = first_edges[uses == 1]
        edge_count = len(boundary)
        if edge_count:
            boundary_ends = next_corners[boundary]
            boundary_points, ring_lookup = np.unique(
                np.concatenate((corners[boundary], corners[boundary_ends])), return_inverse=True,
            )
            starts, ends = np.split(ring_lookup, 2)
            rings = [boundary_points]
            next_point = point_count * (2 if has_back else 1)
            for segment in range(1, segments + 1):
                if segment == segments and has_back:
                    rings.append(boundary_points + point_count)
                else:
                    rings.append(np.arange(next_point, next_point + len(boundary_points)))
                    next_point += len(boundary_points)
                    point_parts.append(boundary_points)
                    angle = math.pi * segment / segments
                    offset_parts.append(np.full(len(boundary_points), front - thickness * (1 - math.cos(angle)) / 2))

            rim_faces = np.searchsorted(face_start, boundary, side="right") - 1
            rim_corners = np.column_stack((boundary_ends, boundary, boundary, boundary_ends)).ravel()
            for outer, inner in zip(rings, rings[1:]):
                count_parts.append(np.full(edge_count, 4))
                index_parts.append(np.column_stack((outer[ends], outer[starts], inner[starts], inner[ends])).ravel())
                face_parts.append(rim_faces)
                corner_parts.append(rim_corners)
            rim = RimTopology(np.stack(rings), starts, ends)

    return ShellTopology(
        np.concatenate(count_parts), np.concatenate(index_parts), np.concatenate(point_parts),
        np.concatenate(face_parts), np.concatenate(corner_parts), np.concatenate(offset_parts),
        face_start, corner_start, next_corners,
        len(corners) * (2 if has_back else 1), rim,
    )


def _round_rim(rim, shell, points, world_normals, linear, inverse, thickness, orientation):
    boundary = rim.rings[0]
    skin_normals = world_normals[boundary]
    world_edges = (points[boundary[rim.ends]] - points[boundary[rim.starts]]) @ linear
    edge_normals = _length_normalized(np.cross(
        world_edges, skin_normals[rim.starts] + skin_normals[rim.ends],
    )) * orientation
    outward = np.zeros_like(skin_normals)
    np.add.at(outward, rim.starts, edge_normals)
    np.add.at(outward, rim.ends, edge_normals)
    outward -= np.sum(outward * skin_normals, axis=1, keepdims=True) * skin_normals
    outward = _length_normalized(outward)

    # Use a shallow elliptical profile whose endpoints are tangent to the skins.
    angle = np.linspace(0, math.pi, len(rim.rings))
    radius = thickness / 4
    shell[rim.rings[1:-1]] += np.sin(angle[1:-1])[:, None, None] * radius * (outward @ inverse)
    world_profile_normals = (
        np.cos(angle)[:, None, None] * radius * skin_normals
        + np.sin(angle)[:, None, None] * (thickness / 2) * outward
    )
    local_normals = _length_normalized((world_profile_normals @ linear.T).reshape(-1, 3))
    local_normals = local_normals.reshape(world_profile_normals.shape)
    return np.stack((
        local_normals[:-1, rim.ends], local_normals[:-1, rim.starts],
        local_normals[1:, rim.starts], local_normals[1:, rim.ends],
    ), axis=2).reshape(-1, 3)


def _primvar_fingerprint(mesh):
    """Include the actual remapped data in the shell cache identity."""
    digest = hashlib.sha256()
    attributes = []
    for primvar in UsdGeom.PrimvarsAPI(mesh).GetPrimvarsWithValues():
        digest.update(repr((
            str(primvar.GetPrimvarName()), str(primvar.GetInterpolation()),
            primvar.GetElementSize(), primvar.IsIndexed(),
        )).encode("utf-8"))
        attributes.append(primvar.GetAttr())
        if primvar.IsIndexed():
            attributes.append(primvar.GetIndicesAttr())
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        digest.update(str(subset.GetElementTypeAttr().Get()).encode("utf-8"))
        attributes.append(subset.GetIndicesAttr())
    for attr in attributes:
        digest.update(str(attr.GetPath()).encode("utf-8"))
        for time in [Usd.TimeCode.Default(), *attr.GetTimeSamples()]:
            digest.update(str(time).encode("utf-8"))
            values = attr.Get(time)
            array = np.asarray(values)
            if array.dtype.kind in "biuf":
                digest.update(repr((array.shape, str(array.dtype))).encode("utf-8"))
                digest.update(array.tobytes())
            else:
                digest.update(str(values).encode("utf-8"))
    return digest.hexdigest()


def _remap_primvars_and_subsets(mesh, output, topology, source_sizes):
    mappings = {
        "vertex": (topology.source_points, source_sizes[0]),
        "varying": (topology.source_points, source_sizes[0]),
        "uniform": (topology.source_faces, source_sizes[1]),
        "faceVarying": (topology.source_corners, source_sizes[2]),
    }
    out_primvars = UsdGeom.PrimvarsAPI(output)
    for primvar in UsdGeom.PrimvarsAPI(mesh).GetPrimvarsWithValues():
        target = out_primvars.GetPrimvar(primvar.GetPrimvarName())
        if primvar.GetPrimvarName() == "normals":
            target.GetAttr().Block()
            continue
        mapping = mappings.get(primvar.GetInterpolation())
        if mapping is None:
            continue
        indices, source_size = mapping
        if primvar.IsIndexed():
            source_attr, target_attr = primvar.GetIndicesAttr(), target.GetIndicesAttr()
            stride = 1
        else:
            source_attr, target_attr = primvar.GetAttr(), target.GetAttr()
            stride = primvar.GetElementSize()
        if stride > 1:
            indices = (indices[:, None] * stride + np.arange(stride)).ravel()
        for time in [Usd.TimeCode.Default(), *source_attr.GetTimeSamples()]:
            values = source_attr.Get(time)
            if values is None:
                continue
            if len(values) != source_size * stride:
                raise ValueError(f"Cannot solidify garment with inconsistent primvar {source_attr.GetPath()}.")
            array_type = type(values)
            if hasattr(array_type, "FromNumpy") and np.asarray(values).dtype.kind in "biuf":
                remapped = array_type.FromNumpy(np.asarray(values)[indices])
            else:
                remapped = array_type([values[int(i)] for i in indices])
            target_attr.Set(remapped, time)

    subset_mappings = {"face": topology.source_faces, "point": topology.source_points}
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        mapping = subset_mappings.get(subset.GetElementTypeAttr().Get())
        if mapping is None:
            raise ValueError(f"Garment solidify supports face and point subsets: {subset.GetPath()}.")
        target = UsdGeom.Subset.Get(output.GetPrim().GetStage(), subset.GetPath())
        source = subset.GetIndicesAttr()
        for time in [Usd.TimeCode.Default(), *source.GetTimeSamples()]:
            values = source.Get(time)
            if values is not None:
                indices = np.flatnonzero(np.isin(mapping, np.asarray(values)))
                target.GetIndicesAttr().Set(Vt.IntArray.FromNumpy(indices.astype(np.int32)), time)


def _solidify_mesh(mesh, output, thickness, offset, edge_mode, segments):
    face_counts = _static_topology(mesh.GetFaceVertexCountsAttr())
    if face_counts is None or not len(face_counts):
        return
    face_indices = _static_topology(mesh.GetFaceVertexIndicesAttr())
    if face_indices is None:
        raise ValueError(f"Missing point indices for garment solidify: {mesh.GetPath()}.")
    counts = np.asarray(face_counts, dtype=np.int64)
    corners = np.asarray(face_indices, dtype=np.int64)
    source = mesh.GetPointsAttr()
    point_times = source.GetTimeSamples()
    default_points = source.Get()
    points = default_points if default_points is not None else source.Get(point_times[0]) if point_times else None
    if points is None or not len(points) or np.any(counts < 3) or counts.sum() != len(corners):
        raise ValueError(f"Invalid polygon mesh for garment solidify: {mesh.GetPath()}.")
    point_count = len(points)
    if corners.min() < 0 or corners.max() >= point_count:
        raise ValueError(f"Invalid point indices for garment solidify: {mesh.GetPath()}.")
    topology = _shell_topology(counts, corners, point_count, thickness, offset, edge_mode, segments)
    out_counts = Vt.IntArray.FromNumpy(topology.counts.astype(np.int32))
    out_indices = Vt.IntArray.FromNumpy(topology.indices.astype(np.int32))
    output.GetFaceVertexCountsAttr().Set(out_counts)
    for t in mesh.GetFaceVertexCountsAttr().GetTimeSamples():
        output.GetFaceVertexCountsAttr().Set(out_counts, t)
    output.GetFaceVertexIndicesAttr().Set(out_indices)
    for t in mesh.GetFaceVertexIndicesAttr().GetTimeSamples():
        output.GetFaceVertexIndicesAttr().Set(out_indices, t)
    output.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    output.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    _remap_primvars_and_subsets(mesh, output, topology, (point_count, len(counts), len(corners)))

    sign = -1 if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded else 1
    times = set(point_times)
    prim = mesh.GetPrim()
    while prim and not prim.IsPseudoRoot():
        transformable = UsdGeom.Xformable(prim)
        if transformable:
            times.update(transformable.GetTimeSamples())
        prim = prim.GetParent()

    samples = [Usd.TimeCode.Default()] if default_points is not None else []
    samples.extend(Usd.TimeCode(time) for time in sorted(times))
    for time in samples:
        local_points = np.asarray(source.Get(time), dtype=np.float64)
        if local_points.shape != (point_count, 3) or not np.isfinite(local_points).all():
            raise ValueError(f"Garment solidify requires a fixed point count and finite points: {mesh.GetPath()}.")
        matrix = UsdGeom.XformCache(time).GetLocalToWorldTransform(mesh.GetPrim())
        linear = np.asarray(matrix)[:3, :3]
        try:
            inverse = np.linalg.inv(linear)
        except np.linalg.LinAlgError as error:
            raise ValueError(f"Garment solidify cannot use a singular transform: {mesh.GetPath()}.") from error

        anchored = local_points[corners] - local_points[corners[topology.corner_starts]]
        face_normals = np.add.reduceat(
            np.cross(anchored, anchored[topology.next_corners]), topology.face_starts,
        )
        vertex_normals = np.column_stack([
            np.bincount(corners, weights=np.repeat(channel, counts), minlength=point_count)
            for channel in face_normals.T
        ]) * sign
        world_normals = _length_normalized(vertex_normals @ inverse.T)
        directions = (world_normals @ inverse)[topology.source_points]
        shell = local_points[topology.source_points] + directions * topology.point_offsets[:, None]
        rim_normals = None
        if topology.rim is not None:
            if segments > 1:
                orientation = sign * math.copysign(1, np.linalg.det(linear))
                rim_normals = _round_rim(
                    topology.rim, shell, local_points, world_normals, linear, inverse, thickness, orientation,
                )
            else:
                quads = shell[topology.indices[topology.skin_corners:]].reshape(-1, 4, 3)
                flat = _length_normalized(np.cross(quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 0]))
                rim_normals = np.repeat(flat * sign, 4, axis=0)
        output.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(shell.astype(np.float32)), time)
        extent = np.stack((shell.min(axis=0), shell.max(axis=0))).astype(np.float32)
        output.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent), time)

        front_normals = _length_normalized(vertex_normals)[corners]
        normals = [front_normals]
        if edge_mode != "rimOnly":
            normals.append(-front_normals[topology.source_corners[len(corners):topology.skin_corners]])
        if rim_normals is not None:
            normals.append(rim_normals)
        output.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.concatenate(normals).astype(np.float32)), time)


def solidify_garment(garment, settings, *, root_path=None):
    import time as _time
    from usd_graph import inherit_stage_metrics

    if not isinstance(settings, dict):
        raise ValueError("Invalid garment solidify settings.")
    thickness_mm = _setting_number(settings, "thicknessMm", 0, 1000)
    offset = _setting_number(settings, "offset", -1, 1)
    edge_mode = settings.get("edgeMode")
    segments = _setting_number(settings, "rimSegments", 1, 8)
    if edge_mode not in ("closed", "open", "rimOnly") or not isinstance(segments, int):
        raise ValueError("Invalid garment solidify edge settings.")
    if not thickness_mm:
        return garment

    mpu = float(UsdGeom.GetStageMetersPerUnit(garment))
    thickness = thickness_mm * 0.001 / mpu
    prims = (garment.Traverse(Usd.TraverseInstanceProxies()) if root_path is None
             else Usd.PrimRange(garment.GetPrimAtPath(root_path), Usd.TraverseInstanceProxies()))
    mesh_prims = []
    for prim in prims:
        if prim.IsA(UsdGeom.Mesh):
            if prim.IsInstanceProxy() or prim.IsInstance():
                raise ValueError(f"Garment solidify requires editable mesh prims: {prim.GetPath()}.")
            mesh_prims.append(prim)

    t0 = _time.perf_counter()
    cache_key = None
    if mesh_prims:
        try:
            import prim_item_cache as _pic
            mesh_paths = [str(p.GetPath()) for p in mesh_prims]
            dep_fp = _pic.fingerprint_prims(garment, mesh_paths, include_skel=False)
            time_sig = []
            for p in mesh_prims:
                pts_ts = UsdGeom.Mesh(p).GetPointsAttr().GetTimeSamples()
                time_sig.append((len(pts_ts), pts_ts[0] if pts_ts else None, pts_ts[-1] if pts_ts else None))
            cache_key = _pic.make_item_key(
                "md_solidify",
                ",".join(mesh_paths[:8]) + (f"+{len(mesh_paths)}" if len(mesh_paths) > 8 else ""),
                {
                    "root": str(root_path or ""),
                    "mpu": round(mpu, 8),
                    "thicknessMm": thickness_mm,
                    "offset": offset,
                    "edgeMode": edge_mode,
                    "rimSegments": segments,
                    "times": time_sig,
                    "primvars": [_primvar_fingerprint(UsdGeom.Mesh(p)) for p in mesh_prims],
                },
                dep_fp,
            )
            cached_delta = _pic.get_cached_layer("md_solidify", cache_key)
            if cached_delta is not None:
                out_layer = Sdf.Layer.CreateAnonymous("garment-solidify.usda")
                out_layer.subLayerPaths = [cached_delta.identifier, garment.GetRootLayer().identifier]
                result = Usd.Stage.Open(out_layer)
                inherit_stage_metrics(result, garment)
                if garment.GetDefaultPrim():
                    result.SetDefaultPrim(result.GetPrimAtPath(garment.GetDefaultPrim().GetPath()))
                return result
        except Exception:
            cache_key = None

    layer = Sdf.Layer.CreateAnonymous("garment-solidify.usda")
    layer.subLayerPaths = [garment.GetRootLayer().identifier]
    result = Usd.Stage.Open(layer)
    inherit_stage_metrics(result, garment)
    if garment.GetDefaultPrim():
        result.SetDefaultPrim(result.GetPrimAtPath(garment.GetDefaultPrim().GetPath()))
    for prim in mesh_prims:
        _solidify_mesh(
            UsdGeom.Mesh(prim), UsdGeom.Mesh.Get(result, prim.GetPath()), thickness,
            offset, edge_mode, segments,
        )
    if cache_key is not None:
        try:
            import prim_item_cache as _pic
            delta = Sdf.Layer.CreateAnonymous("md_solidify_item.usdc")
            delta.TransferContent(layer)
            delta.subLayerPaths.clear()
            _pic.put_cached_layer("md_solidify", cache_key, delta, elapsed_s=_time.perf_counter() - t0)
        except Exception:
            pass
    return result
