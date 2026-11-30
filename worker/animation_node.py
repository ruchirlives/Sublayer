"""Animation algorithms, plugin evaluation and private USD animation layers."""
import bisect
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, Vt

HERE = Path(__file__).resolve().parent
BUILTINS = json.loads((HERE / "motion_algorithms.json").read_text(encoding="utf-8"))
KINDS = {"prim", "point"}
FIELD_TYPES = {"number", "vector", "points", "choice", "boolean", "prim"}
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


def plugins_root():
    local = os.environ.get("LOCALAPPDATA")
    if not local and os.environ.get("USERPROFILE"):
        local = str(Path(os.environ["USERPROFILE"]) / "AppData" / "Local")
    return Path(local) / "Sublayer" / "motion-plugins" if local else Path("motion-plugins")


def plugin_revision(graph):
    """Include installed/enable state even for registered renderer requests."""
    stamps = []
    for node in (graph or {}).get("nodes", []):
        for obj in (node.get("animation") or {}).get("objects", []):
            algorithm, version = obj.get("algorithmId"), obj.get("version")
            if not isinstance(algorithm, str) or not isinstance(version, str):
                continue
            if algorithm.startswith("sublayer.") or not all(IDENTIFIER.fullmatch(x) for x in (algorithm, version)):
                continue
            folder = plugins_root() / algorithm / version
            for name in ("motion.json", "algorithm.py", "enabled"):
                try:
                    stamp = (folder / name).stat()
                    stamps.append((algorithm, version, name, stamp.st_mtime_ns, stamp.st_size))
                except OSError:
                    stamps.append((algorithm, version, name, None, None))
    return hashlib.sha256(repr(sorted(set(stamps))).encode()).hexdigest() if stamps else ""


def _lookup(algorithm, version):
    for manifest in BUILTINS:
        if (manifest["id"], manifest["version"]) == (algorithm, version):
            return manifest, None
    if not isinstance(algorithm, str) or not isinstance(version, str) or not all(
        IDENTIFIER.fullmatch(x) for x in (algorithm, version)
    ) or algorithm.startswith("sublayer."):
        raise ValueError(f"Unsupported animation algorithm {algorithm!r} version {version!r}")
    folder = plugins_root() / algorithm / version
    if not (folder / "motion.json").is_file():
        raise ValueError(f"Motion plugin {algorithm} {version} is missing. Install this version in Applications.")
    if not (folder / "enabled").is_file():
        raise ValueError(f"Motion plugin {algorithm} {version} is disabled. Enable it in Applications.")
    manifest = json.loads((folder / "motion.json").read_text(encoding="utf-8"))
    if (manifest.get("id"), manifest.get("version"), manifest.get("apiVersion")) != (algorithm, version, 1):
        raise ValueError(f"Motion plugin {algorithm} {version} has an incompatible manifest.")
    return manifest, folder / "algorithm.py"


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value, size=3):
    return isinstance(value, (list, tuple)) and len(value) == size and all(_number(x) for x in value)


def _settings(manifest, supplied, stage, time):
    if not isinstance(supplied, dict):
        raise ValueError("Animation parameters must be an object")
    fields = manifest.get("parameters")
    kinds = manifest.get("targetKinds")
    if not isinstance(fields, list) or not isinstance(kinds, list) or not kinds or any(kind not in KINDS for kind in kinds):
        raise ValueError("Invalid motion algorithm manifest")
    values, references = {}, {}
    xforms = UsdGeom.XformCache(Usd.TimeCode(time))
    for field in fields:
        key, kind = field["id"], field["type"]
        if kind not in FIELD_TYPES or key in values:
            raise ValueError("Invalid motion parameter definition")
        value = supplied.get(key, field.get("default"))
        valid = (
            (_number(value) and field.get("min", -math.inf) <= value <= field.get("max", math.inf)) if kind == "number" else
            _vector(value) if kind == "vector" else
            (isinstance(value, list) and all(_vector(p) for p in value)) if kind == "points" else
            (isinstance(value, str) and value in field.get("choices", [])) if kind == "choice" else
            isinstance(value, bool) if kind == "boolean" else isinstance(value, str)
        )
        if not valid:
            raise ValueError(f"Invalid value for motion parameter {key}")
        values[key] = value
        if kind == "prim" and value:
            path = Sdf.Path(value)
            prim = stage.GetPrimAtPath(path) if path.IsAbsolutePath() and path.IsPrimPath() else None
            if not prim or not UsdGeom.Xformable(prim):
                raise ValueError(f"Motion reference has no transform: {value}")
            references[key] = list(xforms.GetLocalToWorldTransform(prim).ExtractTranslation())
    if supplied.keys() - values.keys():
        raise ValueError("Unknown motion parameters: " + ", ".join(sorted(supplied.keys() - values.keys())))
    return values, references


def _unit(value):
    vector = Gf.Vec3d(*value)
    if vector.GetLength() < 1e-9:
        raise ValueError("Motion direction or axis must be nonzero")
    return vector.GetNormalized()


def _quaternion(rotation):
    q = rotation.GetQuat()
    return [q.GetReal(), *q.GetImaginary()]


def _periodic_curve(points, u):
    """Closed uniform cubic B-spline with a convex control polygon."""
    t = (u % 1.0) * len(points)
    n = math.floor(t)
    f = t - n
    weights = ((1-f)**3, 3*f**3 - 6*f*f + 4, -3*f**3 + 3*f*f + 3*f + 1, f**3)
    result = Gf.Vec3d(0)
    for j, weight in enumerate(weights):
        result += points[(n+j-1) % len(points)] * (weight / 6)
    return result


def _flight(settings, refs, position, rng, varying, up, guide):
    centre = Gf.Vec3d(*refs.get("centrePrim", settings["centre"]))
    size = Gf.Vec3d(*settings["size"])
    if min(size) <= 0:
        raise ValueError("Flight volume dimensions must be positive")
    lo, hi = centre-size/2, centre+size/2
    if any(not lo[i] <= position[i] <= hi[i] for i in range(3)):
        return None
    horizontal = [i for i in range(3) if i != up]
    if guide:
        controls = [Gf.Vec3d(*p) for p in guide]
    else:
        controls = []
        for i in range(8):
            angle = i * math.tau / 8
            p = Gf.Vec3d(centre)
            p[horizontal[0]] += math.cos(angle) * size[horizontal[0]] * 0.36
            p[horizontal[1]] += math.sin(angle) * size[horizontal[1]] * 0.36
            p[up] += math.sin(2*angle) * size[up] * 0.15
            controls.append(p)
    if varying:
        for p in controls:
            for i in range(3):
                amount = (settings["height"] if i == up else settings["spacing"]) if guide else 1
                p[i] += rng.uniform(-0.1, 0.1) * size[i] * amount
    if not guide:
        for p in controls:
            for i in range(3):
                amount = settings["height"] if i == up else settings["spacing"]
                p[i] = centre[i] + (p[i]-centre[i]) * amount
    return controls, lo, hi


def _builtin(request):
    params, refs = request["parameters"], request["references"]
    algorithm = request["algorithmId"]
    results, diagnostics = {}, []
    up = "XYZ".index(request["upAxis"].upper())
    guide = params.get("guide", [])
    if algorithm == "sublayer.flock" and guide:
        centre = refs.get("centrePrim", params["centre"])
        size = params["size"]
        if len({tuple(point) for point in guide}) < 3 or any(
            abs(point[i]-centre[i]) > size[i]/2 for point in guide for i in range(3)
        ):
            diagnostics.append("Flight guide needs three distinct points inside the box. Using the default flight path while you edit it.")
            guide = []
    for index, target in enumerate(request["targets"]):
        ident = target["id"]
        rng = random.Random(int.from_bytes(hashlib.sha256(f'{request["seed"]}:{ident}'.encode()).digest(), "big"))
        variation = request["variation"]
        varied = variation == "vary"
        phase = rng.random() if varied else index/max(1, len(request["targets"])) if variation == "stagger" else 0
        position = Gf.Vec3d(*target["position"])
        samples = []
        if algorithm == "sublayer.spin":
            axis = _unit(params["axis"])
            if params["pivotMode"] == "Prim" and "pivotPrim" not in refs:
                raise ValueError("Pick a prim for the Spin pivot")
            pivot = (position if params["pivotMode"] == "Self" else
                     Gf.Vec3d(*refs.get("pivotPrim", params["pivot"]) if params["pivotMode"] == "Prim" else params["pivot"]))
        if algorithm == "sublayer.orbit":
            axis = _unit(params["axis"])
            centre = Gf.Vec3d(*refs.get("centrePrim", params["centre"]))
            radial = position-centre
            radial -= axis * Gf.Dot(radial, axis)
            if radial.GetLength() < 1e-9:
                fallback = Gf.Vec3d(1, 0, 0) if abs(axis[0]) < 0.9 else Gf.Vec3d(0, 0, 1)
                radial = Gf.Cross(axis, fallback)
            radial = radial.GetNormalized() * params["radius"] * (rng.uniform(0.75, 1.25) if varied else 1)
            radial = Gf.Rotation(axis, 360*phase).TransformDir(radial)
        if algorithm == "sublayer.linear":
            if ("from" in refs) != ("to" in refs):
                raise ValueError("Pick both Linear endpoints")
            travel = (Gf.Vec3d(*refs["to"])-Gf.Vec3d(*refs["from"]) if "from" in refs else
                      _unit(params["direction"]) * params["distance"])
            if varied:
                travel *= rng.uniform(0.75, 1.25)
        if algorithm == "sublayer.flock":
            flight = _flight(params, refs, position, rng, varied, up, guide)
            if flight is None:
                diagnostics.append(f"{ident} starts outside the flight volume")
                continue
            controls, lo, hi = flight
            initial = _periodic_curve(controls, phase)
            gain = 1.0
            for p in controls:
                for i in range(3):
                    d = p[i]-initial[i]
                    if d > 1e-9:
                        gain = min(gain, (hi[i]-position[i])/d)
                    if d < -1e-9:
                        gain = min(gain, (lo[i]-position[i])/d)
        for sample in request["samples"]:
            u, direction = sample["cycle"], sample["direction"]
            rotation = Gf.Rotation(Gf.Quatd(1))
            offset = Gf.Vec3d(0)
            if algorithm == "sublayer.spin":
                if variation == "stagger":
                    u = max(0.0, (u-phase*0.65)/(1-phase*0.65))
                rotation = Gf.Rotation(axis, params["degrees"] * u * (1 + phase if varied else 1))
                offset = pivot + rotation.TransformDir(position-pivot) - position
            elif algorithm == "sublayer.orbit":
                turn = Gf.Rotation(axis, 360*u)
                point = turn.TransformDir(radial)
                offset = point-radial
                if params["faceTravel"]:
                    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Cross(axis, point) * direction)
            elif algorithm == "sublayer.linear":
                if variation != "sync":
                    u = max(0.0, min(1.0, (u-phase*0.65)/(1-phase*0.65)))
                if params["easing"] == "Ease in/out":
                    u = u*u*(3-2*u)
                offset = travel * u
            else:
                point = _periodic_curve(controls, u+phase)
                tangent = (_periodic_curve(controls, u+phase+0.0001) -
                           _periodic_curve(controls, u+phase-0.0001)) * direction
                offset = (point-initial) * gain
                if tangent.GetLength() > 1e-9:
                    forward = tangent.GetNormalized()
                    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), forward) * Gf.Rotation(
                        forward, math.sin(math.tau*(u+phase))*params["bank"]*direction,
                    )
            samples.append({"position": list(offset), "rotation": _quaternion(rotation)})
        results[ident] = samples
    return {"targets": results, "diagnostics": diagnostics}


def _evaluate(manifest, script, request):
    if script is None:
        return _builtin(request)
    if not script.is_file():
        raise ValueError(f"Motion plugin entry point is missing: {manifest['id']}")
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(HERE / "motion_plugin_runner.py"), str(script)],
            input=json.dumps(request, allow_nan=False), encoding="utf-8", capture_output=True,
            timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Motion plugin {manifest['id']} exceeded 60 seconds") from exc
    if result.returncode:
        raise ValueError(f"Motion plugin {manifest['id']} failed: {result.stderr.strip()[-1200:]}")
    try:
        return json.loads(result.stdout)
    except ValueError as exc:
        raise ValueError(f"Motion plugin {manifest['id']} returned invalid JSON") from exc


def _timing(obj, upstream):
    start, end = obj.get("startFrame"), obj.get("endFrame")
    mode = obj.get("playback", "once")
    repeat = obj.get("repeatUntil")
    if type(start) is not int or type(end) is not int or end <= start or mode not in ("once", "loop", "pingpong"):
        raise ValueError("Animation needs an integer Start frame before End frame")
    if repeat is not None and (type(repeat) is not int or repeat < end):
        raise ValueError("Repeat until must be at or after End frame")
    stop = end if mode == "once" else repeat if repeat is not None else max(end, math.ceil(upstream.GetEndTimeCode()))
    if stop-start > 10000:
        raise ValueError("Animation is limited to 10,000 frames per object")
    duration = end-start
    frames = []
    for frame in range(start, stop+1):
        cycle, offset = divmod(frame-start, duration)
        if mode == "loop" and cycle and offset == 0:
            frames.append({"frame": frame-0.0001, "cycle": 1.0, "direction": 1})
        fraction = (frame-start)/duration if mode == "once" else offset/duration
        direction = -1 if mode == "pingpong" and cycle % 2 else 1
        frames.append({"frame": frame, "cycle": fraction if direction == 1 else 1-fraction, "direction": direction})
    return frames


def _matchers(assignments, objects):
    matchers = []
    for row in assignments:
        if not row.get("enabled", True):
            continue
        query = row.get("query", "")
        if not isinstance(query, str):
            raise ValueError("Invalid animation selector")
        if not query.strip():
            continue
        obj = objects.get(row.get("objectId"))
        if obj is None:
            raise ValueError("Animation assignment references a missing object")
        mode = row.get("searchType", "simple")
        if mode == "regex":
            try:
                pattern = re.compile(query, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"Invalid Animation selector: {exc}") from exc
            match = pattern.search
        elif mode == "simple":
            import fnmatch
            selectors = [part.strip().casefold() for part in query.split(",") if part.strip()]
            def match(path, selectors=selectors):
                path = path.casefold()
                name = path.rsplit("/", 1)[-1]
                return any(fnmatch.fnmatchcase(path if s.startswith("/") else name,
                                               s if s.startswith("/") or "*" in s or "?" in s else f"*{s}*")
                           for s in selectors)
        else:
            raise ValueError("Unknown Animation selector type")
        matchers.append((row["id"], obj["id"], match))
    return matchers


def _point_orientations(instancer):
    if hasattr(instancer, "GetOrientationsfAttr"):
        attr = instancer.GetOrientationsfAttr()
        if attr.HasAuthoredValue():
            return attr, Gf.Quatf, Vt.QuatfArray
    return instancer.GetOrientationsAttr(), Gf.Quath, Vt.QuathArray


def _point_targets(prim, diagnostics):
    instancer = UsdGeom.PointInstancer(prim)
    indices_attr = instancer.GetProtoIndicesAttr()
    ids_attr = instancer.GetIdsAttr()
    velocities = (instancer.GetVelocitiesAttr(), instancer.GetAngularVelocitiesAttr(), instancer.GetAccelerationsAttr())
    if indices_attr.ValueMightBeTimeVarying() or ids_attr.ValueMightBeTimeVarying():
        diagnostics.append(f"{prim.GetPath()} has changing PointInstancer IDs or prototype assignments")
        return []
    if any(attr.HasAuthoredValue() for attr in velocities):
        diagnostics.append(f"{prim.GetPath()} has velocity-driven PointInstancer placement")
        return []
    indices = indices_attr.Get() if not indices_attr.GetNumTimeSamples() else indices_attr.Get(Usd.TimeCode.EarliestTime())
    ids = ids_attr.Get() if not ids_attr.GetNumTimeSamples() else ids_attr.Get(Usd.TimeCode.EarliestTime())
    if indices is None or (ids is not None and (len(indices) != len(ids) or len(set(ids)) != len(ids))):
        diagnostics.append(f"{prim.GetPath()} has invalid PointInstancer placement arrays")
        return []
    positions = instancer.GetPositionsAttr()
    orientations, _, _ = _point_orientations(instancer)
    for attr in (positions, orientations, instancer.GetScalesAttr()):
        if not attr.HasAuthoredValue() and attr != positions:
            continue
        times = [Usd.TimeCode(t) for t in attr.GetTimeSamples()]
        if attr.Get() is not None or not times:
            times.append(Usd.TimeCode.Default())
        if any((values := attr.Get(time)) is None or len(values) != len(indices) for time in times):
            diagnostics.append(f"{prim.GetPath()} has changing or invalid PointInstancer array sizes")
            return []
    return [(f"{prim.GetPath()}#{ids[i] if ids is not None else i}", i, None) for i in range(len(indices))]


def _validate_result(result, expected, count):
    if not isinstance(result, dict) or not isinstance(result.get("targets"), dict):
        raise ValueError("Motion algorithm must return a targets object")
    diagnostics = result.get("diagnostics", [])
    if not isinstance(diagnostics, list) or not all(isinstance(x, str) for x in diagnostics):
        raise ValueError("Motion algorithm returned invalid diagnostics")
    targets = result["targets"]
    if targets.keys() - expected or (expected - targets.keys() and not diagnostics):
        raise ValueError("Motion algorithm returned unexpected or missing target IDs")
    for series in targets.values():
        if not isinstance(series, list) or len(series) != count:
            raise ValueError("Motion algorithm returned the wrong sample count")
        for sample in series:
            if not isinstance(sample, dict) or not _vector(sample.get("position")):
                raise ValueError("Motion algorithm returned an invalid position offset")
            rotation = sample.get("rotation")
            if rotation is not None and (not _vector(rotation, 4) or sum(x*x for x in rotation) < 1e-12):
                raise ValueError("Motion algorithm returned an invalid quaternion")
    return targets, diagnostics


def _rotation(sample):
    q = sample.get("rotation") or [1, 0, 0, 0]
    return Gf.Quatd(q[0], Gf.Vec3d(*q[1:])).GetNormalized()


def _author_prim(stage, upstream, path, frames, series, suffix):
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    source = UsdGeom.Xformable(upstream.GetPrimAtPath(path))
    op = xf.AddTransformOp(opSuffix=suffix)
    identity = Gf.Matrix4d(1)
    op.Set(identity)
    op.Set(identity, frames[0]["frame"]-0.0001)
    for at, sample in zip(frames, series):
        time = Usd.TimeCode(at["frame"])
        xforms = UsdGeom.XformCache(time)
        local = source.GetLocalTransformation(time)
        world = xforms.GetLocalToWorldTransform(source.GetPrim())
        parent = (identity if source.GetResetXformStack() else
                  UsdGeom.XformCache(time).GetParentToWorldTransform(xf.GetPrim()))
        if abs(local.GetDeterminant()) < 1e-12 or abs(parent.GetDeterminant()) < 1e-12:
            raise ValueError(f"Cannot animate a singular transform at {path}")
        target = world * Gf.Matrix4d(1).SetRotate(_rotation(sample))
        target.SetTranslateOnly(world.ExtractTranslation()+Gf.Vec3d(*sample["position"]))
        op.Set(target * parent.GetInverse() * local.GetInverse(), time)


def _sample_track(track, frame):
    times, series = track
    if frame < times[0]:
        return Gf.Vec3d(0), Gf.Quatd(1)
    index = bisect.bisect_right(times, frame)-1
    a = series[index]
    if index == len(times)-1 or times[index] == frame:
        return Gf.Vec3d(*a["position"]), _rotation(a)
    b = series[index+1]
    fraction = (frame-times[index])/(times[index+1]-times[index])
    return (Gf.Vec3d(*a["position"])*(1-fraction) + Gf.Vec3d(*b["position"])*fraction,
            Gf.Slerp(fraction, _rotation(a), _rotation(b)))


def _author_points(stage, upstream, path, series_by_index):
    src = UsdGeom.PointInstancer(upstream.GetPrimAtPath(path))
    dst = UsdGeom.PointInstancer(stage.GetPrimAtPath(path))
    positions_attr = src.GetPositionsAttr()
    orientations_attr, quat_type, array_type = _point_orientations(src)
    position_out = dst.GetPositionsAttr()
    has_rotation = any(sample.get("rotation") is not None for _, series in series_by_index.values() for sample in series)
    rotation_out = dst.GetPrim().GetAttribute(orientations_attr.GetName()) if has_rotation else None
    # Stronger samples replace the entire weaker time-sample source. Retain its
    # sample times, including those before or after the downstream motion.
    times = set(positions_attr.GetTimeSamples())
    if has_rotation:
        times.update(orientations_attr.GetTimeSamples())
    times.update(time for frames, _ in series_by_index.values() for time in (frames[0]-0.0001, *frames))
    point_count = len(positions_attr.Get(Usd.TimeCode(min(times))))
    if point_count * len(times) > 2_000_000:
        raise ValueError(f"{path} exceeds two million PointInstancer array samples. Shorten the animation range.")
    for frame in sorted(times):
        time = Usd.TimeCode(frame)
        world = UsdGeom.XformCache(time).GetLocalToWorldTransform(src.GetPrim())
        if abs(world.GetDeterminant()) < 1e-12:
            raise ValueError(f"Cannot animate a singular PointInstancer at {path}")
        world_inverse = world.GetInverse()
        basis = world.RemoveScaleShear().ExtractRotationQuat().GetNormalized()
        pts = list(positions_attr.Get(time))
        qs = None
        if has_rotation:
            upstream_rotations = orientations_attr.Get(time)
            qs = list(upstream_rotations) if upstream_rotations is not None else [quat_type(1)] * point_count
        for index, track in series_by_index.items():
            offset, rotation = _sample_track(track, frame)
            pts[index] = Gf.Vec3f(Gf.Vec3d(pts[index]) + world_inverse.TransformDir(offset))
            if qs is not None and rotation != Gf.Quatd(1):
                q = basis.GetInverse() * rotation * basis * Gf.Quatd(qs[index])
                qs[index] = quat_type(q.GetReal(), *q.GetImaginary())
        position_out.Set(Vt.Vec3fArray(pts), time)
        if rotation_out is not None:
            rotation_out.Set(array_type(qs), time)


def _assignment_targets(upstream, matchers, counts, diagnostics):
    matched = defaultdict(list)
    instancers = {}
    private_prototypes = set()
    for prim in upstream.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            instancer = UsdGeom.PointInstancer(prim)
            paths = instancer.GetPrototypesRel().GetForwardedTargets()
            instancers[prim.GetPath()] = paths
            private_prototypes.update(path for path in paths if path.HasPrefix(prim.GetPath()))

    for prim in upstream.Traverse(Usd.TraverseInstanceProxies()):
        prim_path = prim.GetPath()
        if any(prim_path.HasPrefix(path) for path in private_prototypes):
            continue
        path = str(prim_path)
        if prim_path in instancers:
            targets = instancers[prim_path]
            names = [
                [str(p.GetPath()) for p in Usd.PrimRange(upstream.GetPrimAtPath(prototype), Usd.TraverseInstanceProxies())]
                if upstream.GetPrimAtPath(prototype) else []
                for prototype in targets
            ]
            combined = [None]*len(targets)
            whole = None
            for row_id, obj_id, match in matchers:
                all_points = bool(match(path))
                choices = [all_points or any(match(p) for p in children) for children in names]
                if all_points or any(choices):
                    counts[row_id] += 1
                    if all_points:
                        whole = obj_id
                    for index, selected in enumerate(choices):
                        if selected:
                            combined[index] = obj_id
            if whole is None and not any(combined):
                continue
            entries = _point_targets(prim, diagnostics)
            index_attr = UsdGeom.PointInstancer(prim).GetProtoIndicesAttr()
            indices = index_attr.Get(Usd.TimeCode.EarliestTime()) or []
            by_object = defaultdict(list)
            for entry in entries:
                index = indices[entry[1]]
                obj_id = combined[index] if 0 <= index < len(combined) else whole
                if obj_id:
                    by_object[obj_id].append(entry)
            for obj_id, selected in by_object.items():
                matched[obj_id].append((prim, selected))
            continue
        winner = None
        for row_id, obj_id, match in matchers:
            if match(path):
                counts[row_id] += 1
                winner = obj_id
        if winner is not None:
            if prim.IsInstanceProxy() or not UsdGeom.Xformable(prim):
                diagnostics.append(f"Skipped non-editable prim {path}")
            else:
                matched[winner].append((prim, [(path, None, Gf.Vec3d(0))]))
    return matched

def apply_animation(stage, upstream, node):
    settings = node.get("animation") or {}
    objects = {obj["id"]: obj for obj in settings.get("objects", [])}
    matchers = _matchers(settings.get("assignments", []), objects)
    counts = {row_id: 0 for row_id, _, _ in matchers}
    diagnostics = []
    matched = _assignment_targets(upstream, matchers, counts, diagnostics) if matchers else {}
    prim_jobs = []
    point_jobs = defaultdict(dict)
    regions = {}
    ranges = []
    for obj_id, prims in matched.items():
        obj = objects[obj_id]
        manifest, script = _lookup(obj.get("algorithmId"), obj.get("version"))
        frames = _timing(obj, upstream)
        values, refs = _settings(manifest, obj.get("parameters", {}), upstream, frames[0]["frame"])
        if manifest["id"] == "sublayer.flock":
            regions[obj_id] = {"centre": Vt.DoubleArray(refs.get("centrePrim", values["centre"])),
                               "size": Vt.DoubleArray(values["size"])}
        variation = obj.get("variation", "sync")
        seed = obj.get("seed", 0)
        if variation not in ("sync", "stagger", "vary") or type(seed) is not int:
            raise ValueError("Invalid animation variation or seed")
        targets, sources = [], {}
        xforms = UsdGeom.XformCache(Usd.TimeCode(frames[0]["frame"]))
        for prim, entries in sorted(prims, key=lambda item: str(item[0].GetPath())):
            path = str(prim.GetPath())
            world = xforms.GetLocalToWorldTransform(prim)
            kind = "point" if prim.IsA(UsdGeom.PointInstancer) else "prim"
            if kind not in manifest["targetKinds"]:
                diagnostics.append(f"{manifest['label']} does not support {kind} target {path}")
                continue
            point_positions = (UsdGeom.PointInstancer(prim).GetPositionsAttr().Get(Usd.TimeCode(frames[0]["frame"]))
                               if kind == "point" else None)
            for ident, idx, position in entries:
                if idx is not None:
                    position = point_positions[idx]
                transform = Gf.Matrix4d(world)
                transform.SetTranslateOnly(world.Transform(Gf.Vec3d(position)))
                targets.append({"id": ident, "kind": kind, "position": list(transform.ExtractTranslation()),
                                "transform": [list(row) for row in transform]})
                sources[ident] = (path, idx)
        if not targets:
            continue
        if len(targets)*len(frames) > 2_000_000:
            raise ValueError("Animation exceeds two million target samples. Shorten the range or narrow the selector.")
        request = {
            "apiVersion": 1, "algorithmId": manifest["id"], "version": manifest["version"],
            "parameters": values, "references": refs, "samples": frames, "targets": targets,
            "variation": variation if manifest.get("variation") else "sync", "seed": seed,
            "upAxis": str(UsdGeom.GetStageUpAxis(upstream)), "metersPerUnit": UsdGeom.GetStageMetersPerUnit(upstream),
            "timeCodesPerSecond": upstream.GetTimeCodesPerSecond(),
        }
        result, messages = _validate_result(_evaluate(manifest, script, request), set(sources), len(frames))
        diagnostics.extend(messages)
        times = [frame["frame"] for frame in frames]
        if result:
            ranges.append((times[0], times[-1]))
        for ident, series in result.items():
            path, idx = sources[ident]
            if idx is None:
                prim_jobs.append((path, frames, series))
            else:
                point_jobs[path][idx] = (times, series)
    suffix = "sublayerAnimation_" + hashlib.sha256(str(node.get("id")).encode()).hexdigest()[:16]
    for path, frames, series in sorted(prim_jobs, key=lambda job: job[0].count("/")):
        _author_prim(stage, upstream, path, frames, series, suffix)
    for path, series in point_jobs.items():
        _author_points(stage, upstream, path, series)
    if ranges:
        stage.SetStartTimeCode(min(upstream.GetStartTimeCode(), min(start for start, _ in ranges)))
        stage.SetEndTimeCode(max(upstream.GetEndTimeCode(), max(end for _, end in ranges)))
    for row_id, _, _ in matchers:
        if counts[row_id] == 0:
            diagnostics.append(f"Assignment {row_id} matched no prims")
    stage.GetRootLayer().customLayerData = {"sublayerAnimationDiagnostics": {
        "matches": counts, "messages": Vt.StringArray(diagnostics[:100]), "skippedCount": len(diagnostics), "regions": regions,
    }}
