"""Read BVH and retarget it to the connected UsdSkel rest skeleton."""

from dataclasses import dataclass
import math
from pathlib import Path
import re

from pxr import Gf, Tf, Usd, UsdGeom, UsdSkel, Vt


@dataclass
class Joint:
    path: str
    parent: int
    offset: Gf.Vec3d
    channels: list[str]


@dataclass
class Clip:
    joints: list[Joint]
    frame_time: float
    frames: list[list[float]]


def read_bvh(path):
    if Path(path).suffix.lower() != ".bvh":
        raise ValueError("Select a .bvh motion file")
    with open(path, "rb") as stream:
        data = stream.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024:
        raise ValueError("BVH exceeds the 32 MiB file limit")
    tokens = (match.group() for match in re.finditer(r"[^\s{}:]+|[{}:]", data.decode("utf-8-sig")))
    joints = []
    paths = set()

    def take():
        return next(tokens, None)

    def expect(word):
        token = take()
        if token != word:
            raise ValueError(f"BVH expected {word}, found {token}")

    def number(convert=float):
        token = take()
        try:
            value = convert(token)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid BVH number: {token}") from None
        if not math.isfinite(value):
            raise ValueError("BVH numbers must be finite")
        return value

    def offset():
        expect("OFFSET")
        return Gf.Vec3d(*(number() for _ in range(3)))

    def read_joint(parent, depth):
        name = take()
        if depth > 128 or len(joints) >= 1024:
            raise ValueError("BVH hierarchy exceeds the supported depth or joint count")
        if not name or name in ("{", "}", ":") or "/" in name:
            raise ValueError("Invalid BVH joint name")
        while (part := take()) == ":":
            suffix = take()
            if not suffix or suffix in ("{", "}", ":") or "/" in suffix:
                raise ValueError("Invalid BVH joint namespace")
            name += ":" + suffix
        if part != "{":
            raise ValueError(f"Expected BVH joint body for {name}")
        path = name if parent < 0 else f"{joints[parent].path}/{name}"
        if len(path.encode("utf-8")) > 4096:
            raise ValueError("BVH joint path exceeds 4096 bytes")
        if path in paths:
            raise ValueError(f"Duplicate BVH joint path: {path}")
        paths.add(path)
        vector = offset()
        expect("CHANNELS")
        count = number(int)
        if not 0 <= count <= 6:
            raise ValueError("Invalid BVH channel count")
        channels = [take() for _ in range(count)]
        valid = {axis + kind for axis in "XYZ" for kind in ("position", "rotation")}
        if len(set(channels)) != count or any(channel not in valid for channel in channels):
            raise ValueError("Invalid or duplicate BVH channels")
        index = len(joints)
        joints.append(Joint(path, parent, vector, channels))
        while (token := take()) == "JOINT":
            read_joint(index, depth + 1)
        if token == "End":
            expect("Site")
            expect("{")
            offset()
            expect("}")
            token = take()
        if token != "}":
            raise ValueError(f"Expected closing brace for BVH joint {path}")

    expect("HIERARCHY")
    expect("ROOT")
    read_joint(-1, 0)
    expect("MOTION")
    expect("Frames")
    expect(":")
    count = number(int)
    expect("Frame")
    expect("Time")
    expect(":")
    frame_time = number()
    width = sum(len(joint.channels) for joint in joints)
    if not 1 <= count <= 10000 or not 1e-6 <= frame_time <= 60 or not 1 <= width or count * width > 2_000_000:
        raise ValueError("Invalid or unsupported BVH frame timing or sample count")
    frames = [[number() for _ in range(width)] for _ in range(count)]
    if take() is not None:
        raise ValueError("BVH data does not match the declared frame and channel counts")
    return Clip(joints, frame_time, frames)


_AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}


def _basis(up, forward):
    def direction(axis):
        if axis not in ("X", "Y", "Z", "-X", "-Y", "-Z"):
            raise ValueError("Invalid BVH coordinate axis")
        return _AXES[axis[-1]] * (-1 if axis.startswith("-") else 1)

    up, forward = direction(up), direction(forward)
    right = Gf.Cross(up, forward)
    if right.GetLength() == 0:
        raise ValueError("BVH up and forward axes must be perpendicular")
    return Gf.Matrix3d(*right, *up, *forward)


def _local_bvh_pose(clip, frame):
    matrices = []
    cursor = 0
    for joint in clip.joints:
        translation = Gf.Vec3d(joint.offset)
        rotation = Gf.Matrix3d(1)
        for channel in joint.channels:
            value = frame[cursor] if frame is not None else 0
            cursor += 1
            axis = channel[0]
            if channel.endswith("rotation"):
                rotation = Gf.Matrix3d(Gf.Rotation(_AXES[axis], value)) * rotation
            else:
                translation["XYZ".index(axis)] += value
        matrix = Gf.Matrix4d(1).SetRotate(rotation)
        matrix.SetTranslateOnly(translation)
        matrices.append(matrix)
    return Vt.Matrix4dArray(matrices)


def open_bvh_stage(path):
    clip = read_bvh(path)
    stage = Usd.Stage.CreateInMemory()
    root = UsdSkel.Root.Define(stage, "/Motion")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    stage.SetTimeCodesPerSecond(1 / clip.frame_time)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(clip.frames) - 1)
    skeleton = UsdSkel.Skeleton.Define(stage, "/Motion/Skeleton")
    names = []
    for index, joint in enumerate(clip.joints):
        label = Tf.MakeValidIdentifier(joint.path.rsplit("/", 1)[-1])
        token = f"{label}_{index}"
        names.append(token if joint.parent < 0 else f"{names[joint.parent]}/{token}")
    rest = _local_bvh_pose(clip, None)
    skeleton.CreateJointsAttr(names)
    skeleton.CreateRestTransformsAttr(rest)
    skeleton.CreateBindTransformsAttr(UsdSkel.ConcatJointTransforms(UsdSkel.Topology(names), rest))
    animation = UsdSkel.Animation.Define(stage, "/Motion/Animation")
    animation.GetPrim().SetDisplayName(Path(path).stem)
    animation.CreateJointsAttr(names)
    animation.GetPrim().SetCustomDataByKey("sublayer:bvhJoints", Vt.StringArray([joint.path for joint in clip.joints]))
    animation.GetPrim().CreateRelationship("sublayer:bvhSkeleton").SetTargets([skeleton.GetPath()])
    skeleton.GetPrim().SetCustomDataByKey("sublayer:bvhSourceSkeleton", True)
    translations = animation.CreateTranslationsAttr()
    rotations = animation.CreateRotationsAttr()
    animation.CreateScalesAttr(Vt.Vec3hArray(len(names), Gf.Vec3h(1)))
    previous = None
    for index, frame in enumerate(clip.frames):
        t, r, _ = UsdSkel.DecomposeTransforms(_local_bvh_pose(clip, frame))
        _align_quaternions(r, previous)
        translations.Set(t, index)
        rotations.Set(r, index)
        previous = r
    UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([animation.GetPath()])
    return stage


def describe_bvh_animation(animation):
    joints = animation.GetPrim().GetCustomDataByKey("sublayer:bvhJoints")
    return {"joints": list(joints)} if joints else None


def _align_quaternions(rotations, previous):
    if previous is not None:
        for i, rotation in enumerate(rotations):
            dot = rotation.GetReal() * previous[i].GetReal() + Gf.Dot(rotation.GetImaginary(), previous[i].GetImaginary())
            if dot < 0:
                rotations[i] = -rotation


def _global_pose(parents, local):
    topology_matrices = []
    for i, parent in enumerate(parents):
        topology_matrices.append(local[i] if parent < 0 else local[i] * topology_matrices[parent])
    rotations = [matrix.ExtractRotationMatrix() for matrix in topology_matrices]
    positions = [matrix.ExtractTranslation() for matrix in topology_matrices]
    return rotations, positions


def _index(value, count, label):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < count:
        raise ValueError(f"{label} must be a BVH frame index between 0 and {count - 1}")
    return value


def author_retarget(stage, output, target, animation, entry, settings, solver):
    metadata = describe_bvh_animation(animation)
    relationship = animation.GetPrim().GetRelationship("sublayer:bvhSkeleton")
    source_targets = relationship.GetTargets() if relationship else []
    source_skeleton = UsdSkel.Skeleton.Get(stage, source_targets[0]) if len(source_targets) == 1 else None
    if not metadata or not source_skeleton or not source_skeleton.GetPrim().GetCustomDataByKey("sublayer:bvhSourceSkeleton"):
        raise ValueError("Retargeting requires the animation and skeleton from a connected BVH Source")
    source_names = animation.GetJointsAttr().Get() or []
    source_rest = source_skeleton.GetRestTransformsAttr().Get() or []
    original_names = metadata["joints"]
    if (source_names != source_skeleton.GetJointsAttr().Get() or len(source_names) != len(source_rest)
            or len(source_names) != len(original_names)):
        raise ValueError("Connected BVH animation and rest skeleton joint orders differ")
    source_topology = UsdSkel.Topology(source_names)
    if not source_topology.Validate()[0]:
        raise ValueError("Connected BVH skeleton has invalid joint topology")
    source_parents = list(source_topology.GetParentIndices())
    frame_times = animation.GetRotationsAttr().GetTimeSamples()
    if not frame_times:
        raise ValueError("Connected BVH animation has no motion samples")

    def source_pose(frame=None):
        if frame is None:
            return _global_pose(source_parents, source_rest)
        local = animation.GetTransforms(Usd.TimeCode(frame_times[frame]))
        if len(local) != len(source_parents):
            raise ValueError("Connected BVH animation has invalid sample transforms")
        return _global_pose(source_parents, local)

    skeleton = UsdSkel.Skeleton(target)
    names = list(skeleton.GetJointsAttr().Get() or [])
    rest = list(skeleton.GetRestTransformsAttr().Get() or [])
    topology = UsdSkel.Topology(names)
    if not names or len(names) != len(rest) or not topology.Validate()[0]:
        raise ValueError("BVH target needs a valid USD skeleton with rest transforms")
    parents = list(topology.GetParentIndices())
    source_indices = {path: i for i, path in enumerate(original_names)}
    target_indices = {name: i for i, name in enumerate(names)}
    roles = {}
    mapped = {}
    used_sources = set()
    for pair in settings.get("joints", []):
        role, source, target_name = pair["role"], pair["source"], pair["target"]
        if source not in source_indices or target_name not in target_indices:
            raise ValueError(f"BVH mapping for {role} no longer matches the linked rigs")
        src, dst = source_indices[source], target_indices[target_name]
        if role in roles or dst in mapped or src in used_sources:
            raise ValueError("BVH mapping roles and joint paths must be unique")
        roles[role] = (src, dst)
        mapped[dst] = src
        used_sources.add(src)
    if not mapped:
        raise ValueError("Apply a BVH mapping with at least one matching joint")

    mode = settings.get("rootMotion", "inPlace")
    bvh = entry["bvh"]
    units = float(bvh["metersPerUnit"])
    horizontal = float(settings.get("horizontalScale", 1))
    vertical = float(settings.get("verticalScale", 1))
    if mode not in ("inPlace", "preserveDistance", "scaleToCharacter") or not (
        math.isfinite(units) and 1e-9 <= units <= 1000
        and all(math.isfinite(v) and 0 <= v <= 1000 for v in (horizontal, vertical))
    ):
        raise ValueError("Invalid BVH units or root motion settings")
    up_axis = str(UsdGeom.GetStageUpAxis(stage)).upper()
    stage_basis = _basis(up_axis, "-Y" if up_axis == "Z" else "Z")
    source_basis = _basis(bvh["upAxis"], bvh["forwardAxis"])
    source_to_stage = source_basis.GetTranspose() * stage_basis
    world = UsdGeom.Xformable(target).ComputeLocalToWorldTransform(Usd.TimeCode(stage.GetStartTimeCode()))
    if abs(world.GetDeterminant3()) <= 1e-18:
        raise ValueError("BVH target skeleton has a singular placement transform")
    world_inverse = world.GetInverse()
    world_rotation = world.RemoveScaleShear().ExtractRotationMatrix()
    source_to_target = source_to_stage * world_rotation.GetTranspose()
    source_ref_frame = bvh.get("referenceFrame")
    calibration = None if source_ref_frame is None else _index(source_ref_frame, len(frame_times), "Calibration frame")
    source_ref, source_positions = source_pose(calibration)
    rest_translations, rest_quats, rest_scales = UsdSkel.DecomposeTransforms(Vt.Matrix4dArray(rest))
    rest_local = [Gf.Matrix3d(Gf.Rotation(Gf.Quatd(q))) for q in rest_quats]
    rest_global, rest_matrices = [], []
    for i, parent in enumerate(parents):
        rest_global.append(rest_local[i] if parent < 0 else rest_local[i] * rest_global[parent])
        rest_matrices.append(rest[i] if parent < 0 else rest[i] * rest_matrices[parent])
    stage_meters = UsdGeom.GetStageMetersPerUnit(stage)
    if not math.isfinite(stage_meters) or stage_meters <= 0:
        raise ValueError("BVH target stage has invalid units")
    travel_scale = units / stage_meters
    if mode == "scaleToCharacter":
        lengths = []
        for side in ("left", "right"):
            chain = [roles.get(side + part) for part in ("UpperLeg", "LowerLeg", "Foot")]
            if any(pair is None for pair in chain):
                continue
            source_length = sum((source_positions[b[0]] - source_positions[a[0]]).GetLength()
                                for a, b in zip(chain, chain[1:]))
            target_points = [world.Transform(rest_matrices[dst].ExtractTranslation()) for _, dst in chain]
            target_length = sum((b - a).GetLength() for a, b in zip(target_points, target_points[1:]))
            if source_length > 1e-8 and target_length > 1e-8:
                lengths.append((source_length, target_length))
        if not lengths:
            raise ValueError("Scale to character requires one mapped hip, knee and foot chain")
        travel_scale = sum(target for _, target in lengths) / sum(source for source, _ in lengths)

    pelvis = roles.get("pelvis")
    if pelvis is None and mode != "inPlace":
        raise ValueError("Map the pelvis role to transfer BVH root motion")
    start = stage.GetStartTimeCode()
    if entry["mode"] not in ("clip", "pose"):
        raise ValueError("Invalid BVH playback mode")
    is_clip = entry["mode"] == "clip"
    if is_clip and len(names) * len(frame_times) > 2_000_000:
        raise ValueError("Retargeted BVH exceeds two million joint samples")
    pose_frame = float(entry["poseTime"])
    if not is_clip and (not math.isfinite(pose_frame) or not pose_frame.is_integer()):
        raise ValueError("Pose frame must be a whole BVH frame index")
    indices = range(len(frame_times)) if is_clip else [_index(int(pose_frame), len(frame_times), "Pose frame")]
    _, initial_positions = source_pose(0 if is_clip else calibration)
    output.CreateJointsAttr(names)
    translations_attr = output.CreateTranslationsAttr()
    rotations_attr = output.CreateRotationsAttr()
    scales_attr = output.CreateScalesAttr()
    scales_attr.Set(rest_scales)
    previous = None
    for index in indices:
        source_rotations, positions = source_pose(index)
        global_rotations, global_matrices, local_quats = [], [], []
        translations = Vt.Vec3fArray(rest_translations)
        for i, parent in enumerate(parents):
            parent_rot = global_rotations[parent] if parent >= 0 else Gf.Matrix3d(1)
            local = rest_local[i]
            if i in mapped:
                src = mapped[i]
                delta = source_ref[src].GetTranspose() * source_rotations[src]
                target_delta = source_to_target.GetTranspose() * delta * source_to_target
                local = rest_global[i] * target_delta * parent_rot.GetTranspose()
            global_rotations.append(local * parent_rot)
            quat = Gf.Quatf(local.ExtractRotation().GetQuat())
            local_quats.append(quat)
            matrix = UsdSkel.MakeTransform(translations[i], quat, rest_scales[i])
            global_matrices.append(matrix if parent < 0 else matrix * global_matrices[parent])
        if pelvis is not None:
            src, dst = pelvis
            motion = (positions[src] - initial_positions[src]) * source_to_stage * travel_scale
            axis = "XYZ".index(up_axis)
            height = motion[axis]
            motion *= 0 if mode == "inPlace" else horizontal
            motion[axis] = height * vertical
            delta = world_inverse.TransformDir(motion)
            parent = parents[dst]
            if parent >= 0:
                delta = global_matrices[parent].GetInverse().TransformDir(delta)
            translations[dst] += Gf.Vec3f(delta)
        rotations = Vt.QuatfArray(local_quats)
        time = Usd.TimeCode(start + frame_times[index] - frame_times[0]) if is_clip else Usd.TimeCode.Default()
        scales = Vt.Vec3hArray(rest_scales)
        if solver is not None:
            matrices = UsdSkel.MakeTransforms(translations, rotations, scales)
            updates = solver.evaluate(names, matrices)
            for joint, matrix in updates.items():
                translations[joint], rotations[joint], scales[joint] = UsdSkel.DecomposeTransform(matrix)
            scales_attr.Set(scales, time)
        _align_quaternions(rotations, previous)
        translations_attr.Set(translations, time)
        rotations_attr.Set(rotations, time)
        previous = rotations
    if is_clip:
        end = start + frame_times[-1] - frame_times[0]
        stage.SetEndTimeCode(max(stage.GetEndTimeCode(), end))
