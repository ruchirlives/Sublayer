"""Experimental surface approximations for MetaHuman lower-face sculpting."""
from dataclasses import dataclass

import numpy as np
from pxr import UsdGeom, UsdSkel


def _skin_weights(prim, count):
    """Resolve the mesh-local joint order before indexing skin weights."""
    if not prim or not prim.HasAPI(UsdSkel.BindingAPI):
        return None
    binding = UsdSkel.BindingAPI(prim)
    joints = binding.GetJointsAttr().Get()
    if not joints:
        skeleton = binding.GetInheritedSkeleton()
        if not skeleton:
            return None
        joints = skeleton.GetJointsAttr().Get()
    indices = binding.GetJointIndicesPrimvar()
    weights = binding.GetJointWeightsPrimvar()
    if not joints or not indices or not weights:
        return None
    width = indices.GetElementSize()
    ids = np.asarray(indices.ComputeFlattened())
    values = np.asarray(weights.ComputeFlattened(), dtype=np.float32)
    if (width <= 0 or ids.shape != (count * width,) or ids.shape != values.shape
            or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= len(joints))
            or not np.isfinite(values).all()):
        return None
    return joints, ids.reshape(count, width), values.reshape(count, width)


PROTECTION_PRIMVAR = 'sublayer:facialSculptProtection'


def expression_protection(prim, count):
    """Estimate which points need protection from lip-contact and blink targets."""
    binding = UsdSkel.BindingAPI(prim)
    names = binding.GetBlendShapesAttr().Get() or []
    targets = binding.GetBlendShapeTargetsRel().GetForwardedTargets()
    protection = np.zeros(count, dtype=np.float32)
    if len(names) != len(targets):
        return protection
    for name, path in zip(names, targets):
        name = str(name).lower()
        if not any(key in name for key in ('eyeblink', 'eye_blink', 'mouthclose',
                                           'mouth_close', 'lipspress', 'lip_press')):
            continue
        shape = UsdSkel.BlendShape.Get(prim.GetStage(), path)
        if not shape:
            continue
        offsets = np.asarray(shape.GetOffsetsAttr().Get(), dtype=np.float32)
        if offsets.ndim != 2 or offsets.shape[1] != 3 or not len(offsets):
            continue
        indices = shape.GetPointIndicesAttr().Get()
        indices = np.asarray(indices if indices else np.arange(count), dtype=np.int64)
        if indices.shape != (len(offsets),) or np.any((indices < 0) | (indices >= count)):
            continue
        magnitude = np.linalg.norm(offsets, axis=1)
        peak = magnitude.max()
        if np.isfinite(peak) and peak > 0:
            np.maximum.at(protection, indices, np.clip(2 * magnitude / peak, 0, 1))
    return protection


@dataclass
class FaceAtlas:
    rest: np.ndarray
    normals: np.ndarray
    regions: np.ndarray
    compartments: np.ndarray
    axes: np.ndarray
    depth: np.ndarray
    protection: np.ndarray | None = None
    attachment_weights: np.ndarray | None = None
    cartilage: np.ndarray | None = None
    bone: np.ndarray | None = None


def build_atlas(prim, rest, normals, joint_frames=None):
    skin = _skin_weights(prim, len(rest))
    if skin is None:
        return None
    atlas = fit_atlas(rest, normals, *skin)
    if atlas is None:
        return fit_body(rest, normals, *skin, joint_frames or {})
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(PROTECTION_PRIMVAR)
    protection = np.asarray(primvar.ComputeFlattened(), dtype=np.float32) if primvar else None
    if protection is None or protection.shape != (len(rest),) or not np.isfinite(protection).all():
        protection = expression_protection(prim, len(rest))
    joints, indices, weights = skin
    protected = np.array([
        str(joint).split('/')[-1].lower().startswith('facial_')
        and any(key in str(joint).split('/')[-1].lower() for key in ('lip', 'eyelid', 'eyelash'))
        for joint in joints
    ])
    joint_protection = (protected[indices] * weights).sum(axis=1)
    atlas.protection = np.clip(np.maximum(protection, joint_protection), 0, 1)
    return atlas


def fit_atlas(rest, normals, joints, ids, values):
    """Fit an artist-oriented proxy atlas once per mesh and active layer.

    Each facial influence is a soft compartment. Its longest spatial axis
    approximates fibre flow. These are rig-derived estimates, not measurements.
    """
    regions = np.zeros((len(rest), 3), dtype=np.float32)
    compartments = []
    axes = []
    attachment_weights = []
    cartilage = np.zeros(len(rest), dtype=np.float32)
    for index, path in enumerate(joints):
        name = str(path).split('/')[-1].lower()
        if not name.startswith('facial_'):
            continue
        weights = np.where(ids == index, values, 0).sum(axis=1)
        if any(key in name for key in ('nosetip', 'nose_tip', 'noseala', 'nose_ala',
                                       'nasal', 'nostril', 'earcartilage', 'ear_cartilage')):
            cartilage += weights
        column = next((i for i, key in enumerate(('cheek', 'jaw', 'chin')) if key in name), None)
        if column is None:
            continue
        active = weights > 0
        if not active.any():
            continue
        regions[:, column] += weights
        compartments.append(weights)
        local = rest[active]
        mass = weights[active]
        centred = local - np.average(local, axis=0, weights=mass)
        covariance = (centred.T * mass) @ centred
        eigenvalues, vectors = np.linalg.eigh(covariance)
        # Round or point-like regions have no reliable preferred direction.
        axis = vectors[:, -1] if eigenvalues[-1] > 1.1 * eigenvalues[-2] else np.zeros(3)
        axes.append(axis)
        # The two ends of a fitted influence approximate fixed attachment sites.
        # Taper bulk near both ends, allowing the belly between them to expand.
        along = rest @ axis
        lower, upper = along[active].min(), along[active].max()
        if upper > lower:
            t = np.clip((along - lower) / (upper - lower), 0, 1)
            attachment_weights.append(np.clip(np.minimum(t, 1 - t) * 5, 0, 1))
        else:
            attachment_weights.append(np.ones(len(rest), dtype=np.float32))
    if not compartments and not cartilage.any():
        return None
    if not compartments:
        compartments.append(np.zeros(len(rest), dtype=np.float32))
        axes.append(np.zeros(3, dtype=np.float32))
        attachment_weights.append(np.ones(len(rest), dtype=np.float32))
    # A scale-relative inner envelope limits repeated inward tissue edits.
    span = np.linalg.norm(np.ptp(rest[(regions.sum(axis=1) + cartilage) > 0], axis=0))
    depth = span * (0.025 + 0.055 * regions[:, 0])
    return FaceAtlas(rest.copy(), normals.copy(), regions, np.column_stack(compartments),
                     np.asarray(axes, dtype=np.float32), depth,
                     attachment_weights=np.column_stack(attachment_weights),
                     cartilage=np.clip(cartilage, 0, 1))


def body_segments():
    """Yield supported MetaHuman joint pairs and optional proximal influences."""
    yield 'pelvis', 'spine_01', ()
    for index in range(1, 5):
        yield f'spine_{index:02}', f'spine_{index + 1:02}', ()
    yield 'spine_05', 'neck_01', ()
    yield 'neck_01', 'neck_02', ()
    yield 'neck_02', 'head', ()
    for side in ('l', 'r'):
        for start, end in (
            ('clavicle', 'upperarm'), ('upperarm', 'lowerarm'), ('lowerarm', 'hand'),
            ('hand', 'middle_01'), ('thigh', 'calf'), ('calf', 'foot'), ('foot', 'ball'),
        ):
            yield f'{start}_{side}', f'{end}_{side}', (f'{start}_twist',)
        for finger in ('thumb', 'index', 'middle', 'ring', 'pinky'):
            for index in range(1, 3):
                yield f'{finger}_{index:02}_{side}', f'{finger}_{index + 1:02}_{side}', ()


def fit_body(rest, normals, joints, ids, values, joint_frames):
    """Fit tissue regions between supported posed joints."""
    leaves = [str(path).split('/')[-1].lower() for path in joints]
    compartments, axes, attachments = [], [], []
    fat = np.zeros(len(rest), dtype=np.float32)
    bone = np.zeros_like(fat)
    cartilage = np.zeros_like(fat)
    depth = np.zeros_like(fat)
    for upper, lower, twist_prefixes in body_segments():
        if upper not in joint_frames or lower not in joint_frames:
            continue
        origin, endpoint = joint_frames[upper][3, :3], joint_frames[lower][3, :3]
        segment = endpoint - origin
        length = np.linalg.norm(segment)
        if length <= 1e-6:
            continue
        axis = segment / length
        basis = joint_frames[upper][:3, :3]
        # Choose a transverse direction in the posed proximal joint frame.
        transverse = basis - (basis @ axis)[:, None] * axis
        bend = transverse[np.linalg.norm(transverse, axis=1).argmax()]
        bend_length = np.linalg.norm(bend)
        if bend_length <= 1e-6:
            continue
        bend = bend / bend_length
        upper_ids = [i for i, name in enumerate(leaves)
                     if name == upper or (twist_prefixes and name.startswith(twist_prefixes) and name[-2:] == upper[-2:])]
        lower_ids = [i for i, name in enumerate(leaves) if name == lower]
        upper_weight = np.where(np.isin(ids, upper_ids), values, 0).sum(axis=1)
        lower_weight = np.where(np.isin(ids, lower_ids), values, 0).sum(axis=1)
        if not upper_weight.any():
            continue
        relative = rest - origin
        t = relative @ axis / length
        fat_weight = upper_weight * np.clip(t * 8, 0, 1) * np.clip((1.1 - t) * 8, 0, 1)
        split = np.clip(.5 + (relative @ bend) / (.24 * length), 0, 1)
        attachment = np.clip(np.minimum(t - .06, .94 - t) * 5, 0, 1)
        compartments.extend((fat_weight * split, fat_weight * (1 - split)))
        axes.extend((axis, axis))
        attachments.extend((attachment, attachment))
        fat = np.maximum(fat, fat_weight)
        joint_distance = np.linalg.norm(rest - endpoint, axis=1) / length
        joint_weight = np.clip(upper_weight + lower_weight, 0, 1)
        bone_weight = joint_weight * np.clip(1 - joint_distance / .28, 0, 1)
        bone = np.maximum(bone, bone_weight)
        if not upper.startswith(('spine_', 'neck_', 'pelvis')):
            cartilage = np.maximum(cartilage, joint_weight * np.clip(1 - joint_distance / .18, 0, 1))
        depth = np.maximum(depth, length * (.025 * fat_weight + .02 * bone_weight))
    if not compartments:
        return None
    regions = np.column_stack((fat, np.zeros_like(fat), np.zeros_like(fat)))
    return FaceAtlas(rest.copy(), normals.copy(), regions, np.column_stack(compartments),
                     np.asarray(axes), depth, attachment_weights=np.column_stack(attachments),
                     cartilage=cartilage, bone=bone)


def displacement(tool, atlas, points, normals, hit, radius, strength, mask, backface):
    offsets = points - hit
    distance2 = np.einsum('ij,ij->i', offsets, offsets)
    nearest = int(distance2.argmin())
    influences = atlas.compartments[nearest]
    dominant = int(influences.argmax())
    if tool in ("muscle", "fat") and influences[dominant] <= 0:
        return np.zeros_like(points)
    cheek, jaw, chin = atlas.regions.T
    direction = normals
    if tool == 'muscle':
        axis = atlas.axes[dominant]
        normal = atlas.normals[nearest]
        tangent = axis - normal * np.dot(axis, normal)
        length = np.linalg.norm(tangent)
        if length > 0.1:
            along = np.einsum('ij,j->i', offsets, tangent / length)
            across2 = np.maximum(0, distance2 - along ** 2)
            distance2 = distance2 + 2 * across2
        weight = atlas.compartments[:, dominant] ** 2
        if atlas.attachment_weights is not None:
            weight *= atlas.attachment_weights[:, dominant]
        power = 2
    elif tool == 'fat':
        # Overlapping influences blend at boundaries. Disjoint pads stay isolated.
        overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
        weight = overlap * np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0, 1))
        power = 1.5
    elif tool == 'bone':
        weight = atlas.bone if atlas.bone is not None else np.clip(jaw + chin, 0, 1)
        direction = atlas.normals[nearest]
        power = 1
    elif tool == 'cartilage':
        if atlas.cartilage is None:
            return np.zeros_like(points)
        weight = atlas.cartilage
        direction = 0.5 * (normals + atlas.normals[nearest])
        power = 2
    else:
        raise ValueError(f'Unknown anatomy brush {tool}')
    if tool != "muscle" and weight[nearest] <= 0:
        return np.zeros_like(points)
    falloff = np.maximum(0, 1 - distance2 / radius ** 2) ** power
    amount = strength * radius * 0.08 * weight * falloff * np.clip(1 - mask, 0, 1)
    if atlas.cartilage is not None and tool != 'cartilage':
        # Soft tissue can still move over partial support. Bone changes taper
        # faster at the boundary so the cartilage keeps its own silhouette.
        mobility = 1 - atlas.cartilage
        amount *= mobility ** 2 if tool == 'bone' else mobility
    if atlas.protection is not None:
        amount *= (1 - atlas.protection) ** 2
    if backface is not None:
        amount[normals @ backface > 0.25] = 0
    delta = amount[:, None] * direction
    if strength < 0:
        limit = atlas.depth * (2 if tool == 'bone' else 1)
        offset = np.einsum('ij,ij->i', points - atlas.rest, atlas.normals)
        inward = -np.einsum('ij,ij->i', delta, atlas.normals)
        moving = inward > 0
        scale = np.clip((limit[moving] + offset[moving]) / inward[moving], 0, 1)
        delta[moving] *= scale[:, None]
    return delta
