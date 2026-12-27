"""Rig-derived tissue shapes for MetaHuman face and body sculpting."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel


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
    neck_fat: np.ndarray | None = None
    compartment_kinds: list[str] | None = None
    ligament: np.ndarray | None = None
    nasal_bone: np.ndarray | None = None
    joint_frames: dict | None = None
    triangles: np.ndarray | None = None
    is_body: bool = False
    fat_pads: np.ndarray | None = None
    fat_pad_names: list[str] | None = None
    head_vertex_mask: np.ndarray | None = None
    head_sub_atlas: object | None = None
    weld_map: object | None = None
    teeth_points: np.ndarray | None = None

    @cached_property
    def muscle_centers(self):
        """Fit subdermal centerlines using rig influence and tissue depth."""
        interior = self.rest - self.normals * self.depth[:, None]
        mass = self.compartments.sum(axis=0)
        return (self.compartments.T @ interior) / np.maximum(mass[:, None], 1e-8)


def build_atlas(prim, rest, normals, joint_frames=None):
    skin = _skin_weights(prim, len(rest))
    if skin is None:
        return None
    atlas = fit_atlas(rest, normals, *skin)
    if atlas is None:
        return fit_body(rest, normals, *skin, joint_frames or {})
    atlas.joint_frames = joint_frames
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
    atlas.teeth_points = _find_sibling_teeth_points(prim, rest)
    return atlas


def _find_sibling_teeth_points(prim, rest: np.ndarray) -> np.ndarray | None:
    """Locate a character's sibling teeth mesh on the stage (read-only) for exact dental-arch fitting."""
    try:
        stage = prim.GetStage() if prim is not None else None
        if stage is None or len(rest) == 0:
            return None
        head_center = np.asarray(rest, dtype=np.float64).mean(axis=0)
        head_radius = float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0))) * 0.75 + 0.12
        roots = []
        parent = prim.GetParent()
        if parent and parent.IsValid():
            roots.append(parent)
            gp = parent.GetParent()
            if gp and gp.IsValid() and gp.GetPath() != stage.GetPseudoRoot().GetPath():
                roots.append(gp)
        xc = UsdGeom.XformCache()
        candidates = []
        seen = set()
        for root in roots:
            for p in Usd.PrimRange(root):
                if p.GetPath() in seen or not p.IsA(UsdGeom.Mesh):
                    continue
                seen.add(p.GetPath())
                low = p.GetName().lower()
                if "teeth" not in low:
                    continue
                pts_attr = UsdGeom.Mesh(p).GetPointsAttr().Get()
                if not pts_attr or len(pts_attr) < 16:
                    continue
                pts = np.asarray(pts_attr, dtype=np.float64)
                M = np.array(xc.GetLocalToWorldTransform(p), dtype=np.float64)
                world = pts @ M[:3, :3] + M[3, :3]
                if not np.isfinite(world).all():
                    continue
                if float(np.linalg.norm(world.mean(axis=0) - head_center)) > head_radius:
                    continue
                lod_rank = 0 if "lod0" in low else (1 if "lod" not in low else 2)
                candidates.append((lod_rank, -len(world), world))
            if candidates:
                break
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2].astype(np.float64)
    except Exception:
        return None


def fit_atlas(rest, normals, joints, ids, values):
    """Fit an artist-oriented proxy atlas once per mesh and active layer.

    Each facial influence is a soft compartment. Its longest spatial axis
    approximates fibre flow. These are rig-derived estimates, not measurements.
    """
    regions = np.zeros((len(rest), 3), dtype=np.float32)
    compartments = []
    compartment_kinds = []
    axes = []
    attachment_weights = []
    cartilage = np.zeros(len(rest), dtype=np.float32)
    ear_cartilage = np.zeros(len(rest), dtype=np.float32)
    nose_all = np.zeros(len(rest), dtype=np.float32)
    bone = np.zeros(len(rest), dtype=np.float32)
    neck_fat = np.zeros(len(rest), dtype=np.float32)
    raw_neck = np.zeros(len(rest), dtype=np.float32)
    ligament = np.zeros(len(rest), dtype=np.float32)
    for index, path in enumerate(joints):
        name = str(path).split('/')[-1].lower()
        if not name.startswith('facial_'):
            continue
        weights = np.where(ids == index, values, 0).sum(axis=1)
        if 'neck' in name:
            raw_neck += weights
            neck_fat += weights * (.55 if ('neckback' in name or 'neck_back' in name) else .95)
        # Anchor only true bony/ocular/oral landmarks so cheeks, jowls, and submental chin
        # remain free to plump and drape naturally into jowls and double-chin folds.
        if any(key in name for key in ('eyelid', 'brow', 'forehead', 'nosebridge', 'nose_bridge', 'ear')):
            ligament = np.maximum(ligament, weights * 0.80)
        elif any(key in name for key in ('lip', 'mouth')):
            ligament = np.maximum(ligament, weights * 0.45)
        elif 'chin' in name:
            # Keep the anterior bony chin tip (mentalis) anchored so it never balloons forward
            # into a beak, while leaving the underside (submental double-chin) completely free.
            chin_front = np.clip((normals[:, 2] - 0.20) / 0.45, 0.0, 1.0).astype(np.float32)
            ligament = np.maximum(ligament, weights * (0.05 + 0.50 * chin_front))
        if any(key in name for key in ('earcartilage', 'ear_cartilage')) or (
            '_ear' in name and 'beard' not in name and 'tear' not in name
        ):
            ear_cartilage += weights
        if any(key in name for key in ('nosetip', 'nose_tip', 'noseala', 'nose_ala',
                                       'nasal', 'nostril', 'septum', 'nosebridge', 'nose_bridge')):
            nose_all += weights
        if any(key in name for key in ('jaw', 'chin', 'brow', 'forehead',
                                       'zygoma', 'malar', 'temple', 'skull', 'cranium')):
            bone += weights
        column = next((i for i, key in enumerate(('cheek', 'jaw', 'chin')) if key in name), None)
        is_neck_muscle = any(key in name for key in ('neck', 'sterno', 'mastoid', 'platysma'))
        is_face_sheet = any(key in name for key in ('temple', 'temporalis', 'forehead', 'brow', 'zygoma', 'malar', 'nasolabial'))
        if column is None and not is_neck_muscle and not is_face_sheet:
            continue
        active = weights > 0
        if not active.any():
            continue
        if column is not None:
            regions[:, column] += weights
        compartments.append(weights)
        if is_neck_muscle:
            compartment_kinds.append('fusiform')
        elif column in (1, 2):  # jaw (masseter) / chin (mentalis)
            compartment_kinds.append('block')
        else:  # cheek, zygomaticus, temporalis, brow, forehead, nasolabial sheets
            compartment_kinds.append('sheet')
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
    # Anatomically split the nose along its vertical axis:
    #   - Upper ~45% = rigid Nasal Bone (aligned with glabella/brow above)
    #   - Lower ~55% = Nasal Cartilage (tip, alae, septum, coupled to nasal bone border)
    nasal_bone = np.zeros(len(rest), dtype=np.float32)
    if nose_all.any():
        nose_active = nose_all > 0.05
        if nose_active.any():
            # Use Y as vertical axis (standard MetaHuman Y-up)
            ny = rest[:, 1]
            y_lo = float(ny[nose_active].min())
            y_hi = float(ny[nose_active].max())
            if (y_hi - y_lo) > 1e-4:
                h_n = np.clip((ny - y_lo) / (y_hi - y_lo), 0.0, 1.0)
                t_bone = np.clip((h_n - 0.42) / 0.22, 0.0, 1.0)
                bone_frac = (t_bone * t_bone * (3.0 - 2.0 * t_bone)).astype(np.float32)
                nasal_bone = nose_all * bone_frac
                nasal_cart = nose_all * (1.0 - bone_frac)
            else:
                nasal_cart = nose_all
            cartilage = np.maximum(ear_cartilage, nasal_cart)
            bone = bone + nasal_bone
        else:
            cartilage = np.maximum(ear_cartilage, nose_all)
    else:
        cartilage = ear_cartilage

    if not compartments and not cartilage.any() and not neck_fat.any():
        return None
    if not compartments:
        compartments.append(np.zeros(len(rest), dtype=np.float32))
        axes.append(np.zeros(3, dtype=np.float32))
        attachment_weights.append(np.ones(len(rest), dtype=np.float32))
    # A scale-relative inner envelope limits repeated inward tissue edits.
    face = (regions.sum(axis=1) + cartilage) > 0
    depth = np.zeros(len(rest), dtype=np.float32)
    if face.any():
        span = np.linalg.norm(np.ptp(rest[face], axis=0))
        # Attenuate fat growth on the bony anterior chin tip while preserving full weight
        # on the underside of the chin (submental double-chin) and boosting cheek/jowl fullness.
        face_fwd_r = normals[face].mean(axis=0)
        fn_r = float(np.linalg.norm(face_fwd_r))
        if fn_r > 1e-6:
            face_fwd_r = face_fwd_r / fn_r
            chin_front_tip = np.clip((normals @ face_fwd_r - 0.20) / 0.45, 0.0, 1.0).astype(np.float32)
            submental_under = np.clip((-normals[:, 1] - 0.08) / 0.50, 0.0, 1.0).astype(np.float32)
            chin_submental_mask = np.clip(0.22 + 0.78 * np.maximum(1.0 - chin_front_tip, submental_under), 0.22, 1.0)
            regions[:, 2] = regions[:, 2] * chin_submental_mask
        regions[:, 0] = np.clip(regions[:, 0] * 1.35, 0.0, 1.0)
        regions[:, 1] = np.clip(regions[:, 1] * 1.45, 0.0, 1.0)
        depth[:] = span * (0.025 + 0.055 * regions[:, 0])
    if neck_fat.any():
        span = np.linalg.norm(np.ptp(rest[neck_fat >= .15 * neck_fat.max()], axis=0))
        # Anterior/submental throat carries the fullest fat and drapes into neck rolls,
        # while lateral and posterior nuchal neck still thicken smoothly at high body fat.
        if face.any():
            face_fwd = normals[face].mean(axis=0)
            fn = float(np.linalg.norm(face_fwd))
            if fn > 1e-6:
                face_fwd = face_fwd / fn
                front_facing = np.clip((normals @ face_fwd + 0.15) / 0.75, 0.0, 1.0).astype(np.float32)
                neck_fat = neck_fat * (0.48 + 0.52 * front_facing)
                # Gentle posterior cervical spine anchor only (never lock anterior/lateral throat)
                back_only = np.clip((-normals @ face_fwd - 0.35) / 0.50, 0.0, 1.0).astype(np.float32)
                ligament = np.maximum(ligament, np.clip(raw_neck * back_only * 0.24, 0.0, 0.28))
        # Soft cervicomental retaining crease right at the chin-to-throat overlap so heavy
        # submental fat overhangs the upper anterior neck as a natural double-chin fold.
        cm_crease = np.sqrt(np.clip(regions[:, 2] * neck_fat, 0.0, 1.0))
        ligament = np.maximum(ligament, cm_crease * 0.28)
        # Rig influence tapers the pad into its surrounding skin.
        neck_fat = np.clip(1.25 * neck_fat, 0, 1)
        neck_fat = neck_fat ** 2 * (3 - 2 * neck_fat)
        # Keep anterior submental fat depth proportional to cheek/chin depth
        depth = np.maximum(depth, min(span * .045, 0.016) * neck_fat)
    return FaceAtlas(rest.copy(), normals.copy(), regions, np.column_stack(compartments),
                     np.asarray(axes, dtype=np.float32), depth,
                     attachment_weights=np.column_stack(attachment_weights),
                     cartilage=np.clip(cartilage, 0, 1),
                     bone=np.clip(bone, 0, 1) if bone.any() else None,
                     neck_fat=neck_fat,
                     compartment_kinds=compartment_kinds,
                     ligament=np.clip(ligament, 0, 1),
                     nasal_bone=np.clip(nasal_bone, 0, 1) if nasal_bone.any() else None)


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


def _posed_body_axes(joint_frames: dict, rest: np.ndarray):
    """Derive pose-invariant global Up, Left, and Anterior (Forward) unit axes from the rig."""
    if 'pelvis' in joint_frames and 'neck_01' in joint_frames:
        up = joint_frames['neck_01'][3, :3] - joint_frames['pelvis'][3, :3]
    elif 'spine_01' in joint_frames and 'spine_05' in joint_frames:
        up = joint_frames['spine_05'][3, :3] - joint_frames['spine_01'][3, :3]
    else:
        ext = rest.max(axis=0) - rest.min(axis=0)
        up = np.zeros(3, dtype=np.float64)
        up[int(np.argmax(ext))] = 1.0
    up = np.asarray(up, dtype=np.float64)
    up /= max(float(np.linalg.norm(up)), 1e-8)

    if 'upperarm_l' in joint_frames and 'upperarm_r' in joint_frames:
        left = joint_frames['upperarm_l'][3, :3] - joint_frames['upperarm_r'][3, :3]
    elif 'thigh_l' in joint_frames and 'thigh_r' in joint_frames:
        left = joint_frames['thigh_l'][3, :3] - joint_frames['thigh_r'][3, :3]
    else:
        left = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    left = np.asarray(left, dtype=np.float64)
    left = left - np.dot(left, up) * up
    l_norm = float(np.linalg.norm(left))
    left = (left / l_norm) if l_norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    fwd = np.cross(left, up)
    f_norm = float(np.linalg.norm(fwd))
    fwd = (fwd / f_norm) if f_norm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Disambiguate anterior direction using foot->ball toe vector if present
    for side in ('l', 'r'):
        if f'foot_{side}' in joint_frames and f'ball_{side}' in joint_frames:
            toe = np.asarray(joint_frames[f'ball_{side}'][3, :3] - joint_frames[f'foot_{side}'][3, :3], dtype=np.float64)
            if float(np.dot(toe, fwd)) < 0.0:
                fwd = -fwd
                left = -left
            break
    return up.astype(np.float32), left.astype(np.float32), fwd.astype(np.float32)


def fit_body(rest, normals, joints, ids, values, joint_frames):
    """Fit tissue regions, 18 anatomical fat compartments, and retaining ligaments between posed joints."""
    leaves = [str(path).split('/')[-1].lower() for path in joints]
    compartments, axes, attachments, compartment_kinds = [], [], [], []
    fat = np.zeros(len(rest), dtype=np.float32)
    bone = np.zeros_like(fat)
    cartilage = np.zeros_like(fat)
    depth = np.zeros_like(fat)
    ligament = np.zeros_like(fat)
    body_up, body_left, body_fwd = _posed_body_axes(joint_frames, rest)

    # 20 macro anatomical fat compartments (paired L/R) for realistic adipose distribution
    pad_names = [
        'epigastric_l', 'epigastric_r',
        'infraumbilical_l', 'infraumbilical_r',
        'flank_l', 'flank_r',
        'pectoral_l', 'pectoral_r',
        'subscapular_l', 'subscapular_r',
        'tricep_l', 'tricep_r',
        'gluteal_l', 'gluteal_r',
        'thigh_l', 'thigh_r',
        'calf_l', 'calf_r',
        'forearm_l', 'forearm_r',
        'neck_collar',
    ]
    pad_map = {name: np.zeros(len(rest), dtype=np.float32) for name in pad_names}

    for upper, lower, twist_prefixes in body_segments():
        if upper not in joint_frames or lower not in joint_frames:
            continue
        origin, endpoint = joint_frames[upper][3, :3], joint_frames[lower][3, :3]
        segment = endpoint - origin
        length = np.linalg.norm(segment)
        if length <= 1e-6:
            continue
        axis = segment / length
        # Use true anterior vector projected perpendicular to segment axis on trunk/legs,
        # falling back to joint frame transverse axis only when collinear with body_fwd.
        ant_proj = body_fwd - np.dot(body_fwd, axis) * axis
        ant_len = float(np.linalg.norm(ant_proj))
        if ant_len > 0.25:
            bend = ant_proj / ant_len
        else:
            basis = joint_frames[upper][:3, :3]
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
        fat_weight = upper_weight * np.clip((t + .45) * 4, 0, 1) * np.clip((1.35 - t) * 4, 0, 1)
        split = np.clip(.5 + (relative @ bend) / (.24 * length), 0, 1)
        attachment = np.clip(np.minimum(t - .06, .94 - t) * 5, 0, 1)
        # Consistent lateral coordinate (+ = anatomical Left, - = anatomical Right)
        lat_world = (relative @ body_left) / max(length, 1e-4)
        is_left_w = np.clip(0.5 + lat_world * 3.5, 0.0, 1.0).astype(np.float32)
        is_right_w = (1.0 - is_left_w).astype(np.float32)

        if upper in ('pelvis', 'spine_01', 'spine_02', 'spine_03'):
            lat = lat_world
            front_w = fat_weight * split
            back_w = fat_weight * (1 - split)
            ab_band = np.clip(np.sin(np.clip(t, 0, 1) * np.pi), 0, 1) ** 1.5
            midline_gap = np.clip((np.abs(lat) - 0.07) / 0.14, 0, 1)
            rectus_zone = np.clip((0.85 - np.abs(lat)) / 0.25, 0, 1) * midline_gap
            oblique_zone = np.clip((np.abs(lat) - 0.52) / 0.28, 0, 1)

            if upper == 'pelvis':
                # Broad U-shaped suprapubic/inguinal retaining crease (lets lower-belly
                # apron overhang evenly across the width instead of funneling into a V-point)
                v_crease_t = 0.22 + 0.20 * (np.clip(np.abs(lat) / 0.95, 0.0, 1.0) ** 1.6)
                inguinal = front_w * np.exp(-(((t - v_crease_t) / 0.26) ** 2)) * np.clip(1.25 - np.abs(lat), 0.0, 1.0)
                ligament = np.maximum(ligament, inguinal * 0.20)
                # Very compliant iliac crest transition so outer hips blend smoothly
                iliac = fat_weight * oblique_zone * np.exp(-(((t - 0.85) / 0.28) ** 2))
                ligament = np.maximum(ligament, iliac * 0.20)
                # Infraumbilical lower-belly pad above U-crease + Posterior gluteal pad
                above_inguinal = np.clip((t - v_crease_t + 0.18) * 2.8, 0.0, 1.0)
                pad_map['infraumbilical_l'] = np.maximum(pad_map['infraumbilical_l'], front_w * above_inguinal * (1.0 - oblique_zone) * is_left_w * 1.15)
                pad_map['infraumbilical_r'] = np.maximum(pad_map['infraumbilical_r'], front_w * above_inguinal * (1.0 - oblique_zone) * is_right_w * 1.15)
                # Keep lateral hip flank fuller anteriorly/laterally and smoothly blended into glutes posteriorly
                pelvis_flank_w = fat_weight * oblique_zone * (0.35 + 0.65 * split) * 0.88
                pad_map['flank_l'] = np.maximum(pad_map['flank_l'], pelvis_flank_w * is_left_w)
                pad_map['flank_r'] = np.maximum(pad_map['flank_r'], pelvis_flank_w * is_right_w)
                # Smooth lower gluteal fold and continuous upper-hip taper into lower back
                glute_fold = back_w * np.exp(-(((t + 0.22) / 0.18) ** 2))
                ligament = np.maximum(ligament, glute_fold * 0.42)
                glute_top_taper = np.clip((1.15 - t) * 1.25, 0.55, 1.0)
                glute_body = back_w * np.clip((t + 0.18) * 3.0, 0.0, 1.0) * glute_top_taper
                pad_map['gluteal_l'] = np.maximum(pad_map['gluteal_l'], glute_body * is_left_w * 0.95)
                pad_map['gluteal_r'] = np.maximum(pad_map['gluteal_r'], glute_body * is_right_w * 0.95)
            else:
                # Soft linea alba & compact navel dimple (no vertebra-junction horizontal stripes
                # so heavy abdominal fat unifies into one smooth, rounded dome/apron)
                la_strength = 0.12 if upper == 'spine_01' else 0.22
                ligament = np.maximum(ligament, front_w * (1.0 - midline_gap) * la_strength)
                # Compact umbilicus (navel) dimple at spine_01 -> spine_02 junction
                if upper == 'spine_01':
                    umb_d2 = ((t - 0.92) / 0.16) ** 2 + (lat / 0.11) ** 2
                    ligament = np.maximum(ligament, front_w * np.exp(-umb_d2) * 0.34)
                    pad_map['infraumbilical_l'] = np.maximum(pad_map['infraumbilical_l'], front_w * (1.0 - oblique_zone) * is_left_w * 1.15)
                    pad_map['infraumbilical_r'] = np.maximum(pad_map['infraumbilical_r'], front_w * (1.0 - oblique_zone) * is_right_w * 1.15)
                else:
                    if upper == 'spine_02':
                        umb_d2 = ((t - 0.05) / 0.16) ** 2 + (lat / 0.11) ** 2
                        ligament = np.maximum(ligament, front_w * np.exp(-umb_d2) * 0.34)
                    epig_scale = 1.05 if upper == 'spine_02' else 0.88
                    pad_map['epigastric_l'] = np.maximum(pad_map['epigastric_l'], front_w * (1.0 - oblique_zone) * is_left_w * epig_scale)
                    pad_map['epigastric_r'] = np.maximum(pad_map['epigastric_r'], front_w * (1.0 - oblique_zone) * is_right_w * epig_scale)
                # Gentle sub-pectoral transition at top of spine_03 (avoids hard horizontal shelf)
                if upper == 'spine_03':
                    imf_t = 0.84 - 0.12 * np.clip((np.abs(lat) - 0.35) / 0.45, 0.0, 1.0)
                    imf = front_w * np.exp(-(((t - imf_t) / 0.22) ** 2)) * np.clip((np.abs(lat) - 0.10) / 0.15, 0.0, 1.0)
                    ligament = np.maximum(ligament, imf * 0.26)
                # Taper flanks smoothly upward from full lower waist/love handles toward narrower upper ribs
                flank_scale = 1.02 if upper == 'spine_01' else (0.76 if upper == 'spine_02' else 0.42)
                flank_w = fat_weight * oblique_zone * (0.45 + 0.55 * split) * flank_scale
                pad_map['flank_l'] = np.maximum(pad_map['flank_l'], flank_w * is_left_w)
                pad_map['flank_r'] = np.maximum(pad_map['flank_r'], flank_w * is_right_w)
                back_scale = 0.86 if upper == 'spine_01' else (0.68 if upper == 'spine_02' else 0.54)
                pad_map['subscapular_l'] = np.maximum(pad_map['subscapular_l'], back_w * is_left_w * back_scale)
                pad_map['subscapular_r'] = np.maximum(pad_map['subscapular_r'], back_w * is_right_w * back_scale)

            left_mask = (lat > 0).astype(np.float32)
            right_mask = (lat < 0).astype(np.float32)
            for cw, kind in (
                (front_w * rectus_zone * left_mask * ab_band, 'ab'),
                (front_w * rectus_zone * right_mask * ab_band, 'ab'),
                (front_w * oblique_zone * left_mask, 'block'),
                (front_w * oblique_zone * right_mask, 'block'),
                (back_w, 'block'),
            ):
                if cw.any():
                    compartments.append(cw)
                    compartment_kinds.append(kind)
                    axes.append(axis)
                    attachments.append(attachment)
        elif upper in ('spine_04', 'spine_05'):
            lat = lat_world
            front_w = fat_weight * split
            back_w = fat_weight * (1 - split)
            sternum_gap = np.clip((np.abs(lat) - 0.07) / 0.16, 0, 1)
            # Soft sternum midline and inframammary transition so heavy pectorals flow naturally
            ligament = np.maximum(ligament, front_w * (1.0 - sternum_gap) * 0.38)
            if upper == 'spine_04':
                imf = front_w * sternum_gap * np.exp(-(((t - 0.06) / 0.24) ** 2))
                ligament = np.maximum(ligament, imf * 0.30)
            pec_w = front_w * sternum_gap * (0.95 if upper == 'spine_04' else 0.55)
            pad_map['pectoral_l'] = np.maximum(pad_map['pectoral_l'], pec_w * is_left_w)
            pad_map['pectoral_r'] = np.maximum(pad_map['pectoral_r'], pec_w * is_right_w)
            uback_scale = 0.48 if upper == 'spine_04' else 0.36
            pad_map['subscapular_l'] = np.maximum(pad_map['subscapular_l'], back_w * is_left_w * uback_scale)
            pad_map['subscapular_r'] = np.maximum(pad_map['subscapular_r'], back_w * is_right_w * uback_scale)
            left_mask = (lat > 0).astype(np.float32)
            right_mask = (lat < 0).astype(np.float32)
            for cw, kind in (
                (front_w * sternum_gap * left_mask, 'block'),
                (front_w * sternum_gap * right_mask, 'block'),
                (back_w, 'block'),
            ):
                if cw.any():
                    compartments.append(cw)
                    compartment_kinds.append(kind)
                    axes.append(axis)
                    attachments.append(attachment)
        else:
            compartments.extend((fat_weight * split, fat_weight * (1 - split)))
            seg_kind = 'block' if upper.startswith(('spine_', 'pelvis', 'clavicle')) else 'fusiform'
            compartment_kinds.extend((seg_kind, seg_kind))
            axes.extend((axis, axis))
            attachments.extend((attachment, attachment))
            side_s = 'l' if upper.endswith('_l') else ('r' if upper.endswith('_r') else None)
            if side_s is not None:
                # True posterior/inferior hanging mask for tricep "bat-wing" and glute/thigh pads
                down_dir = -body_up - np.dot(-body_up, axis) * axis
                d_len = float(np.linalg.norm(down_dir))
                hang_split = np.clip(0.55 + (relative @ (down_dir / d_len)) / (0.28 * length), 0.15, 1.0) if d_len > 1e-4 else (1.0 - split)
                if upper.startswith('upperarm_'):
                    # Taper proximal inner/underside arm near the axillary fold so arm and lateral
                    # chest fat do not collide into a boxy armpit shelf.
                    taper_axilla = np.clip((t - 0.08) * 2.8, 0.18, 1.0)
                    axilla_blend = (1.0 - hang_split) * 0.45 + hang_split * taper_axilla
                    taper_elbow = np.clip((0.92 - t) * 3.5, 0.22, 1.0)
                    pad_map[f'tricep_{side_s}'] = np.maximum(pad_map[f'tricep_{side_s}'], fat_weight * (0.28 + 0.72 * axilla_blend) * taper_elbow)
                elif upper.startswith('thigh_'):
                    # Smooth taper right across the knee so medial/posterior thigh fat bridges
                    # naturally into the calf instead of pinching into an hourglass.
                    taper_knee = np.clip((1.22 - t) * 1.15, 0.52, 1.0)
                    thigh_profile = 0.74 + 0.26 * (1.0 - split)
                    g_fold = fat_weight * (1.0 - split) * np.exp(-(((t - 0.06) / 0.14) ** 2))
                    ligament = np.maximum(ligament, g_fold * 0.48)
                    pad_map[f'thigh_{side_s}'] = np.maximum(pad_map[f'thigh_{side_s}'], fat_weight * taper_knee * thigh_profile)
                elif upper.startswith('calf_'):
                    # Smooth knee-to-calf flow tapering toward the ankle, keeping shin crest leaner
                    taper_ankle = np.clip((0.88 - t) * 1.75, 0.14, 0.78) * np.clip((t + 0.25) * 2.2, 0.62, 1.0)
                    shin_lean = 0.24 + 0.76 * (1.0 - split)
                    ligament = np.maximum(ligament, fat_weight * split * 0.24)
                    pad_map[f'calf_{side_s}'] = np.maximum(pad_map[f'calf_{side_s}'], fat_weight * taper_ankle * shin_lean)
                elif upper.startswith('lowerarm_'):
                    # Forearms carry minimal fat and taper smoothly toward the wrist
                    taper_wrist = np.clip((0.88 - t) * 2.4, 0.12, 0.65)
                    pad_map[f'forearm_{side_s}'] = np.maximum(pad_map[f'forearm_{side_s}'], fat_weight * taper_wrist * 0.70)
                elif upper.startswith('clavicle_'):
                    # Bony clavicular ridge anchor
                    ligament = np.maximum(ligament, fat_weight * split * 0.78)
                    pad_map[f'pectoral_{side_s}'] = np.maximum(pad_map[f'pectoral_{side_s}'], fat_weight * np.clip((t - 0.2) * 2.0, 0.0, 0.45))
            elif upper in ('neck_01', 'neck_02'):
                # Continuous lower/mid cervical fat collar (anterior, anterolateral, and
                # nuchal pad) bridging seamlessly into the head's submental/neck fat.
                collar_w = fat_weight * (0.62 + 0.38 * split)
                pad_map['neck_collar'] = np.maximum(pad_map['neck_collar'], collar_w)
                # Horizontal retaining creases at the suprasternal/clavicular base (t~0.05)
                # and mid-neck (t~0.55) encourage realistic horizontal neck rolls under gravity.
                if upper == 'neck_01':
                    base_crease = fat_weight * split * np.exp(-(((t - 0.05) / 0.22) ** 2))
                    mid_crease = fat_weight * split * np.exp(-(((t - 0.55) / 0.20) ** 2))
                    ligament = np.maximum(ligament, base_crease * 0.34)
                    ligament = np.maximum(ligament, mid_crease * 0.24)

        # Anatomically realistic regional fat deposition scale
        if upper.startswith(('thumb_', 'index_', 'middle_', 'ring_', 'pinky_')):
            fat_scale = .10
        elif upper.startswith(('hand_', 'foot_')):
            fat_scale = .18
        elif upper.startswith('clavicle_'):
            fat_scale = .35
        elif upper.startswith(('lowerarm_', 'calf_')):
            taper_d = np.clip((0.90 - t) * 2.5, 0.18, 0.68)
            shin_f = (0.30 + 0.70 * (1.0 - split)) if upper.startswith('calf_') else 0.72
            fat_scale = taper_d * shin_f
        elif upper.startswith('upperarm_'):
            fat_scale = (0.45 + 0.55 * (1.0 - split)) * np.clip((0.94 - t) * 3.0, 0.25, 1.0)
        elif upper.startswith('thigh_'):
            fat_scale = np.clip((0.92 - t) * 3.0, 0.22, 1.0)
        elif upper in ('spine_04', 'spine_05'):
            stern_lean = np.clip((np.abs(lat_world) - 0.06) / 0.16, 0.15, 1.0)
            fat_scale = split * stern_lean * 0.92 + (1.0 - split) * 0.65
        else:
            fat_scale = 1.0
        fat = np.clip(fat + fat_weight * fat_scale, 0, 1)
        joint_distance = np.linalg.norm(rest - endpoint, axis=1) / length
        joint_weight = np.clip(upper_weight + lower_weight, 0, 1)
        bone_weight = joint_weight * np.clip(1 - joint_distance / .26, 0, 1)
        bone = np.maximum(bone, bone_weight)
        # Keep the knee and cervical neck ligaments gentle so heavy thigh/calf and
        # neck/double-chin fat bridge and fold naturally instead of pinching rigid.
        if upper.startswith(('thigh_', 'calf_')):
            ligament = np.maximum(ligament, bone_weight * (0.10 + 0.22 * split))
        elif upper in ('neck_01', 'neck_02') or (upper == 'spine_05' and lower == 'neck_01'):
            ligament = np.maximum(ligament, bone_weight * (0.08 + 0.14 * (1.0 - split)))
        else:
            ligament = np.maximum(ligament, bone_weight * 0.72)
        if not upper.startswith(('spine_', 'neck_', 'pelvis')):
            cartilage = np.maximum(cartilage, joint_weight * np.clip(1 - joint_distance / .18, 0, 1))
        # Subcutaneous tissue thickness scales with local cross-sectional radius
        radial = np.linalg.norm(relative - (t * length)[:, None] * axis, axis=1)
        seg_depth = np.clip(radial * .24, .004, .042)
        depth = np.maximum(depth, seg_depth * fat_weight * np.clip(fat_scale, 0.2, 1.0) + np.minimum(seg_depth * .30, .007) * bone_weight)
    if not compartments:
        return None
    fat_pads_arr = np.column_stack([pad_map[name] for name in pad_names]).astype(np.float32)
    regions = np.column_stack((fat, np.zeros_like(fat), np.zeros_like(fat)))
    return FaceAtlas(rest.copy(), normals.copy(), regions, np.column_stack(compartments),
                     np.asarray(axes), depth, attachment_weights=np.column_stack(attachments),
                     cartilage=cartilage, bone=bone, compartment_kinds=compartment_kinds,
                     ligament=np.clip(ligament, 0, 1), joint_frames=joint_frames, is_body=True,
                     fat_pads=fat_pads_arr, fat_pad_names=pad_names)


def _solve_influence(weight, radial_distance, mobility, seed, adjacency):
    """Relax the requested tissue edit against a fixed outer brush boundary."""
    offsets, neighbors = adjacency
    eligible = (radial_distance < 1) & (mobility > 0)
    result = np.zeros_like(weight)
    if not eligible[seed]:
        return result

    def edges_for(vertices):
        counts = offsets[vertices + 1] - offsets[vertices]
        starts = np.cumsum(counts) - counts
        edges = np.repeat(offsets[vertices] - starts, counts) + np.arange(counts.sum())
        return counts, neighbors[edges]

    # Restrict the solve to the component under the stroke. A second sheet,
    # eyelid or lip can be spatially close without sharing this local patch.
    visited = np.zeros(len(weight), dtype=bool)
    frontier = np.array([seed])
    visited[seed] = True
    while frontier.size:
        _, adjacent = edges_for(frontier)
        frontier = np.unique(adjacent[eligible[adjacent] & ~visited[adjacent]])
        visited[frontier] = True

    vertices = np.flatnonzero(visited)
    counts, adjacent = edges_for(vertices)
    rows = np.repeat(np.arange(len(vertices)), counts)
    local = np.full(len(weight), -1, dtype=np.intp)
    local[vertices] = np.arange(len(vertices))
    inside = visited[adjacent]
    rows, columns = rows[inside], local[adjacent[inside]]
    neighbor_mobility = mobility[vertices[columns]]
    degree = np.maximum(1, counts)

    # Core vertices track the tissue edit; the transition band increasingly
    # favors the surrounding surface. Excluded neighbors contribute zero.
    radial = radial_distance[vertices]
    transition = np.clip((radial - .55) / .45, 0, 1)
    rim = transition ** 2 * (3 - 2 * transition)
    # A scalar edit solves one channel. Muscle transports a 3D displacement.
    channels = weight.reshape(len(weight), -1)
    target = channels[vertices] * (1 - rim[:, None])
    constraint = 2 * (1 - rim)
    denominator = 1 + constraint + 3 * rim
    influence = target.copy()
    for _ in range(6):
        average = np.column_stack([
            np.bincount(rows, weights=channel[columns] * neighbor_mobility, minlength=len(vertices)) / degree
            for channel in influence.T
        ])
        average[counts == 0] = influence[counts == 0]
        influence = (constraint[:, None] * target + average) / denominator[:, None]
    result[vertices] = (influence * (1 - rim[:, None])).reshape(result[vertices].shape)
    return result


def _muscle_shape(atlas, distance2, nearest, radius, adjacency, *, whole_compartment=False):
    """Resize fitted muscle cross-sections and carry their motion to the skin."""
    nearby = np.array([nearest])
    if adjacency is not None:
        offsets, neighbors = adjacency
        ring = neighbors[offsets[nearest]:offsets[nearest + 1]]
        nearby = np.r_[nearest, ring[distance2[ring] < radius ** 2]]
    contact = np.maximum(0, 1 - distance2[nearby] / radius ** 2)
    picked = contact @ atlas.compartments[nearby]
    total = picked.sum()
    region = np.zeros_like(atlas.rest)
    anchored = np.zeros(len(atlas.rest), dtype=bool)
    if total <= 0:
        return region, anchored

    if whole_compartment:
        # Select the entire anatomical muscle compartment(s) under the cursor dot
        active_cols = np.flatnonzero(picked)
        vertices = np.flatnonzero(atlas.compartments[:, active_cols].sum(axis=1) > 1e-4)
    else:
        vertices = np.flatnonzero(distance2 < radius ** 2)
    rest = atlas.rest[vertices]
    support = np.zeros(len(vertices))
    free = np.zeros(len(vertices))
    for index in np.flatnonzero(picked):
        axis = atlas.axes[index]
        relative = rest - atlas.muscle_centers[index]
        cross_section = relative - (relative @ axis)[:, None] * axis
        length = np.linalg.norm(cross_section, axis=1)
        radial = cross_section / np.maximum(length[:, None], 1e-8)
        # Skin receives a fraction of the radial motion based on its rig
        # coupling; in whole-compartment mode the entire muscle belly responds.
        if whole_compartment:
            band = 1.0
        else:
            along = (rest - atlas.rest[nearest]) @ axis
            band = np.clip(1 - (along / radius) ** 2, 0, 1) ** 2
        coupling = atlas.compartments[vertices, index] * (picked[index] / total)
        attachment = atlas.attachment_weights[vertices, index] if atlas.attachment_weights is not None else 1
        tendon_taper = attachment ** 2 * (3 - 2 * attachment)
        # The fitted depth bounds cross-section growth on wide brush strokes.
        travel = np.minimum(length, 4 * atlas.depth[vertices])
        region[vertices] += (coupling * band * tendon_taper * travel)[:, None] * radial
        support += coupling
        free += coupling * tendon_taper
    anchored[vertices] = (support > 0) & (free == 0)
    return region, anchored


def limit_outward_displacement(atlas, points, delta, *, soften=True):
    """Brake near the fitted tissue envelope, including across separate strokes."""
    offset = np.einsum('ij,ij->i', points - atlas.rest, atlas.normals)
    outward = np.einsum('ij,ij->i', delta, atlas.normals)
    moving = outward > 0
    limit = atlas.depth[moving]
    remaining = np.maximum(0, limit - offset[moving])
    scale = np.minimum(1, remaining / outward[moving])
    if soften:
        # Reserve the last half of the thickness for progressively smaller edits.
        brake = np.divide(2 * remaining, limit, out=np.zeros_like(remaining), where=limit > 0)
        scale = np.minimum(scale, brake)
    delta[moving] *= scale[:, None]
    return delta


def _fat_shape(atlas, nearest, offsets, radius, gravity):
    cheek, jaw, chin = atlas.regions.T
    influences = atlas.compartments[nearest]
    overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
    facial_weight = overlap * np.sqrt(np.clip(cheek + .35 * (jaw + chin), 0, 1))
    neck = atlas.neck_fat
    neck_weight = neck[nearest] if neck is not None else 0
    total = influences.sum() + neck_weight
    if total <= 0:
        return facial_weight, atlas.normals

    neck_mix = neck_weight / total
    neck_pad = neck * neck_weight if neck_weight > 0 else 0
    weight = (1 - neck_mix) * facial_weight + neck_mix * neck_pad
    if gravity is None:
        return weight, atlas.normals

    normal = atlas.normals[nearest]
    downhill_at_hit = gravity - np.dot(gravity, normal) * normal
    downhill_distance = np.clip(offsets @ downhill_at_hit / radius, -1, 1)
    downhill = gravity - (atlas.normals @ gravity)[:, None] * atlas.normals
    face_mass = cheek[nearest] + jaw[nearest] + chin[nearest]
    cheek_mix = (1 - neck_mix) * cheek[nearest] / face_mass if face_mass > 0 else 0
    # Shift the cheek's fullness downhill within its supported patch.
    # Normalizing the target keeps this from acting as a strength boost.
    cheek_pad = facial_weight * np.exp(3.6 * downhill_distance)
    footprint = np.maximum(0, 1 - np.einsum('ij,ij->i', offsets, offsets) / radius ** 2) ** 3
    tilted_sum = float(cheek_pad @ footprint)
    if tilted_sum > 0:
        cheek_pad *= float(facial_weight @ footprint) / tilted_sum
    weight += cheek_mix * (cheek_pad - facial_weight)
    if neck_weight > 0:
        weight += neck_mix * neck_pad * np.expm1(2.4 * downhill_distance)
    # Carry the skin downhill over the pad as well as changing its thickness.
    sag = .15 + .75 * cheek_mix
    if neck_weight > 0:
        sag = sag + .55 * neck_mix * neck
    return weight, atlas.normals + np.asarray(sag).reshape(-1, 1) * downhill


def displacement(tool, atlas, points, normals, hit, radius, strength, mask, backface,
                 *, adjacency=None, stroke_start=None, gravity=None, tris=None,
                 whole_compartment=False):
    offsets = points - hit
    distance2 = np.einsum('ij,ij->i', offsets, offsets)
    nearest = int(distance2.argmin())
    cheek, jaw, chin = atlas.regions.T
    # Use the fitted surface to avoid steepening a dab as live normals rotate.
    direction = atlas.normals
    if tool == 'muscle':
        muscle_motion, anchored = _muscle_shape(
            atlas, distance2, nearest, radius, adjacency, whole_compartment=whole_compartment
        )
    elif tool == 'fat':
        weight, direction = _fat_shape(atlas, nearest, offsets, radius, gravity)
    elif tool == 'bone':
        base_bone = atlas.bone if atlas.bone is not None else np.clip(jaw + chin, 0, 1)
        if whole_compartment:
            influences = atlas.compartments[nearest]
            overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
            if overlap.max() > 1e-4:
                weight = base_bone * overlap
            else:
                # Localize bony landmarks (nasal bridge, septum, brow) around the hit
                local_r = max(float(radius), 0.025)
                weight = base_bone * np.exp(-distance2 / (2.0 * local_r * local_r)).astype(np.float32)
        else:
            weight = base_bone
        direction = atlas.normals[nearest]
    elif tool == 'cartilage':
        if atlas.cartilage is None:
            return np.zeros_like(points)
        weight = atlas.cartilage
        if whole_compartment and adjacency is not None and weight[nearest] > 0:
            # Isolate only the connected cartilage structure under the crosshair
            # (e.g., just the clicked ear or just the nose; mirror handles the other side).
            offsets_a, neighbors_a = adjacency
            eligible = weight > 1e-4
            visited = np.zeros(len(weight), dtype=bool)
            frontier = np.array([nearest], dtype=np.intp)
            visited[nearest] = True
            while frontier.size:
                counts = offsets_a[frontier + 1] - offsets_a[frontier]
                starts = np.cumsum(counts) - counts
                edges = np.repeat(offsets_a[frontier] - starts, counts) + np.arange(counts.sum())
                adj = neighbors_a[edges]
                frontier = np.unique(adj[eligible[adj] & ~visited[adj]])
                visited[frontier] = True
            weight = np.where(visited, weight, 0.0)
        direction = 0.65 * atlas.normals + 0.35 * atlas.normals[nearest]
    else:
        raise ValueError(f'Unknown anatomy brush {tool}')
    if tool != "muscle" and weight[nearest] <= 0:
        return np.zeros_like(points)
    t = np.clip(distance2 / radius ** 2, 0, 1)
    # Quintic taper has zero slope and curvature where it meets untouched mesh.
    # In whole_compartment mode, the anatomical compartment weights define the region.
    if whole_compartment:
        falloff = np.ones_like(t)
    else:
        u = 1 - t
        falloff = u ** 3 * (1 + 3 * t + 6 * t ** 2)
    mobility = np.clip(1 - mask, 0, 1)
    if atlas.cartilage is not None and tool != 'cartilage':
        # Soft tissue can still move over partial support. When sculpting the nasal bone
        # in whole_compartment mode, couple the attached upper nasal cartilage smoothly
        # so the nose bridge and cartilage move together without a 90° step.
        on_nasal_bone = (
            whole_compartment
            and tool == 'bone'
            and atlas.nasal_bone is not None
            and float(atlas.nasal_bone[nearest]) > 0.15
        )
        if on_nasal_bone:
            support = 1.0 - 0.35 * atlas.cartilage
            mobility *= support
        else:
            support = 1 - atlas.cartilage
            mobility *= support ** 2 if tool == 'bone' else support
    if atlas.protection is not None:
        mobility *= (1 - atlas.protection) ** 2
    if backface is not None:
        facing = np.clip((.25 - normals @ backface) / .5, 0, 1)
        mobility *= facing ** 2 * (3 - 2 * facing)
    if tool == 'muscle':
        mobility[anchored] = 0
        if adjacency is not None and not whole_compartment:
            muscle_motion = _solve_influence(muscle_motion, np.sqrt(t), mobility, nearest, adjacency)
        delta = strength * .16 * (falloff * mobility)[:, None] * muscle_motion
        length = np.linalg.norm(delta, axis=1)
        # Cross-section edits can slide the skin as well as lift it. Limit
        # travel along the transferred motion even where it is tangential.
        travel = np.einsum('ij,ij->i', points - atlas.rest, delta) / np.maximum(length, 1e-8)
        remaining = np.maximum(0, atlas.depth - travel)
        delta *= np.minimum(1, remaining / np.maximum(length, 1e-8))[:, None]
    else:
        if adjacency is not None and not whole_compartment:
            weight = _solve_influence(weight, np.sqrt(t), mobility, nearest, adjacency)
        # In whole-compartment mode (crosshair click-drag), smooth the effective mask
        # over mesh edges so bony landmarks (like the nasal bridge meeting nasal
        # cartilage) transition organically instead of forming a sharp 90° shelf.
        eff_w = (weight * falloff * mobility).astype(np.float32)
        if whole_compartment and adjacency is not None and tool in ('bone', 'cartilage'):
            offsets_a, neighbors_a = adjacency
            n_v = len(eff_w)
            ea = np.repeat(np.arange(n_v, dtype=np.int32), np.diff(offsets_a))
            deg = np.maximum(np.diff(offsets_a).astype(np.float32), 1.0)
            for _ in range(5):
                avg_w = np.bincount(ea, weights=eff_w[neighbors_a], minlength=n_v).astype(np.float32) / deg
                eff_w = 0.45 * eff_w + 0.55 * avg_w
        # Local tissue depth limits dab travel regardless of brush coverage.
        dab_radius = min(radius, 4 * atlas.depth[nearest])
        delta = (strength * dab_radius * .05 * eff_w)[:, None] * direction
    if stroke_start is not None:
        # Limit buildup by the accumulated travel along the dab direction, so
        # dense pointer samples do not keep pulling up the same patch.
        length = np.linalg.norm(delta, axis=1)
        travel = np.einsum('ij,ij->i', points - stroke_start, delta) / np.maximum(length, 1e-8)
        limit = radius * .18
        remaining = np.clip(1 - travel / limit, 0, 1)
        delta *= (np.minimum(1, limit / np.maximum(length, 1e-8)) * remaining)[:, None]
    if strength < 0:
        limit = atlas.depth * (2 if tool == 'bone' else 1)
        offset = np.einsum('ij,ij->i', points - atlas.rest, atlas.normals)
        inward = -np.einsum('ij,ij->i', delta, atlas.normals)
        moving = inward > 0
        scale = np.clip((limit[moving] + offset[moving]) / inward[moving], 0, 1)
        delta[moving] *= scale[:, None]
    elif strength > 0:
        limit_outward_displacement(atlas, points, delta)
    return delta


def compartment_weights(tool, atlas, hit, *, adjacency=None):
    """Return [0..1] per-vertex highlight weights for the anatomical compartment under `hit`."""
    n = len(atlas.rest)
    out = np.zeros(n, dtype=np.float32)
    if atlas is None or n == 0:
        return out
    d2 = np.einsum('ij,ij->i', atlas.rest - hit[None, :], atlas.rest - hit[None, :])
    nearest = int(d2.argmin())
    cheek, jaw, chin = atlas.regions.T

    if tool in ('fat', 'skinStretch'):
        influences = atlas.compartments[nearest]
        neck = atlas.neck_fat
        neck_hit = float(neck[nearest]) if neck is not None else 0.0
        total_hit = float(influences.sum()) + neck_hit
        if total_hit <= 1e-6:
            return out
        overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
        facial_pad = overlap * np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0.0, 1.0))
        neck_mix = neck_hit / total_hit
        neck_pad = (neck * neck_hit) if (neck is not None and neck_hit > 0.0) else 0.0
        w = ((1.0 - neck_mix) * facial_pad + neck_mix * neck_pad).astype(np.float32)
    elif tool == 'muscle':
        picked = atlas.compartments[nearest]
        total_p = float(picked.sum())
        if total_p <= 1e-6:
            return out
        dom_idx = int(np.argmax(picked))
        w = (atlas.compartments @ (picked / total_p)).astype(np.float32)
        if atlas.attachment_weights is not None:
            attach = atlas.attachment_weights[:, dom_idx].astype(np.float32)
            w *= attach ** 2 * (3.0 - 2.0 * attach)
    elif tool == 'bone':
        base_bone = atlas.bone if atlas.bone is not None else np.clip(jaw + chin, 0.0, 1.0)
        influences = atlas.compartments[nearest]
        overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
        w = (base_bone * overlap if overlap.max() > 1e-4 else base_bone).astype(np.float32)
    elif tool == 'cartilage':
        if atlas.cartilage is None or atlas.cartilage[nearest] <= 1e-4:
            return out
        w = atlas.cartilage.astype(np.float32)
        if adjacency is not None:
            offsets_a, neighbors_a = adjacency
            eligible = w > 1e-4
            visited = np.zeros(n, dtype=bool)
            frontier = np.array([nearest], dtype=np.intp)
            visited[nearest] = True
            while frontier.size:
                counts = offsets_a[frontier + 1] - offsets_a[frontier]
                starts = np.cumsum(counts) - counts
                edges = np.repeat(offsets_a[frontier] - starts, counts) + np.arange(counts.sum())
                adj = neighbors_a[edges]
                frontier = np.unique(adj[eligible[adj] & ~visited[adj]])
                visited[frontier] = True
            w = np.where(visited, w, 0.0).astype(np.float32)
    else:
        return out

    peak = float(w.max())
    if peak > 1e-6:
        out = np.clip(w / peak, 0.0, 1.0)
    return out
