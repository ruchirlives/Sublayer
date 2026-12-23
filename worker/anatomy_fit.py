"""Landmark-driven deformation of the named Z-Anatomy body atlas.

The source articulation centres are estimated from the template's named bone
surfaces. A shared tetrahedral lattice transports soft tissue; long bones use
individual axial transforms. This is a geometric registration, not a measured
patient anatomy or a muscle activation simulation.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import re
import sys

import numpy as np


def anatomical_name(name):
    return re.split(r"_\d{3}(?:_|$)", name.lower(), maxsplit=1)[0]


def z_anatomy_kind(name):
    name = anatomical_name(name)
    if any(word in name for word in ("bursa", "sheath", "tendon", "retinaculum", "ligament", "artery", "vein", "nerve", "sinus", "septum_of", "system", "text")):
        return None
    if "muscle" in name or any(word in name for word in ("biceps_brachii", "triceps_brachii", "flexor_", "extensor_", "levator_", "depressor_", "brachialis", "orbicularis", "sternocleidomastoid", "trapezius", "buccinator", "masseter", "temporalis", "platysma", "psoas_major", "psoas_minor", "tensor_fasciae_latae")):
        return "muscle"
    if "cartilage" in name:
        return "cartilage"
    if any(word in name for word in ("fat", "adipose")):
        return "fat"
    if (re.match(r"(?:humerus|femur|radius|ulna|tibia|fibula|scapula|clavicle|patella|talus|calcaneus|mandible|sacrum|coccyx|vertebra|hip_bone|sternum|navicular|cuboid|cuneiform|atlas|axis)(?:_|$)", name)
            or any(word in name for word in ("_bone", "_rib", "_phalanx", "_metacarpal", "_metatarsal", "of_sternum", "maxilla"))):
        return "bone"
    return None


def _unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _basis(axis, reference):
    axis = _unit(axis)
    second = reference - np.dot(reference, axis) * axis
    if np.linalg.norm(second) < 1e-5:
        fallback = np.eye(3)[np.argmin(np.abs(axis))]
        second = fallback - np.dot(fallback, axis) * axis
    second = _unit(second)
    return np.stack((axis, second, np.cross(axis, second)), axis=1)


@dataclass
class Segment:
    start: str
    end: str
    source_a: np.ndarray
    source_b: np.ndarray
    target_a: np.ndarray
    target_b: np.ndarray
    matrix: np.ndarray

    def deform(self, points):
        return (points - self.source_a) @ self.matrix.T + self.target_a

    def distance_squared(self, points):
        axis = self.source_b - self.source_a
        relative = points - self.source_a
        t = np.clip(relative @ axis / np.dot(axis, axis), 0.0, 1.0)
        delta = relative - t[:, None] * axis
        return np.einsum("ij,ij->i", delta, delta)


def _segment(start, end, source, target, source_ref, target_ref, body_scale):
    sa, sb, ta, tb = source[start], source[end], target[start], target[end]
    source_length = np.linalg.norm(sb - sa)
    target_length = np.linalg.norm(tb - ta)
    if source_length < 1e-5 or target_length < 1e-5:
        return None
    ratio = target_length / source_length
    # Preserve articular cross-sections while allowing modest physique variation.
    transverse = np.clip(np.sqrt(ratio * body_scale), 0.75 * body_scale, 1.35 * body_scale)
    matrix = (_basis(tb - ta, target_ref) @ np.diag([ratio, transverse, transverse])
              @ _basis(sb - sa, source_ref).T)
    return Segment(start, end, sa, sb, ta, tb, matrix)


def _end(vertices, high):
    threshold = np.percentile(vertices[:, 1], 88 if high else 12)
    mask = vertices[:, 1] >= threshold if high else vertices[:, 1] <= threshold
    return vertices[mask].mean(axis=0)


def _source_joints(bones):
    """Infer repeatable landmarks from the calibrated neutral Z-Anatomy meshes."""
    required = [f"{bone}_{side}" for side in ("l", "r") for bone in
                ("humerus", "radius", "ulna", "femur", "tibia", "clavicle", "hip_bone")]
    if any(name not in bones for name in required) or "vertebra_t1" not in bones:
        return None
    joints = {}
    for side in ("l", "r"):
        def mesh(name):
            return bones[f"{name}_{side}"]
        joints[f"upperarm_{side}"] = _end(mesh("humerus"), True)
        joints[f"lowerarm_{side}"] = (_end(mesh("humerus"), False) + _end(mesh("ulna"), True)) * .5
        joints[f"hand_{side}"] = (_end(mesh("radius"), False) + _end(mesh("ulna"), False)) * .5
        joints[f"thigh_{side}"] = _end(mesh("femur"), True)
        joints[f"calf_{side}"] = (_end(mesh("femur"), False) + _end(mesh("tibia"), True)) * .5
        joints[f"foot_{side}"] = _end(mesh("tibia"), False)
        clavicle = mesh("clavicle")
        joints[f"clavicle_{side}"] = clavicle[np.abs(clavicle[:, 0]) <= np.percentile(np.abs(clavicle[:, 0]), 15)].mean(axis=0)
        toes = [v for n, v in bones.items() if n.startswith("proximal_phalanx_of_") and n.endswith(f"foot_{side}")]
        if toes:
            toe = np.concatenate(toes)
            joints[f"ball_{side}"] = toe[toe[:, 2] <= np.percentile(toe[:, 2], 35)].mean(axis=0)
        for finger, ordinal in zip(("thumb", "index", "middle", "ring", "pinky"),
                                   ("first", "second", "third", "fourth", "fifth")):
            proximal = bones.get(f"proximal_phalanx_of_{ordinal}_finger_of_hand_{side}")
            middle = bones.get(f"middle_phalanx_of_{ordinal}_finger_of_hand_{side}")
            distal = bones.get(f"distal_phalanx_of_{ordinal}_finger_of_hand_{side}")
            if proximal is None or distal is None:
                continue
            if finger == "thumb":
                metacarpal = bones.get(f"first_metacarpal_bone_{side}")
                if metacarpal is None:
                    continue
                chain = (metacarpal, proximal, distal)
            elif middle is not None:
                chain = (proximal, middle, distal)
            else:
                continue
            direction = _unit(chain[-1].mean(0) - chain[0].mean(0))
            def cap(vertices, end):
                proj = vertices @ direction
                limit = np.percentile(proj, 85 if end else 15)
                return vertices[proj >= limit if end else proj <= limit].mean(0)
            joints[f"{finger}_01_{side}"] = cap(chain[0], False)
            for i in (1, 2):
                joints[f"{finger}_{i+1:02}_{side}"] = (cap(chain[i-1], True) + cap(chain[i], False)) * .5
            joints[f"{finger}_tip_{side}"] = cap(chain[-1], True)
    hips = (joints["thigh_l"] + joints["thigh_r"]) * .5
    joints["pelvis"] = hips + np.array([0., .024, .018])
    # The animation spine pivots lie anterior to the vertebral bodies.
    levels = {"spine_01": "vertebra_l5", "spine_02": "vertebra_l3",
              "spine_03": "vertebra_t12", "spine_04": "vertebra_t8",
              "spine_05": "vertebra_t4", "neck_01": "vertebra_c7",
              "neck_02": "vertebra_c4", "head": "vertebra_c1"}
    for joint, bone in levels.items():
        if bone in bones:
            joints[joint] = bones[bone].mean(0) + np.array([0., 0., .028 if joint.startswith("spine") else .012])
    if "head" not in joints and "vertebra_c2" in bones:
        joints["head"] = bones["vertebra_c2"].mean(0) + np.array([0., .021, .012])
    if "head" not in joints:
        atlas_bone = next((v for n, v in bones.items() if n.startswith("atlas__c1")), None)
        if atlas_bone is not None:
            joints["head"] = atlas_bone.mean(0) + np.array([0., .005, .012])
    return joints


def _muscle_region(name):
    name = anatomical_name(name)
    if not name.endswith(("_l", "_r")):
        return "general"
    regions = (
        ("hip", ("gluteus", "piriformis", "obturator", "gemellus", "quadratus_femoris", "iliacus", "psoas", "tensor_fasciae")),
        ("shoulder", ("deltoid", "supraspinatus", "infraspinatus", "subscapularis", "teres_", "rhomboid", "serratus_anterior", "pectoralis", "latissimus", "trapezius")),
        ("lower", ("femoris", "vastus", "adductor", "gracilis", "sartorius", "semitendinosus", "semimembranosus", "gastrocnemius", "soleus", "tibialis", "fibularis", "perone", "hallucis", "popliteus", "plantaris", "plantar", "foot", "digitorum_longus", "digitorum_brevis")),
        ("upper", ("brachii", "brachialis", "brachioradialis", "pronator", "supinator", "anconeus", "carpi", "pollicis", "palmar", "digitorum_superficialis", "digitorum_profundus", "digiti_minimi", "hand", "indicis", "opponens_pollicis")),
    )
    return next((region for region, parts in regions if any(part in name for part in parts)), "general")


class AnatomyFit:
    def __init__(self, raw_meshes, joint_frames):
        self.bones = {anatomical_name(name): vertices for name, vertices, _ in raw_meshes
                      if z_anatomy_kind(name) == "bone"}
        self.source = _source_joints(self.bones)
        self.target = {name: np.asarray(matrix, dtype=np.float64)[3, :3] for name, matrix in joint_frames.items()}
        core = ("pelvis", "spine_05", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r",
                "hand_l", "hand_r", "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r")
        if self.source is None or any(name not in self.source or name not in self.target for name in core):
            raise ValueError("Z-Anatomy fitting needs named bilateral source bones and MetaHuman core joints.")
        self.target_up = _unit(self.target["spine_05"] - self.target["pelvis"])
        right = _unit(self.target["upperarm_l"] - self.target["upperarm_r"])
        self.target_forward = _unit(np.cross(right, self.target_up))
        self.target_right = _unit(np.cross(self.target_up, self.target_forward))
        # Animation spine joints are sampled along a continuous centreline;
        # their numbering does not identify individual anatomical vertebrae.
        # Use the pelvis and lower neck as the homologous end landmarks.
        if "neck_01" in self.source and "neck_01" in self.target:
            source_pelvis, source_neck = self.source["pelvis"], self.source["neck_01"]
            target_pelvis, target_neck = self.target["pelvis"], self.target["neck_01"]
            target_axis = target_neck - target_pelvis
            vertebrae = sorted((v.mean(0) for n, v in self.bones.items() if n.startswith("vertebra_")), key=lambda p: p[1])
            vertebrae = np.asarray(vertebrae)
            for index in range(1, 6):
                joint = f"spine_{index:02}"
                if joint not in self.target:
                    continue
                fraction = np.clip(np.dot(self.target[joint] - target_pelvis, target_axis) / np.dot(target_axis, target_axis), 0., 1.)
                height = source_pelvis[1] + fraction * (source_neck[1] - source_pelvis[1])
                depth = np.interp(height, vertebrae[:, 1], vertebrae[:, 2]) + .028
                self.source[joint] = np.array([source_pelvis[0], height, depth])
            self.scale = np.linalg.norm(target_axis) / np.linalg.norm(source_neck - source_pelvis)
        else:
            source_height = np.linalg.norm(self.source["spine_05"] - self.source["pelvis"])
            self.scale = np.linalg.norm(self.target["spine_05"] - self.target["pelvis"]) / source_height
        self.segments = []
        self.by_start = {}
        # The pelvis spans both femoral heads. Fit that bilateral articulation
        # independently of the short lumbar animation segments.
        self.pelvis_segment = _segment(
            "thigh_r", "thigh_l", self.source, self.target,
            np.array([0., 1., 0.]), self.target_up, self.scale,
        )
        if self.pelvis_segment is not None:
            self.segments.append(self.pelvis_segment)
        from anatomy_brush import body_segments
        pairs = [(a, b) for a, b, _ in body_segments()]
        for side in ("l", "r"):
            for finger in ("thumb", "index", "middle", "ring", "pinky"):
                start, end, tip = (f"{finger}_{part}_{side}" for part in ("02", "03", "tip"))
                if all(j in self.source for j in (start, end, tip)) and all(j in self.target for j in (start, end)):
                    ratio = np.linalg.norm(self.source[tip] - self.source[end]) / np.linalg.norm(self.source[end] - self.source[start])
                    self.target[tip] = self.target[end] + ratio * (self.target[end] - self.target[start])
                    pairs.append((end, tip))
        for start, end in pairs:
            if not all(j in self.source and j in self.target for j in (start, end)):
                continue
            sr, tr = np.array([0., 0., 1.]), self.target_forward
            if start.startswith(("lowerarm_", "hand_")):
                side = start[-1]
                thumb, hand = f"thumb_01_{side}", f"hand_{side}"
                if thumb in self.source and thumb in self.target:
                    sr = self.source[thumb] - self.source[hand]
                    tr = self.target[thumb] - self.target[hand]
            fitted = _segment(start, end, self.source, self.target, sr, tr, self.scale)
            if fitted is not None:
                self.segments.append(fitted)
                self.by_start[start] = fitted
        self._build_lattice()
        occupied = [vertices for name, vertices, _ in raw_meshes
                    if z_anatomy_kind(name) in ("muscle", "fat", "cartilage") and not _is_trunk_structure(name)
                    and _muscle_region(name) == "general"]
        if occupied:
            self._regularize_lattice(np.concatenate(occupied))

    def _build_lattice(self):
        points = np.stack(list(self.source.values()))
        # The padding contains all superficial limbs and the head; no label mesh
        # participates in calculating lattice bounds or the fitting transforms.
        self.spacing = .014
        self.minimum = points.min(0) - np.array([.22, .13, .25])
        maximum = points.max(0) + np.array([.22, .20, .28])
        self.shape = np.ceil((maximum - self.minimum) / self.spacing).astype(int) + 1
        grid = np.indices(tuple(self.shape), dtype=np.float32).reshape(3, -1).T
        grid = self.minimum + grid * self.spacing
        mapped = np.empty_like(grid)
        for start in range(0, len(grid), 8192):
            p = grid[start:start+8192]
            weights = np.stack([s.distance_squared(p) for s in self.segments], axis=1)
            # Compact spatial influence limits transfer between adjacent limbs,
            # retaining a smooth shared displacement field across articulations.
            nearest = np.min(weights, axis=1, keepdims=True)
            weights = ((nearest + .00012) / (weights + .00012)) ** 3
            weights /= weights.sum(axis=1, keepdims=True)
            result = np.zeros_like(p)
            for index, segment in enumerate(self.segments):
                result += weights[:, index, None] * segment.deform(p)
            mapped[start:start+len(p)] = result
        self.grid = mapped.reshape(*self.shape, 3).astype(np.float32)

    def _regularize_lattice(self, points):
        """Project ill-conditioned occupied tetrahedra toward positive gradients."""
        cells = np.unique(np.clip(np.floor((points - self.minimum) / self.spacing).astype(np.int32),
                                  0, self.shape - 2), axis=0)
        axes = np.eye(3, dtype=np.int32)
        minimum_volume = self.spacing ** 3 * self.scale ** 3 * .015
        subdivisions = [np.stack((np.zeros(3, dtype=np.int32), axes[order[0]],
                                  axes[order[0]] + axes[order[1]], np.ones(3, dtype=np.int32)))
                        for order in permutations(range(3))]
        for _ in range(96):
            bad_count = 0
            proposals = []
            indices = []
            for corners in subdivisions:
                source = corners.astype(np.float64) * self.spacing
                source_edges = source[1:] - source[0]
                vertex_indices = cells[:, None, :] + corners
                fitted = self.grid[tuple(vertex_indices.transpose(2, 0, 1))]
                edges = fitted[:, 1:] - fitted[:, :1]
                determinant = np.einsum("ij,ij->i", np.cross(edges[:, 0], edges[:, 1]), edges[:, 2])
                determinant *= np.sign(np.linalg.det(source_edges))
                bad = determinant < minimum_volume
                if not bad.any():
                    continue
                bad_count += int(bad.sum())
                deformed = fitted[bad].astype(np.float64)
                gradient = np.linalg.inv(source_edges) @ edges[bad]
                u, singular, vh = np.linalg.svd(gradient)
                # Clamp the weak singular direction and remove any reflection.
                reflected = np.linalg.det(u @ vh) < 0.
                u[reflected, :, -1] *= -1.
                singular = np.maximum(singular, self.scale * .28)
                positive = (u * singular[:, None, :]) @ vh
                proposed = (source - source.mean(0)) @ positive + deformed.mean(1, keepdims=True)
                proposals.append((proposed - deformed).reshape(-1, 3))
                indices.append(vertex_indices[bad].reshape(-1, 3))
            if not bad_count:
                return
            nodes, inverse, counts = np.unique(np.concatenate(indices), axis=0, return_inverse=True, return_counts=True)
            correction = np.zeros((len(nodes), 3), dtype=np.float64)
            np.add.at(correction, inverse, np.concatenate(proposals))
            self.grid[tuple(nodes.T)] += (.8 * correction / counts[:, None]).astype(np.float32)
        print(f"Anatomy fitting: {bad_count} occupied lattice tetrahedra remain poorly conditioned.", file=sys.stderr)

    def deform(self, vertices):
        """Embed vertices in the six-tetrahedron subdivision of each lattice cell."""
        local = (vertices - self.minimum) / self.spacing
        cell = np.clip(np.floor(local).astype(int), 0, self.shape - 2)
        f = np.clip(local - cell, 0., 1.)
        order = np.argsort(-f, axis=1)
        sorted_f = np.take_along_axis(f, order, axis=1)
        weights = np.column_stack((1 - sorted_f[:, 0], sorted_f[:, 0] - sorted_f[:, 1],
                                   sorted_f[:, 1] - sorted_f[:, 2], sorted_f[:, 2]))
        result = weights[:, 0, None] * self.grid[tuple(cell.T)]
        corners = cell.copy()
        rows = np.arange(len(cell))
        for i in range(3):
            corners[rows, order[:, i]] += 1
            result += weights[:, i+1, None] * self.grid[tuple(corners.T)]
        return result.astype(np.float32)

    def bone_segment(self, name, vertices):
        name = anatomical_name(name)
        side = name[-1] if name.endswith(("_l", "_r")) else ""
        for bone, joint in (("humerus", "upperarm"), ("radius", "lowerarm"), ("ulna", "lowerarm"),
                            ("femur", "thigh"), ("tibia", "calf"), ("fibula", "calf"),
                            ("clavicle", "clavicle"), ("scapula", "clavicle"), ("patella", "calf"),
                            ("talus", "foot"), ("calcaneus", "foot")):
            if side and name == f"{bone}_{side}" and f"{joint}_{side}" in self.by_start:
                return self.by_start[f"{joint}_{side}"]
        if side and "finger_of_hand" in name:
            for ordinal, finger in zip(("first", "second", "third", "fourth", "fifth"), ("thumb", "index", "middle", "ring", "pinky")):
                if f"_{ordinal}_" in name:
                    index = {"proximal": 1, "middle": 2, "distal": 3}.get(name.split("_")[0])
                    if index is not None:
                        if finger == "thumb" and index == 1:
                            index = 2
                        matched = self.by_start.get(f"{finger}_{index:02}_{side}")
                        if matched is not None:
                            return matched
        if side and "metacarpal" in name and f"hand_{side}" in self.by_start:
            return self.by_start[f"hand_{side}"]
        if side and ("phalanx" in name and "foot" in name or "metatarsal" in name):
            if f"foot_{side}" in self.by_start:
                return self.by_start[f"foot_{side}"]
        if name.startswith(("hip_bone", "sacrum", "coccyx")) and self.pelvis_segment is not None:
            return self.pelvis_segment
        # Other bones use the nearest segment's *single* affine map rather than
        # warping vertices independently across joint boundaries.
        center = vertices.mean(axis=0, keepdims=True)
        candidates = self.segments
        if name.startswith("vertebra") or "_rib" in name or "sternum" in name:
            candidates = [s for s in candidates if s.start.startswith(("pelvis", "spine_", "neck_"))] or candidates
        return min(candidates, key=lambda segment: segment.distance_squared(center)[0])

    def fit_bone(self, name, vertices):
        transform = self.bone_segment(name, vertices)
        return transform.deform(vertices).astype(np.float32)

    def fit_muscle(self, name, points):
        """Restrict limb muscles to their anatomical chain before interpolation.

        The template's hands lie next to the hips. Spatial proximity alone
        incorrectly pulls gluteal and abdominal tissue toward the posed hands.
        """
        name = anatomical_name(name)
        side = name[-1] if name.endswith(("_l", "_r")) else ""
        if not side:
            return self.deform(points)
        region = _muscle_region(name)
        if region == "hip":
            thigh = self.by_start.get(f"thigh_{side}")
            if thigh is not None and self.pelvis_segment is not None:
                weight = np.clip((self.source[f"thigh_{side}"][1] + .045 - points[:, 1]) / .135, 0., 1.)
                weight = weight * weight * (3. - 2. * weight)
                return (self.pelvis_segment.deform(points) * (1. - weight[:, None]) + thigh.deform(points) * weight[:, None]).astype(np.float32)
        if region == "shoulder":
            candidates = [s for s in self.segments if s.start in (f"clavicle_{side}", f"upperarm_{side}") or s.start.startswith(("spine_", "neck_"))]
        elif region == "lower":
            candidates = [s for s in self.segments if s.start in (f"thigh_{side}", f"calf_{side}", f"foot_{side}")]
            if self.pelvis_segment is not None:
                candidates.append(self.pelvis_segment)
        elif region == "upper":
            candidates = [s for s in self.segments if s.start.endswith(f"_{side}") and s.start.startswith(("clavicle_", "upperarm_", "lowerarm_", "hand_", "thumb_", "index_", "middle_", "ring_", "pinky_"))]
        else:
            return self.deform(points)
        if not candidates:
            return self.deform(points)
        distance = np.stack([s.distance_squared(points) for s in candidates], axis=1)
        nearest = np.min(distance, axis=1, keepdims=True)
        weights = ((nearest + .00018) / (distance + .00018)) ** 3
        weights /= weights.sum(axis=1, keepdims=True)
        result = np.zeros_like(points, dtype=np.float64)
        for i, segment in enumerate(candidates):
            result += segment.deform(points) * weights[:, i, None]
        return result.astype(np.float32)


def _is_trunk_structure(name):
    name = anatomical_name(name)
    return ("_rib" in name or "sternum" in name or name.startswith("vertebra_t")
            or any(part in name for part in ("intercostal", "abdominal", "abdominis", "transversus_thoracis",
                                             "iliocostalis_thoracis", "serratus_posterior", "quadratus_lumborum")))


class TorsoEnvelope:
    """Fit a shared rib-cage/abdominal volume to measured skin cross-sections."""

    def __init__(self, registration, raw_meshes, skin, triangles):
        self.fit = registration
        joints = ["pelvis", *(f"spine_{i:02}" for i in range(1, 6)), "neck_01"]
        joints = [j for j in joints if j in registration.source and j in registration.target]
        self.source_centers = np.stack([registration.source[j] for j in joints])
        self.target_centers = np.stack([registration.target[j] for j in joints])
        self.heights = self.source_centers[:, 1]
        self.levels = np.linspace(self.heights[0] - .055, self.heights[-1] + .025, 72)
        self.angles = 64
        self.ratios = np.full((len(self.levels), self.angles), registration.scale, dtype=np.float64)
        self.source_radii = np.full_like(self.ratios, .13)
        torso = [v for name, v, _ in raw_meshes if _is_trunk_structure(name) and z_anatomy_kind(name) is not None]
        if not torso or triangles is None or not len(triangles):
            return
        wp = _warp_runtime()
        if wp is None:
            return
        torso = np.concatenate(torso)
        torso_width = np.percentile(np.abs(torso[:, 0]), 99) + .025
        extensions = [v[np.abs(v[:, 0]) < torso_width] for name, v, _ in raw_meshes
                      if z_anatomy_kind(name) == "muscle" and any(k in name for k in
                          ("pectoralis", "latissimus", "trapezius", "serratus_anterior", "longissimus", "multifidus"))]
        torso = np.concatenate([torso, *extensions])
        torso = torso[(torso[:, 1] >= self.levels[0]) & (torso[:, 1] <= self.levels[-1])]
        y, theta, radial = self._coordinates(torso)
        level = np.clip(np.rint(y).astype(int), 0, len(self.levels) - 1)
        angle = np.rint(theta).astype(int) % self.angles
        source_radii = np.zeros_like(self.ratios)
        np.maximum.at(source_radii, (level, angle), radial)
        # The template consists of individual organs/muscles, so fill sparse
        # cross-section samples from adjacent sectors conservatively.
        for _ in range(5):
            expanded = np.maximum.reduce((np.roll(source_radii, 1, axis=1), np.roll(source_radii, -1, axis=1),
                                         np.vstack((source_radii[0], source_radii[:-1])),
                                         np.vstack((source_radii[1:], source_radii[-1]))))
            source_radii = np.where(source_radii > .005, source_radii, expanded)
        source_radii = np.maximum(source_radii, .02)
        self.source_radii = source_radii
        theta = np.arange(self.angles) * (2 * np.pi / self.angles)
        direction = (np.cos(theta)[:, None] * registration.target_right +
                     np.sin(theta)[:, None] * registration.target_forward)
        target_centers = self._interpolate(self.levels, self.target_centers)
        origins = np.repeat(target_centers, self.angles, axis=0)
        directions = np.tile(direction, (len(self.levels), 1))
        target_radii = _ray_envelope(wp, origins, directions, skin, triangles, .35 * registration.scale).reshape(self.ratios.shape)
        # The same section field shapes skeletal rib arches and their surrounding
        # muscles. Reserve modest soft-tissue clearance from the skin.
        clearance = .008 * registration.scale
        valid = target_radii > .015 * registration.scale
        ratios = np.where(valid, (target_radii - clearance) / source_radii, registration.scale)
        ratios = np.clip(ratios, registration.scale * .40, registration.scale * 1.55)
        for _ in range(6):
            neighbors = (np.roll(ratios, 1, axis=1) + np.roll(ratios, -1, axis=1) +
                         np.vstack((ratios[0], ratios[:-1])) + np.vstack((ratios[1:], ratios[-1]))) * .25
            ratios = .45 * ratios + .55 * neighbors
        self.ratios = ratios

    def _interpolate(self, height, centers):
        # Preserve the longitudinal correspondence beyond the end joints rather
        # than flattening anatomy onto the ends of the sampled volume.
        index = np.clip(np.searchsorted(self.heights, height) - 1, 0, len(self.heights) - 2)
        fraction = (height - self.heights[index]) / np.maximum(self.heights[index + 1] - self.heights[index], 1e-5)
        return centers[index] + fraction[:, None] * (centers[index + 1] - centers[index])

    def _coordinates(self, points):
        height = points[:, 1]
        center = self._interpolate(height, self.source_centers)
        x, z = points[:, 0] - center[:, 0], points[:, 2] - center[:, 2]
        theta = np.mod(np.arctan2(z, x), 2 * np.pi) * self.angles / (2 * np.pi)
        level = (height - self.levels[0]) / (self.levels[1] - self.levels[0])
        return level, theta, np.hypot(x, z)

    def deform(self, points):
        level, theta, radial = self._coordinates(points)
        level = np.clip(level, 0., len(self.levels) - 1.0001)
        i, j = level.astype(int), theta.astype(int) % self.angles
        a, b = level - i, theta - theta.astype(int)
        next_j = (j + 1) % self.angles
        scale = ((1-a) * ((1-b) * self.ratios[i, j] + b * self.ratios[i, next_j])
                 + a * ((1-b) * self.ratios[i+1, j] + b * self.ratios[i+1, next_j]))
        radians = theta * 2 * np.pi / self.angles
        direction = (np.cos(radians)[:, None] * self.fit.target_right +
                     np.sin(radians)[:, None] * self.fit.target_forward)
        return (self._interpolate(points[:, 1], self.target_centers) + direction * (radial * scale)[:, None]).astype(np.float32)

    def blend(self, points, limb_fit):
        """Blend the coherent core into shoulder and hip musculature."""
        y = points[:, 1]
        level = np.clip((y - self.levels[0]) / (self.levels[1] - self.levels[0]), 0., len(self.levels) - 1)
        width = np.maximum(self.source_radii[level.astype(int), 0], self.source_radii[level.astype(int), self.angles // 2])
        fraction = np.clip((width + .025 - np.abs(points[:, 0])) / .065, 0., 1.)
        fraction *= np.clip((y - self.levels[0]) / .08, 0., 1.) * np.clip((self.levels[-1] - y) / .045, 0., 1.)
        fraction = fraction * fraction * (3. - 2. * fraction)
        active = fraction > 0.
        if active.any():
            torso = self.deform(points[active])
            limb_fit[active] += (torso - limb_fit[active]) * fraction[active, None]
        return limb_fit

    def fit_scapula(self, name, points):
        side = anatomical_name(name)[-1]
        source_joint = self.fit.source[f"upperarm_{side}"]
        target_joint = self.fit.target[f"upperarm_{side}"]
        # Preserve the glenoid articulation at the humeral head while the
        # blade follows the fitted thorax rather than the clavicle's rotation.
        result = self.deform(points)
        delta = target_joint - self.deform(source_joint[None, :])[0]
        influence = np.clip(1. - np.linalg.norm(points - source_joint, axis=1) / .15, 0., 1.)
        return (result + delta * influence[:, None]).astype(np.float32)


def is_foot_bone(name):
    name = anatomical_name(name)
    return ("foot" in name and "phalanx" in name or "metatarsal" in name or
            name.startswith(("talus", "calcaneus", "navicular", "cuboid", "cuneiform")))


class FootEnvelope:
    """Fit the foot's hindfoot, ball and toe envelope in a shared local frame."""

    def __init__(self, fit, side, raw_meshes, skin):
        self.fit = fit
        self.side = side
        ankle, ball = f"foot_{side}", f"ball_{side}"
        self.source_origin = fit.source[ankle]
        self.target_origin = fit.target[ankle]
        source_up = np.array([0., 1., 0.])
        target_up = fit.target_up
        sf = fit.source[ball] - self.source_origin
        tf = fit.target[ball] - self.target_origin
        sf = _unit(sf - source_up * np.dot(source_up, sf))
        tf = _unit(tf - target_up * np.dot(target_up, tf))
        self.source_frame = np.stack((sf, np.cross(source_up, sf), source_up), axis=1)
        self.target_frame = np.stack((tf, np.cross(target_up, tf), target_up), axis=1)
        source = np.concatenate([v for n, v, _ in raw_meshes if is_foot_bone(n) and anatomical_name(n).endswith(f"_{side}")])
        source = (source - self.source_origin) @ self.source_frame
        target = (skin - self.target_origin) @ self.target_frame
        mask = (target[:, 2] < .025 * fit.scale) & (np.abs(target[:, 1]) < .105 * fit.scale) & (target[:, 0] > -.09 * fit.scale) & (target[:, 0] < .28 * fit.scale)
        target = target[mask]
        if not len(target):
            raise ValueError("No target foot surface within the anatomical foot envelope")
        self.source_min, self.source_max = source.min(0), source.max(0)
        self.target_min = target.min(0) + .0035 * fit.scale
        self.target_max = target.max(0) - .0035 * fit.scale
        self.source_ball = np.dot(fit.source[ball] - self.source_origin, sf)
        self.target_ball = np.dot(fit.target[ball] - self.target_origin, tf)

    def deform(self, points):
        local = (points - self.source_origin) @ self.source_frame
        mapped = local.copy()
        for axis in (1, 2):
            positive = np.clip(self.target_max[axis] / max(self.source_max[axis], .005), .55*self.fit.scale, 1.35*self.fit.scale)
            negative = np.clip(self.target_min[axis] / min(self.source_min[axis], -.005), .55*self.fit.scale, 1.35*self.fit.scale)
            mapped[:, axis] *= np.where(local[:, axis] >= 0, positive, negative)
        x = local[:, 0]
        behind = np.clip(self.target_min[0] / min(self.source_min[0], -.005), .5*self.fit.scale, 1.5*self.fit.scale)
        toe = np.clip((self.target_max[0] - self.target_ball) / max(self.source_max[0] - self.source_ball, .005), .45*self.fit.scale, 1.5*self.fit.scale)
        mapped[:, 0] = np.where(x < 0, x * behind, np.where(x <= self.source_ball,
                                    x * self.target_ball / max(self.source_ball, .005),
                                    self.target_ball + (x - self.source_ball) * toe))
        return (mapped @ self.target_frame.T + self.target_origin).astype(np.float32)


def _warp_runtime():
    try:
        import warp as wp
    except ImportError:
        wp = None
    return wp if wp is not None and hasattr(wp, "kernel") else None


def _ray_envelope(wp, origins, directions, skin, triangles, limit):
    @wp.kernel
    def sample(mesh: wp.uint64, starts: wp.array(dtype=wp.vec3), rays: wp.array(dtype=wp.vec3),
               max_distance: float, radii: wp.array(dtype=float)):
        i = wp.tid()
        hit = wp.mesh_query_ray(mesh, starts[i], rays[i], max_distance)
        if hit.result:
            radii[i] = hit.t

    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    mesh = wp.Mesh(points=wp.array(skin, dtype=wp.vec3, device=device),
                   indices=wp.array(np.asarray(triangles, dtype=np.int32).ravel(), dtype=wp.int32, device=device))
    starts = wp.array(origins, dtype=wp.vec3, device=device)
    rays = wp.array(directions, dtype=wp.vec3, device=device)
    radii = wp.zeros(len(origins), dtype=float, device=device)
    wp.launch(sample, dim=len(origins), inputs=[mesh.id, starts, rays, float(limit), radii], device=device)
    return radii.numpy()


def transfer_bone_contacts(source_points, fitted_points, bone_pairs, scale, radius=.014):
    """Carry template muscle/bone contacts with corresponding fitted triangles.

    These are proximity-derived attachment constraints. They preserve the
    template's local bone offsets and do not infer tendon physiology.
    """
    wp = _warp_runtime()
    if wp is None or not bone_pairs or not len(source_points):
        return fitted_points, np.zeros(len(source_points), dtype=np.float32)
    @wp.kernel
    def attach(source: wp.uint64, target: wp.uint64, radius: float, scale_factor: float,
               original: wp.array(dtype=wp.vec3), fitted: wp.array(dtype=wp.vec3),
               weights: wp.array(dtype=float)):
        i = wp.tid()
        p = original[i]
        hit = wp.mesh_query_point_no_sign(source, p, radius)
        if hit.result:
            q = wp.mesh_eval_position(source, hit.face, hit.u, hit.v)
            n = wp.mesh_eval_face_normal(source, hit.face)
            t = wp.mesh_eval_position(target, hit.face, hit.u, hit.v)
            tn = wp.mesh_eval_face_normal(target, hit.face)
            distance = wp.length(p - q)
            u = wp.clamp(1.0 - distance / radius, 0.0, 1.0)
            weight = u * u * (3.0 - 2.0 * u)
            # Transport the complete bone-local offset, including tangent
            # components at edges and corners, through the corresponding face.
            sa = wp.mesh_eval_position(source, hit.face, 1., 0.)
            sb = wp.mesh_eval_position(source, hit.face, 0., 1.)
            ta = wp.mesh_eval_position(target, hit.face, 1., 0.)
            tb = wp.mesh_eval_position(target, hit.face, 0., 1.)
            st = wp.normalize(sb - sa)
            tt = wp.normalize(tb - ta)
            sn = wp.cross(n, st)
            tbn = wp.cross(tn, tt)
            local = p - q
            anchor = t + (tt * wp.dot(local, st) + tbn * wp.dot(local, sn) + tn * wp.dot(local, n)) * scale_factor
            fitted[i] = wp.lerp(fitted[i], anchor, weight)
            weights[i] = weight
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    source_vertices, target_vertices, triangles = [], [], []
    cursor = 0
    for original, fitted, faces in bone_pairs:
        source_vertices.append(original)
        target_vertices.append(fitted)
        triangles.append(faces + cursor)
        cursor += len(original)
    indices = wp.array(np.concatenate(triangles).ravel(), dtype=wp.int32, device=device)
    source_mesh = wp.Mesh(points=wp.array(np.concatenate(source_vertices), dtype=wp.vec3, device=device), indices=indices)
    target_mesh = wp.Mesh(points=wp.array(np.concatenate(target_vertices), dtype=wp.vec3, device=device), indices=indices)
    original = wp.array(source_points, dtype=wp.vec3, device=device)
    fitted = wp.array(fitted_points, dtype=wp.vec3, device=device)
    weights = wp.zeros(len(source_points), dtype=float, device=device)
    wp.launch(attach, dim=len(source_points), inputs=[source_mesh.id, target_mesh.id, radius, scale, original, fitted, weights], device=device)
    return fitted.numpy(), weights.numpy()


def constrain_soft_tissue(points, skin, triangles, scale, attachment_weights=None, clearance=.003, query_distance=.065):
    """Push superficial tissue points inward against the actual target surface.

    Warp BVH queries also work on CPU. The open neck/eye boundaries are kept
    local by bounding corrections; this pass is not an inter-muscle collision
    solver. Returns the constrained points and count of corrected vertices.
    """
    if triangles is None or not len(triangles) or not len(points):
        return points, 0
    wp = _warp_runtime()
    if wp is None:
        print("Anatomy fitting: Warp runtime unavailable; skin containment skipped.", file=sys.stderr)
        return points, 0
    if attachment_weights is None:
        attachment_weights = np.zeros(len(points), dtype=np.float32)
    return _warp_constrain(wp, points, skin, triangles, clearance * scale, query_distance * scale, attachment_weights)


def _warp_constrain(wp, points, skin, triangles, clearance, query_distance, attachment_weights):
    @wp.kernel
    def fit_skin(mesh: wp.uint64, margin: float, max_distance: float,
                 vertices: wp.array(dtype=wp.vec3), corrected: wp.array(dtype=wp.int32),
                 attachments: wp.array(dtype=float)):
        i = wp.tid()
        position = vertices[i]
        hit = wp.mesh_query_point_sign_normal(mesh, position, max_distance)
        if hit.result:
            closest = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
            normal = wp.mesh_eval_face_normal(mesh, hit.face)
            signed = wp.dot(position - closest, normal)
            if signed > -margin:
                vertices[i] = wp.lerp(position, closest - normal * margin, 1.0 - attachments[i])
                corrected[i] = 1
    # Compilation uses the same worker environment and GPU as the sculpt solver.
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    skin_array = wp.array(np.asarray(skin, dtype=np.float32), dtype=wp.vec3, device=device)
    indices = wp.array(np.asarray(triangles, dtype=np.int32).ravel(), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=skin_array, indices=indices)
    positions = wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=device)
    flags = wp.zeros(len(points), dtype=wp.int32, device=device)
    attached = wp.array(attachment_weights, dtype=float, device=device)
    wp.launch(fit_skin, dim=len(points), inputs=[mesh.id, clearance, query_distance, positions, flags, attached], device=device)
    return positions.numpy(), int(flags.numpy().sum())


def tissue_surface_distance(skin_points, bodies, max_distance):
    """Measure skin-to-fitted-anatomy clearance against actual triangles."""
    wp = _warp_runtime()
    if wp is None or not bodies:
        return None

    @wp.kernel
    def measure(mesh: wp.uint64, limit: float, skin: wp.array(dtype=wp.vec3), distance: wp.array(dtype=float)):
        i = wp.tid()
        p = skin[i]
        hit = wp.mesh_query_point_no_sign(mesh, p, limit)
        distance[i] = limit
        if hit.result:
            q = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
            distance[i] = wp.length(p - q)

    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    triangles = []
    cursor = 0
    for body in bodies:
        triangles.append(body.tris + cursor)
        cursor += len(body.verts)
    vertices = wp.array(np.concatenate([b.verts for b in bodies]), dtype=wp.vec3, device=device)
    indices = wp.array(np.concatenate(triangles).ravel(), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points=vertices, indices=indices)
    skin = wp.array(skin_points, dtype=wp.vec3, device=device)
    out = wp.zeros(len(skin_points), dtype=float, device=device)
    wp.launch(measure, dim=len(skin_points), inputs=[mesh.id, float(max_distance), skin, out], device=device)
    return out.numpy()
