"""Eye-, jaw- and neck-anchored registration of the Z-Anatomy craniofacial atlas."""
from __future__ import annotations

import numpy as np

from anatomy_fit import _basis, _unit, anatomical_name, z_anatomy_kind, _segment, _ray_envelope, _warp_runtime


FACE_JOINTS = frozenset({
    "facial_l_eye", "facial_r_eye", "facial_c_jaw", "facial_c_chin",
    "facial_l_jawline", "facial_r_jawline", "facial_c_nosebridge",
    "facial_c_nosetip", "facial_c_noseupper", "facial_l_cheekouter4",
    "facial_r_cheekouter4", "facial_c_teethupper", "facial_c_teethlower",
    "facial_l_ear", "facial_r_ear", "facial_l_eyesackupper",
    "facial_r_eyesackupper", "facial_l_eyesacklower", "facial_r_eyesacklower",
})


def _cap(points, direction, percentile=90):
    projection = points @ direction
    return points[projection >= np.percentile(projection, percentile)].mean(0)


def _smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


class HeadAnatomyFit:
    """Fit the cranial vault, mandible and cervical region in anatomical frames."""

    def __init__(self, raw_meshes, atlas):
        self.meshes = {anatomical_name(name): vertices for name, vertices, _ in raw_meshes}
        self.target = {name: np.asarray(matrix, dtype=np.float64)[3, :3] for name, matrix in (atlas.joint_frames or {}).items()}
        required = ("facial_l_eye", "facial_r_eye", "facial_c_jaw", "facial_c_chin", "head", "neck_02")
        if any(name not in self.target for name in required):
            raise ValueError("Z-Anatomy head fitting requires evaluated MetaHuman eye, jaw, chin and neck joints.")
        source_eyes = []
        for side in ("l", "r"):
            rectus = [self.meshes.get(f"{direction}_rectus_muscle_{side}") for direction in ("superior", "inferior", "medial", "lateral")]
            if any(v is None for v in rectus):
                raise ValueError("Z-Anatomy head fitting requires the named orbital rectus muscles.")
            tips = np.stack([_cap(v, np.array([0., 0., 1.])) for v in rectus])
            # Rectus attachment tips surround the anterior part of the globe.
            # The eye centre is slightly posterior to their attachment ring.
            centre = tips.mean(0)
            centre[2] -= .0035
            source_eyes.append(centre)
        self.source_eye = np.mean(source_eyes, axis=0)
        target_eyes = np.stack([self.target["facial_l_eye"], self.target["facial_r_eye"]])
        self.target_eye = target_eyes.mean(0)
        source_lateral = source_eyes[0] - source_eyes[1]
        target_lateral = target_eyes[0] - target_eyes[1]
        target_up = _unit(self.target["head"] - self.target["neck_02"])
        target_right = _unit(target_lateral)
        target_up = _unit(target_up - target_right * np.dot(target_right, target_up))
        self.target_forward = _unit(np.cross(target_right, target_up))
        self.target_up = target_up
        cranial = np.concatenate([v for n, v in self.meshes.items() if any(k in n for k in ("parietal_bone", "frontal_bone", "occipital_bone", "temporal_bone")) and z_anatomy_kind(n) == "bone"])
        source_crown = _cap(cranial, np.array([0., 1., 0.]), 98)
        skin = np.asarray(atlas.rest, dtype=np.float64)
        target_crown = _cap(skin, target_up, 98) - target_up * .005
        source_frame = _basis(source_lateral, source_crown - self.source_eye)
        target_frame = _basis(target_lateral, target_crown - self.target_eye)
        target_inside = skin - np.asarray(atlas.normals) * .005
        source_local = (cranial - self.source_eye) @ source_frame
        target_local = (target_inside - self.target_eye) @ target_frame
        scalp = (skin - self.target_eye) @ target_up > .012
        head_region = (skin - self.target_eye) @ target_up > -.060
        source_width = np.percentile(np.abs(source_local[:, 0]), 99.5)
        target_width = np.percentile(np.abs(target_local[scalp, 0]), 99.5)
        eye_scale = np.linalg.norm(target_lateral) / np.linalg.norm(source_lateral)
        sx = min(eye_scale, target_width / source_width)
        sy = np.linalg.norm((target_crown - self.target_eye) @ target_frame[:, 1:]) / np.linalg.norm((source_crown - self.source_eye) @ source_frame[:, 1:])
        # Measured front/back cranial depth prevents the old uniformly scaled
        # vault from extending through the forehead or occipital scalp.
        source_depth = np.percentile(source_local[:, 2], [1, 99])
        target_depth = np.percentile(target_local[head_region, 2], [1, 99])
        ratios = [abs(t / s) for s, t in zip(source_depth, target_depth) if abs(s) > .015 and np.sign(s) == np.sign(t)]
        sz = min(ratios) if ratios else eye_scale
        sx, sy, sz = np.clip([sx, sy, sz], eye_scale * .72, eye_scale * 1.28)
        self.cranium = target_frame @ np.diag([sx, sy, sz]) @ source_frame.T
        self.scale = float(np.cbrt(sx * sy * sz))
        self.source_mandible = self.meshes["mandible"]
        # Condylar heads are posterior to the coronoid processes. Use both
        # posterior superior caps to locate the actual articulation midpoint.
        condyles = []
        for sign in (1., -1.):
            side = self.source_mandible[self.source_mandible[:, 0] * sign > .025]
            posterior = side[side[:, 2] < np.percentile(side[:, 2], 35)]
            condyles.append(_cap(posterior, np.array([0., 1., 0.]), 80))
        self.source_jaw = np.mean(condyles, axis=0)
        rig_jaw = self.target["facial_c_jaw"]
        # Complete the cranial frame using the mandibular hinge as a third
        # sagittal landmark, retaining the eye line and crown correspondence.
        jaw_vector = self.source_jaw - self.source_eye
        sagittal = source_frame[:, 2]
        denominator = np.dot(jaw_vector, sagittal)
        if abs(denominator) > .012:
            correction = np.outer(rig_jaw - self.cranial_points(self.source_jaw[None, :])[0], sagittal) / denominator
            for fraction in (1., .75, .5, .25):
                candidate = self.cranium + fraction * correction
                singular = np.linalg.svd(candidate, compute_uv=False)
                if np.linalg.det(candidate) > 0. and singular.min() >= .65 * self.scale and singular.max() <= 1.45 * self.scale:
                    self.cranium = candidate
                    break
        # The mandible and temporal bones must share the same fitted hinge.
        self.target_jaw = self.cranial_points(self.source_jaw[None, :])[0]
        chin_vertices = self.source_mandible[(np.abs(self.source_mandible[:, 0]) < .018) & (self.source_mandible[:, 1] < np.percentile(self.source_mandible[:, 1], 40))]
        source_chin = _cap(chin_vertices, np.array([0., 0., 1.]), 90)
        target_chin = self.target["facial_c_chin"] - self.target_forward * .005
        head = _segment("jaw", "chin", {"jaw": self.source_jaw, "chin": source_chin},
                        {"jaw": self.target_jaw, "chin": target_chin}, np.array([1., 0., 0.]), target_right, self.scale)
        self.jaw = head.matrix if head is not None else self.cranium
        if "facial_l_jawline" in self.target and "facial_r_jawline" in self.target and head is not None:
            source_width = np.ptp(self.source_mandible[:, 0])
            target_width = np.linalg.norm(self.target["facial_l_jawline"] - self.target["facial_r_jawline"]) - .010
            ratio = np.clip(target_width / source_width, .75 * self.scale, 1.20 * self.scale)
            source_basis = _basis(source_chin - self.source_jaw, np.array([1., 0., 0.]))
            target_basis = _basis(target_chin - self.target_jaw, target_right)
            axial = np.linalg.norm(target_chin - self.target_jaw) / np.linalg.norm(source_chin - self.source_jaw)
            self.jaw = target_basis @ np.diag([axial, ratio, self.scale]) @ source_basis.T
        source_neck = self.meshes.get("vertebra_c7")
        source_head = next((v for n, v in self.meshes.items() if n.startswith("atlas__c1")), None)
        if source_head is None:
            source_head = self.meshes.get("vertebra_c2")
        self.neck = None
        if source_neck is not None and source_head is not None and "neck_01" in self.target:
            source_neck = source_neck.mean(0) + np.array([0., 0., .012])
            source_head = source_head.mean(0) + np.array([0., .005, .012])
            self.neck = _segment("neck", "head", {"neck": source_neck, "head": source_head},
                                 {"neck": self.target["neck_01"], "head": self.cranial_points(source_head[None, :])[0]},
                                 np.array([0., 0., 1.]), self.target_forward, self.scale)
        self.cranial_center = self.cranial_points(cranial.mean(0, keepdims=True))[0]
        self.cranial_basis = np.stack((target_right, target_up, self.target_forward), axis=1)
        self.cranial_ratios = None
        self._fit_vault(cranial, skin, getattr(atlas, "triangles", None))
        # Local soft-tissue targets derived from actual facial joint positions.
        self.landmarks = []
        for source_name, target_name, location, clearance, radius in (
            ("nasal_septal_cartilage", "facial_c_nosetip", "front", .003, .025),
            ("nasal_bone_l", "facial_c_nosebridge", "centre", .004, .025),
            ("zygomatic_bone_l", "facial_l_cheekouter4", "centre", .008, .040),
            ("zygomatic_bone_r", "facial_r_cheekouter4", "centre", .008, .040),
        ):
            if source_name not in self.meshes or target_name not in self.target:
                continue
            points = self.meshes[source_name]
            landmark = _cap(points, np.array([0., 0., 1.])) if location == "front" else points.mean(0)
            fitted = self.cranial_points(landmark[None, :])[0]
            delta = self.target[target_name] - self.target_forward * clearance - fitted
            limit = .015 * self.scale
            delta *= min(1., limit / max(np.linalg.norm(delta), 1e-8))
            self.landmarks.append((landmark, delta, radius))

    def cranial_points(self, points):
        return (points - self.source_eye) @ self.cranium.T + self.target_eye

    def _spherical_coordinates(self, points):
        local = (points - self.cranial_center) @ self.cranial_basis
        radial = np.linalg.norm(local, axis=1)
        elevation = np.arcsin(np.clip(local[:, 1] / np.maximum(radial, 1e-8), -1., 1.))
        azimuth = np.mod(np.arctan2(local[:, 2], local[:, 0]), 2 * np.pi)
        return (elevation + np.pi / 2) * 31 / np.pi, azimuth * 64 / (2 * np.pi), radial

    def _fit_vault(self, skull, skin, triangles):
        """Adjust the shared cranial vault using radial scalp measurements."""
        wp = _warp_runtime()
        if wp is None or triangles is None or not len(triangles):
            return
        elevation, azimuth, radius = self._spherical_coordinates(self.cranial_points(skull))
        field = np.zeros((32, 64), dtype=np.float64)
        np.maximum.at(field, (np.clip(np.rint(elevation).astype(int), 0, 31), np.rint(azimuth).astype(int) % 64), radius)
        elevations = np.linspace(-np.pi/2, np.pi/2, 32)
        azimuths = np.arange(64) * (2 * np.pi / 64)
        el, az = np.meshgrid(elevations, azimuths, indexing="ij")
        rays = np.stack((np.cos(el)*np.cos(az), np.sin(el), np.cos(el)*np.sin(az)), axis=-1).reshape(-1, 3) @ self.cranial_basis.T
        origins = np.repeat(self.cranial_center[None, :], len(rays), axis=0)
        target = _ray_envelope(wp, origins, rays, skin.astype(np.float32), triangles, .24 * self.scale).reshape(field.shape)
        for _ in range(4):
            neighbors = np.maximum.reduce((np.roll(field, 1, axis=1), np.roll(field, -1, axis=1),
                                           np.vstack((field[0], field[:-1])), np.vstack((field[1:], field[-1]))))
            field = np.where(field > .015, field, neighbors)
        # Keep a thin scalp allowance; only valid source and target rays acquire
        # a shape correction. Smooth across directions to retain bone surfaces.
        valid = (field > .025) & (target > .025)
        ratios = np.where(valid, (target - .006 * self.scale) / np.maximum(field, .025), 1.)
        ratios = np.clip(ratios, .72, 1.26)
        for _ in range(5):
            mean = (np.roll(ratios, 1, axis=1) + np.roll(ratios, -1, axis=1) +
                    np.vstack((ratios[0], ratios[:-1])) + np.vstack((ratios[1:], ratios[-1]))) * .25
            ratios = .4 * ratios + .6 * mean
        self.cranial_ratios = ratios

    def conform_vault(self, source, transformed):
        if self.cranial_ratios is None:
            return transformed
        elevation, azimuth, _ = self._spherical_coordinates(transformed)
        elevation = np.clip(elevation, 0., 30.99999)
        a, b = elevation.astype(int), azimuth.astype(int) % 64
        u, v = elevation - a, azimuth - azimuth.astype(int)
        f = self.cranial_ratios
        ratio = ((1-u)*((1-v)*f[a,b] + v*f[a,(b+1)%64]) + u*((1-v)*f[a+1,b] + v*f[a+1,(b+1)%64]))
        # Protect the orbital and mandibular articulations while fitting the
        # upper and posterior calvarium as one continuous surface.
        upper = _smoothstep((source[:, 1] - self.source_eye[1] + .006) / .033)
        posterior = _smoothstep((self.source_eye[2] - .020 - source[:, 2]) / .048)
        weight = np.maximum(upper, posterior) * _smoothstep((source[:, 1] - self.source_jaw[1] + .025) / .055)
        weight *= _smoothstep(np.linalg.norm(source-self.source_jaw, axis=1) / .045)
        return self.cranial_center + (transformed-self.cranial_center) * (1. + weight*(ratio-1.))[:, None]

    def jaw_points(self, points):
        return (points - self.source_jaw) @ self.jaw.T + self.target_jaw

    def deform(self, name, points, kind):
        n = anatomical_name(name)
        cranial = self.conform_vault(points, self.cranial_points(points))
        jaw = self.jaw_points(points)
        neck = self.neck.deform(points) if self.neck is not None else cranial
        if kind == "bone":
            if n == "mandible" or n.startswith("lower_") and any(k in n for k in ("tooth", "incisor", "canine", "premolar", "molar")):
                return jaw.astype(np.float32)
            if n.startswith(("vertebra_c", "atlas__c1", "axis__c2", "hyoid", "clavicle", "scapula")) or "_rib" in n or "sternum" in n:
                return neck.astype(np.float32)
            return cranial.astype(np.float32)
        jaw_weight = _smoothstep((self.source_eye[1] - .014 - points[:, 1]) / .069)
        jaw_weight *= _smoothstep((points[:, 2] - .012) / .048)
        neck_weight = _smoothstep((self.source_jaw[1] - .025 - points[:, 1]) / .090)
        result = cranial * (1. - jaw_weight[:, None]) + jaw * jaw_weight[:, None]
        result = result * (1. - neck_weight[:, None]) + neck * neck_weight[:, None]
        for landmark, delta, radius in self.landmarks:
            influence = _smoothstep(1. - np.linalg.norm(points - landmark, axis=1) / radius)
            result += influence[:, None] * delta
        return result.astype(np.float32)
