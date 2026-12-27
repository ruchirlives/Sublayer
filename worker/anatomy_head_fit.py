"""Two-part landmark-pinned Thin-Plate Spline (TPS) cage registration for Z-Anatomy heads."""
from __future__ import annotations

import numpy as np

from anatomy_fit import _unit, anatomical_name, z_anatomy_kind, _segment, _ray_envelope, _warp_runtime


FACE_JOINTS = frozenset({
    "facial_l_eye", "facial_r_eye", "facial_c_jaw", "facial_c_chin",
    "facial_c_chin2", "facial_c_chin3",
    "facial_l_jawline", "facial_r_jawline", "facial_l_jawrecess", "facial_r_jawrecess",
    "facial_c_nosebridge", "facial_c_nosetip", "facial_c_noseupper", "facial_c_noselower",
    "facial_l_cheekouter4", "facial_r_cheekouter4",
    "facial_c_teethupper", "facial_c_teethlower",
    "facial_l_lipcorner", "facial_r_lipcorner",
    "facial_l_ear", "facial_r_ear",
    "facial_l_eyesackupper", "facial_r_eyesackupper",
    "facial_l_eyesacklower", "facial_r_eyesacklower",
})


def _cap(points, direction, percentile=90):
    projection = points @ direction
    return points[projection >= np.percentile(projection, percentile)].mean(0)


def _smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


class _TPSCage:
    """3D biharmonic Thin-Plate Spline (phi(r) = r) cage deformer over pinned landmarks.

    Minimizes 3D bending energy while interpolating every landmark constraint smoothly
    with zero piecewise steps, wings, or pinches. Evaluated as a smooth residual field
    over an orthogonal base anatomical frame so sparse regions extrapolate cleanly.
    """

    def __init__(self, ctrl_pts: np.ndarray, deltas: np.ndarray, regs: np.ndarray | None = None):
        pts = np.asarray(ctrl_pts, dtype=np.float64)
        dlt = np.asarray(deltas, dtype=np.float64)
        if regs is None:
            reg = np.full(len(pts), 1e-5, dtype=np.float64)
        else:
            reg = np.asarray(regs, dtype=np.float64)

        # Deduplicate nearly coincident pins (keep tighter-regularized / earlier pin)
        keep = []
        for i in range(len(pts)):
            if not np.isfinite(pts[i]).all() or not np.isfinite(dlt[i]).all():
                continue
            if any(np.linalg.norm(pts[i] - pts[j]) < 2.5e-3 for j in keep):
                continue
            keep.append(i)

        if len(keep) < 4:
            self.ctrl = np.zeros((0, 3), dtype=np.float64)
            self.weights = np.zeros((0, 3), dtype=np.float64)
            self.affine = np.zeros((4, 3), dtype=np.float64)
            return

        P = pts[keep]
        D = dlt[keep]
        R = reg[keep]
        M = len(P)

        diff = P[:, None, :] - P[None, :, :]
        K = np.linalg.norm(diff, axis=2)
        char_len = max(float(np.median(K[K > 1e-6])) if np.any(K > 1e-6) else 0.08, 1e-3)
        # Mild diagonal regularization scaled to characteristic landmark spacing
        K[np.arange(M), np.arange(M)] += R * char_len

        A = np.ones((M, 4), dtype=np.float64)
        A[:, 1:] = P
        sys_mat = np.zeros((M + 4, M + 4), dtype=np.float64)
        sys_mat[:M, :M] = K
        sys_mat[:M, M:] = A
        sys_mat[M:, :M] = A.T
        # Tiny ridge on polynomial block for rank-deficient / near-planar safety
        sys_mat[M:, M:] = -1e-10 * np.eye(4, dtype=np.float64)

        rhs = np.zeros((M + 4, 3), dtype=np.float64)
        rhs[:M] = D

        try:
            sol = np.linalg.solve(sys_mat, rhs)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(sys_mat, rhs, rcond=None)

        self.ctrl = P
        self.weights = sol[:M]
        self.affine = sol[M:]

    def eval(self, points: np.ndarray) -> np.ndarray:
        """Evaluate smooth 3D residual displacement at points (N, 3)."""
        pts = np.asarray(points, dtype=np.float64)
        n = len(pts)
        if n == 0 or len(self.ctrl) == 0:
            return np.zeros_like(pts, dtype=np.float64)
        out = np.empty((n, 3), dtype=np.float64)
        # Chunked BLAS-friendly evaluation (< 2 ms for 30k vertices)
        chunk = 2048
        c0 = self.affine[0]
        c_lin = self.affine[1:]
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            X = pts[start:end]
            # Pairwise Euclidean distance to M control points
            d = np.linalg.norm(X[:, None, :] - self.ctrl[None, :, :], axis=2)
            out[start:end] = d @ self.weights + (X @ c_lin + c0)
        return out


class HeadAnatomyFit:
    """Two-part landmark-pinned TPS cage registration for cranium/midface and mandible.

    Uses two coupled 3D biharmonic Thin-Plate Spline cages sharing exact TMJ condyle pins:
      1. Cranium & Midface cage: pinned at L/R eyes + orbital rims, upper dental arch
         (measured directly from character teeth mesh when present), L/R zygomatic arches
         & malar cheekbones, nasal bridge, cranial vault envelope (brow/crown/parietals/
         occiput), and L/R TMJ fossae.
      2. Mandible cage: pinned at L/R TMJ condyles (identical to cranium TMJ fossae),
         lower dental arch (front incisors + L/R molars so the jaw never recedes behind
         the teeth line), anterior/inferior chin (pogonion & menton), L/R gonial angles,
         and L/R mid-mandibular body.

    Because both cages solve minimum-bending-energy residuals over an orthogonal
    Frankfort-pitched frame, every landmark locks accurately while the jawline,
    zygoma, and alveolar sockets transition smoothly with zero wings or pinches.
    """

    def __init__(self, raw_meshes, atlas, *, neck_base=None):
        self.meshes = {anatomical_name(name): vertices for name, vertices, _ in raw_meshes}
        self.target = {name: np.asarray(matrix, dtype=np.float64)[3, :3] for name, matrix in (atlas.joint_frames or {}).items()}
        required = ("facial_l_eye", "facial_r_eye", "facial_c_jaw", "facial_c_chin", "head", "neck_02")
        if any(name not in self.target for name in required):
            raise ValueError("Z-Anatomy head fitting requires evaluated MetaHuman eye, jaw, chin and neck joints.")

        # 1. Eye centers & orthonormal source/target frames (Frankfort ear-to-eye pitch, zero shear)
        source_eyes = []
        for side in ("l", "r"):
            rectus = [self.meshes.get(f"{direction}_rectus_muscle_{side}") for direction in ("superior", "inferior", "medial", "lateral")]
            if any(v is None for v in rectus):
                raise ValueError("Z-Anatomy head fitting requires the named orbital rectus muscles.")
            tips = np.stack([_cap(v, np.array([0., 0., 1.])) for v in rectus])
            centre = tips.mean(0)
            centre[2] -= .0035
            source_eyes.append(centre)
        self.source_eyes = source_eyes
        self.source_eye = np.mean(source_eyes, axis=0)
        target_eyes = np.stack([self.target["facial_l_eye"], self.target["facial_r_eye"]])
        self.target_eyes = target_eyes
        self.target_eye = target_eyes.mean(0)

        source_lateral = source_eyes[0] - source_eyes[1]
        target_lateral = target_eyes[0] - target_eyes[1]
        src_right = _unit(source_lateral)
        src_up = _unit(np.array([0., 1., 0.]) - src_right * src_right[1])
        src_fwd = _unit(np.cross(src_right, src_up))
        self.source_frame = np.stack((src_right, src_up, src_fwd), axis=1)

        # Mandibular condyles (TMJ) in source
        self.source_mandible = self.meshes["mandible"]
        condyles = []
        for sign in (1., -1.):
            side = self.source_mandible[self.source_mandible[:, 0] * sign > .025]
            posterior = side[side[:, 2] < np.percentile(side[:, 2], 35)]
            condyles.append(_cap(posterior, np.array([0., 1., 0.]), 80))
        self.source_condyle_l = condyles[0]
        self.source_condyle_r = condyles[1]
        self.source_jaw = np.mean(condyles, axis=0)

        tgt_right = _unit(target_lateral)
        neck_up = _unit(self.target["head"] - self.target["neck_02"])
        neck_up = _unit(neck_up - tgt_right * np.dot(tgt_right, neck_up))
        if "facial_l_ear" in self.target and "facial_r_ear" in self.target:
            target_ear = 0.5 * (self.target["facial_l_ear"] + self.target["facial_r_ear"])
            src_ear = self.source_jaw - src_fwd * .010
            src_e2e = self.source_eye - src_ear
            src_pitch = np.arctan2(np.dot(src_e2e, src_up), max(np.dot(src_e2e, src_fwd), 1e-6))
            tgt_e2e = self.target_eye - target_ear
            tgt_e2e = tgt_e2e - tgt_right * np.dot(tgt_right, tgt_e2e)
            if np.linalg.norm(tgt_e2e) > .03:
                e_hat = _unit(tgt_e2e)
                n_perp = _unit(np.cross(tgt_right, e_hat))
                if np.dot(n_perp, neck_up) < 0.:
                    n_perp = -n_perp
                tgt_fwd = _unit(np.cos(src_pitch) * e_hat - np.sin(src_pitch) * n_perp)
                tgt_up = _unit(np.cross(tgt_fwd, tgt_right))
                if np.dot(tgt_up, neck_up) < 0.:
                    tgt_up = -tgt_up
                    tgt_fwd = _unit(np.cross(tgt_right, tgt_up))
            else:
                tgt_up = neck_up
                tgt_fwd = _unit(np.cross(tgt_right, tgt_up))
        else:
            tgt_up = neck_up
            tgt_fwd = _unit(np.cross(tgt_right, tgt_up))

        self.target_up = tgt_up
        self.target_forward = tgt_fwd
        self.target_frame = np.stack((tgt_right, tgt_up, tgt_fwd), axis=1)

        # 2. Compute clean orthogonal base linear scales (sx, sy_upper, sy_face, sz_front, sz_back)
        cranial_names = ("frontal", "parietal", "occipital", "temporal", "sphenoid", "maxilla", "zygomatic", "nasal_bone")
        cranial = np.concatenate([
            v for n, v in self.meshes.items()
            if z_anatomy_kind(n) == "bone" and any(k in n for k in cranial_names)
        ])
        skin = np.asarray(atlas.rest, dtype=np.float64)
        normals = np.asarray(atlas.normals, dtype=np.float64)
        eye_scale = float(np.linalg.norm(target_lateral) / max(np.linalg.norm(source_lateral), 1e-6))
        skin_inner = skin - normals * (.005 * eye_scale)

        source_local = (cranial - self.source_eye) @ self.source_frame
        target_local = (skin_inner - self.target_eye) @ self.target_frame
        skin_eye_loc = (skin - self.target_eye) @ self.target_frame

        # Restrict scalp/vault envelope to cranial region (above chin, excludes descending neck/chest)
        head_region = target_local[:, 1] >= -.025 * eye_scale
        if np.count_nonzero(head_region) < 32:
            head_region = np.ones(len(target_local), dtype=bool)
        upper_vault_mask = target_local[:, 1] >= .010 * eye_scale
        if np.count_nonzero(upper_vault_mask) < 24:
            upper_vault_mask = head_region

        src_vault_w = float(np.percentile(np.abs(source_local[source_local[:, 1] >= .010, 0]), 98)) if np.any(source_local[:, 1] >= .010) else float(np.percentile(np.abs(source_local[:, 0]), 98))
        tgt_vault_w = float(np.percentile(np.abs(target_local[upper_vault_mask, 0]), 98))
        sx_vault = tgt_vault_w / max(src_vault_w, 1e-6)
        sx = float(np.clip(0.55 * eye_scale + 0.45 * sx_vault, eye_scale * .70, eye_scale * 1.40))

        source_crown_y = float(np.percentile(source_local[:, 1], 99.5))
        target_crown_y = float(np.percentile(target_local[:, 1], 99.5))
        sy_upper = float(np.clip(target_crown_y / max(source_crown_y, 1e-6), eye_scale * .68, eye_scale * 1.38))

        # Source dental landmarks (upper & lower incisors + molars) in source eye-local coords
        up_inc_list = [v for n, v in self.meshes.items() if n.startswith("upper_") and ("incisor" in n or "canine" in n)]
        up_all_list = [v for n, v in self.meshes.items() if n.startswith("upper_") and any(k in n for k in ("tooth", "incisor", "canine", "premolar", "molar"))]
        lo_inc_list = [v for n, v in self.meshes.items() if n.startswith("lower_") and ("incisor" in n or "canine" in n)]
        lo_all_list = [v for n, v in self.meshes.items() if n.startswith("lower_") and any(k in n for k in ("tooth", "incisor", "canine", "premolar", "molar"))]

        if up_inc_list:
            up_inc_loc = (np.concatenate(up_inc_list) - self.source_eye) @ self.source_frame
            src_up_bite_y = float(np.percentile(up_inc_loc[:, 1], 4))
            src_up_gum_y = float(np.percentile(up_inc_loc[:, 1], 65))
            src_up_front_z = float(np.percentile(up_inc_loc[:, 2], 96))
        else:
            mx_pts = np.concatenate([v for n, v in self.meshes.items() if "maxilla" in n and z_anatomy_kind(n) == "bone"])
            mx_loc = (mx_pts - self.source_eye) @ self.source_frame
            src_up_bite_y = float(np.percentile(mx_loc[:, 1], 2)) - .009
            src_up_gum_y = float(np.percentile(mx_loc[:, 1], 8))
            src_up_front_z = float(np.percentile(mx_loc[:, 2], 95))

        # Target occlusal bite plane & dental arch (directly from character teeth mesh when present!)
        teeth_pts = getattr(atlas, "teeth_points", None)
        has_teeth_mesh = teeth_pts is not None and len(teeth_pts) >= 24

        tgt_bite_y = None
        if "facial_c_teethupper" in self.target and "facial_c_teethlower" in self.target:
            tu_y = float((self.target["facial_c_teethupper"] - self.target_eye) @ tgt_up)
            tl_y = float((self.target["facial_c_teethlower"] - self.target_eye) @ tgt_up)
            tgt_bite_y = 0.5 * (tu_y + tl_y)
        elif "facial_l_lipcorner" in self.target and "facial_r_lipcorner" in self.target:
            lip_mid = 0.5 * (self.target["facial_l_lipcorner"] + self.target["facial_r_lipcorner"])
            tgt_bite_y = float((lip_mid - self.target_eye) @ tgt_up) + .004
        elif "facial_c_teethupper" in self.target:
            tgt_bite_y = float((self.target["facial_c_teethupper"] - self.target_eye) @ tgt_up) - .008
        elif "facial_c_chin" in self.target:
            tgt_bite_y = float((self.target["facial_c_chin"] - self.target_eye) @ tgt_up) * 0.68

        tgt_up_teeth_loc = None
        tgt_lo_teeth_loc = None
        if has_teeth_mesh:
            t_loc = (np.asarray(teeth_pts, dtype=np.float64) - self.target_eye) @ self.target_frame
            split_y = tgt_bite_y if tgt_bite_y is not None else float(np.median(t_loc[:, 1]))
            split_y = float(np.clip(split_y, np.percentile(t_loc[:, 1], 25), np.percentile(t_loc[:, 1], 75)))
            up_m = t_loc[:, 1] > split_y
            lo_m = t_loc[:, 1] <= split_y
            if np.count_nonzero(up_m) >= 12 and np.count_nonzero(lo_m) >= 12:
                tgt_up_teeth_loc = t_loc[up_m]
                tgt_lo_teeth_loc = t_loc[lo_m]
                # Refine bite plane directly from the upper/lower tooth meeting plane if joints absent
                if tgt_bite_y is None:
                    tgt_bite_y = split_y

        if tgt_bite_y is not None and src_up_bite_y < -.020 and tgt_bite_y < -.020:
            sy_face = float(np.clip(tgt_bite_y / src_up_bite_y, eye_scale * .68, eye_scale * 1.42))
        else:
            sy_face = sy_upper
            tgt_bite_y = src_up_bite_y * sy_face

        # Posterior & anterior base depth scales
        source_back_z = float(np.percentile(source_local[:, 2], 1))
        target_back_z = float(np.percentile(target_local[head_region, 2], 1))
        sz_back = abs(target_back_z / source_back_z) if abs(source_back_z) > .015 else eye_scale
        if "facial_l_ear" in self.target and "facial_r_ear" in self.target:
            target_ear = 0.5 * (self.target["facial_l_ear"] + self.target["facial_r_ear"])
            tgt_ear_z = float((target_ear - self.target_eye) @ tgt_fwd)
            src_ear_z = float((self.source_jaw - src_fwd * .010 - self.source_eye) @ src_fwd)
            if tgt_ear_z < -.03 and src_ear_z < -.03:
                sz_back = min(sz_back, max(0.5 * (sz_back + abs(tgt_ear_z / src_ear_z)), 0.78 * eye_scale))
        sz_back = float(np.clip(sz_back, eye_scale * .68, eye_scale * 1.38))

        front_ratios = []
        source_front_z = float(np.percentile(source_local[:, 2], 99))
        target_front_z = float(np.percentile(target_local[head_region, 2], 99))
        if source_front_z > .010 and target_front_z > .010:
            front_ratios.append(target_front_z / source_front_z)
        if tgt_up_teeth_loc is not None and src_up_front_z > .010:
            up_front_z = float(np.percentile(tgt_up_teeth_loc[:, 2], 98))
            if up_front_z > .010:
                front_ratios.append(up_front_z / src_up_front_z)
        if "facial_c_nosebridge" in self.target and "nasal_bone_l" in self.meshes:
            nb_pts = np.concatenate([self.meshes[k] for k in ("nasal_bone_l", "nasal_bone_r") if k in self.meshes])
            src_nb_z = float(np.percentile(((nb_pts - self.source_eye) @ self.source_frame)[:, 2], 70))
            tgt_nb_z = float((self.target["facial_c_nosebridge"] - tgt_fwd * .0035 - self.target_eye) @ tgt_fwd)
            if src_nb_z > .010 and tgt_nb_z > .010:
                front_ratios.append(tgt_nb_z / src_nb_z)
        sz_front = float(np.clip(float(np.median(front_ratios)) if front_ratios else eye_scale, eye_scale * .68, eye_scale * 1.45))

        self.sx = sx
        self.sy_upper = sy_upper
        self.sy_face = sy_face
        self.sz_back = sz_back
        self.sz_front = sz_front
        self.cranium = self.target_frame @ np.diag([sx, 0.5 * (sy_upper + sy_face), 0.5 * (sz_front + sz_back)]) @ self.source_frame.T
        self.scale = float(np.cbrt(sx * (0.5 * (sy_upper + sy_face)) * (0.5 * (sz_front + sz_back))))

        # 3. Resolve exact target upper & lower dental arch landmarks (in target eye-local coords)
        src_up_front_loc = np.array([0., src_up_bite_y, src_up_front_z], dtype=np.float64)
        if tgt_up_teeth_loc is not None:
            front_u = tgt_up_teeth_loc[np.abs(tgt_up_teeth_loc[:, 0]) < .014 * self.scale]
            if len(front_u) < 4:
                front_u = tgt_up_teeth_loc
            tgt_up_front_z = float(np.percentile(front_u[:, 2], 98))
            tgt_up_bite_y = tgt_bite_y
            tgt_up_gum_y = float(np.percentile(front_u[:, 1], 70))
            tgt_up_molar_x = float(np.percentile(np.abs(tgt_up_teeth_loc[:, 0]), 97))
            lat_u = tgt_up_teeth_loc[np.abs(tgt_up_teeth_loc[:, 0]) >= 0.72 * tgt_up_molar_x]
            tgt_up_molar_z = float(np.percentile(lat_u[:, 2], 30)) if len(lat_u) >= 4 else tgt_up_front_z - .028 * self.scale
        else:
            # Fallback without teeth mesh: align Z to anterior mouth/lip skin minus lip thickness,
            # or fall back to base cranial Z if skin is sparse/synthetic.
            tgt_up_bite_y = tgt_bite_y
            tgt_up_gum_y = tgt_bite_y + (src_up_gum_y - src_up_bite_y) * sy_face
            base_up_z = src_up_front_z * sz_front
            lip_band = (
                (np.abs(skin_eye_loc[:, 0]) < .016 * self.scale)
                & (skin_eye_loc[:, 1] >= tgt_bite_y - .006 * self.scale)
                & (skin_eye_loc[:, 1] <= tgt_bite_y + .018 * self.scale)
                & (skin_eye_loc[:, 2] > .010 * self.scale)
            )
            if np.count_nonzero(lip_band) >= 16:
                lip_skin_z = float(np.percentile(skin_eye_loc[lip_band, 2], 95))
                # Upper incisor labial surface sits ~10 mm behind anterior vermilion lip skin
                tgt_up_front_z = float(np.clip(lip_skin_z - .010 * self.scale, base_up_z * 0.85, base_up_z * 1.25))
            else:
                tgt_up_front_z = base_up_z
            tgt_up_molar_x = None
            tgt_up_molar_z = None
        tgt_up_front_loc = np.array([0., tgt_up_bite_y, tgt_up_front_z], dtype=np.float64)

        # Shared L/R TMJ condyle target pins (identical for Cranium & Mandible!)
        src_cond_l_loc = (self.source_condyle_l - self.source_eye) @ self.source_frame
        src_cond_r_loc = (self.source_condyle_r - self.source_eye) @ self.source_frame
        tgt_cond_l_loc = self._cranium_base_loc(src_cond_l_loc[None, :])[0]
        tgt_cond_r_loc = self._cranium_base_loc(src_cond_r_loc[None, :])[0]
        if "facial_l_ear" in self.target and "facial_r_ear" in self.target:
            ear_l_loc = (self.target["facial_l_ear"] - self.target_eye) @ self.target_frame
            ear_r_loc = (self.target["facial_r_ear"] - self.target_eye) @ self.target_frame
            ear_y = 0.5 * (ear_l_loc[1] + ear_r_loc[1])
            ear_z = 0.5 * (ear_l_loc[2] + ear_r_loc[2])
            # External acoustic meatus sits ~10 mm posterior to TMJ condyle at same vertical level
            tmj_z_ear = ear_z + .010 * self.scale
            tmj_z = float(np.clip(0.5 * (tgt_cond_l_loc[2] + tmj_z_ear), tgt_cond_l_loc[2] - .010 * self.scale, tgt_cond_l_loc[2] + .010 * self.scale))
            tmj_y = float(np.clip(0.5 * (tgt_cond_l_loc[1] + ear_y), tgt_cond_l_loc[1] - .010 * self.scale, tgt_cond_l_loc[1] + .010 * self.scale))
            tgt_cond_l_loc[1] = tgt_cond_r_loc[1] = tmj_y
            tgt_cond_l_loc[2] = tgt_cond_r_loc[2] = tmj_z

        self.target_condyle_l = tgt_cond_l_loc @ self.target_frame.T + self.target_eye
        self.target_condyle_r = tgt_cond_r_loc @ self.target_frame.T + self.target_eye
        self.target_jaw = 0.5 * (self.target_condyle_l + self.target_condyle_r)

        # 4. Build PART 1: Cranium & Midface Landmark-Pinned TPS Cage
        cran_src = []
        cran_tgt = []
        cran_reg = []

        def _add_cran(src_loc_pt, tgt_loc_pt, reg=2e-5):
            cran_src.append(np.asarray(src_loc_pt, dtype=np.float64))
            cran_tgt.append(np.asarray(tgt_loc_pt, dtype=np.float64))
            cran_reg.append(float(reg))

        # 4a. Exact eye center pins + eye midpoint (keeps orbital centers 100% aligned to eyeballs!)
        _add_cran(np.zeros(3), np.zeros(3), reg=1e-6)
        for s_eye, t_eye in zip(source_eyes, target_eyes):
            se_loc = (s_eye - self.source_eye) @ self.source_frame
            te_loc = (t_eye - self.target_eye) @ self.target_frame
            _add_cran(se_loc, te_loc, reg=1e-6)

        # 4b. Upper dental arch pins (front incisors + maxilla cervical gumline + L/R molars)
        _add_cran(src_up_front_loc, tgt_up_front_loc, reg=1e-6)
        if tgt_up_teeth_loc is not None:
            # Pin the maxilla's own anterior alveolar rim directly to the character's upper
            # cervical gumline so the scalloped bony sockets hug the upper gums with zero gap!
            mx_bones = [v for n, v in self.meshes.items() if "maxilla" in n and z_anatomy_kind(n) == "bone"]
            if mx_bones:
                mx_loc = (np.concatenate(mx_bones) - self.source_eye) @ self.source_frame
                mx_front = mx_loc[(np.abs(mx_loc[:, 0]) < .014) & (mx_loc[:, 2] > .012)]
                if len(mx_front) >= 8:
                    src_mx_rim_y = float(np.percentile(mx_front[:, 1], 4))
                    rim_band = mx_front[mx_front[:, 1] <= src_mx_rim_y + .006]
                    src_mx_rim_z = float(np.percentile(rim_band[:, 2], 95)) if len(rim_band) else src_up_front_z - .001
                    front_u = tgt_up_teeth_loc[np.abs(tgt_up_teeth_loc[:, 0]) < .014 * self.scale]
                    if len(front_u) < 4:
                        front_u = tgt_up_teeth_loc
                    # Cervical gumline sits ~40% up the upper teeth+gum mesh (right where enamel meets gum)
                    tgt_mx_rim_y = float(np.percentile(front_u[:, 1], 40))
                    tgt_mx_rim_z = tgt_up_front_z - .0005 * self.scale
                    _add_cran(
                        np.array([0., src_mx_rim_y, src_mx_rim_z]),
                        np.array([0., tgt_mx_rim_y, tgt_mx_rim_z]),
                        reg=1e-6,
                    )
        if up_all_list and tgt_up_molar_x is not None:
            up_all_loc = (np.concatenate(up_all_list) - self.source_eye) @ self.source_frame
            src_um_x = float(np.percentile(np.abs(up_all_loc[:, 0]), 97))
            lat_su = up_all_loc[np.abs(up_all_loc[:, 0]) >= 0.72 * src_um_x]
            src_um_z = float(np.percentile(lat_su[:, 2], 30)) if len(lat_su) >= 4 else src_up_front_z - .028
            for sign in (1., -1.):
                _add_cran(
                    np.array([sign * src_um_x, src_up_gum_y, src_um_z]),
                    np.array([sign * tgt_up_molar_x, tgt_up_gum_y, tgt_up_molar_z]),
                    reg=2e-6,
                )

        # 4c. Shared L/R TMJ temporal fossa pins
        _add_cran(src_cond_l_loc, tgt_cond_l_loc, reg=1e-6)
        _add_cran(src_cond_r_loc, tgt_cond_r_loc, reg=1e-6)

        # 4d. L/R Zygomatic arch width + anterior malar cheekbone prominence (measured from live skin!)
        zygo_l = self.meshes.get("zygomatic_bone_l")
        zygo_r = self.meshes.get("zygomatic_bone_r")
        if zygo_l is not None and zygo_r is not None:
            zl_loc = (zygo_l - self.source_eye) @ self.source_frame
            zr_loc = (zygo_r - self.source_eye) @ self.source_frame
            src_zygo_hw = 0.5 * (float(np.percentile(np.abs(zl_loc[:, 0]), 98)) + float(np.percentile(np.abs(zr_loc[:, 0]), 98)))
            src_zygo_y = float(np.median(np.concatenate((zl_loc[:, 1], zr_loc[:, 1]))))
            src_zygo_z_lat = float(np.median(zl_loc[np.abs(zl_loc[:, 0]) >= 0.90 * src_zygo_hw, 2])) if np.any(np.abs(zl_loc[:, 0]) >= 0.90 * src_zygo_hw) else float(np.median(zl_loc[:, 2]))

            zygo_skin = (
                (target_local[:, 1] >= -.042 * eye_scale)
                & (target_local[:, 1] <= .002 * eye_scale)
                & (target_local[:, 2] >= -.032 * eye_scale)
                & (target_local[:, 2] <= .055 * eye_scale)
            )
            if np.count_nonzero(zygo_skin) >= 20 and src_zygo_hw > .025:
                # target_local is inset 5 mm; keep 1 mm extra zygomatic fascia clearance (~6 mm total)
                tgt_zygo_hw = float(np.percentile(np.abs(target_local[zygo_skin, 0]), 98)) - .001 * eye_scale
                tgt_zygo_hw = float(np.clip(tgt_zygo_hw, src_zygo_hw * eye_scale * 0.72, src_zygo_hw * eye_scale * 1.45))
                for sign in (1., -1.):
                    s_pt = np.array([sign * src_zygo_hw, src_zygo_y, src_zygo_z_lat])
                    t_pt = self._cranium_base_loc(s_pt[None, :])[0]
                    t_pt[0] = sign * tgt_zygo_hw
                    _add_cran(s_pt, t_pt, reg=4e-5)

            # Anterior malar cheekbone prominence (below outer eye, lateral to nose)
            src_mal_z = 0.5 * (float(np.percentile(zl_loc[:, 2], 95)) + float(np.percentile(zr_loc[:, 2], 95)))
            mal_l = zl_loc[zl_loc[:, 2] >= src_mal_z - .006]
            src_mal_x = float(np.median(np.abs(mal_l[:, 0]))) if len(mal_l) >= 3 else 0.72 * src_zygo_hw
            src_mal_y = float(np.median(mal_l[:, 1])) if len(mal_l) >= 3 else src_zygo_y
            malar_skin = (
                (target_local[:, 1] >= -.038 * eye_scale)
                & (target_local[:, 1] <= -.008 * eye_scale)
                & (np.abs(target_local[:, 0]) >= .030 * eye_scale)
                & (np.abs(target_local[:, 0]) <= .064 * eye_scale)
                & (target_local[:, 2] > -.005 * eye_scale)
            )
            if np.count_nonzero(malar_skin) >= 20:
                tgt_mal_z = float(np.percentile(target_local[malar_skin, 2], 95)) - .002 * eye_scale
                for sign in (1., -1.):
                    s_pt = np.array([sign * src_mal_x, src_mal_y, src_mal_z])
                    t_pt = self._cranium_base_loc(s_pt[None, :])[0]
                    t_pt[2] = float(np.clip(tgt_mal_z, t_pt[2] - .012 * eye_scale, t_pt[2] + .018 * eye_scale))
                    _add_cran(s_pt, t_pt, reg=4e-5)

        # 4e. Nasal bridge pin (keeps nasal bones tight beneath nose bridge epidermis)
        if "nasal_bone_l" in self.meshes and "facial_c_nosebridge" in self.target:
            nb_pts = np.concatenate([self.meshes[k] for k in ("nasal_bone_l", "nasal_bone_r") if k in self.meshes])
            nb_loc = (nb_pts - self.source_eye) @ self.source_frame
            s_nb = np.array([0., float(np.median(nb_loc[:, 1])), float(np.percentile(nb_loc[:, 2], 80))])
            tgt_nb = self.target["facial_c_nosebridge"].copy()
            near_br = (
                (np.abs((skin - tgt_nb) @ tgt_right) < .008)
                & (np.abs((skin - tgt_nb) @ tgt_up) < .010)
                & (((skin - self.target_eye) @ tgt_fwd) > .010)
            )
            if np.any(near_br):
                br_skin_z = float(np.percentile((skin[near_br] - tgt_nb) @ tgt_fwd, 95))
                tgt_nb = tgt_nb + tgt_fwd * max(0.0, br_skin_z - .0030)
            t_nb = (tgt_nb - self.target_eye) @ self.target_frame
            t_nb[0] = 0.0
            _add_cran(s_nb, t_nb, reg=2e-5)

        # 4f. Cranial vault envelope pins (midline glabella + L/R supraorbital brow arches,
        #     crown, L/R parietals, occiput) measured directly from live brow/scalp skin!
        if "frontal_bone" in self.meshes:
            fb_loc = (self.meshes["frontal_bone"] - self.source_eye) @ self.source_frame
            # Midline glabella brow ridge (~4.5 mm behind live brow skin)
            fb_mid = (fb_loc[:, 1] >= .008) & (fb_loc[:, 1] <= .028) & (np.abs(fb_loc[:, 0]) < .014)
            sk_mid = (
                (skin_eye_loc[:, 1] >= .008 * eye_scale)
                & (skin_eye_loc[:, 1] <= .028 * eye_scale)
                & (np.abs(skin_eye_loc[:, 0]) < .014 * eye_scale)
                & (skin_eye_loc[:, 2] > .010 * eye_scale)
            )
            if np.any(fb_mid) and np.count_nonzero(sk_mid) >= 8:
                s_gl = np.array([0., float(np.median(fb_loc[fb_mid, 1])), float(np.percentile(fb_loc[fb_mid, 2], 95))])
                t_gl = self._cranium_base_loc(s_gl[None, :])[0]
                t_gl[2] = float(np.percentile(skin_eye_loc[sk_mid, 2], 96)) - .0045 * eye_scale
                _add_cran(s_gl, t_gl, reg=2e-5)

            # L/R Supraorbital brow arches directly above each eye (natural overhang over eyeball!)
            for s_eye, t_eye in zip(source_eyes, target_eyes):
                se_x = float(((s_eye - self.source_eye) @ self.source_frame)[0])
                te_x = float(((t_eye - self.target_eye) @ self.target_frame)[0])
                fb_orb = (fb_loc[:, 1] >= .010) & (fb_loc[:, 1] <= .024) & (np.abs(fb_loc[:, 0] - se_x) < .012)
                sk_orb = (
                    (skin_eye_loc[:, 1] >= .010 * eye_scale)
                    & (skin_eye_loc[:, 1] <= .024 * eye_scale)
                    & (np.abs(skin_eye_loc[:, 0] - te_x) < .012 * eye_scale)
                    & (skin_eye_loc[:, 2] > .010 * eye_scale)
                )
                if np.any(fb_orb) and np.count_nonzero(sk_orb) >= 8:
                    s_ob = np.array([se_x, float(np.median(fb_loc[fb_orb, 1])), float(np.percentile(fb_loc[fb_orb, 2], 95))])
                    t_ob = self._cranium_base_loc(s_ob[None, :])[0]
                    t_ob[0] = te_x
                    # Supraorbital ridge sits ~4.5 mm behind eyebrow skin so it overhangs the cornea naturally
                    t_ob[2] = float(np.percentile(skin_eye_loc[sk_orb, 2], 96)) - .0045 * eye_scale
                    _add_cran(s_ob, t_ob, reg=2e-5)

        # Crown, L/R parietal bosses, occiput
        crown_s = np.array([0., source_crown_y, float(np.median(source_local[source_local[:, 1] >= source_crown_y - .015, 2]))])
        crown_t = self._cranium_base_loc(crown_s[None, :])[0]
        crown_t[1] = target_crown_y
        _add_cran(crown_s, crown_t, reg=5e-5)

        occ_s = np.array([0., float(np.median(source_local[source_local[:, 2] <= source_back_z + .015, 1])), source_back_z])
        occ_t = self._cranium_base_loc(occ_s[None, :])[0]
        occ_t[2] = target_back_z
        _add_cran(occ_s, occ_t, reg=5e-5)

        par_y = 0.45 * source_crown_y
        par_z = 0.40 * source_back_z
        for sign in (1., -1.):
            p_s = np.array([sign * src_vault_w, par_y, par_z])
            p_t = self._cranium_base_loc(p_s[None, :])[0]
            p_t[0] = sign * tgt_vault_w
            _add_cran(p_s, p_t, reg=5e-5)

        cran_src_arr = np.stack(cran_src, axis=0)
        cran_tgt_arr = np.stack(cran_tgt, axis=0)
        cran_base_arr = self._cranium_base_loc(cran_src_arr)
        self.cranium_cage = _TPSCage(cran_base_arr, cran_tgt_arr - cran_base_arr, np.array(cran_reg))

        # 5. Build PART 2: Mandible Landmark-Pinned TPS Cage (shares exact TMJ condyles!)
        src_mand_loc = (self.source_mandible - self.source_jaw) @ self.source_frame
        jaw_skin_loc = (skin - self.target_jaw) @ self.target_frame

        # Measure source mandible vertical/anteroposterior base scales
        if lo_inc_list:
            lo_inc_loc = (np.concatenate(lo_inc_list) - self.source_jaw) @ self.source_frame
            src_lo_bite_y = float(np.percentile(lo_inc_loc[:, 1], 96))
            src_lo_gum_y = float(np.percentile(lo_inc_loc[:, 1], 35))
            src_lo_front_z = float(np.percentile(lo_inc_loc[:, 2], 96))
        else:
            src_lo_bite_y = float(src_up_bite_y + (self.source_eye - self.source_jaw) @ src_up)
            src_lo_gum_y = src_lo_bite_y - .010
            src_lo_front_z = float(src_up_front_z + (self.source_eye - self.source_jaw) @ src_fwd) - .002

        # Exact target lower dental arch in jaw-local coords
        tgt_up_front_world = tgt_up_front_loc @ self.target_frame.T + self.target_eye
        tgt_up_front_jaw = (tgt_up_front_world - self.target_jaw) @ self.target_frame
        fitted_bite_y = float(tgt_up_front_jaw[1])

        if tgt_lo_teeth_loc is not None:
            tgt_lo_world = tgt_lo_teeth_loc @ self.target_frame.T + self.target_eye
            lo_t_jaw = (tgt_lo_world - self.target_jaw) @ self.target_frame
            front_l = lo_t_jaw[np.abs(lo_t_jaw[:, 0]) < .014 * self.scale]
            if len(front_l) < 4:
                front_l = lo_t_jaw
            tgt_lo_front_z = float(np.percentile(front_l[:, 2], 98))
            tgt_lo_bite_y = fitted_bite_y
            tgt_lo_gum_y = float(np.percentile(front_l[:, 1], 35))
            tgt_lo_molar_x = float(np.percentile(np.abs(lo_t_jaw[:, 0]), 97))
            lat_l = lo_t_jaw[np.abs(lo_t_jaw[:, 0]) >= 0.72 * tgt_lo_molar_x]
            tgt_lo_molar_z = float(np.percentile(lat_l[:, 2], 30)) if len(lat_l) >= 4 else tgt_lo_front_z - .026 * self.scale
        else:
            tgt_lo_bite_y = fitted_bite_y
            tgt_lo_gum_y = fitted_bite_y + (src_lo_gum_y - src_lo_bite_y) * sy_face
            # Natural 1.8 mm overbite cleanly behind upper incisors
            tgt_lo_front_z = float(tgt_up_front_jaw[2]) - .0018 * self.scale
            tgt_lo_molar_x = None
            tgt_lo_molar_z = None

        # Source chin landmarks (pogonion = anterior chin point, menton = inferior chin point)
        src_chin_mid = src_mand_loc[(np.abs(src_mand_loc[:, 0]) < .016) & (src_mand_loc[:, 1] < src_lo_bite_y - .014)]
        if len(src_chin_mid) < 6:
            src_chin_mid = src_mand_loc[np.abs(src_mand_loc[:, 0]) < .020]
        src_pog_z = float(np.percentile(src_chin_mid[:, 2], 97))
        src_pog_pts = src_chin_mid[src_chin_mid[:, 2] >= src_pog_z - .004]
        src_pog_y = float(np.median(src_pog_pts[:, 1])) if len(src_pog_pts) else float(np.percentile(src_chin_mid[:, 1], 25))
        src_men_y = float(np.percentile(src_chin_mid[:, 1], 2))
        src_men_pts = src_chin_mid[src_chin_mid[:, 1] <= src_men_y + .004]
        src_men_z = float(np.median(src_men_pts[:, 2])) if len(src_men_pts) else src_pog_z - .006

        # Target chin landmarks measured directly from live anterior chin skin column (excludes throat!)
        if "facial_c_chin2" in self.target:
            tgt_pog_z = float((self.target["facial_c_chin2"] - tgt_fwd * .008 - self.target_jaw) @ tgt_fwd)
        else:
            tgt_pog_z = float((self.target["facial_c_chin"] - tgt_fwd * .002 - self.target_jaw) @ tgt_fwd)
        if "facial_c_chin3" in self.target:
            tgt_men_y = float((self.target["facial_c_chin3"] + tgt_up * .005 - self.target_jaw) @ tgt_up)
        else:
            tgt_men_y = float((self.target["facial_c_chin"] - tgt_up * .006 - self.target_jaw) @ tgt_up)

        chin_band_mask = (
            (np.abs(jaw_skin_loc[:, 0]) < .020 * self.scale)
            & (jaw_skin_loc[:, 2] > .050 * self.scale)
            & (jaw_skin_loc[:, 1] < fitted_bite_y - .012 * self.scale)
            & (jaw_skin_loc[:, 1] > fitted_bite_y - .068 * self.scale)
        )
        if np.count_nonzero(chin_band_mask) >= 16:
            front_skin_z = float(np.percentile(jaw_skin_loc[chin_band_mask, 2], 97))
            # Anterior bony pogonion sits ~9 mm behind front chin skin (mentalis + fat pad + skin)
            mesh_pog_z = front_skin_z - .009 * self.scale
            if mesh_pog_z > .028 * self.scale:
                tgt_pog_z = mesh_pog_z
            inf_chin_mask = chin_band_mask & (jaw_skin_loc[:, 2] >= front_skin_z - .014 * self.scale)
            if np.count_nonzero(inf_chin_mask) >= 10:
                # Inferior bony menton sits ~8 mm above inferior chin skin
                mesh_men_y = float(np.percentile(jaw_skin_loc[inf_chin_mask, 1], 5)) + .008 * self.scale
                if mesh_men_y < fitted_bite_y - .015 * self.scale:
                    tgt_men_y = mesh_men_y

        # Base linear mandible scales (used as well-conditioned prior for Mandible TPS Cage)
        jy_upper = float(np.clip(fitted_bite_y / src_lo_bite_y, .68 * self.scale, 1.48 * self.scale)) if (src_lo_bite_y < -.015 and fitted_bite_y < -.015) else sy_face
        src_sub_chin = src_men_y - src_lo_bite_y
        tgt_sub_chin = tgt_men_y - fitted_bite_y
        jy_lower = float(np.clip(tgt_sub_chin / src_sub_chin, .68 * self.scale, 1.55 * self.scale)) if (src_sub_chin < -.010 and tgt_sub_chin < -.010) else jy_upper
        jz_base = float(np.clip(tgt_lo_front_z / src_lo_front_z, .68 * self.scale, 1.50 * self.scale)) if (src_lo_front_z > .025 and tgt_lo_front_z > .025) else sz_front

        self.jx = sx
        self.jy_upper = jy_upper
        self.jy_lower = jy_lower
        self.jz = jz_base
        self._jaw_bite_y = src_lo_bite_y
        self.jaw = self.target_frame @ np.diag([sx, 0.5 * (jy_upper + jy_lower), jz_base]) @ self.source_frame.T

        # Assemble Mandible TPS Cage landmarks (all in jaw-local coords)
        jaw_src = []
        jaw_tgt = []
        jaw_reg = []

        def _add_jaw(src_loc_pt, tgt_loc_pt, reg=2e-5):
            jaw_src.append(np.asarray(src_loc_pt, dtype=np.float64))
            jaw_tgt.append(np.asarray(tgt_loc_pt, dtype=np.float64))
            jaw_reg.append(float(reg))

        # 5a. Exact L/R TMJ condyles (identical world points to Cranium TMJ fossae!)
        _add_jaw((self.source_condyle_l - self.source_jaw) @ self.source_frame, (self.target_condyle_l - self.target_jaw) @ self.target_frame, reg=1e-6)
        _add_jaw((self.source_condyle_r - self.source_jaw) @ self.source_frame, (self.target_condyle_r - self.target_jaw) @ self.target_frame, reg=1e-6)

        # 5b. Lower dental arch (front incisors + L/R molars -> exact socket lock, ZERO recession!)
        src_lo_front_pt = np.array([0., src_lo_bite_y, src_lo_front_z])
        tgt_lo_front_pt = np.array([0., tgt_lo_bite_y, tgt_lo_front_z])
        _add_jaw(src_lo_front_pt, tgt_lo_front_pt, reg=1e-6)
        if lo_all_list and tgt_lo_molar_x is not None:
            lo_all_loc = (np.concatenate(lo_all_list) - self.source_jaw) @ self.source_frame
            src_lm_x = float(np.percentile(np.abs(lo_all_loc[:, 0]), 97))
            lat_sl = lo_all_loc[np.abs(lo_all_loc[:, 0]) >= 0.72 * src_lm_x]
            src_lm_z = float(np.percentile(lat_sl[:, 2], 30)) if len(lat_sl) >= 4 else src_lo_front_z - .026
            for sign in (1., -1.):
                _add_jaw(
                    np.array([sign * src_lm_x, src_lo_gum_y, src_lm_z]),
                    np.array([sign * tgt_lo_molar_x, tgt_lo_gum_y, tgt_lo_molar_z]),
                    reg=2e-6,
                )

        # 5c. Anterior chin (pogonion) & inferior chin (menton)
        tgt_pog_y = fitted_bite_y + (src_pog_y - src_lo_bite_y) * jy_lower
        tgt_men_z = tgt_pog_z - max(src_pog_z - src_men_z, .003) * jz_base
        _add_jaw(np.array([0., src_pog_y, src_pog_z]), np.array([0., tgt_pog_y, tgt_pog_z]), reg=1e-5)
        _add_jaw(np.array([0., src_men_y, src_men_z]), np.array([0., tgt_men_y, tgt_men_z]), reg=1e-5)

        # 5d. L/R Gonial Angles & L/R Mid-Mandibular Body (measured directly from live jawline skin!)
        #     Gives a smooth, continuous, pinch-free jawline transition from gonion -> body -> chin.
        z_gon_src = float(np.clip(0.18 * src_pog_z, .004, .016))
        z_mid_src = float(0.55 * src_pog_z)
        for zc_src, lat_clr, inf_clr, reg_w in (
            (z_gon_src, .0145 * self.scale, .0085 * self.scale, 2e-5),
            (z_mid_src, .0110 * self.scale, .0080 * self.scale, 3e-5),
        ):
            sl_m = (src_mand_loc[:, 1] < -.022) & (np.abs(src_mand_loc[:, 2] - zc_src) <= .011)
            if np.count_nonzero(sl_m) < 8:
                continue
            src_bot_y = float(np.percentile(src_mand_loc[sl_m, 1], 6))
            rim_m = sl_m & (src_mand_loc[:, 1] <= src_bot_y + .014)
            if np.count_nonzero(rim_m) < 6:
                rim_m = sl_m
            src_hw = float(np.percentile(np.abs(src_mand_loc[rim_m, 0]), 97))
            src_z = float(np.median(src_mand_loc[rim_m, 2]))
            src_y = float(np.percentile(src_mand_loc[rim_m, 1], 15))
            if src_hw < .014:
                continue

            base_pt = self._jaw_base_loc(np.array([[src_hw, src_y, src_z]]))[0]
            zc_tgt = float(base_pt[2])
            sk_y_lo = min(float(base_pt[1]), tgt_men_y) - .014 * self.scale
            sk_y_hi = min(fitted_bite_y - .004 * self.scale, float(base_pt[1]) + .026 * self.scale)
            sk_lat = (
                (jaw_skin_loc[:, 1] >= sk_y_lo)
                & (jaw_skin_loc[:, 1] <= sk_y_hi)
                & (np.abs(jaw_skin_loc[:, 2] - zc_tgt) <= .012 * self.scale)
            )
            if np.count_nonzero(sk_lat) >= 12:
                sk_hw = float(np.percentile(np.abs(jaw_skin_loc[sk_lat, 0]), 97))
                tgt_hw = float(np.clip(sk_hw - lat_clr, base_pt[0] * 0.72, base_pt[0] * 1.44))
                # Measure inferior border laterally along the jawline rim (excludes medial throat!)
                sk_inf = sk_lat & (np.abs(jaw_skin_loc[:, 0]) >= 0.45 * sk_hw)
                if np.count_nonzero(sk_inf) >= 8:
                    sk_bot = float(np.percentile(jaw_skin_loc[sk_inf, 1], 8)) + inf_clr
                    tgt_y = float(np.clip(sk_bot, base_pt[1] - .014 * self.scale, base_pt[1] + .012 * self.scale))
                else:
                    tgt_y = float(base_pt[1])
                for sign in (1., -1.):
                    _add_jaw(
                        np.array([sign * src_hw, src_y, src_z]),
                        np.array([sign * tgt_hw, tgt_y, zc_tgt]),
                        reg=reg_w,
                    )

        jaw_src_arr = np.stack(jaw_src, axis=0)
        jaw_tgt_arr = np.stack(jaw_tgt, axis=0)
        jaw_base_arr = self._jaw_base_loc(jaw_src_arr)
        self.mandible_cage = _TPSCage(jaw_base_arr, jaw_tgt_arr - jaw_base_arr, np.array(jaw_reg))

        # 6. Cervical spine segment (C7 -> C1)
        source_neck = self.meshes.get("vertebra_c7")
        source_head = next((v for n, v in self.meshes.items() if n.startswith("atlas__c1")), None)
        if source_head is None:
            source_head = self.meshes.get("vertebra_c2")
        self.neck = None
        if source_neck is not None and source_head is not None and (neck_base is not None or "neck_01" in self.target):
            source_neck_pt = source_neck.mean(0) + np.array([0., 0., .012])
            source_head_pt = source_head.mean(0) + np.array([0., .005, .012])
            target_neck_pt = np.asarray(neck_base, dtype=np.float64) if neck_base is not None else self.target["neck_01"]
            self.neck = _segment("neck", "head", {"neck": source_neck_pt, "head": source_head_pt},
                                 {"neck": target_neck_pt, "head": self.cranial_points(source_head_pt[None, :])[0]},
                                 np.array([0., 0., 1.]), self.target_forward, self.scale)

        # 7. Fine radial scalp vault refinement (strictly upper calvarium & occiput behind orbits)
        self.cranial_center = self.cranial_points(cranial.mean(0, keepdims=True))[0]
        self.cranial_basis = self.target_frame
        self.cranial_ratios = None
        self._fit_vault(cranial, skin, getattr(atlas, "triangles", None))

        # 8. Nasal cartilage tip landmark (tracks sculpted nose tip cleanly at 3.5 mm clearance)
        self.landmarks = []
        self.nasal_landmarks = []
        nose_tip_target = self.target.get("facial_c_nosetip")
        if nose_tip_target is not None:
            near_tip = (
                (np.abs((skin - nose_tip_target) @ tgt_right) < .010)
                & (np.abs((skin - nose_tip_target) @ tgt_up) < .012)
                & (((skin - self.target_eye) @ tgt_fwd) > .015)
            )
            if np.any(near_tip):
                tip_skin_z = float(np.percentile((skin[near_tip] - nose_tip_target) @ tgt_fwd, 98))
                nose_tip_target = nose_tip_target + tgt_fwd * max(0.0, tip_skin_z - .0035)
        if "nasal_septal_cartilage" in self.meshes and nose_tip_target is not None:
            points = self.meshes["nasal_septal_cartilage"]
            landmark = _cap(points, np.array([0., 0., 1.]))
            fitted = self.cranial_points(landmark[None, :])[0]
            delta = nose_tip_target - fitted
            limit = .020 * self.scale
            delta *= min(1., limit / max(np.linalg.norm(delta), 1e-8))
            # Wide 48 mm falloff blends upper lateral & lower alar nasal cartilages together seamlessly
            self.landmarks.append((landmark, delta, .048))
            self.nasal_landmarks.append((landmark, delta, .048))

    def _cranium_base_loc(self, src_loc: np.ndarray) -> np.ndarray:
        x = src_loc[:, 0] * self.sx
        y = np.where(src_loc[:, 1] >= 0., src_loc[:, 1] * self.sy_upper, src_loc[:, 1] * self.sy_face)
        z = np.where(src_loc[:, 2] >= 0., src_loc[:, 2] * self.sz_front, src_loc[:, 2] * self.sz_back)
        return np.column_stack((x, y, z))

    def _jaw_base_loc(self, src_loc: np.ndarray) -> np.ndarray:
        x = src_loc[:, 0] * self.jx
        y_b = self._jaw_bite_y
        y = np.where(
            src_loc[:, 1] >= y_b,
            src_loc[:, 1] * self.jy_upper,
            y_b * self.jy_upper + (src_loc[:, 1] - y_b) * self.jy_lower,
        )
        z = src_loc[:, 2] * self.jz
        return np.column_stack((x, y, z))

    def cranial_points(self, points):
        src_loc = (points - self.source_eye) @ self.source_frame
        base = self._cranium_base_loc(src_loc)
        warped = base + self.cranium_cage.eval(base)
        return warped @ self.target_frame.T + self.target_eye

    def jaw_points(self, points):
        src_loc = (points - self.source_jaw) @ self.source_frame
        base = self._jaw_base_loc(src_loc)
        warped = base + self.mandible_cage.eval(base)
        return warped @ self.target_frame.T + self.target_jaw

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
        src_loc = (source - self.source_eye) @ self.source_frame
        upper = _smoothstep((src_loc[:, 1] - .022) / .035)
        posterior = _smoothstep((-.025 - src_loc[:, 2]) / .045)
        weight = np.maximum(upper, posterior) * _smoothstep((source[:, 1] - self.source_jaw[1] + .025) / .055)
        weight *= _smoothstep(np.linalg.norm(source - self.source_jaw, axis=1) / .045)
        return self.cranial_center + (transformed - self.cranial_center) * (1. + weight * (ratio - 1.))[:, None]

    def deform(self, name, points, kind):
        n = anatomical_name(name)
        cranial = self.conform_vault(points, self.cranial_points(points))
        jaw = self.jaw_points(points)
        neck = self.neck.deform(points) if self.neck is not None else cranial
        if kind == "bone":
            if n == "mandible" or (n.startswith("lower_") and any(k in n for k in ("tooth", "incisor", "canine", "premolar", "molar"))):
                return jaw.astype(np.float32)
            if n.startswith(("vertebra_c", "atlas__c1", "axis__c2", "hyoid", "clavicle", "scapula")) or "_rib" in n or "sternum" in n:
                return neck.astype(np.float32)
            if n.startswith("nasal_bone"):
                result = cranial.copy()
                for landmark, delta, radius in self.nasal_landmarks:
                    influence = _smoothstep(1. - np.linalg.norm(points - landmark, axis=1) / radius)
                    result += influence[:, None] * delta
                return result.astype(np.float32)
            return cranial.astype(np.float32)
        if kind == "cartilage" and any(k in n for k in ("nasal", "alar")):
            result = cranial.copy()
            for landmark, delta, radius in self.nasal_landmarks:
                influence = _smoothstep(1. - np.linalg.norm(points - landmark, axis=1) / radius)
                result += influence[:, None] * delta
            return result.astype(np.float32)
        jaw_weight = _smoothstep((self.source_eye[1] - .014 - points[:, 1]) / .069)
        jaw_weight *= _smoothstep((points[:, 2] - .012) / .048)
        neck_weight = _smoothstep((self.source_jaw[1] - .025 - points[:, 1]) / .090)
        result = cranial * (1. - jaw_weight[:, None]) + jaw * jaw_weight[:, None]
        result = result * (1. - neck_weight[:, None]) + neck * neck_weight[:, None]
        for landmark, delta, radius in self.landmarks:
            influence = _smoothstep(1. - np.linalg.norm(points - landmark, axis=1) / radius)
            result += influence[:, None] * delta
        return result.astype(np.float32)
