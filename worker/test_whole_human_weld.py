"""Unit tests for virtual whole-human neck welding and shear-free eye/mouth HeadAnatomyFit."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from anatomy_brush import FaceAtlas
from anatomy_head_fit import HeadAnatomyFit
from whole_human_weld import (
    build_welded_mesh_map,
    build_whole_human_atlas,
    find_open_boundary_vertices,
)


def _make_cylinder_mesh(y0: float, y1: float, n_ring: int = 12, radius: float = 0.06):
    angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    xs = radius * np.cos(angles)
    zs = radius * np.sin(angles)
    ring0 = np.column_stack((xs, np.full(n_ring, y0), zs))
    ring1 = np.column_stack((xs, np.full(n_ring, y1), zs))
    verts = np.vstack((ring0, ring1)).astype(np.float32)
    tris = []
    for i in range(n_ring):
        j = (i + 1) % n_ring
        tris.append((i, j, n_ring + j))
        tris.append((i, n_ring + j, n_ring + i))
    return verts, np.asarray(tris, dtype=np.int32)


def _dummy_atlas(verts: np.ndarray, tris: np.ndarray, *, is_body: bool, n_comp: int = 3):
    n = len(verts)
    normals = np.column_stack((verts[:, 0], np.zeros(n), verts[:, 2])).astype(np.float32)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
    return FaceAtlas(
        rest=verts.copy(),
        normals=normals,
        regions=np.full((n, 3), 0.5, dtype=np.float32),
        compartments=np.full((n, n_comp), 1.0 / n_comp, dtype=np.float32),
        axes=np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (n_comp, 1)),
        depth=np.full(n, 0.015, dtype=np.float32),
        protection=np.zeros(n, dtype=np.float32),
        cartilage=np.zeros(n, dtype=np.float32),
        ligament=np.zeros(n, dtype=np.float32),
        is_body=is_body,
        triangles=tris,
        fat_pads=np.full((n, n_comp), 0.5, dtype=np.float32) if is_body else None,
        fat_pad_names=[f"pad_{i}" for i in range(n_comp)] if is_body else None,
        joint_frames={"neck_01": np.eye(4, dtype=np.float64)},
    )


class WholeHumanWeldTests(unittest.TestCase):
    def test_welds_coincident_neck_seam_and_roundtrips_split(self):
        bv, bt = _make_cylinder_mesh(0.0, 1.40, n_ring=16)
        hv, ht = _make_cylinder_mesh(1.40, 1.70, n_ring=16)

        b_bnd = find_open_boundary_vertices(bt, len(bv))
        self.assertEqual(len(b_bnd), 32)

        weld = build_welded_mesh_map(bv, bt, hv, ht, tol=1e-3, min_seam_verts=8)
        self.assertIsNotNone(weld)
        self.assertEqual(weld.n_seam, 16)
        self.assertEqual(weld.n_welded, len(bv) + len(hv) - 16)

        # Deform welded mesh smoothly and verify zero seam gap after split
        deformed = weld.welded_rest.copy()
        deformed[:, 0] *= 1.25
        deformed[:, 2] += 0.02
        b_out, h_out = weld.split(deformed)
        self.assertEqual(b_out.shape, bv.shape)
        self.assertEqual(h_out.shape, hv.shape)
        seam_gap = np.linalg.norm(b_out[weld.seam_body_idx] - h_out[weld.seam_head_idx], axis=1)
        self.assertLess(float(seam_gap.max()), 1e-6)

    def test_build_whole_human_atlas_merges_compartments_and_masks(self):
        bv, bt = _make_cylinder_mesh(0.0, 1.40, n_ring=12)
        hv, ht = _make_cylinder_mesh(1.40, 1.70, n_ring=12)
        weld = build_welded_mesh_map(bv, bt, hv, ht, tol=1e-3, min_seam_verts=8)
        b_atlas = _dummy_atlas(bv, bt, is_body=True, n_comp=4)
        h_atlas = _dummy_atlas(hv, ht, is_body=False, n_comp=2)
        merged = build_whole_human_atlas(weld, b_atlas, h_atlas)

        self.assertTrue(merged.is_body)
        self.assertIs(merged.head_sub_atlas, h_atlas)
        self.assertIs(merged.weld_map, weld)
        self.assertEqual(len(merged.rest), weld.n_welded)
        self.assertEqual(len(merged.head_vertex_mask), weld.n_welded)
        self.assertTrue(bool(np.any(merged.head_vertex_mask)))
        self.assertTrue(bool(np.any(~merged.head_vertex_mask)))
        # 4 body + 2 head muscle compartments; 4 body + 4 facial/neck fat pads
        self.assertEqual(merged.compartments.shape, (weld.n_welded, 6))
        self.assertEqual(merged.fat_pads.shape, (weld.n_welded, 8))


class HeadAnatomyFitTests(unittest.TestCase):
    def _synthetic_source_meshes(self):
        def _box(x0, x1, y0, y1, z0, z1):
            xs, ys, zs = np.meshgrid(
                np.linspace(x0, x1, 4), np.linspace(y0, y1, 4), np.linspace(z0, z1, 4)
            )
            return np.column_stack((xs.ravel(), ys.ravel(), zs.ravel())).astype(np.float32)

        meshes = []
        # Orbital rectus muscles centered at (+/-0.030, 1.590, 0.0685)
        for side, sx in (("l", 0.030), ("r", -0.030)):
            for d, dy, dx in (("superior", 0.010, 0.0), ("inferior", -0.010, 0.0), ("medial", 0.0, -0.010 * np.sign(sx)), ("lateral", 0.0, 0.010 * np.sign(sx))):
                meshes.append((
                    f"{d}_rectus_muscle_{side}",
                    _box(sx + dx - 0.002, sx + dx + 0.002, 1.590 + dy - 0.002, 1.590 + dy + 0.002, 0.045, 0.072),
                    np.zeros((0, 3), dtype=np.int32),
                ))
        # Cranium vault & orbital rim
        meshes.append(("frontal_bone", _box(-0.060, 0.060, 1.608, 1.700, 0.020, 0.088), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("parietal_bone_l", _box(0.0, 0.072, 1.590, 1.700, -0.070, 0.030), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("parietal_bone_r", _box(-0.072, 0.0, 1.590, 1.700, -0.070, 0.030), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("occipital_bone", _box(-0.055, 0.055, 1.540, 1.660, -0.090, -0.030), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("maxilla_l", _box(0.0, 0.045, 1.538, 1.574, 0.040, 0.092), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("maxilla_r", _box(-0.045, 0.0, 1.538, 1.574, 0.040, 0.092), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("upper_medial_incisor_l", _box(0.001, 0.009, 1.526, 1.550, 0.082, 0.093), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("lower_medial_incisor_l", _box(0.001, 0.008, 1.503, 1.527, 0.078, 0.089), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("mandible", _box(-0.050, 0.050, 1.496, 1.570, 0.005, 0.084), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("nasal_bone_l", _box(0.0, 0.008, 1.574, 1.604, 0.080, 0.098), np.zeros((0, 3), dtype=np.int32)))
        meshes.append(("nasal_septal_cartilage", _box(-0.002, 0.002, 1.550, 1.585, 0.075, 0.114), np.zeros((0, 3), dtype=np.int32)))
        return meshes

    def _frame(self, xyz):
        m = np.eye(4, dtype=np.float64)
        m[3, :3] = xyz
        return m

    def test_scales_midface_and_mandible_to_match_eyes_and_mouth_without_shear(self):
        raw = self._synthetic_source_meshes()
        # Target head with a 20% taller midface (eye->mouth) than upper cranium (eye->crown),
        # plus MetaHuman-style low facial_c_jaw pivot (must NOT induce skull shear).
        joints = {
            "facial_l_eye": self._frame([0.032, 1.600, 0.095]),
            "facial_r_eye": self._frame([-0.032, 1.600, 0.095]),
            "facial_l_ear": self._frame([0.072, 1.574, 0.008]),
            "facial_r_ear": self._frame([-0.072, 1.574, 0.008]),
            "facial_c_teethupper": self._frame([0.0, 1.531, 0.090]),
            "facial_c_teethlower": self._frame([0.0, 1.511, 0.089]),
            "facial_c_jaw": self._frame([0.0, 1.545, 0.036]),
            "facial_c_chin": self._frame([0.0, 1.486, 0.105]),
            "facial_c_chin2": self._frame([0.0, 1.482, 0.120]),
            "facial_c_chin3": self._frame([0.0, 1.472, 0.115]),
            "facial_l_jawline": self._frame([0.056, 1.505, 0.068]),
            "facial_r_jawline": self._frame([-0.056, 1.505, 0.068]),
            "head": self._frame([0.0, 1.535, 0.008]),
            "neck_02": self._frame([0.0, 1.480, -0.005]),
        }
        # Ellipsoidal head skin centered around eye/skull
        u = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        v = np.linspace(-np.pi / 2, np.pi / 2, 16)
        uu, vv = np.meshgrid(u, v)
        sx = 0.080 * np.cos(vv) * np.cos(uu)
        sy = 1.595 + 0.115 * np.sin(vv)
        sz = 0.010 + 0.105 * np.cos(vv) * np.sin(uu)
        skin = np.column_stack((sx.ravel(), sy.ravel(), sz.ravel())).astype(np.float32)
        nrms = skin - np.array([0.0, 1.595, 0.010], dtype=np.float32)
        nrms /= np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-6)
        atlas = SimpleNamespace(rest=skin, normals=nrms, triangles=None, joint_frames=joints)

        fit = HeadAnatomyFit(raw, atlas)
        # Eye center aligns exactly
        eye_fitted = fit.cranial_points(fit.source_eye[None, :])[0]
        self.assertLess(float(np.linalg.norm(eye_fitted - fit.target_eye)), 1e-5)
        # Midface vertical scale is distinctly taller than upper cranium scale
        self.assertGreater(fit.sy_face, fit.sy_upper * 1.08)
        # Fitted upper & lower incisors meet cleanly at the target mouth plane (1.521 m)
        up_pts = dict((n, pts) for n, pts, _ in raw)["upper_medial_incisor_l"]
        lo_pts = dict((n, pts) for n, pts, _ in raw)["lower_medial_incisor_l"]
        up_dst = fit.deform("upper_medial_incisor_l", up_pts, "bone")
        lo_dst = fit.deform("lower_medial_incisor_l", lo_pts, "bone")
        target_bite_y = 0.5 * (1.531 + 1.511)
        self.assertAlmostEqual(float(up_dst[:, 1].min()), target_bite_y, delta=0.004)
        self.assertAlmostEqual(float(lo_dst[:, 1].max()), target_bite_y, delta=0.004)
        # No severe open-mouth gap or underbite
        self.assertLess(abs(float(up_dst[:, 1].min() - lo_dst[:, 1].max())), 0.004)
        self.assertLessEqual(float(lo_dst[:, 2].max()), float(up_dst[:, 2].max()) + 0.002)
        # Low facial_c_jaw pivot must NOT shear the cranium matrix (off-diagonal ratio tiny)
        m = fit.target_frame.T @ fit.cranium @ fit.source_frame
        off_diag = m - np.diag(np.diag(m))
        self.assertLess(float(np.max(np.abs(off_diag))), 1e-5)

    def test_fit_clavicle_anchors_sternal_end_to_manubrium(self):
        from anatomy_fit import TorsoEnvelope

        env = TorsoEnvelope.__new__(TorsoEnvelope)
        env.fit = SimpleNamespace(
            source={"upperarm_l": np.array([0.18, 1.35, -0.02], dtype=np.float64)},
            target={"upperarm_l": np.array([0.19, 1.35, -0.02], dtype=np.float64)},
            target_up=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            scale=1.0,
        )
        # Simulated torso envelope shifts anterior chest forward by +8 cm in Z
        env.deform = lambda pts: (np.asarray(pts, dtype=np.float64) + np.array([0.0, 0.0, 0.08])).astype(np.float32)

        xs = np.linspace(0.02, 0.17, 20)
        zs = np.linspace(0.01, -0.02, 20)
        clav = np.column_stack((xs, np.full_like(xs, 1.37), zs)).astype(np.float32)
        fitted = env.fit_clavicle("clavicle_l", clav)
        # Sternal end must track anterior manubrium (+8 cm forward in Z), not posterior spine pivot
        self.assertGreater(float(fitted[:3, 2].mean()), 0.07)
        # Acromial end stays aligned near the lateral shoulder joint
        self.assertGreater(float(fitted[-3:, 0].mean()), 0.16)

    def test_phase_a_hypertrophy_responsiveness_and_sibling_groups(self):
        from anatomy_relax import _hypertrophy_responsiveness, _muscle_sibling_group

        # Prime movers > secondary > deep stabilizers > mimetic facial on global apply
        self.assertEqual(_hypertrophy_responsiveness("pectoralis_major_muscle_l", global_apply=True), 1.0)
        self.assertEqual(_hypertrophy_responsiveness("gluteus_maximus_muscle_l", global_apply=True), 1.0)
        self.assertLess(
            _hypertrophy_responsiveness("flexor_digitorum_profundus_l", global_apply=True),
            _hypertrophy_responsiveness("sternocleidomastoid_muscle_l", global_apply=True),
        )
        self.assertLess(
            _hypertrophy_responsiveness("gluteus_minimus_muscle_l", global_apply=True),
            _hypertrophy_responsiveness("gluteus_maximus_muscle_l", global_apply=True),
        )
        # Mimetic facial muscles do not bloat on body-wide Apply All, but remain brushable locally
        self.assertEqual(_hypertrophy_responsiveness("orbicularis_oculi_l", global_apply=True), 0.0)
        self.assertGreater(_hypertrophy_responsiveness("orbicularis_oculi_l", global_apply=False), 0.2)
        self.assertEqual(_hypertrophy_responsiveness("masseteric_fascia_l", global_apply=False), 0.0)
        # Deep cervical spine stabilizers must not match thoracic prime-mover substrings ("spinalis")
        self.assertAlmostEqual(_hypertrophy_responsiveness("semispinalis_colli_muscle_l", global_apply=True), 0.22)
        self.assertAlmostEqual(_hypertrophy_responsiveness("spinalis_capitis_muscle_l", global_apply=True), 0.22)
        self.assertAlmostEqual(_hypertrophy_responsiveness("sternocleidomastoid_muscle_l", global_apply=True), 0.40)
        # Split multi-part muscles resolve to shared sibling groups
        self.assertEqual(
            _muscle_sibling_group("ascending_part_of_trapezius_muscle_l_001"),
            _muscle_sibling_group("transverse_part_of_trapezius_muscle_l_001"),
        )
        self.assertNotEqual(
            _muscle_sibling_group("ascending_part_of_trapezius_muscle_l_001"),
            _muscle_sibling_group("ascending_part_of_trapezius_muscle_r_001"),
        )


if __name__ == "__main__":
    unittest.main()
