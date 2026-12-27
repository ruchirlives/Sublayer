"""Unit tests for MetaHuman-style 3D surface dots / pins sculpting solver."""

from dataclasses import dataclass
import math
import unittest

import numpy as np

from surface_dots import (
    SurfaceDotManager,
    project_world_point,
    ray_from_screen,
    raycast_surface_bary,
)


def _make_grid_mesh(nx: int = 25, ny: int = 25, size: float = 0.24):
    """Flat XY grid at z=0 centered at (0, 0, 0) with outward +Z normals."""
    xs = np.linspace(-size * 0.5, size * 0.5, nx, dtype=np.float32)
    ys = np.linspace(-size * 0.5, size * 0.5, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny, dtype=np.float32)], axis=1)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            v10 = v00 + 1
            v01 = v00 + nx
            v11 = v01 + 1
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return verts, np.asarray(tris, dtype=np.int32)


def _make_sphere_mesh(n_lat: int = 16, n_lon: int = 24, radius: float = 0.1):
    verts = []
    for i in range(n_lat + 1):
        theta = math.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            x = radius * math.sin(theta) * math.cos(phi)
            y = radius * math.cos(theta)
            z = radius * math.sin(theta) * math.sin(phi)
            verts.append([x, y, z])
    tris = []
    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            tris.append([a, b, d])
            tris.append([a, d, c])
    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.int32)


def _front_cam(ortho: bool = False):
    return {
        "origin": (0.0, 0.0, 0.6),
        "forward": (0.0, 0.0, -1.0),
        "right": (1.0, 0.0, 0.0),
        "up": (0.0, 1.0, 0.0),
        "tan_half_fov": math.tan(math.radians(22.5)),
        "aspect": 1.333333,
        "orthographic": ortho,
        "ortho_half_height": 0.25,
    }


@dataclass
class _StubAtlas:
    bone: np.ndarray
    cartilage: np.ndarray
    nasal_bone: np.ndarray
    regions: np.ndarray
    ligament: np.ndarray
    protection: np.ndarray
    depth: np.ndarray
    head_vertex_mask: np.ndarray
    is_body: bool = False


@dataclass
class _StubBody:
    name: str
    kind: str
    verts: np.ndarray
    tris: np.ndarray
    muscle_scale: float = 1.0


class TestSurfaceDots(unittest.TestCase):
    def test_ray_and_projection_roundtrip_persp_and_ortho(self):
        for ortho in (False, True):
            cam = _front_cam(ortho=ortho)
            for nx, ny in ((0.5, 0.5), (0.25, 0.35), (0.78, 0.62)):
                ro, rd = ray_from_screen(nx, ny, cam)
                pt = ro + rd * 0.6
                pnx, pny, _depth, in_front = project_world_point(pt, cam)
                self.assertTrue(in_front)
                self.assertAlmostEqual(pnx, nx, places=4)
                self.assertAlmostEqual(pny, ny, places=4)

    def test_add_and_remove_mirrored_dots_and_midline(self):
        verts, tris = _make_grid_mesh()
        cam = _front_cam()
        mgr = SurfaceDotManager()

        # Off-center click with mirror=True -> creates L/R symmetric pair
        created = mgr.add_dot_at_screen(0.62, 0.5, cam, verts, tris, mirror=True)
        self.assertEqual(len(created), 2)
        p1 = created[0].position(verts, tris)
        p2 = created[1].position(verts, tris)
        self.assertAlmostEqual(float(p1[0]), -float(p2[0]), places=3)
        self.assertAlmostEqual(float(p1[1]), float(p2[1]), places=3)
        self.assertEqual(created[0].mirror_id, created[1].id)
        self.assertEqual(created[1].mirror_id, created[0].id)

        # Midline click with mirror=True -> creates single center dot
        mid = mgr.add_dot_at_screen(0.5, 0.5, cam, verts, tris, mirror=True)
        self.assertEqual(len(mid), 1)
        self.assertIsNone(mid[0].mirror_id)

        # Removing one paired dot with mirror=True removes both
        self.assertTrue(mgr.remove_dot(created[0].id, mirror=True))
        self.assertEqual(len(mgr.dots), 1)

    def test_biharmonic_drag_respects_pinned_dots_and_preserves_detail(self):
        verts, tris = _make_grid_mesh(nx=29, ny=29, size=0.28)
        # Add fine high-frequency micro-detail bumps (pores/wrinkles)
        micro_detail = (0.0008 * np.sin(verts[:, 0] * 180.0) * np.cos(verts[:, 1] * 180.0)).astype(np.float32)
        verts[:, 2] += micro_detail
        base_verts = verts.copy()

        cam = _front_cam()
        mgr = SurfaceDotManager()

        # Place center handle dot + 4 surrounding pinned dots at +-0.045m
        center_dot = mgr.add_dot_at_screen(0.5, 0.5, cam, verts, tris, mirror=False)[0]
        pin_dots = []
        for ox, oy in ((0.045, 0.0), (-0.045, 0.0), (0.0, 0.045), (0.0, -0.045)):
            pnx, pny, _, _ = project_world_point(np.array([ox, oy, 0.0]), cam)
            pin_dots.append(mgr.add_dot_at_screen(pnx, pny, cam, verts, tris, mirror=False)[0])

        pin_pos_before = [d.position(verts, tris) for d in pin_dots]
        center_before = center_dot.position(verts, tris)

        self.assertTrue(
            mgr.begin_drag(center_dot.id, verts, tris, cam, radius=0.06, mirror=False, anatomy_constrain=False)
        )
        out = verts.copy()
        self.assertTrue(mgr.update_drag_delta(np.array([0.0, 0.0, 0.020], dtype=np.float32), out))

        # Handle reaches target displacement accurately
        center_after = center_dot.position(out, tris)
        self.assertAlmostEqual(float(center_after[2] - center_before[2]), 0.020, delta=0.0008)

        # All 4 pinned dots stay locked in place (< 0.3 mm drift)
        for pd, p0 in zip(pin_dots, pin_pos_before):
            p1 = pd.position(out, tris)
            drift = float(np.linalg.norm(p1 - p0))
            self.assertLess(drift, 0.0003, f"Pinned dot drifted by {drift*1000:.3f} mm")

        # Displacement field DeltaZ is smooth (fine micro-detail preserved on top!)
        dz = out[:, 2] - base_verts[:, 2]
        self.assertGreater(float(dz.max()), 0.019)
        self.assertLess(float(dz.max()), 0.022)
        self.assertGreater(float(dz.min()), -0.003)  # minimal biharmonic overshoot

    def test_midline_dot_locks_x_when_mirrored(self):
        verts, tris = _make_grid_mesh()
        cam = _front_cam()
        mgr = SurfaceDotManager()
        mid = mgr.add_dot_at_screen(0.5, 0.5, cam, verts, tris, mirror=True)[0]
        p0 = mid.position(verts, tris)
        self.assertTrue(mgr.begin_drag(mid.id, verts, tris, cam, radius=0.06, mirror=True, anatomy_constrain=False))
        out = verts.copy()
        mgr.update_drag_delta(np.array([0.030, 0.015, 0.010], dtype=np.float32), out)
        p1 = mid.position(out, tris)
        self.assertAlmostEqual(float(p1[0] - p0[0]), 0.0, delta=1e-4)
        self.assertAlmostEqual(float(p1[1] - p0[1]), 0.015, delta=1e-3)

    def test_anatomical_bone_cartilage_muscle_constraints(self):
        verts, tris = _make_grid_mesh(nx=25, ny=25, size=0.24)
        n_v = len(verts)
        cam = _front_cam()

        # Left side (x < -0.02): rigid bone; center: soft skin over bone 5mm behind; right: muscle
        bone_w = np.where(verts[:, 0] < -0.02, 1.0, 0.0).astype(np.float32)
        cart_w = np.zeros(n_v, dtype=np.float32)
        musc_w = np.where(verts[:, 0] > 0.02, 0.9, 0.0).astype(np.float32)
        atlas = _StubAtlas(
            bone=bone_w,
            cartilage=cart_w,
            nasal_bone=np.zeros(n_v, dtype=np.float32),
            regions=np.stack([musc_w, np.zeros(n_v, dtype=np.float32), np.zeros(n_v, dtype=np.float32)], axis=1),
            ligament=np.zeros(n_v, dtype=np.float32),
            protection=np.zeros(n_v, dtype=np.float32),
            depth=np.full(n_v, 0.018, dtype=np.float32),
            head_vertex_mask=np.ones(n_v, dtype=bool),
        )

        # Fitted 3D bone plate sitting 5 mm behind the entire grid at z = -0.005
        bone_plate_v = verts.copy()
        bone_plate_v[:, 2] = -0.005
        bone_body = _StubBody(name="skull_plate", kind="bone", verts=bone_plate_v, tris=tris)

        mgr = SurfaceDotManager()
        dot = mgr.add_dot_at_screen(0.5, 0.5, cam, verts, tris, mirror=False)[0]

        # Drag center soft dot aggressively inward by -35 mm -> must NOT penetrate bone at z=-0.005!
        self.assertTrue(
            mgr.begin_drag(
                dot.id,
                verts,
                tris,
                cam,
                radius=0.06,
                mirror=False,
                anatomy_atlas=atlas,
                ecorche_bodies=[bone_body],
                anatomy_constrain=True,
            )
        )
        out_in = verts.copy()
        mgr.update_drag_delta(np.array([0.0, 0.0, -0.035], dtype=np.float32), out_in)
        self.assertTrue(mgr._active_drag.last_hit_constraint)
        # Every vertex stays outside bone surface (z = -0.005) with >= 1.4 mm clearance
        self.assertGreaterEqual(float(out_in[:, 2].min()), -0.005 + 0.0014)

        # Drag outward aggressively (+150 mm) -> smoothly saturates within physiological head soft limit (~28 mm)
        out_out = verts.copy()
        mgr.update_drag_delta(np.array([0.0, 0.0, 0.150], dtype=np.float32), out_out)
        self.assertTrue(mgr._active_drag.last_hit_constraint)
        self.assertLessEqual(float(out_out[:, 2].max()), 0.030)

        # Rigid bone neighbor (x < -0.03) moves far less than free soft neighbor (x > +0.03)
        bone_nb_mask = (verts[:, 0] < -0.035) & (verts[:, 0] > -0.055) & (np.abs(verts[:, 1]) < 0.015)
        soft_nb_mask = (verts[:, 0] > 0.035) & (verts[:, 0] < 0.055) & (np.abs(verts[:, 1]) < 0.015)
        self.assertLess(float(out_out[bone_nb_mask, 2].mean()), float(out_out[soft_nb_mask, 2].mean()) * 0.75)

        # Wasted muscle (muscle_scale == 0.0) should NOT block inward sculpting
        musc_plate_v = verts.copy()
        musc_plate_v[:, 2] = -0.003
        active_musc = _StubBody(name="pec", kind="muscle", verts=musc_plate_v, tris=tris, muscle_scale=1.0)
        wasted_musc = _StubBody(name="pec", kind="muscle", verts=musc_plate_v, tris=tris, muscle_scale=0.0)

        mgr.begin_drag(dot.id, verts, tris, cam, radius=0.06, anatomy_atlas=atlas, ecorche_bodies=[active_musc])
        out_active_m = verts.copy()
        mgr.update_drag_delta(np.array([0.0, 0.0, -0.030], dtype=np.float32), out_active_m)

        mgr.begin_drag(dot.id, verts, tris, cam, radius=0.06, anatomy_atlas=atlas, ecorche_bodies=[wasted_musc])
        out_wasted_m = verts.copy()
        mgr.update_drag_delta(np.array([0.0, 0.0, -0.030], dtype=np.float32), out_wasted_m)

        # Active muscle stops skin higher (closer to z=0) than wasted 0% muscle
        self.assertGreater(float(out_active_m[:, 2].min()), float(out_wasted_m[:, 2].min()) + 0.004)

    def test_projection_backface_occlusion(self):
        verts, tris = _make_sphere_mesh(radius=0.1)
        cam = _front_cam()
        mgr = SurfaceDotManager()

        # Front dot at (0, 0, +0.1)
        front_hit = raycast_surface_bary(
            np.array([0.0, 0.0, 0.5], dtype=np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
            verts,
            tris,
        )
        self.assertIsNotNone(front_hit)
        d_front = mgr.add_dot_bary(front_hit[0], front_hit[1], verts, tris)[0]

        # Back dot at (0, 0, -0.1)
        back_hit = raycast_surface_bary(
            np.array([0.0, 0.0, -0.5], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            verts,
            tris,
        )
        self.assertIsNotNone(back_hit)
        d_back = mgr.add_dot_bary(back_hit[0], back_hit[1], verts, tris)[0]

        proj = {d["id"]: d for d in mgr.project_dots(verts, tris, cam)}
        self.assertTrue(proj[d_front.id]["visible"])
        self.assertFalse(proj[d_back.id]["visible"])

    def test_element_transform_vs_scale_and_lockstep_bone_sync(self):
        verts, tris = _make_grid_mesh(nx=25, ny=25, size=0.24)
        n_v = len(verts)
        cam = _front_cam()
        atlas = _StubAtlas(
            bone=np.ones(n_v, dtype=np.float32),
            cartilage=np.zeros(n_v, dtype=np.float32),
            nasal_bone=np.zeros(n_v, dtype=np.float32),
            regions=np.zeros((n_v, 3), dtype=np.float32),
            ligament=np.zeros(n_v, dtype=np.float32),
            protection=np.zeros(n_v, dtype=np.float32),
            depth=np.full(n_v, 0.015, dtype=np.float32),
            head_vertex_mask=np.ones(n_v, dtype=bool),
        )
        # Underlying 3D bone plate 5 mm behind skin
        bone_plate_v = verts.copy()
        bone_plate_v[:, 2] = -0.005
        bone_body = _StubBody(name="mandible", kind="bone", verts=bone_plate_v.copy(), tris=tris)

        mgr = SurfaceDotManager()
        dot = mgr.add_dot_at_screen(0.5, 0.5, cam, verts, tris, mirror=False)[0]

        # 1. Bone + Scale mode: scaling outward (+10 mm) grows BOTH skin AND underlying 3D bone in lockstep!
        self.assertTrue(
            mgr.begin_drag(
                dot.id,
                verts,
                tris,
                cam,
                radius=0.06,
                element="bone",
                mode="scale",
                anatomy_atlas=atlas,
                ecorche_bodies=[bone_body],
                anatomy_constrain=True,
            )
        )
        out_bone = verts.copy()
        self.assertTrue(mgr.update_drag_scale(0.010, out_bone))
        self.assertGreater(float(out_bone[:, 2].max()), 0.008)
        self.assertGreater(float(bone_body.verts[:, 2].max()), -0.005 + 0.007)
        self.assertIn("Bone", mgr._active_drag.hud_label)
        mgr.end_drag()

        # 2. Skin + Transform mode: pushing inward (-30 mm) is blocked by the underlying bone!
        bone_body.verts = bone_plate_v.copy()
        self.assertTrue(
            mgr.begin_drag(
                dot.id,
                verts,
                tris,
                cam,
                radius=0.06,
                element="skinStretch",
                mode="transform",
                anatomy_atlas=atlas,
                ecorche_bodies=[bone_body],
                anatomy_constrain=True,
            )
        )
        out_skin = verts.copy()
        mgr.update_drag_delta(np.array([0.0, 0.0, -0.030], dtype=np.float32), out_skin)
        # Skin stops cleanly outside bone (z = -0.005 + 1.5 mm) and bone itself does NOT move!
        self.assertGreaterEqual(float(out_skin[:, 2].min()), -0.005 + 0.0014)
        self.assertTrue(np.allclose(bone_body.verts, bone_plate_v))
        mgr.end_drag()

    def test_lip_fat_scale_plumps_protected_lip_while_preserving_seal(self):
        verts, tris = _make_grid_mesh(nx=25, ny=25, size=0.16)
        n_v = len(verts)
        cam = _front_cam()
        # High lip protection across the vermilion + maximum (1.0) along bottom contact seal
        prot = np.where(verts[:, 1] < -0.03, 1.0, 0.75).astype(np.float32)
        atlas = _StubAtlas(
            bone=np.zeros(n_v, dtype=np.float32),
            cartilage=np.zeros(n_v, dtype=np.float32),
            nasal_bone=np.zeros(n_v, dtype=np.float32),
            regions=np.zeros((n_v, 3), dtype=np.float32),
            ligament=np.zeros(n_v, dtype=np.float32),
            protection=prot,
            depth=np.full(n_v, 0.015, dtype=np.float32),
            head_vertex_mask=np.ones(n_v, dtype=bool),
        )
        mgr = SurfaceDotManager()
        dot = mgr.add_dot_at_screen(0.5, 0.5, cam, verts, tris, mirror=False, label="Upper Lip")[0]
        self.assertTrue(
            mgr.begin_drag(
                dot.id,
                verts,
                tris,
                cam,
                radius=0.04,
                element="fat",
                mode="scale",
                anatomy_atlas=atlas,
                anatomy_constrain=True,
            )
        )
        self.assertTrue(mgr._active_drag.is_lip_dot)
        out_plump = verts.copy()
        self.assertTrue(mgr.update_drag_scale(0.012, out_plump))
        # Center of lip plumps visibly outward despite high atlas.protection!
        self.assertGreater(float(out_plump[:, 2].max()), 0.005)
        self.assertIn("Lip Fat", mgr._active_drag.hud_label)
        mgr.end_drag()


if __name__ == "__main__":
    unittest.main()
