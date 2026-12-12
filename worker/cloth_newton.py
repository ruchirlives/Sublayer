"""NVIDIA Newton (SolverVBD) GPU cloth simulation & interactive brush backend for Cache Sculptor.

Wraps `newton.ModelBuilder.add_cloth_mesh` + `newton.solvers.SolverVBD` (parallel
graph-colored Gauss-Seidel Vertex Block Descent with triangle FEM elasticity,
dihedral bending, and built-in vertex-triangle & edge-edge self-contact) so both:
- Full-garment cloth simulation (batch & interactive frame-by-frame Sim), and
- Interactive viewport cloth brushes (`Cloth Drag`, `Cloth Relax`, `Cloth Push`)
run 100% resident on GPU while reusing Sublayer's animated `wp.Mesh` BVH body
colliders, collider-bound vertex pinning, and coarse cloth proxy reconstruction.
"""

from __future__ import annotations

import os
import sys

import numpy as np

import cloth_kernels as ck

_NEWTON = None
_NEWTON_CHECKED = False
_NEWTON_KERNELS_BUILT = False

newton_sync_mask_kernel = None
newton_apply_pin_targets_kernel = None
newton_apply_wind_kernel = None
newton_apply_brush_kernel = None
newton_damp_clamp_vel_kernel = None
newton_update_vel_after_collider_kernel = None
newton_strain_limit_edge_kernel = None
newton_apply_mouse_pull_kernel = None
newton_detect_body_contacts_kernel = None
newton_clamp_point_outside_collider_kernel = None


def get_newton():
    """Lazily import NVIDIA Newton and initialize Warp, returning `(newton, wp, dev)` or `(None, None, None)`."""
    global _NEWTON, _NEWTON_CHECKED
    wp, dev = ck.get_warp()
    if wp is None or dev is None:
        return None, None, None
    if _NEWTON_CHECKED:
        return (_NEWTON, wp, dev) if _NEWTON is not None else (None, None, None)
    _NEWTON_CHECKED = True
    for pkg_dir in (
        os.environ.get("ORCHFLOW_PACKAGES_DIR"),
        r"I:\AI\Sublayer\packages\py312",
    ):
        if pkg_dir and os.path.isdir(pkg_dir) and pkg_dir not in sys.path:
            sys.path.append(pkg_dir)
    try:
        import newton

        _build_newton_kernels(wp)
        _NEWTON = newton
        return _NEWTON, wp, dev
    except Exception:
        _NEWTON = None
        return None, None, None


def _build_newton_kernels(wp):
    global _NEWTON_KERNELS_BUILT
    global newton_sync_mask_kernel
    global newton_apply_pin_targets_kernel
    global newton_apply_wind_kernel
    global newton_apply_brush_kernel
    global newton_damp_clamp_vel_kernel
    global newton_update_vel_after_collider_kernel
    global newton_strain_limit_edge_kernel
    global newton_apply_mouse_pull_kernel
    global newton_detect_body_contacts_kernel
    global newton_clamp_point_outside_collider_kernel

    if _NEWTON_KERNELS_BUILT:
        return
    _NEWTON_KERNELS_BUILT = True

    @wp.kernel
    def _sync_mask(
        sublayer_inv_mass: wp.array(dtype=float),
        orig_mass: wp.array(dtype=float),
        orig_inv_mass: wp.array(dtype=float),
        out_mass: wp.array(dtype=float),
        out_inv_mass: wp.array(dtype=float),
        out_flags: wp.array(dtype=wp.int32),
        active_flag: wp.int32,
    ):
        i = wp.tid()
        im = sublayer_inv_mass[i]
        if im <= 1.0e-5 or orig_inv_mass[i] <= 0.0:
            out_mass[i] = 0.0
            out_inv_mass[i] = 0.0
            out_flags[i] = wp.int32(0)
        else:
            # Scale mass inversely with Sublayer's partial mobility weight [0..1]
            # so partially-masked vertices feel heavier and resist motion smoothly.
            w = wp.clamp(im, 0.05, 1.0)
            out_mass[i] = orig_mass[i] / w
            out_inv_mass[i] = orig_inv_mass[i] * w
            out_flags[i] = active_flag

    @wp.kernel
    def _apply_pin_targets(
        pos: wp.array(dtype=wp.vec3),
        vel: wp.array(dtype=wp.vec3),
        pin_w: wp.array(dtype=float),
        pin_target: wp.array(dtype=wp.vec3),
        inv_dt: float,
    ):
        i = wp.tid()
        pw = pin_w[i]
        if pw >= 0.999:
            target = pin_target[i]
            vel[i] = (target - pos[i]) * inv_dt
            pos[i] = target
        elif pw > 1.0e-4:
            target = pin_target[i]
            blend = wp.clamp(pw * 0.55, 0.0, 0.92)
            new_p = pos[i] + (target - pos[i]) * blend
            vel[i] = vel[i] * (1.0 - blend)
            pos[i] = new_p

    @wp.kernel
    def _apply_wind(
        vel: wp.array(dtype=wp.vec3),
        normals: wp.array(dtype=wp.vec3),
        mass: wp.array(dtype=float),
        flags: wp.array(dtype=wp.int32),
        wind_vec: wp.vec3,
        air_drag: float,
        out_f: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        if flags[i] == 0 or mass[i] <= 0.0:
            out_f[i] = wp.vec3(0.0, 0.0, 0.0)
            return
        v_rel = wind_vec - vel[i]
        n = normals[i]
        vn = wp.dot(v_rel, n)
        # Aerodynamic pressure normal to cloth + mild tangential drag
        f_aero = (n * vn * 0.85 + v_rel * 0.15) * (air_drag * mass[i] * 8.0)
        out_f[i] = f_aero

    @wp.kernel
    def _apply_brush(
        pos: wp.array(dtype=wp.vec3),
        vel: wp.array(dtype=wp.vec3),
        out_f: wp.array(dtype=wp.vec3),
        stroke_start: wp.array(dtype=wp.vec3),
        normals: wp.array(dtype=wp.vec3),
        inv_mass: wp.array(dtype=float),
        brush_w: wp.array(dtype=float),
        total_delta: wp.vec3,
        sub_inflate: float,
        drag_spring: float,
        dt: float,
        damping: float,
        mode: int,
    ):
        i = wp.tid()
        out_f[i] = wp.vec3(0.0, 0.0, 0.0)
        im = inv_mass[i]
        if im <= 0.0:
            vel[i] = wp.vec3(0.0, 0.0, 0.0)
            return
        bw = brush_w[i]
        p = pos[i]
        v = vel[i]
        if mode == 0:
            # Cloth Drag: pull vertices toward stroke_start + total_delta; VBD resolves stretch & folds
            v = v * 0.25
            if bw > 0.0:
                target = stroke_start[i] + total_delta
                pull = wp.clamp(bw * drag_spring, 0.0, 0.65)
                p = p + (target - p) * pull
            pos[i] = p
            vel[i] = v
        elif mode == 1:
            # Cloth Relax: let Newton VBD + gravity settle wrinkles cleanly
            vel[i] = v * wp.clamp(1.0 - damping, 0.0, 1.0)
        else:
            # Cloth Push / Inflate along live vertex normal
            v = v * 0.25
            if bw > 0.0:
                p = p + normals[i] * (sub_inflate * bw)
            pos[i] = p
            vel[i] = v

    @wp.kernel
    def _damp_clamp_vel(
        vel: wp.array(dtype=wp.vec3),
        flags: wp.array(dtype=wp.int32),
        damping: float,
        max_speed: float,
    ):
        i = wp.tid()
        if flags[i] == 0:
            vel[i] = wp.vec3(0.0, 0.0, 0.0)
            return
        v = vel[i] * wp.clamp(1.0 - damping, 0.0, 1.0)
        spd = wp.length(v)
        if spd > max_speed and max_speed > 1.0e-6:
            v = v * (max_speed / spd)
        vel[i] = v

    @wp.kernel
    def _update_vel_after_collider(
        pos: wp.array(dtype=wp.vec3),
        pos_before_col: wp.array(dtype=wp.vec3),
        vel: wp.array(dtype=wp.vec3),
        flags: wp.array(dtype=wp.int32),
        inv_dt: float,
        friction: float,
        max_speed: float,
    ):
        i = wp.tid()
        if flags[i] == 0:
            vel[i] = wp.vec3(0.0, 0.0, 0.0)
            return
        dp = pos[i] - pos_before_col[i]
        dlen = wp.length(dp)
        if dlen > 1.0e-6:
            # Vertex was pushed out by collider: remove inward velocity and apply tangential friction
            n = dp / dlen
            v = vel[i]
            vn = wp.dot(v, n)
            if vn < 0.0:
                v = v - n * vn
            v_tan = v - n * wp.dot(v, n)
            v = (v - v_tan * wp.clamp(friction, 0.0, 0.95)) + dp * (inv_dt * 0.15)
            spd = wp.length(v)
            if spd > max_speed and max_speed > 1.0e-6:
                v = v * (max_speed / spd)
            vel[i] = v

    @wp.kernel
    def _strain_limit_edge(
        pos: wp.array(dtype=wp.vec3),
        inv_mass: wp.array(dtype=float),
        edge_v0: wp.array(dtype=int),
        edge_v1: wp.array(dtype=int),
        edge_rest: wp.array(dtype=float),
        corr_sum: wp.array(dtype=wp.vec3),
        corr_count: wp.array(dtype=int),
        max_strain: float,
        stiffness: float,
    ):
        eid = wp.tid()
        i0 = edge_v0[eid]
        i1 = edge_v1[eid]
        w0 = inv_mass[i0]
        w1 = inv_mass[i1]
        w_sum = w0 + w1
        if w_sum <= 1.0e-8:
            return
        p0 = pos[i0]
        p1 = pos[i1]
        diff = p1 - p0
        dist = wp.length(diff)
        max_len = edge_rest[eid] * (1.0 + max_strain)
        if dist <= max_len or dist <= 1.0e-8:
            return
        err = (dist - max_len) * stiffness
        n = diff / dist
        scale = err / w_sum
        if w0 > 0.0:
            wp.atomic_add(corr_sum, i0, n * (scale * w0))
            wp.atomic_add(corr_count, i0, 1)
        if w1 > 0.0:
            wp.atomic_add(corr_sum, i1, -n * (scale * w1))
            wp.atomic_add(corr_count, i1, 1)

    @wp.kernel
    def _apply_mouse_pull(
        pos: wp.array(dtype=wp.vec3),
        vel: wp.array(dtype=wp.vec3),
        flags: wp.array(dtype=wp.int32),
        pull_w: wp.array(dtype=float),
        pull_offset: wp.array(dtype=wp.vec3),
        target_world: wp.vec3,
        pull_strength: float,
        inv_dt: float,
    ):
        i = wp.tid()
        w = pull_w[i]
        if w <= 1.0e-5 or flags[i] == 0:
            return
        goal = target_world + pull_offset[i]
        p = pos[i]
        blend = wp.clamp(w * pull_strength, 0.0, 0.85)
        new_p = p + (goal - p) * blend
        vel[i] = vel[i] * (1.0 - blend * 0.8) + (new_p - p) * (inv_dt * 0.12)
        pos[i] = new_p

    @wp.kernel
    def _detect_body_contacts(
        pos: wp.array(dtype=wp.vec3),
        flags: wp.array(dtype=wp.int32),
        col_mesh_id: wp.uint64,
        detect_dist: float,
        contact_max: int,
        out_count: wp.array(dtype=wp.int32),
        out_particle: wp.array(dtype=wp.int32),
        out_shape: wp.array(dtype=wp.int32),
        out_body_pos: wp.array(dtype=wp.vec3),
        out_body_vel: wp.array(dtype=wp.vec3),
        out_normal: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        if flags[i] == 0:
            return
        p = pos[i]
        # Use angle-weighted face-normal sign (NOT winding number) so open/non-watertight
        # character body meshes (e.g. MetaHuman with open neck/eyes/mouth) never invert sign.
        q = wp.mesh_query_point_sign_normal(col_mesh_id, p, detect_dist)
        if not q.result:
            return
        cp = wp.mesh_eval_position(col_mesh_id, q.face, q.u, q.v)
        fn = wp.mesh_eval_face_normal(col_mesh_id, q.face)
        diff = p - cp
        dlen = wp.length(diff)
        # An open avatar can report an inside sign far from the actual contact.
        if dlen >= detect_dist:
            return
        if q.sign < 0.0:
            n = fn if wp.length(fn) > 1.0e-6 else (-diff / wp.max(dlen, 1.0e-6))
        else:
            n = (diff / dlen) if dlen > 1.0e-6 else fn
        nlen = wp.length(n)
        if nlen <= 1.0e-6:
            return
        n = n / nlen
        cid = wp.atomic_add(out_count, 0, 1)
        if cid < contact_max:
            out_particle[cid] = wp.int32(i)
            out_shape[cid] = wp.int32(0)
            out_body_pos[cid] = cp
            out_body_vel[cid] = wp.vec3(0.0, 0.0, 0.0)
            out_normal[cid] = n

    @wp.kernel
    def _clamp_point_outside_collider(
        pt: wp.array(dtype=wp.vec3),
        col_mesh_id: wp.uint64,
        min_clearance: float,
        max_query_dist: float,
    ):
        p = pt[0]
        q = wp.mesh_query_point_sign_normal(col_mesh_id, p, max_query_dist)
        if not q.result:
            return
        cp = wp.mesh_eval_position(col_mesh_id, q.face, q.u, q.v)
        fn = wp.mesh_eval_face_normal(col_mesh_id, q.face)
        diff = p - cp
        dlen = wp.length(diff)
        signed_d = q.sign * dlen
        if signed_d >= min_clearance:
            return
        n = fn if (q.sign < 0.0 or dlen <= 1.0e-6) else (diff / dlen)
        nlen = wp.length(n)
        if nlen > 1.0e-6:
            n = n / nlen
            pt[0] = cp + n * min_clearance

    newton_sync_mask_kernel = _sync_mask
    newton_apply_pin_targets_kernel = _apply_pin_targets
    newton_apply_wind_kernel = _apply_wind
    newton_apply_brush_kernel = _apply_brush
    newton_damp_clamp_vel_kernel = _damp_clamp_vel
    newton_update_vel_after_collider_kernel = _update_vel_after_collider
    newton_strain_limit_edge_kernel = _strain_limit_edge
    newton_apply_mouse_pull_kernel = _apply_mouse_pull
    newton_detect_body_contacts_kernel = _detect_body_contacts
    newton_clamp_point_outside_collider_kernel = _clamp_point_outside_collider


def _sanitize_cloth_triangles(verts_world: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Filter out degenerate or zero-area triangles so Newton's mesh builder stays well-conditioned."""
    t2d = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    if t2d.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32)
    n_verts = int(verts_world.shape[0])
    valid = (
        (t2d[:, 0] >= 0)
        & (t2d[:, 1] >= 0)
        & (t2d[:, 2] >= 0)
        & (t2d[:, 0] < n_verts)
        & (t2d[:, 1] < n_verts)
        & (t2d[:, 2] < n_verts)
        & (t2d[:, 0] != t2d[:, 1])
        & (t2d[:, 1] != t2d[:, 2])
        & (t2d[:, 2] != t2d[:, 0])
    )
    t2d = t2d[valid]
    if t2d.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32)
    v0 = verts_world[t2d[:, 0]]
    v1 = verts_world[t2d[:, 1]]
    v2 = verts_world[t2d[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    med_area = float(np.median(areas)) if areas.size > 0 else 0.0
    eps_area = max(1.0e-12, med_area * 1.0e-6)
    t2d = t2d[areas > eps_area]
    return np.ascontiguousarray(t2d.reshape(-1), dtype=np.int32)


def map_cloth_params_to_newton(
    stretch_stiff: float,
    bend_stiff: float,
    damping: float,
    air_drag: float,
    unit_scale: float,
) -> dict:
    """Map Sublayer's artist-friendly [0..1] cloth parameters into Newton VBD physical constants."""
    s = max(0.0, min(1.0, float(stretch_stiff)))
    b = max(0.0, min(1.0, float(bend_stiff)))
    d = max(0.0, min(0.95, float(damping)))
    ad = max(0.0, min(5.0, float(air_drag)))
    us = max(1.0e-4, float(unit_scale))

    # Keep particle masses invariant when stage units are cm (unit_scale=100) vs meters (1.0)
    # Using light areal density (0.05 kg/m^2) improves VBD Gauss-Seidel conditioning & convergence.
    density = 0.05 / (us * us)
    # Exponential stiffness curves: responsive across [0..1] with stiff woven cloth near 0.95-1.0
    tri_ke = (100.0 * (10.0 ** (3.0 * s))) if s > 1.0e-4 else 10.0
    tri_ka = tri_ke
    tri_kd = 1.0e-4 + d * 4.0e-3
    edge_ke = (1.0e-4 * (10.0 ** (3.0 * b))) if b > 1.0e-4 else 0.0
    edge_kd = 1.0e-4 + d * 2.0e-3
    tri_drag = ad * 0.08
    tri_lift = ad * 0.02

    return {
        "density": float(density),
        "tri_ke": float(tri_ke),
        "tri_ka": float(tri_ka),
        "tri_kd": float(tri_kd),
        "edge_ke": float(edge_ke),
        "edge_kd": float(edge_kd),
        "tri_drag": float(tri_drag),
        "tri_lift": float(tri_lift),
    }


class NewtonClothSolver:
    """GPU cloth solver powered by NVIDIA Newton's `SolverVBD` (Vertex Block Descent)."""

    def __init__(
        self,
        verts_world: np.ndarray,
        tris: np.ndarray,
        *,
        stretch_stiff: float = 0.95,
        bend_stiff: float = 0.35,
        damping: float = 0.08,
        air_drag: float = 0.05,
        unit_scale: float = 1.0,
        up_axis: str = "Y",
        gravity_vec: tuple[float, float, float] = (0.0, -9.81, 0.0),
        iterations: int = 8,
        self_collision: bool = False,
        self_thickness: float = 0.004,
    ):
        newton, wp, dev = get_newton()
        if newton is None or wp is None or dev is None:
            raise RuntimeError("NVIDIA Newton is not available in this Python environment.")

        self.newton = newton
        self.wp = wp
        self.dev = dev
        self.n_verts = int(verts_world.shape[0])
        self.active_flag = int(newton.ParticleFlags.ACTIVE)

        clean_tris = _sanitize_cloth_triangles(verts_world, tris)
        if clean_tris.size < 3:
            raise ValueError("Cloth mesh has no valid non-degenerate triangles for Newton SolverVBD.")

        params = map_cloth_params_to_newton(
            stretch_stiff=stretch_stiff,
            bend_stiff=bend_stiff,
            damping=damping,
            air_drag=air_drag,
            unit_scale=unit_scale,
        )
        self.params = params

        axis_enum = newton.Axis.Z if str(up_axis).upper() == "Z" else newton.Axis.Y
        builder = newton.ModelBuilder(
            up_axis=axis_enum,
            gravity=(float(gravity_vec[0]), float(gravity_vec[1]), float(gravity_vec[2])),
        )
        verts_list = [
            wp.vec3(float(p[0]), float(p[1]), float(p[2]))
            for p in np.ascontiguousarray(verts_world, dtype=np.float32)
        ]
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=verts_list,
            indices=clean_tris.tolist(),
            density=params["density"],
            tri_ke=params["tri_ke"],
            tri_ka=params["tri_ka"],
            tri_kd=params["tri_kd"],
            tri_drag=params["tri_drag"],
            tri_lift=params["tri_lift"],
            edge_ke=params["edge_ke"],
            edge_kd=params["edge_kd"],
            particle_radius=max(1.0e-4, float(self_thickness) * 0.5),
            validate_mesh=False,
        )
        builder.color()
        self.model = builder.finalize(device=dev)

        # Keep immutable copies of unmasked particle masses so brush/pin masks can be updated live on GPU
        self._orig_mass = wp.clone(self.model.particle_mass)
        self._orig_inv_mass = wp.clone(self.model.particle_inv_mass)

        use_self = bool(self_collision and self_thickness > 1.0e-6 and clean_tris.size >= 6)
        self.self_collision = use_self
        gap = max(1.0e-4, float(self_thickness) * 0.5)
        margin = max(gap * 1.5, float(self_thickness))

        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=max(1, min(64, int(iterations))),
            particle_enable_self_contact=use_self,
            particle_self_contact_margin=margin if use_self else None,
            particle_self_contact_gap=gap if use_self else None,
            particle_enable_tile_solve=True,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self._wp_pre_col = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_prev_q = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_gravity_scratch = wp.zeros(1, dtype=wp.vec3, device=dev)
        self.stretch_stiff = max(0.0, min(1.0, float(stretch_stiff)))

    def get_positions_wp(self):
        return self.state_0.particle_q

    def get_velocities_wp(self):
        return self.state_0.particle_qd

    def set_positions_and_velocities(self, wp_pos, wp_vel=None):
        self.wp.copy(self.state_0.particle_q, wp_pos)
        if wp_vel is not None:
            self.wp.copy(self.state_0.particle_qd, wp_vel)
        else:
            self.state_0.particle_qd.zero_()

    def sync_mask_from_inv_mass(self, wp_sublayer_inv_mass):
        """Update Newton `particle_mass`, `particle_inv_mass`, and `particle_flags` on GPU."""
        self.wp.launch(
            newton_sync_mask_kernel,
            dim=self.n_verts,
            inputs=[
                wp_sublayer_inv_mass,
                self._orig_mass,
                self._orig_inv_mass,
                self.model.particle_mass,
                self.model.particle_inv_mass,
                self.model.particle_flags,
                self.wp.int32(self.active_flag),
            ],
            device=self.dev,
        )

    def set_gravity(self, gx: float, gy: float, gz: float):
        g_arr = np.array([[float(gx), float(gy), float(gz)]], dtype=np.float32)
        self.wp.copy(self.model.gravity, self.wp.array(g_arr, dtype=self.wp.vec3, device=self.dev))

    def apply_mouse_pull(
        self,
        wp_pull_w,
        wp_pull_offset,
        target_world: tuple[float, float, float],
        pull_strength: float,
        dt: float,
    ):
        """Pull grabbed cloth vertices toward the live 3D mouse cursor target (MD-style hand tool)."""
        inv_dt = 1.0 / max(1.0e-6, float(dt))
        self.wp.launch(
            newton_apply_mouse_pull_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self.state_0.particle_qd,
                self.model.particle_flags,
                wp_pull_w,
                wp_pull_offset,
                self.wp.vec3(float(target_world[0]), float(target_world[1]), float(target_world[2])),
                float(pull_strength),
                float(inv_dt),
            ],
            device=self.dev,
        )

    def step_sim(
        self,
        dt: float,
        *,
        wp_pin_w,
        wp_pin_target,
        wp_inv_mass,
        wp_normals,
        wind_vec: tuple[float, float, float],
        air_drag: float,
        damping: float,
        max_speed: float,
        collider_mesh_id=None,
        margin: float = 0.004,
        friction: float = 0.35,
        max_query_dist: float = 0.25,
        is_settle: bool = False,
        wp_e0=None,
        wp_e1=None,
        wp_erest=None,
        wp_corr_sum=None,
        wp_corr_cnt=None,
        wp_tether_anchor=None,
        wp_tether_dist=None,
        max_step: float = 0.05,
        stretch_stiff: float | None = None,
    ):
        """Run one Newton VBD cloth simulation substep + strain-limiting + LRA + collider push-out on GPU."""
        wp = self.wp
        inv_dt = 1.0 / max(1.0e-6, float(dt))
        s_stiff = self.stretch_stiff if stretch_stiff is None else max(0.0, min(1.0, float(stretch_stiff)))

        # 1. Track animated collider-bound pins before solving
        wp.launch(
            newton_apply_pin_targets_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self.state_0.particle_qd,
                wp_pin_w,
                wp_pin_target,
                float(inv_dt),
            ],
            device=self.dev,
        )
        wp.copy(self._wp_prev_q, self.state_0.particle_q)

        # 2. Apply aerodynamic wind/drag forces into state_0.particle_f
        has_wind = (abs(wind_vec[0]) + abs(wind_vec[1]) + abs(wind_vec[2])) > 1.0e-5
        if (not is_settle) and (has_wind or air_drag > 1.0e-5):
            wp.launch(
                newton_apply_wind_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_qd,
                    wp_normals,
                    self.model.particle_mass,
                    self.model.particle_flags,
                    wp.vec3(float(wind_vec[0]), float(wind_vec[1]), float(wind_vec[2])),
                    float(air_drag),
                    self.state_0.particle_f,
                ],
                device=self.dev,
            )
        else:
            self.state_0.particle_f.zero_()

        # 3. Newton Vertex Block Descent (VBD) step: triangle FEM + dihedral bend + self-contact
        self.solver.step(self.state_0, self.state_1, self.control, None, float(dt))
        self.state_0, self.state_1 = self.state_1, self.state_0

        # 4. Stretch-only strain limiting + global LRA tether to eliminate Gauss-Seidel sag
        #    while preserving Newton VBD's crisp compression folds & dihedral bending.
        applied_projection = False
        if s_stiff > 0.05 and wp_e0 is not None and wp_e1 is not None and wp_erest is not None and wp_corr_sum is not None and wp_corr_cnt is not None:
            n_edges = int(wp_e0.shape[0])
            if n_edges > 0:
                max_strain = max(0.002, (1.0 - s_stiff) * 0.12)
                strain_iters = max(8, int(round(20.0 * s_stiff)))
                mid_it = strain_iters // 2
                wp_corr_sum.zero_()
                wp_corr_cnt.zero_()
                for it_s in range(strain_iters):
                    wp.launch(
                        newton_strain_limit_edge_kernel,
                        dim=n_edges,
                        inputs=[
                            self.state_0.particle_q,
                            wp_inv_mass,
                            wp_e0,
                            wp_e1,
                            wp_erest,
                            wp_corr_sum,
                            wp_corr_cnt,
                            float(max_strain),
                            float(s_stiff),
                        ],
                        device=self.dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=self.n_verts,
                        inputs=[
                            self.state_0.particle_q,
                            wp_corr_sum,
                            wp_corr_cnt,
                            float(1.5),
                            float(max_step),
                        ],
                        device=self.dev,
                    )
                    if it_s == mid_it and collider_mesh_id is not None:
                        wp.launch(
                            ck.cloth_collider_kernel,
                            dim=self.n_verts,
                            inputs=[
                                self.state_0.particle_q,
                                self._wp_prev_q,
                                wp_inv_mass,
                                collider_mesh_id,
                                float(margin),
                                0.0,
                                float(max_query_dist),
                            ],
                            device=self.dev,
                        )
                applied_projection = True

        if s_stiff > 0.05 and wp_tether_anchor is not None and wp_tether_dist is not None:
            lra_allow = max(0.002, (1.0 - s_stiff) * 0.08 + 0.002)
            wp.launch(
                ck.cloth_lra_tether_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    wp_inv_mass,
                    wp_tether_anchor,
                    wp_tether_dist,
                    float(lra_allow),
                ],
                device=self.dev,
            )
            applied_projection = True

        # 5. Enforce animated body collider push-out (deforming skinned character mesh BVH)
        if collider_mesh_id is not None:
            wp.copy(self._wp_pre_col, self.state_0.particle_q)
            wp.launch(
                ck.cloth_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_prev_q,
                    wp_inv_mass,
                    collider_mesh_id,
                    float(margin),
                    float(friction),
                    float(max_query_dist),
                ],
                device=self.dev,
            )

        # 6. Reconcile velocity with final inextensible & collision-free position
        eff_damp = min(0.95, float(damping) * (0.45 if is_settle else 0.25))
        if applied_projection or collider_mesh_id is not None:
            wp.launch(
                ck.cloth_sim_update_vel_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_prev_q,
                    self.state_0.particle_qd,
                    wp_inv_mass,
                    float(inv_dt),
                    float(eff_damp),
                    float(max_speed),
                ],
                device=self.dev,
            )
        else:
            wp.launch(
                newton_damp_clamp_vel_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_qd,
                    self.model.particle_flags,
                    float(eff_damp),
                    float(max_speed),
                ],
                device=self.dev,
            )

    def step_brush(
        self,
        dt: float,
        *,
        mode: int,
        wp_stroke_start,
        wp_normals,
        wp_brush_w,
        wp_inv_mass,
        total_delta: np.ndarray,
        drag_spring: float,
        sub_inflate: float,
        g_vec: tuple[float, float, float],
        damping: float,
        max_speed: float,
        collider_mesh_id=None,
        margin: float = 0.004,
        friction: float = 0.35,
        max_query_dist: float = 0.15,
        wp_e0=None,
        wp_e1=None,
        wp_erest=None,
        wp_corr_sum=None,
        wp_corr_cnt=None,
        max_step: float = 0.025,
        stretch_stiff: float | None = None,
    ):
        """Run one Newton VBD interactive cloth brush substep (`Cloth Drag`, `Cloth Relax`, `Cloth Push`)."""
        wp = self.wp
        inv_dt = 1.0 / max(1.0e-6, float(dt))
        s_stiff = self.stretch_stiff if stretch_stiff is None else max(0.0, min(1.0, float(stretch_stiff)))

        # Only Cloth Relax (mode == 1) uses gravity; Drag & Push use zero gravity
        if mode == 1:
            self.set_gravity(g_vec[0], g_vec[1], g_vec[2])
        else:
            self.set_gravity(0.0, 0.0, 0.0)

        wp.copy(self._wp_prev_q, self.state_0.particle_q)
        wp.launch(
            newton_apply_brush_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self.state_0.particle_qd,
                self.state_0.particle_f,
                wp_stroke_start,
                wp_normals,
                wp_inv_mass,
                wp_brush_w,
                wp.vec3(float(total_delta[0]), float(total_delta[1]), float(total_delta[2])),
                float(sub_inflate),
                float(drag_spring),
                float(dt),
                float(damping),
                int(mode),
            ],
            device=self.dev,
        )

        self.solver.step(self.state_0, self.state_1, self.control, None, float(dt))
        self.state_0, self.state_1 = self.state_1, self.state_0

        # Stretch-only strain limiting so Cloth Drag/Push/Relax form crisp folds instead of rubbery stretching
        if s_stiff > 0.05 and wp_e0 is not None and wp_e1 is not None and wp_erest is not None and wp_corr_sum is not None and wp_corr_cnt is not None:
            n_edges = int(wp_e0.shape[0])
            if n_edges > 0:
                max_strain = max(0.002, (1.0 - s_stiff) * 0.10)
                strain_iters = max(12, int(round(28.0 * s_stiff)))
                wp_corr_sum.zero_()
                wp_corr_cnt.zero_()
                for _ in range(strain_iters):
                    wp.launch(
                        newton_strain_limit_edge_kernel,
                        dim=n_edges,
                        inputs=[
                            self.state_0.particle_q,
                            wp_inv_mass,
                            wp_e0,
                            wp_e1,
                            wp_erest,
                            wp_corr_sum,
                            wp_corr_cnt,
                            float(max_strain),
                            float(s_stiff),
                        ],
                        device=self.dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=self.n_verts,
                        inputs=[
                            self.state_0.particle_q,
                            wp_corr_sum,
                            wp_corr_cnt,
                            float(1.45),
                            float(max_step),
                        ],
                        device=self.dev,
                    )

        if collider_mesh_id is not None:
            wp.launch(
                ck.cloth_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_prev_q,
                    wp_inv_mass,
                    collider_mesh_id,
                    float(margin),
                    float(friction),
                    float(max_query_dist),
                ],
                device=self.dev,
            )

        wp.launch(
            ck.cloth_sim_update_vel_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self._wp_prev_q,
                self.state_0.particle_qd,
                wp_inv_mass,
                float(inv_dt),
                float(min(0.95, damping * 0.5)),
                float(max_speed),
            ],
            device=self.dev,
        )


def extract_usd_uv_panels(
    mesh,
    verts_world: np.ndarray,
    time_code,
    flip_winding: bool = False,
):
    """Extract auto-calibrated 2D UV pattern panels `(panel_verts, panel_indices)` from a `UsdGeom.Mesh`.

    Automatically scales the 2D UV coordinates by `sqrt(area_3d / area_uv)` so normalized `[0, 1]`
    UDIM UVs, cm UVs, and mm UVs (e.g. from Marvelous Designer) all match the real-world 3D garment
    dimensions as flat zero-stress rest panels for `newton.solvers.SolverStyle3D`.
    Returns `(None, None)` if the mesh has no valid UVs.
    """
    from pxr import UsdGeom

    primvars = UsdGeom.PrimvarsAPI(mesh)
    uv_pv = None
    for name in ("st", "uv", "UVMap", "map1"):
        cand = primvars.GetPrimvar(name)
        if cand and cand.HasValue():
            uv_pv = cand
            break
    if uv_pv is None:
        return None, None

    interp = uv_pv.GetInterpolation()
    if interp not in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        return None, None

    counts_raw = mesh.GetFaceVertexCountsAttr().Get(time_code)
    indices_raw = mesh.GetFaceVertexIndicesAttr().Get(time_code)
    if not counts_raw or not indices_raw:
        return None, None
    counts = np.asarray(counts_raw, dtype=np.int32)
    indices = np.asarray(indices_raw, dtype=np.int32)
    n_verts = int(verts_world.shape[0])

    # Extract raw UV table + per-corner UV index array
    raw_vals = uv_pv.Get(time_code)
    if raw_vals is None or len(raw_vals) == 0:
        uv_times = uv_pv.GetAttr().GetTimeSamples()
        if uv_times:
            raw_vals = uv_pv.Get(uv_times[0])
    if raw_vals is None or len(raw_vals) == 0:
        return None, None
    uv_vals = np.asarray(raw_vals, dtype=np.float32)
    if uv_vals.ndim != 2 or uv_vals.shape[1] < 2 or not np.isfinite(uv_vals[:, :2]).all():
        return None, None
    uv_vals = np.ascontiguousarray(uv_vals[:, :2], dtype=np.float32)

    face_varying = interp == UsdGeom.Tokens.faceVarying
    uv_element_count = len(indices) if face_varying else n_verts
    if uv_pv.IsIndexed():
        uv_idx_raw = uv_pv.GetIndices(time_code)
        if uv_idx_raw is None or len(uv_idx_raw) != uv_element_count:
            return None, None
        element_uv_idx = np.asarray(uv_idx_raw, dtype=np.int32)
    else:
        if len(uv_vals) != uv_element_count:
            return None, None
        element_uv_idx = np.arange(uv_element_count, dtype=np.int32)

    if face_varying:
        corner_uv_idx = element_uv_idx
    else:
        # Leave invalid mesh indices for the triangle filter to discard.
        valid_corners = (indices >= 0) & (indices < n_verts)
        corner_uv_idx = np.full_like(indices, -1)
        corner_uv_idx[valid_corners] = element_uv_idx[indices[valid_corners]]

    # Fan-triangulate matching `_triangulate_mesh`
    tri_v = []
    tri_u = []
    offset = 0
    for c in counts.tolist():
        if c >= 3:
            v0 = int(indices[offset])
            u0 = int(corner_uv_idx[offset])
            for k in range(1, c - 1):
                v1 = int(indices[offset + k])
                v2 = int(indices[offset + k + 1])
                u1 = int(corner_uv_idx[offset + k])
                u2 = int(corner_uv_idx[offset + k + 1])
                if flip_winding:
                    tri_v.append((v0, v2, v1))
                    tri_u.append((u0, u2, u1))
                else:
                    tri_v.append((v0, v1, v2))
                    tri_u.append((u0, u1, u2))
        offset += c

    if not tri_v:
        return None, None

    tv = np.asarray(tri_v, dtype=np.int32)
    tu = np.asarray(tri_u, dtype=np.int32)
    n_uv = int(uv_vals.shape[0])

    valid_3d = (
        (tv[:, 0] >= 0) & (tv[:, 1] >= 0) & (tv[:, 2] >= 0)
        & (tv[:, 0] < n_verts) & (tv[:, 1] < n_verts) & (tv[:, 2] < n_verts)
        & (tv[:, 0] != tv[:, 1]) & (tv[:, 1] != tv[:, 2]) & (tv[:, 2] != tv[:, 0])
    )
    tv = tv[valid_3d]
    tu = tu[valid_3d]
    if tv.shape[0] == 0:
        return None, None

    p0 = verts_world[tv[:, 0]]
    p1 = verts_world[tv[:, 1]]
    p2 = verts_world[tv[:, 2]]
    areas_3d = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    med_3d = float(np.median(areas_3d)) if areas_3d.size > 0 else 0.0
    keep_3d = areas_3d > max(1.0e-12, med_3d * 1.0e-6)
    p0, p1, p2 = p0[keep_3d], p1[keep_3d], p2[keep_3d]
    tu = tu[keep_3d]
    areas_3d = areas_3d[keep_3d]
    if tu.shape[0] == 0:
        return None, None

    valid_u = (
        (tu[:, 0] >= 0) & (tu[:, 1] >= 0) & (tu[:, 2] >= 0)
        & (tu[:, 0] < n_uv) & (tu[:, 1] < n_uv) & (tu[:, 2] < n_uv)
        & (tu[:, 0] != tu[:, 1]) & (tu[:, 1] != tu[:, 2]) & (tu[:, 2] != tu[:, 0])
    )
    if not np.all(valid_u):
        return None, None

    q0 = uv_vals[tu[:, 0]]
    q1 = uv_vals[tu[:, 1]]
    q2 = uv_vals[tu[:, 2]]
    signed_uv = 0.5 * ((q1[:, 0] - q0[:, 0]) * (q2[:, 1] - q0[:, 1]) - (q1[:, 1] - q0[:, 1]) * (q2[:, 0] - q0[:, 0]))
    areas_uv = np.abs(signed_uv)
    total_uv_area = float(np.sum(areas_uv))
    total_3d_area = float(np.sum(areas_3d))
    if total_uv_area <= 1.0e-12 or total_3d_area <= 1.0e-12:
        return None, None

    # Require almost all triangles to have valid non-collapsed UV area
    med_uv = float(np.median(areas_uv))
    min_uv_area = max(1.0e-12, med_uv * 1.0e-4)
    if float(np.mean(areas_uv > min_uv_area)) < 0.92:
        return None, None

    # Per-island UV scale calibration: find connected UV islands via union-find over UV indices
    # so panels with different texel densities (e.g. sleeves, collar, cuffs, bow) each match
    # their exact 1:1 physical 3D rest area instead of bunching up or shrinking.
    parent = list(range(n_uv))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tu.tolist():
        ra, rb, rc = _find(a), _find(b), _find(c)
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra

    global_scale = float(np.sqrt(total_3d_area / total_uv_area))
    island_3d: dict[int, float] = {}
    island_uv: dict[int, float] = {}
    tri_roots = [_find(int(a)) for a in tu[:, 0].tolist()]
    for r, a3, au in zip(tri_roots, areas_3d.tolist(), areas_uv.tolist()):
        island_3d[r] = island_3d.get(r, 0.0) + a3
        island_uv[r] = island_uv.get(r, 0.0) + au

    island_scale: dict[int, float] = {}
    for r, a3 in island_3d.items():
        au = island_uv.get(r, 0.0)
        if au > 1.0e-12 and a3 > 1.0e-12:
            island_scale[r] = float(np.sqrt(a3 / au))
        else:
            island_scale[r] = global_scale

    vert_scales = np.full((n_uv, 1), global_scale, dtype=np.float32)
    for vi in range(n_uv):
        r = _find(vi)
        if r in island_scale:
            vert_scales[vi, 0] = island_scale[r]
    scaled_uv = np.ascontiguousarray(uv_vals * vert_scales, dtype=np.float32)

    # Validate that the calibrated 2D UVs are genuinely isometric to the 3D rest garment.
    # Non-uniformly packed UVs, gathered/pleated trims, or distorted UDIMs would inject massive
    # artificial expansion/shrinkage on frame 0 (ballooning shoulders / vertical pleating).
    # If >5% of triangles have >30% edge-length distortion vs 3D, fall back to exact isometric
    # per-triangle tangent-plane rest panels instead.
    u0 = scaled_uv[tu[:, 0]]
    u1 = scaled_uv[tu[:, 1]]
    u2 = scaled_uv[tu[:, 2]]
    e01_3d = np.linalg.norm(p1 - p0, axis=1)
    e12_3d = np.linalg.norm(p2 - p1, axis=1)
    e20_3d = np.linalg.norm(p0 - p2, axis=1)
    e01_2d = np.linalg.norm(u1 - u0, axis=1)
    e12_2d = np.linalg.norm(u2 - u1, axis=1)
    e20_2d = np.linalg.norm(u0 - u2, axis=1)
    r01 = e01_2d / np.maximum(e01_3d, 1.0e-8)
    r12 = e12_2d / np.maximum(e12_3d, 1.0e-8)
    r20 = e20_2d / np.maximum(e20_3d, 1.0e-8)
    ok_iso = (
        (r01 >= 0.72) & (r01 <= 1.38)
        & (r12 >= 0.72) & (r12 <= 1.38)
        & (r20 >= 0.72) & (r20 <= 1.38)
    )
    if float(np.mean(ok_iso)) < 0.95:
        return None, None

    # Un-mirror any negative-signed-area UV triangles (common on symmetrical MD panels)
    # by reflecting U -> -U on flipped triangles so every triangle has positive signed area
    # while preserving exact 2D edge lengths and warp/weft grain directions.
    neg_mask = signed_uv < 0.0
    if np.any(neg_mask):
        n_orig_uv = int(scaled_uv.shape[0])
        flipped_uv = scaled_uv.copy()
        flipped_uv[:, 0] = -flipped_uv[:, 0]
        scaled_uv = np.ascontiguousarray(np.vstack([scaled_uv, flipped_uv]), dtype=np.float32)
        tu = tu.copy()
        tu[neg_mask] += n_orig_uv

    # Replace any remaining degenerate/sliver UV triangles (zero area or extreme aspect ratio)
    # with their exact isometric 3D local tangent-plane triangle so inv_D / cotangents never
    # overflow float32 into inf/NaN inside Style3D's PDMatrixBuilder.
    qu0 = scaled_uv[tu[:, 0]]
    qu1 = scaled_uv[tu[:, 1]]
    qu2 = scaled_uv[tu[:, 2]]
    s_scaled = 0.5 * ((qu1[:, 0] - qu0[:, 0]) * (qu2[:, 1] - qu0[:, 1]) - (qu1[:, 1] - qu0[:, 1]) * (qu2[:, 0] - qu0[:, 0]))
    l_max2 = np.maximum.reduce([
        np.sum((qu1 - qu0) ** 2, axis=1),
        np.sum((qu2 - qu1) ** 2, axis=1),
        np.sum((qu0 - qu2) ** 2, axis=1),
    ])
    med_s = float(np.median(np.abs(s_scaled))) if s_scaled.size > 0 else 1.0e-6
    bad_uv = (s_scaled <= max(1.0e-10, med_s * 1.0e-4)) | (s_scaled < l_max2 * 1.0e-3)
    if np.any(bad_uv):
        bad_idx = np.nonzero(bad_uv)[0]
        bp0 = p0[bad_idx]
        bp1 = p1[bad_idx]
        bp2 = p2[bad_idx]
        be1 = bp1 - bp0
        be2 = bp2 - bp0
        bl1 = np.maximum(np.linalg.norm(be1, axis=1, keepdims=True), 1.0e-5)
        bu_hat = be1 / bl1
        bproj = np.sum(be2 * bu_hat, axis=1, keepdims=True)
        bperp = be2 - bproj * bu_hat
        bh2 = np.maximum(np.linalg.norm(bperp, axis=1, keepdims=True), bl1 * 0.05)
        n_bad = int(bad_idx.shape[0])
        patch_uv = np.zeros((n_bad * 3, 2), dtype=np.float32)
        patch_uv[1::3, 0] = bl1[:, 0]
        patch_uv[2::3, 0] = bproj[:, 0]
        patch_uv[2::3, 1] = bh2[:, 0]
        base_uv = int(scaled_uv.shape[0])
        scaled_uv = np.ascontiguousarray(np.vstack([scaled_uv, patch_uv]), dtype=np.float32)
        tu = tu.copy()
        tu[bad_idx, 0] = base_uv + np.arange(0, n_bad * 3, 3, dtype=np.int32)
        tu[bad_idx, 1] = base_uv + np.arange(1, n_bad * 3, 3, dtype=np.int32)
        tu[bad_idx, 2] = base_uv + np.arange(2, n_bad * 3, 3, dtype=np.int32)

    return scaled_uv, np.ascontiguousarray(tu.reshape(-1), dtype=np.int32)


def map_cloth_params_to_style3d(
    stretch_stiff: float,
    bend_stiff: float,
    damping: float,
    air_drag: float,
    unit_scale: float,
) -> dict:
    """Map Sublayer's [0..1] cloth parameters into Newton `SolverStyle3D` anisotropic garment constants."""
    s = max(0.0, min(1.0, float(stretch_stiff)))
    b = max(0.0, min(1.0, float(bend_stiff)))
    d = max(0.0, min(0.95, float(damping)))
    ad = max(0.0, min(5.0, float(air_drag)))
    us = max(1.0e-4, float(unit_scale))

    density = 0.25 / (us * us)
    # Anisotropic woven cloth calibrated to Newton Style3D's PCG sweet spot (~1e3 for woven garments):
    # strong warp & weft resistance, softer bias/shear for natural MD-style drape without PCG locking.
    warp_weft = (100.0 * (10.0 ** (1.25 * s))) if s > 1.0e-4 else 40.0
    shear = warp_weft * 0.45
    # Calibrated Crouzeix-Raviart quadratic bending for real garment meshes (3-5 mm MD triangles):
    # Force scales as bend_k * (3/A) * x ~ bend_k / us, so bend_k MUST scale as us^2 for m vs cm.
    # Physical moduli in meters: Silk(0.08)->2.2e-6, Cotton(0.30)->6.0e-6, Denim(0.65)->3.0e-5, Leather(0.85)->7.5e-5.
    bend_k = ((1.5e-6 * (10.0 ** (2.0 * b))) * (us * us)) if b > 1.0e-4 else 0.0
    tri_kd = 1.0e-4 + d * 3.0e-3
    edge_kd = (1.0e-4 + d * 2.0e-3)

    return {
        "density": float(density),
        "tri_aniso_ke": (float(warp_weft), float(warp_weft), float(shear)),
        "edge_aniso_ke": (float(bend_k), float(bend_k), float(bend_k)),
        "tri_kd": float(tri_kd),
        "edge_kd": float(edge_kd),
        "tri_drag": float(ad * 0.08),
        "tri_lift": float(ad * 0.02),
    }


class NewtonStyle3DClothSolver:
    """MD-class GPU garment cloth solver powered by NVIDIA Newton's `SolverStyle3D` (global PD + PCG).

    Uses 2D UV pattern islands (when available) as flat zero-stress rest panels with anisotropic
    warp/weft/shear stiffness and built-in GPU BVH self-collision.
    """

    def __init__(
        self,
        verts_world: np.ndarray,
        tris: np.ndarray,
        *,
        panel_verts: np.ndarray | None = None,
        panel_indices: np.ndarray | None = None,
        stretch_stiff: float = 0.95,
        bend_stiff: float = 0.35,
        damping: float = 0.08,
        air_drag: float = 0.05,
        unit_scale: float = 1.0,
        up_axis: str = "Y",
        gravity_vec: tuple[float, float, float] = (0.0, -9.81, 0.0),
        iterations: int = 8,
        self_collision: bool = True,
        self_thickness: float = 0.004,
    ):
        newton, wp, dev = get_newton()
        if newton is None or wp is None or dev is None:
            raise RuntimeError("NVIDIA Newton is not available in this Python environment.")
        from newton.solvers import style3d

        self.newton = newton
        self.wp = wp
        self.dev = dev
        self.n_verts = int(verts_world.shape[0])
        self.active_flag = int(newton.ParticleFlags.ACTIVE)
        self.stretch_stiff = max(0.0, min(1.0, float(stretch_stiff)))
        self.unit_scale = max(1.0e-4, float(unit_scale))

        clean_tris = _sanitize_cloth_triangles(verts_world, tris)
        if clean_tris.size < 3:
            raise ValueError("Cloth mesh has no valid non-degenerate triangles for Newton SolverStyle3D.")
        self.clean_tris = clean_tris

        params = map_cloth_params_to_style3d(
            stretch_stiff=stretch_stiff,
            bend_stiff=bend_stiff,
            damping=damping,
            air_drag=air_drag,
            unit_scale=unit_scale,
        )
        self.params = params

        axis_enum = newton.Axis.Z if str(up_axis).upper() == "Z" else newton.Axis.Y
        builder = newton.ModelBuilder(
            up_axis=axis_enum,
            gravity=(float(gravity_vec[0]), float(gravity_vec[1]), float(gravity_vec[2])),
        )
        newton.solvers.SolverStyle3D.register_custom_attributes(builder)

        use_uv_panels = (
            panel_verts is not None
            and panel_indices is not None
            and len(panel_indices) == len(clean_tris)
        )
        self.using_uv_panels = use_uv_panels
        if use_uv_panels:
            # Guard against any remaining negative-signed-area (mirrored) UV triangles
            pv_np = np.ascontiguousarray(panel_verts, dtype=np.float32)
            pi_2d = np.ascontiguousarray(panel_indices, dtype=np.int32).reshape(-1, 3)
            q0 = pv_np[pi_2d[:, 0]]
            q1 = pv_np[pi_2d[:, 1]]
            q2 = pv_np[pi_2d[:, 2]]
            s_area = 0.5 * ((q1[:, 0] - q0[:, 0]) * (q2[:, 1] - q0[:, 1]) - (q1[:, 1] - q0[:, 1]) * (q2[:, 0] - q0[:, 0]))
            neg = s_area < 0.0
            if np.any(neg):
                n_uv = int(pv_np.shape[0])
                flipped = pv_np.copy()
                flipped[:, 0] = -flipped[:, 0]
                pv_np = np.ascontiguousarray(np.vstack([pv_np, flipped]), dtype=np.float32)
                pi_2d = pi_2d.copy()
                pi_2d[neg] += n_uv
            panel_verts = pv_np
            panel_indices = pi_2d.reshape(-1)
        else:
            # Build per-triangle isometric 2D rest panels in each triangle's own local tangent plane
            # so horizontal (XZ) or arbitrarily oriented meshes never collapse under XY projection.
            t2d = clean_tris.reshape(-1, 3)
            p0 = verts_world[t2d[:, 0]]
            p1 = verts_world[t2d[:, 1]]
            p2 = verts_world[t2d[:, 2]]
            e1 = p1 - p0
            e2 = p2 - p0
            l1 = np.linalg.norm(e1, axis=1, keepdims=True)
            l1_safe = np.maximum(l1, 1.0e-5)
            u_hat = e1 / l1_safe
            proj = np.sum(e2 * u_hat, axis=1, keepdims=True)
            perp = e2 - proj * u_hat
            h2 = np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), l1_safe * 0.05)
            n_t = int(t2d.shape[0])
            local_uv = np.zeros((n_t * 3, 2), dtype=np.float32)
            local_uv[1::3, 0] = l1_safe[:, 0]
            local_uv[2::3, 0] = proj[:, 0]
            local_uv[2::3, 1] = h2[:, 0]
            panel_verts = local_uv
            panel_indices = np.arange(n_t * 3, dtype=np.int32)
        verts_list = [
            wp.vec3(float(p[0]), float(p[1]), float(p[2]))
            for p in np.ascontiguousarray(verts_world, dtype=np.float32)
        ]
        # Keep Style3D's PCG matrix well-conditioned across mesh resolutions:
        # on dense 50k-100k MD meshes, per-vertex mass drops ~100x while tri_aniso_ke is
        # area-invariant, which otherwise pushes pd_diags / (m/dt^2) > 100,000 and freezes PCG.
        if self.n_verts > 4000:
            res_scale = max(0.08, min(1.0, (4000.0 / float(self.n_verts)) ** 0.75))
            ke = params["tri_aniso_ke"]
            params["tri_aniso_ke"] = (ke[0] * res_scale, ke[1] * res_scale, ke[2] * res_scale)
        add_kwargs = dict(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=verts_list,
            indices=clean_tris.tolist(),
            panel_verts=[
                wp.vec2(float(u[0]), float(u[1]))
                for u in np.ascontiguousarray(panel_verts, dtype=np.float32)
            ],
            panel_indices=np.ascontiguousarray(panel_indices, dtype=np.int32).tolist(),
            density=params["density"],
            scale=1.0,
            particle_radius=max(1.0e-4, float(self_thickness) * 0.5),
            tri_aniso_ke=wp.vec3(*params["tri_aniso_ke"]),
            edge_aniso_ke=wp.vec3(*params["edge_aniso_ke"]),
            tri_kd=params["tri_kd"],
            edge_kd=params["edge_kd"],
            tri_drag=params["tri_drag"],
            tri_lift=params["tri_lift"],
            validate_mesh=False,
        )

        style3d.add_cloth_mesh(builder, **add_kwargs)
        # Add one dummy static world-space shape (body=-1, margin=0) so SolverStyle3D's
        # implicit body-particle contact pipeline (`eval_body_contact_kernel`) solves
        # deforming character mesh contacts + Coulomb friction directly inside global PCG.
        builder.add_shape_sphere(
            body=-1,
            xform=wp.transform(wp.vec3(0.0, -1.0e6, 0.0), wp.quat_identity()),
            radius=1.0e-4,
            cfg=newton.ModelBuilder.ShapeConfig(mu=0.35, margin=0.0, gap=0.0),
        )
        self.model = builder.finalize(device=dev)
        self.model.soft_contact_ke = 8.0e3
        self.model.soft_contact_kd = 2.0e-2
        self.model.soft_contact_mu = 0.35

        self._orig_mass = wp.clone(self.model.particle_mass)
        self._orig_inv_mass = wp.clone(self.model.particle_inv_mass)

        nl_iters = max(2, min(16, int(iterations)))
        lin_iters = max(12, min(28, int(iterations) + 8))
        self.solver = newton.solvers.SolverStyle3D(
            self.model,
            config=newton.solvers.SolverStyle3D.Config(
                iterations=nl_iters,
                linear_iterations=lin_iters,
                enable_mouse_dragging=True,
                drag_spring_stiff=250.0,
            ),
        )
        pd_diag_check = self.solver.pd_diags.numpy()
        if not np.isfinite(pd_diag_check).all():
            raise RuntimeError("Style3D PD matrix contains non-finite diagonals (degenerate mesh/UV elements).")
        use_self = bool(self_collision and self_thickness > 1.0e-6 and clean_tris.size >= 6)
        self.self_collision = use_self
        if self.solver.collision is not None:
            # Scale Coulomb stick-slip velocity threshold to match stage units (m vs cm)
            self.solver.collision.friction_epsilon = 1.0e-2 * self.unit_scale
            if use_self:
                # Newton uses a contact thickness of twice its BVH radius. Size that
                # band against short edges so fine trims are not wedged apart by contact.
                t2d_e = clean_tris.reshape(-1, 3)
                e01 = np.linalg.norm(verts_world[t2d_e[:, 1]] - verts_world[t2d_e[:, 0]], axis=1)
                e12 = np.linalg.norm(verts_world[t2d_e[:, 2]] - verts_world[t2d_e[:, 1]], axis=1)
                e20 = np.linalg.norm(verts_world[t2d_e[:, 0]] - verts_world[t2d_e[:, 2]], axis=1)
                short_edge = float(np.percentile(np.concatenate([e01, e12, e20]), 10))
                self.solver.collision.radius = min(float(self_thickness) * 0.5, short_edge * 0.25)
            else:
                # Keep `solver.collision` alive for implicit body contacts, disabling only self-collision
                self.solver.collision.stiff_vf = 0.0
                self.solver.collision.stiff_ee = 0.0
                self.solver.collision.stiff_ef = 0.0

        self._collision_pipeline = newton.CollisionPipeline(self.model)
        self._contacts = self._collision_pipeline.contacts()
        self._last_margin = -1.0
        self._last_friction = -1.0
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self._wp_prev_q = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_drag_pt = wp.zeros(1, dtype=wp.vec3, device=dev)

    def get_positions_wp(self):
        return self.state_0.particle_q

    def get_velocities_wp(self):
        return self.state_0.particle_qd

    def set_positions_and_velocities(self, wp_pos, wp_vel=None):
        self.wp.copy(self.state_0.particle_q, wp_pos)
        if wp_vel is not None:
            self.wp.copy(self.state_0.particle_qd, wp_vel)
        else:
            self.state_0.particle_qd.zero_()

    def sync_mask_from_inv_mass(self, wp_sublayer_inv_mass):
        self.wp.launch(
            newton_sync_mask_kernel,
            dim=self.n_verts,
            inputs=[
                wp_sublayer_inv_mass,
                self._orig_mass,
                self._orig_inv_mass,
                self.model.particle_mass,
                self.model.particle_inv_mass,
                self.model.particle_flags,
                self.wp.int32(self.active_flag),
            ],
            device=self.dev,
        )

    def set_gravity(self, gx: float, gy: float, gz: float):
        g_arr = np.array([[float(gx), float(gy), float(gz)]], dtype=np.float32)
        self.wp.copy(self.model.gravity, self.wp.array(g_arr, dtype=self.wp.vec3, device=self.dev))

    def clamp_drag_target_outside_collider(
        self,
        target_world: tuple[float, float, float],
        collider_mesh_id,
        margin: float,
        max_query_dist: float,
    ) -> tuple[float, float, float]:
        """Keep the interactive Pull cursor target outside the body collider so cloth glides over skin."""
        if collider_mesh_id is None:
            return target_world
        pt_np = np.array([[float(target_world[0]), float(target_world[1]), float(target_world[2])]], dtype=np.float32)
        self.wp.copy(self._wp_drag_pt, self.wp.array(pt_np, dtype=self.wp.vec3, device="cpu"))
        min_clear = max(1.0e-4, float(margin) * 2.0)
        self.wp.launch(
            newton_clamp_point_outside_collider_kernel,
            dim=1,
            inputs=[
                self._wp_drag_pt,
                collider_mesh_id,
                float(min_clear),
                float(max_query_dist),
            ],
            device=self.dev,
        )
        out = self._wp_drag_pt.numpy()[0]
        return (float(out[0]), float(out[1]), float(out[2]))

    def set_mouse_drag(
        self,
        tri_index: int,
        target_world: tuple[float, float, float] | None,
        bary: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        strength: float = 0.75,
    ):
        """Drive SolverStyle3D's built-in implicit global PCG mouse drag spring (MD-style hand pull)."""
        if tri_index < 0 or target_world is None:
            self.solver.drag_index.fill_(-1)
            return
        self.solver.config.drag_spring_stiff = float(400.0 + 1600.0 * max(0.05, min(2.0, float(strength))))
        self.solver._update_drag_info(
            int(tri_index),
            self.wp.vec3(float(target_world[0]), float(target_world[1]), float(target_world[2])),
            self.wp.vec3(float(bary[0]), float(bary[1]), float(bary[2])),
        )

    def apply_mouse_pull(
        self,
        wp_pull_w,
        wp_pull_offset,
        target_world: tuple[float, float, float],
        pull_strength: float,
        dt: float,
    ):
        """Pull grabbed cloth vertices toward the live 3D mouse cursor target (MD-style hand tool)."""
        inv_dt = 1.0 / max(1.0e-6, float(dt))
        self.wp.launch(
            newton_apply_mouse_pull_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self.state_0.particle_qd,
                self.model.particle_flags,
                wp_pull_w,
                wp_pull_offset,
                self.wp.vec3(float(target_world[0]), float(target_world[1]), float(target_world[2])),
                float(pull_strength),
                float(inv_dt),
            ],
            device=self.dev,
        )

    def step_sim(
        self,
        dt: float,
        *,
        wp_pin_w,
        wp_pin_target,
        wp_inv_mass,
        wp_normals,
        wind_vec: tuple[float, float, float],
        air_drag: float,
        damping: float,
        max_speed: float,
        collider_mesh_id=None,
        margin: float = 0.004,
        friction: float = 0.35,
        max_query_dist: float = 0.25,
        is_settle: bool = False,
        **_unused,
    ):
        """Run one Newton SolverStyle3D global PD/PCG cloth step + animated body collider push-out."""
        wp = self.wp
        inv_dt = 1.0 / max(1.0e-6, float(dt))

        wp.launch(
            newton_apply_pin_targets_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self.state_0.particle_qd,
                wp_pin_w,
                wp_pin_target,
                float(inv_dt),
            ],
            device=self.dev,
        )
        wp.copy(self._wp_prev_q, self.state_0.particle_q)

        has_wind = (abs(wind_vec[0]) + abs(wind_vec[1]) + abs(wind_vec[2])) > 1.0e-5
        if (not is_settle) and (has_wind or air_drag > 1.0e-5):
            wp.launch(
                newton_apply_wind_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_qd,
                    wp_normals,
                    self.model.particle_mass,
                    self.model.particle_flags,
                    wp.vec3(float(wind_vec[0]), float(wind_vec[1]), float(wind_vec[2])),
                    float(air_drag),
                    self.state_0.particle_f,
                ],
                device=self.dev,
            )
        else:
            self.state_0.particle_f.zero_()

        # Feed deforming body mesh contacts directly into SolverStyle3D's implicit PCG contact pipeline
        self._contacts.soft_contact_count.zero_()
        if collider_mesh_id is not None and self._contacts.soft_contact_max > 0:
            eff_margin = max(1.0e-4, float(margin))
            if abs(eff_margin - self._last_margin) > 1.0e-7:
                self.model.particle_radius.fill_(eff_margin)
                self._last_margin = eff_margin
            eff_fric = max(0.0, min(1.0, float(friction)))
            if abs(eff_fric - self._last_friction) > 1.0e-5:
                self.model.soft_contact_mu = eff_fric
                self.model.shape_material_mu.fill_(eff_fric)
                self._last_friction = eff_fric
            detect_dist = min(max_query_dist, max(eff_margin * 2.5, eff_margin + 0.005 * self.unit_scale))
            wp.launch(
                newton_detect_body_contacts_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self.model.particle_flags,
                    collider_mesh_id,
                    float(detect_dist),
                    int(self._contacts.soft_contact_max),
                    self._contacts.soft_contact_count,
                    self._contacts.soft_contact_particle,
                    self._contacts.soft_contact_shape,
                    self._contacts.soft_contact_body_pos,
                    self._contacts.soft_contact_body_vel,
                    self._contacts.soft_contact_normal,
                ],
                device=self.dev,
            )

        self.solver.step(self.state_0, self.state_1, self.control, self._contacts, float(dt))
        self.state_0, self.state_1 = self.state_1, self.state_0

        # Strictly-inside safety guard: implicit PCG handles normal contact at ~eff_margin;
        # this only activates if a fast pull/motion pushed a vertex past 0.25*margin inside the body.
        if collider_mesh_id is not None:
            safety_margin = max(1.0e-4, float(margin) * 0.25)
            wp.launch(
                ck.cloth_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_prev_q,
                    wp_inv_mass,
                    collider_mesh_id,
                    float(safety_margin),
                    0.0,
                    min(float(max_query_dist), 2.0 * safety_margin),
                ],
                device=self.dev,
            )

        # Velocity damping & stability speed cap (preserving Style3D's smooth implicit velocities)
        eff_damp = min(0.95, float(damping) * (0.45 if is_settle else 0.18))
        wp.launch(
            newton_damp_clamp_vel_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_qd,
                self.model.particle_flags,
                float(eff_damp),
                float(max_speed),
            ],
            device=self.dev,
        )

    def step_brush(
        self,
        dt: float,
        *,
        mode: int,
        wp_stroke_start,
        wp_normals,
        wp_brush_w,
        wp_inv_mass,
        total_delta: np.ndarray,
        drag_spring: float,
        sub_inflate: float,
        g_vec: tuple[float, float, float],
        damping: float,
        max_speed: float,
        collider_mesh_id=None,
        margin: float = 0.004,
        friction: float = 0.35,
        max_query_dist: float = 0.15,
        **_unused,
    ):
        """Run one Newton SolverStyle3D interactive cloth brush step (`Cloth Drag`, `Cloth Relax`, `Cloth Push`)."""
        wp = self.wp
        inv_dt = 1.0 / max(1.0e-6, float(dt))

        if mode == 1:
            self.set_gravity(g_vec[0], g_vec[1], g_vec[2])
        else:
            self.set_gravity(0.0, 0.0, 0.0)

        wp.copy(self._wp_prev_q, self.state_0.particle_q)
        wp.launch(
            newton_apply_brush_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self.state_0.particle_qd,
                self.state_0.particle_f,
                wp_stroke_start,
                wp_normals,
                wp_inv_mass,
                wp_brush_w,
                wp.vec3(float(total_delta[0]), float(total_delta[1]), float(total_delta[2])),
                float(sub_inflate),
                float(drag_spring),
                float(dt),
                float(damping),
                int(mode),
            ],
            device=self.dev,
        )

        self.solver.step(self.state_0, self.state_1, self.control, self._contacts, float(dt))
        self.state_0, self.state_1 = self.state_1, self.state_0

        if collider_mesh_id is not None:
            wp.launch(
                ck.cloth_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_prev_q,
                    wp_inv_mass,
                    collider_mesh_id,
                    float(margin),
                    float(friction),
                    float(max_query_dist),
                ],
                device=self.dev,
            )

        wp.launch(
            ck.cloth_sim_update_vel_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_q,
                self._wp_prev_q,
                self.state_0.particle_qd,
                wp_inv_mass,
                float(inv_dt),
                float(min(0.95, damping * 0.45)),
                float(max_speed),
            ],
            device=self.dev,
        )
