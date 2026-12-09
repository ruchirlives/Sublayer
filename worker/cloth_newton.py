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

    newton_sync_mask_kernel = _sync_mask
    newton_apply_pin_targets_kernel = _apply_pin_targets
    newton_apply_wind_kernel = _apply_wind
    newton_apply_brush_kernel = _apply_brush
    newton_damp_clamp_vel_kernel = _damp_clamp_vel
    newton_update_vel_after_collider_kernel = _update_vel_after_collider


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
    density = 0.25 / (us * us)
    # Exponential stiffness curves: responsive across [0..1] with stiff woven cloth near 0.95-1.0
    tri_ke = (100.0 * (10.0 ** (3.3 * s))) if s > 1.0e-4 else 10.0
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
        self._wp_gravity_scratch = wp.zeros(1, dtype=wp.vec3, device=dev)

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
    ):
        """Run one Newton VBD cloth simulation substep + animated collider push-out on GPU."""
        wp = self.wp
        inv_dt = 1.0 / max(1.0e-6, float(dt))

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

        # 4. Enforce animated body collider push-out (deforming skinned character mesh BVH)
        if collider_mesh_id is not None:
            wp.copy(self._wp_pre_col, self.state_0.particle_q)
            wp.launch(
                ck.cloth_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_pre_col,
                    wp_inv_mass,
                    collider_mesh_id,
                    float(margin),
                    float(friction),
                    float(max_query_dist),
                ],
                device=self.dev,
            )
            wp.launch(
                newton_update_vel_after_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_pre_col,
                    self.state_0.particle_qd,
                    self.model.particle_flags,
                    float(inv_dt),
                    float(friction),
                    float(max_speed),
                ],
                device=self.dev,
            )

        # 5. Velocity damping & stability speed cap
        eff_damp = min(0.95, float(damping) * (0.45 if is_settle else 0.25))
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
    ):
        """Run one Newton VBD interactive cloth brush substep (`Cloth Drag`, `Cloth Relax`, `Cloth Push`)."""
        wp = self.wp
        inv_dt = 1.0 / max(1.0e-6, float(dt))

        # Only Cloth Relax (mode == 1) uses gravity; Drag & Push use zero gravity
        if mode == 1:
            self.set_gravity(g_vec[0], g_vec[1], g_vec[2])
        else:
            self.set_gravity(0.0, 0.0, 0.0)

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

        if collider_mesh_id is not None:
            wp.copy(self._wp_pre_col, self.state_0.particle_q)
            wp.launch(
                ck.cloth_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_pre_col,
                    wp_inv_mass,
                    collider_mesh_id,
                    float(margin),
                    float(friction),
                    float(max_query_dist),
                ],
                device=self.dev,
            )
            wp.launch(
                newton_update_vel_after_collider_kernel,
                dim=self.n_verts,
                inputs=[
                    self.state_0.particle_q,
                    self._wp_pre_col,
                    self.state_0.particle_qd,
                    self.model.particle_flags,
                    float(inv_dt),
                    float(friction),
                    float(max_speed),
                ],
                device=self.dev,
            )

        wp.launch(
            newton_damp_clamp_vel_kernel,
            dim=self.n_verts,
            inputs=[
                self.state_0.particle_qd,
                self.model.particle_flags,
                float(min(0.95, damping * 0.5)),
                float(max_speed),
            ],
            device=self.dev,
        )
