"""Regression coverage for Z-Anatomy registration and the sculpt entry point."""
import hashlib
import os
from pathlib import Path
import unittest

import numpy as np

from anatomy_fit import AnatomyFit, _muscle_region, _segment, _warp_runtime, constrain_soft_tissue, transfer_bone_contacts, z_anatomy_kind
from anatomy_relax import close_skin_seam, TissueRelaxation


def _exposed_fraction(bodies, skin, triangles, kind):
    wp = _warp_runtime()

    @wp.kernel
    def distance(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), result: wp.array(dtype=int)):
        i = wp.tid()
        p = points[i]
        hit = wp.mesh_query_point_sign_normal(mesh, p, .15)
        if hit.result:
            q = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
            if wp.length(p - q) * hit.sign > .002:
                result[i] = 1

    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    mesh = wp.Mesh(points=wp.array(skin, dtype=wp.vec3, device=device), indices=wp.array(np.asarray(triangles,dtype=np.int32).ravel(), dtype=int, device=device))
    vertices = np.concatenate([body.verts for body in bodies if body.kind == kind])
    points = wp.array(vertices, dtype=wp.vec3, device=device)
    flags = wp.zeros(len(vertices), dtype=int, device=device)
    wp.launch(distance, dim=len(vertices), inputs=[mesh.id, points, flags], device=device)
    return int(flags.numpy().sum()), len(vertices)


class AnatomyFitTests(unittest.TestCase):
    def test_axial_bone_transform_hits_both_joints(self):
        source = {"a": np.array([0., 0., 0.]), "b": np.array([0., 1., 0.])}
        target = {"a": np.array([3., 2., 1.]), "b": np.array([5., 2., 1.])}
        segment = _segment("a", "b", source, target, np.array([0., 0., 1.]), np.array([0., 0., 1.]), 1.)
        np.testing.assert_allclose(segment.deform(np.stack(list(source.values()))), np.stack(list(target.values())))
        self.assertGreater(np.linalg.det(segment.matrix), 0.)
        self.assertLess(np.linalg.norm(segment.matrix @ np.array([1., 0., 0.])), 1.4)

    def test_tetrahedral_embedding_reproduces_affine_map(self):
        fit = AnatomyFit.__new__(AnatomyFit)
        fit.minimum = np.array([-1., -1., -1.])
        fit.spacing = .5
        fit.shape = np.array([5, 5, 5])
        coords = np.indices(tuple(fit.shape)).transpose(1, 2, 3, 0) * fit.spacing + fit.minimum
        matrix = np.array([[1., .2, 0.], [0., 1.2, .1], [0., 0., .8]])
        translation = np.array([3., 2., 1.])
        fit.grid = coords @ matrix.T + translation
        points = np.random.default_rng(7).uniform(-.99, .99, (500, 3))
        np.testing.assert_allclose(fit.deform(points), points @ matrix.T + translation, atol=3e-7)

    def test_z_anatomy_names_classify_by_anatomy(self):
        self.assertEqual(z_anatomy_kind("humerus_l_001_humerus_002"), "bone")
        self.assertEqual(z_anatomy_kind("fibula_r_001_fibula_001"), "bone")
        self.assertEqual(z_anatomy_kind("long_head_of_biceps_brachii_l_001"), "muscle")
        self.assertEqual(z_anatomy_kind("nasal_septal_cartilage_001"), "cartilage")
        self.assertIsNone(z_anatomy_kind("subtendinous_bursa_of_sartorius_muscle_r_001"))
        self.assertEqual(z_anatomy_kind("Atlas__C1__001"), "bone")
        self.assertEqual(z_anatomy_kind("Axis__C2__001"), "bone")
        self.assertEqual(_muscle_region("gluteus_maximus_muscle_l_001"), "hip")
        self.assertEqual(_muscle_region("long_head_of_biceps_brachii_l_001"), "upper")

    def test_virtual_seam_cap_preserves_source_and_closes_boundary(self):
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        points = np.vstack((np.column_stack((.1 * np.cos(angles), np.zeros(16), .1 * np.sin(angles))), [0., -.1, 0.])).astype(np.float32)
        triangles = np.array([(i, (i+1) % 16, 16) for i in range(16)], dtype=np.int32)
        initial = points.copy()
        capped, faces = close_skin_seam(points, triangles)
        self.assertEqual(len(capped), len(points) + 1)
        self.assertEqual(len(faces), len(triangles) + 16)
        np.testing.assert_array_equal(points, initial)
        edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
        self.assertTrue(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))

    def test_muscle_contact_relaxation_accepts_only_lower_energy(self):
        wp = _warp_runtime()
        if wp is None or not wp.is_cuda_available():
            self.skipTest("CUDA Warp runtime unavailable")
        cube = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],dtype=np.float32)
        faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]],dtype=np.int32)
        left = cube * .025
        source = np.vstack((left, left + [.05,.004,.004])).astype(np.float32)
        fitted = np.vstack((left, left + [.015,.004,.004])).astype(np.float32)
        skin = cube * .2 - .08
        relax = TissueRelaxation(source, fitted, fitted.copy(), np.zeros(len(fitted),dtype=np.float32), [faces,faces+8], [8,8], 1., skin, faces, False)
        before, after = relax.relax_muscle_contacts(3)
        self.assertGreater(before[1], 0.)
        self.assertLessEqual(after[1], before[1])

    def test_bone_contact_and_skin_clearance(self):
        if _warp_runtime() is None:
            self.skipTest("Warp runtime unavailable")
        source = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
        target = source + np.array([0., 0., .1], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        points = np.array([[.2, .3, 0.]], dtype=np.float32)
        fitted, weights = transfer_bone_contacts(points, points.copy(), [(source, target, faces)], 1.)
        np.testing.assert_allclose(fitted, points + [0., 0., .1], atol=1e-6)
        self.assertAlmostEqual(float(weights[0]), 1., places=5)
        outside = np.array([[.25, .25, .008]], dtype=np.float32)
        corrected, count = constrain_soft_tissue(outside, source, faces, 1.)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(corrected, [[.25, .25, -.003]], atol=1e-6)

    @unittest.skipUnless(os.environ.get("SUBLAYER_TEST_SAMURAI_ANATOMY"), "real local assets opt-in")
    def test_samurai_body_preparation(self):
        from pxr import Gf, UsdGeom
        from cache_edit import _get_or_create_sessions, step_cache_brush
        from metahuman import load_dna

        dna = Path(r"I:/CGPROJECTS/Samurai/body.dna")
        template = Path(r"I:/AI/Sublayer/assets/ecorche/z-anatomy/z_anatomy_full.usdc")
        hashes = {p: hashlib.sha256(p.read_bytes()).digest() for p in (dna, template)}
        stage = load_dna(str(dna))
        # The graph normally establishes metre coordinates on the composed stage.
        UsdGeom.Xformable(stage.GetDefaultPrim()).AddScaleOp().Set(Gf.Vec3f(.01))
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        cfg = {"targetQuery": "/MetaHuman/body_lod0_mesh_0", "ecorchePath": str(template)}
        camera = {"origin": (0., .9, 3.), "forward": (0., 0., -1.), "right": (1., 0., 0.), "up": (0., 1., 0.), "aspect": 1., "tan_half_fov": .414}
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(cfg["targetQuery"]))
        original_points = np.asarray(mesh.GetPointsAttr().Get()).copy()
        updates = step_cache_brush(stage, cfg, {"tool": "fat", "anatomyPrepare": True}, camera, write_usd=False)
        self.assertEqual(updates, [])
        _, session = _get_or_create_sessions(stage, cfg, 0.)[0]
        self.assertIsNotNone(session.newton_tissue)
        solver = session.newton_tissue
        self.assertTrue(session.anatomy_atlas.is_body)
        self.assertGreater(len(solver.ecorche_bodies), 350)
        self.assertGreater(sum(body.kind == "bone" for body in solver.ecorche_bodies), 100)
        self.assertGreater(sum(body.kind == "muscle" for body in solver.ecorche_bodies), 200)
        self.assertTrue(all(body.is_registered for body in solver.ecorche_bodies))
        self.assertIsNotNone(solver._anatomical_bone_mesh)
        self.assertIsNotNone(solver.ecorche_fat_depth)
        self.assertTrue(np.isfinite(solver.evaluate_skin()).all())
        for kind, limit in (("muscle", .005), ("bone", .035)):
            exposed, total = _exposed_fraction(solver.ecorche_bodies, session.anatomy_atlas.rest, session.tris, kind)
            print(f"Samurai body {kind}: {exposed}/{total} samples over 2 mm outside the skin")
            self.assertLess(exposed / total, limit)
        humerus = next(b for b in solver.ecorche_bodies if b.name.startswith("humerus_l_"))
        for name in ("upperarm_l", "lowerarm_l"):
            joint = session.anatomy_joint_frames[name][3, :3]
            self.assertLess(np.linalg.norm(humerus.verts - joint, axis=1).min(), .035)
        np.testing.assert_array_equal(np.asarray(mesh.GetPointsAttr().Get()), original_points)
        for path, digest in hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)
        print(f"Samurai: {len(solver.ecorche_bodies)} fitted meshes, {solver.n_tets} tissue tetrahedra, actual bone BVH ready")

    @unittest.skipUnless(os.environ.get("SUBLAYER_TEST_SAMURAI_GROWTH"), "real linked Samurai growth opt-in")
    def test_samurai_fat_regrowth_and_muscle_contact_growth(self):
        from cache_edit import prepared_anatomy_sessions, step_cache_brush
        from usd_graph import _load_sublayer_project_graph, compile_graph

        graph = _load_sublayer_project_graph(r"I:/CGPROJECTS/Samurai/Anatomy Sculptor.sublayer", follow_pin=True)
        cfg = next(n["cacheEdit"] for n in graph["nodes"] if n.get("operation") == "cache_edit")
        cfg.update(simEnabled=False, layers=[], activeLayerId="", targetQuery="/Scene/MetaHuman/Body/body_lod0_mesh_0",
                   ecorchePath=r"I:/AI/Sublayer/assets/ecorche/z-anatomy/z_anatomy_full.usdc")
        stage, _, _ = compile_graph(graph, frame=1.)
        camera = {"origin": (0., .9, 3.), "forward": (0., 0., -1.), "right": (1., 0., 0.), "up": (0., 1., 0.), "aspect": 1., "tan_half_fov": .414}
        step_cache_brush(stage, cfg, {"tool": "fat", "anatomyPrepare": True}, camera, frame=1., write_usd=False)
        solver = prepared_anatomy_sessions(stage, cfg, 1.)[0].newton_tissue
        self.assertTrue(solver.cage.get("is_conforming"))
        before = solver._fat_target_depth.copy()
        n = len(before)
        used = np.zeros(n, dtype=bool)
        used[solver.cage_tets.ravel() % n] = True
        abdomen_ids = [i for i, name in enumerate(solver.atlas.fat_pad_names)
                       if "epigastric" in name or "infraumbilical" in name]
        abdomen = np.max(solver.atlas.fat_pads[:, abdomen_ids], axis=1)[solver.nearest_skin[:n]] > .2
        skin = solver.apply_global_and_solve("fat", -30., substeps=3)
        self.assertTrue(np.isfinite(skin).all())
        self.assertTrue(np.any(solver._fat_target_depth < before - .0001))
        lean = (solver._fat_target_depth < .0005) & abdomen & used & ~solver.pinned[:n]
        self.assertTrue(np.any(lean))
        before = solver._fat_target_depth.copy()
        skin = solver.apply_global_and_solve("fat", 5., substeps=3)
        self.assertTrue(np.isfinite(skin).all())
        self.assertTrue(np.any(lean & (solver._fat_target_depth > before + .0001)))
        fat = solver.conforming_fat_preview()
        self.assertIsNotNone(fat)
        self.assertTrue(np.isfinite(fat.verts).all())
        self.assertGreater(len(fat.tris), 0)
        # The live UI path must advance more than one frame and preserve
        # momentum; a frozen cage previously passed a finite-geometry check.
        displayed = fat.verts.copy()
        motions = []
        for _ in range(4):
            previous = solver.state_0.particle_q.numpy().copy()
            step_cache_brush(stage, cfg, {"tool": "fat", "anatomyRelax": True,
                                         "anatomyGravity": 1.0, "simSubsteps": 6}, camera, frame=1., write_usd=False)
            current = solver.state_0.particle_q.numpy()
            motions.append(float(np.linalg.norm(current - previous, axis=1).max()))
        self.assertGreater(max(motions[1:]), .0001)
        self.assertGreater(np.linalg.norm(solver.conforming_fat_preview().verts - displayed, axis=1).max(), .0001)
        solver.reset_to_rest()
        muscles = [b for b in solver.ecorche_bodies if b.kind == "muscle"]
        original = [b.verts.copy() for b in muscles]
        biceps = next(b for b in muscles if "biceps_brachii" in b.name)
        hit = solver.atlas.rest[np.argmin(np.linalg.norm(solver.atlas.rest - biceps.center, axis=1))]
        skin = solver.paint_muscle_and_solve(hit, .12, .5, substeps=3)
        self.assertTrue(np.isfinite(skin).all())
        self.assertTrue(any(np.max(np.linalg.norm(b.verts - old, axis=1)) > 1e-5 for b, old in zip(muscles, original)))
        solver.reset_to_rest()
        progress = []
        fat_before = solver.conforming_fat_preview().verts.copy()
        depth_before = solver._fat_target_depth.copy()
        skin = solver.apply_global_and_solve("muscle", .3, substeps=3, progress=progress.append)
        self.assertTrue(np.isfinite(skin).all())
        self.assertTrue(any(np.max(np.linalg.norm(b.verts - old, axis=1)) > 1e-5 for b, old in zip(muscles, original)))
        self.assertTrue(any("1/" in message for message in progress))
        self.assertEqual(progress[-1], "Solving skin and tissue deformation")
        self.assertGreater(np.linalg.norm(solver.conforming_fat_preview().verts - fat_before, axis=1).max(), .0001)
        np.testing.assert_allclose(solver._fat_target_depth, depth_before, atol=1e-6, rtol=0)
        solver.reset_to_rest()
        solver.apply_global_and_solve("fat", -30., substeps=3)
        zero = solver._fat_target_depth < .0005
        fine_zero = np.sum(zero[solver.skin_tet_v] * solver.skin_bary, axis=1) > .99
        before_skin = solver.evaluate_skin()
        before_depth = solver._fat_target_depth.copy()
        skin = solver.apply_global_and_solve("muscle", .3, substeps=3)
        self.assertTrue(np.any(fine_zero & (np.linalg.norm(skin - before_skin, axis=1) > .0001)))
        np.testing.assert_allclose(solver._fat_target_depth, before_depth, atol=1e-6, rtol=0)

    @unittest.skipUnless(os.environ.get("SUBLAYER_TEST_SAMURAI_ANATOMY"), "real local assets opt-in")
    def test_samurai_head_fitting_from_full_template(self):
        from pxr import Gf, UsdGeom
        from anatomy_brush import build_atlas
        from cache_edit import _get_or_create_sessions, _recompute_normals_cpu
        from ecorche_scene import load_external_ecorche
        from metahuman import load_dna

        stage = load_dna(r"I:/CGPROJECTS/Samurai/head.dna")
        UsdGeom.Xformable(stage.GetDefaultPrim()).AddScaleOp().Set(Gf.Vec3f(.01))
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        prim, session = _get_or_create_sessions(stage, {"targetQuery": "/MetaHuman/head_lod0_mesh_0"}, 0.)[0]
        points = session.pos_world.copy()
        atlas = build_atlas(prim, points, _recompute_normals_cpu(points, session.tris), session.anatomy_joint_frames)
        atlas.triangles = session.tris.reshape(-1, 3)
        fitted = load_external_ecorche(r"I:/AI/Sublayer/assets/ecorche/z-anatomy/z_anatomy_full.usdc", atlas)
        self.assertGreater(len(fitted), 100)
        self.assertTrue(all(b.is_registered for b in fitted))
        self.assertTrue(any(b.name.startswith("mandible_") and b.kind == "bone" for b in fitted))
        self.assertTrue(any(b.name.startswith("atlas__c1") and b.kind == "bone" for b in fitted))
        self.assertTrue(any(b.name.startswith("axis__c2") and b.kind == "bone" for b in fitted))
        self.assertFalse(any(b.name.startswith(("femur_", "humerus_", "tibia_")) for b in fitted))
        self.assertTrue(all(np.isfinite(b.verts).all() for b in fitted))
        for kind, limit in (("muscle", .005), ("bone", .055)):
            exposed, total = _exposed_fraction(fitted, points, session.tris, kind)
            print(f"Samurai head {kind}: {exposed}/{total} samples over 2 mm outside the skin")
            self.assertLess(exposed / total, limit)
        print(f"Samurai head: {len(fitted)} scoped fitted bone and soft-tissue meshes")


if __name__ == "__main__":
    unittest.main()
