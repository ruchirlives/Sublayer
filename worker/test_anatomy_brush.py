import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel

from anatomy_brush import displacement, build_atlas, expression_protection, FaceAtlas


class AnatomyBrushTest(unittest.TestCase):
    def test_tissue_solve_blends_over_multiple_edges_and_holds_the_boundary(self):
        from anatomy_brush import _solve_influence

        # A connected strip plus a separate strip inside the brush footprint.
        radial = np.array([0., .25, .55, .8, 1., .1, .3])
        weight = np.array([1., 0, 0, 0, 1, 1, 1])
        adjacency = (np.array([0, 1, 3, 5, 7, 8, 9, 10]),
                     np.array([1, 0, 2, 1, 3, 2, 4, 3, 6, 5]))
        mobility = np.ones(len(weight))
        solved = _solve_influence(weight, radial, mobility, 0, adjacency)
        self.assertTrue(np.all(np.diff(solved[:5]) < 0))
        np.testing.assert_array_equal(solved[4:], 0)
        mobility[1] = 0
        blocked = _solve_influence(weight, radial, mobility, 0, adjacency)
        np.testing.assert_array_equal(blocked[1:], 0)

    def test_feather_follows_mesh_edges_and_respects_brush_gates(self):
        points = np.array([[0., 0, 0], [.1, 0, 0], [.2, 0, 0], [.1, .01, 0], [1, 0, 0]])
        normals = np.tile([0., 0, 1], (5, 1))
        regions = np.zeros((5, 3))
        regions[0, 0] = 1
        atlas = FaceAtlas(points.copy(), normals, regions, regions.copy(),
                          np.zeros((3, 3)), np.ones(5))
        adjacency = (np.array([0, 3, 4, 5, 5, 6]), np.array([1, 2, 4, 0, 0, 0]))
        delta = displacement('muscle', atlas, points, normals, points[0], 1,
                             1, np.array([0, 0, 1, 0, 0]), None, adjacency=adjacency)
        self.assertGreater(delta[0, 2], delta[1, 2])
        self.assertGreater(delta[1, 2], 0)
        np.testing.assert_array_equal(delta[2:], 0)

    def test_muscle_picks_weak_tissue_across_a_skin_weight_gap(self):
        points = np.array([[0., 0, 0], [.008, 0, 0], [.004, .007, 0],
                           [.002, 0, .001]])
        normals = np.tile([0., 0, 1], (4, 1))
        regions = np.zeros((4, 3))
        regions[:, 0] = [0, .2, .25, 1]
        atlas = FaceAtlas(points, normals, regions, regions.copy(), np.zeros((3, 3)),
                          np.array([.004, .008, .008, .008]))
        adjacency = (np.array([0, 2, 4, 6, 6]), np.array([1, 2, 0, 2, 0, 1]))
        delta = displacement('muscle', atlas, points, normals, points[0], .04,
                             1, np.zeros(4), None, adjacency=adjacency)
        self.assertGreater(delta[0, 2], 0.00004)
        self.assertGreater(delta[2, 2], 0.0002)
        np.testing.assert_array_equal(delta[3], 0)

    def test_fat_sags_along_surface_with_bounded_stroke_buildup(self):
        rest = np.zeros((1, 3))
        normals = np.array([[0., 0, 1]])
        regions = np.array([[1., 0, 0]])
        atlas = FaceAtlas(rest, normals, regions, regions.copy(), np.zeros((3, 3)), np.ones(1))
        for gravity, expected in (((0, -1, 0), -.15), ((0, 0, -1), 0)):
            points = rest.copy()
            for _ in range(100):
                points += displacement('fat', atlas, points, normals, points[0], 1,
                                       1, np.zeros(1), None, stroke_start=rest, gravity=gravity)
            self.assertGreater(points[0, 2], .15)
            self.assertLessEqual(points[0, 2], .18)
            self.assertAlmostEqual(points[0, 1] / points[0, 2], expected)

    def test_neck_fat_deposits_more_volume_downhill_and_fades_at_the_edge(self):
        from anatomy_brush import fit_atlas

        points = np.array([[0., 0, 0], [0., .025, 0], [0., -.025, 0],
                           [.03, 0, 0], [.1, 0, 0]])
        normals = np.tile([0., 0, 1], (len(points), 1))
        atlas = fit_atlas(points, normals, ["head", "FACIAL_C_12IPV_NeckB1"],
                          np.array([[1], [1], [1], [1], [0]]), np.full((5, 1), .4))
        adjacency = (np.array([0, 3, 4, 5, 6, 6]), np.array([1, 2, 3, 0, 0, 0]))
        self.assertIsNotNone(atlas)
        self.assertFalse(atlas.regions.any())
        down = displacement("fat", atlas, points, normals, points[0], .05, 1,
                            np.zeros(5), None, gravity=(0, -1, 0), adjacency=adjacency)
        up = displacement("fat", atlas, points, normals, points[0], .05, 1,
                          np.zeros(5), None, gravity=(0, 1, 0), adjacency=adjacency)
        self.assertGreater(down[2, 2], 1.5 * down[1, 2])
        self.assertLess(down[0, 1], -.35 * down[0, 2])
        np.testing.assert_allclose(up[[2, 1], 2], down[[1, 2], 2])
        np.testing.assert_array_equal(down[4], 0)

    def test_viewport_muscle_crosses_weight_gap_and_wide_fat_stays_within_depth(self):
        from cache_edit import reset_cache_sessions, step_cache_brush

        self.addCleanup(reset_cache_sessions)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        mesh = UsdGeom.Mesh.Define(stage, "/Cheek")
        mesh.CreatePointsAttr([(-.1, -.1, 0), (.1, -.1, 0), (.1, .1, 0),
                               (-.1, .1, 0), (0, 0, 0)])
        mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4])
        binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        binding.CreateJointsAttr(["FACIAL_L_Cheek"])
        binding.CreateJointIndicesPrimvar(False, 1).Set([0] * 5)
        binding.CreateJointWeightsPrimvar(False, 1).Set([1] * 5)
        camera = {
            "origin": (0, 0, 2), "forward": (0, 0, -1),
            "right": (1, 0, 0), "up": (0, 1, 0), "aspect": 1, "tan_half_fov": .414,
        }

        def stroke(stroke_id, invert=False, tool="fat"):
            return step_cache_brush(stage, {"targetQuery": "/Cheek"},
                                    {"tool": tool, "radius": 3., "strength": 1.,
                                     "newStroke": True, "strokeId": stroke_id,
                                     "invert": invert}, camera)

        original = mesh.GetPointsAttr().Get()
        weights = binding.GetJointWeightsPrimvar()
        weights.Set([1, 1, 1, 1, 0])
        muscle = stroke(1, tool="muscle")
        self.assertEqual(len(muscle), 1)
        self.assertGreater(muscle[0][1][4, 2], 0)

        reset_cache_sessions()
        mesh.GetPointsAttr().Set(original)
        weights.Set([1] * 5)
        first = stroke(1)
        self.assertEqual(len(first), 1)
        self.assertGreater(first[0][1][4, 2], 0)
        for stroke_id in range(2, 41):
            stroke(stroke_id)
        points = np.asarray(mesh.GetPointsAttr().Get())
        depth = np.hypot(.2, .2) * (.025 + .055)
        self.assertLessEqual(float(points[:, 2].max()), depth + 1e-6)
        self.assertLess(points[4, 1], 0)
        self.assertLess(stroke(41, invert=True)[0][1][4, 2], points[4, 2])

    def test_skin_regions(self):
        rest = np.array([[0., 0, 0], [1., 0, 0]])
        normals = np.tile([0., 0, 1], (2, 1))
        stage = Usd.Stage.CreateInMemory()
        skeleton = UsdSkel.Skeleton.Define(stage, '/Rig')
        skeleton.CreateJointsAttr(['head', 'head/FACIAL_L_CheekOuter', 'head/FACIAL_C_Jaw'])
        prim = UsdGeom.Mesh.Define(stage, '/Skin').GetPrim()
        self.assertIsNone(build_atlas(prim, rest, normals))
        binding = UsdSkel.BindingAPI.Apply(prim)
        binding.CreateSkeletonRel().SetTargets(['/Rig'])
        binding.CreateJointIndicesPrimvar(False, 2).Set([0, 1, 1, 2])
        binding.CreateJointWeightsPrimvar(False, 2).Set([0.5, 0.5, 0.25, 0.75])
        np.testing.assert_allclose(build_atlas(prim, rest, normals).regions, [[0.5, 0, 0], [0.25, 0.75, 0]])
        self.assertIsNone(build_atlas(prim, np.zeros((3, 3)), np.zeros((3, 3))))

    def test_profiles_and_protection(self):
        points = np.zeros((5, 3), dtype=np.float32)
        points[:, 0] = [0, 0.2, 0.3, 0.4, 2]
        normals = np.array([[0, 0, 1], [0.6, 0, 0.8], [0, 0, 1],
                            [0, 0, -1], [0, 0, 1]], dtype=np.float32)
        regions = np.tile(np.array([0.3, 0.6, 0], dtype=np.float32), (5, 1))
        mask = np.array([0, 0, 1, 0, 0], dtype=np.float32)
        atlas = FaceAtlas(points.copy(), normals, regions, regions.copy(),
                          np.zeros((3, 3)), np.ones(5))
        results = {}
        for tool in ('muscle', 'fat', 'bone'):
            def dab(strength):
                return displacement(tool, atlas, points, normals, points[0], 1,
                                    strength, mask, -normals[0])
            results[tool] = dab(1)
            np.testing.assert_allclose(dab(-1), -results[tool])
            np.testing.assert_array_equal(results[tool][2:], 0)
        self.assertGreater(results['fat'][1, 0], results['muscle'][1, 0])
        self.assertGreater(results['muscle'][1, 2], 0)
        self.assertLess(results['muscle'][1, 0], 0)
        self.assertEqual(results['bone'][1, 0], 0)
        self.assertGreater(results['bone'][1, 2], 0)

    def test_axis_compartments_and_floor(self):
        points = np.array([[0., 0, 0], [.25, 0, 0], [0, .25, 0], [0, -.25, 0]])
        normals = np.tile([0., 0, 1], (4, 1))
        regions = np.tile([1., 0, 0], (4, 1))
        atlas = FaceAtlas(points.copy(), normals, regions,
                          np.array([[1., 0], [1, 0], [1, 0], [0, 1]]),
                          np.array([[1., 0, 0], [0, 0, 0]]), np.full(4, .02))
        def dab(tool, strength):
            return displacement(tool, atlas, points, normals, points[0],
                                1, strength, np.zeros(4), None)
        muscle = dab('muscle', 1)
        self.assertGreater(muscle[1, 2], muscle[2, 2])
        self.assertEqual(dab('fat', 1)[3, 2], 0)
        for _ in range(4):
            points[:] += dab('fat', -4)
        np.testing.assert_allclose(points[:3, 2], -.02)
        np.testing.assert_allclose(dab('fat', -4), 0, atol=1e-15)

    def test_muscle_resizes_cross_sections_and_keeps_attachments_fixed(self):
        ring = np.array([[0., 1, 0], [0., 0, 1], [0., -1, 0], [0., 0, -1]])
        normals = np.tile(ring, (5, 1))
        points = normals * .04
        points[:, 0] = np.repeat([-.2, -.1, 0., .1, .2], 4)
        regions = np.tile([1., 0, 0], (len(points), 1))
        attachments = np.repeat([0., .5, 1., .5, 0.], 4).reshape(-1, 1)
        atlas = FaceAtlas(points, normals, regions, regions[:, :1],
                          np.array([[1., 0, 0]]), np.full(len(points), .02),
                          attachment_weights=attachments)
        outward = displacement('muscle', atlas, points, normals, points[8], .3, 1,
                               np.zeros(len(points)), None)
        inward = displacement('muscle', atlas, points, normals, points[8], .3, -1,
                              np.zeros(len(points)), None)
        np.testing.assert_array_equal(outward[:, 0], 0)
        np.testing.assert_array_equal(outward[np.r_[:4, 16:20]], 0)
        np.testing.assert_allclose(inward, -outward)
        radial_growth = np.sum(outward * normals, axis=1).reshape(5, 4)
        self.assertTrue(np.all(radial_growth[2] > radial_growth[1]))
        self.assertTrue(np.all(radial_growth[1] > 0))

    def test_expression_protection_uses_sparse_contact_targets(self):
        stage = Usd.Stage.CreateInMemory()
        prim = UsdGeom.Mesh.Define(stage, '/Skin').GetPrim()
        binding = UsdSkel.BindingAPI.Apply(prim)
        blink = UsdSkel.BlendShape.Define(stage, '/Blink')
        blink.CreatePointIndicesAttr([1, 3])
        blink.CreateOffsetsAttr([(0, 0, 1), (0, 0, .125)])
        binding.CreateBlendShapesAttr(['eyeBlinkLeft'])
        binding.CreateBlendShapeTargetsRel().SetTargets(['/Blink'])
        np.testing.assert_allclose(expression_protection(prim, 4), [0, 1, 0, .25])
        binding.GetBlendShapesAttr().Set(['mouthSmileLeft'])
        np.testing.assert_array_equal(expression_protection(prim, 4), 0)

    def test_attachment_taper_and_cartilage_are_local(self):
        from anatomy_brush import fit_atlas

        points = np.array([[-1., 0, 0], [0., 0, 0], [1., 0, 0], [0., .5, 0]])
        normals = np.tile([0., 0, 1], (4, 1))
        atlas = fit_atlas(points, normals, ['FACIAL_L_Cheek', 'FACIAL_C_NoseTip'],
                          np.array([[0], [0], [0], [1]]), np.ones((4, 1)))
        muscle = displacement('muscle', atlas, points, normals, points[1],
                              3, 1, np.zeros(4), None)
        np.testing.assert_array_equal(muscle[[0, 2, 3]], 0)
        self.assertGreater(muscle[1, 2], 0)
        cartilage = displacement('cartilage', atlas, points, normals, points[3],
                                 3, 1, np.zeros(4), None)
        np.testing.assert_array_equal(cartilage[:3], 0)
        self.assertGreater(cartilage[3, 2], 0)

    def test_cartilage_constrains_other_brushes_in_both_directions(self):
        points = np.array([[0., 0, 0], [.2, 0, 0], [0, .2, 0], [-.2, 0, 0]])
        normals = np.tile([0., 0, 1], (4, 1))
        regions = np.tile([0., 1, 0], (4, 1))
        atlas = FaceAtlas(points.copy(), normals, regions, np.ones((4, 1)),
                          np.zeros((1, 3)), np.ones(4))
        for tool in ('muscle', 'fat', 'bone'):
            for strength in (1, -1):
                with self.subTest(tool=tool, strength=strength):
                    atlas.cartilage = None
                    baseline = displacement(tool, atlas, points, normals, points[0],
                                            1, strength, np.zeros(4), None)
                    atlas.cartilage = np.array([0., 0., .5, 1.])
                    constrained = displacement(tool, atlas, points, normals, points[0],
                                               1, strength, np.zeros(4), None)
                    expected = .25 if tool == 'bone' else .5
                    np.testing.assert_allclose(constrained[:2], baseline[:2])
                    np.testing.assert_allclose(constrained[2], baseline[2] * expected)
                    np.testing.assert_array_equal(constrained[3], 0)

    def test_upper_arm_atlas_follows_pose_and_isolates_elbow(self):
        from anatomy_brush import fit_body

        straight = np.array([[.5, .1, 0], [.5, -.1, 0], [1, .1, 0], [1.5, 0, 0]])
        normals = np.tile([0., 0, 1], (4, 1))
        joints = ['upperarm_l', 'lowerarm_l']
        ids = np.array([[0], [0], [1], [1]])
        for rotation in (np.eye(3), np.array([[0., 1, 0], [-1., 0, 0], [0., 0, 1]])):
            with self.subTest(rotation=rotation):
                points = straight @ rotation
                # Bring the forearm up in the second pose.
                if rotation[0, 1]:
                    points[-1] = points[2] + [.5, 0, 0]
                upper, lower = np.eye(4), np.eye(4)
                upper[:3, :3] = rotation
                lower[3, :3] = [1., 0, 0] @ rotation
                atlas = fit_body(points, normals, joints, ids, np.ones((4, 1)),
                                 dict(zip(joints, (upper, lower))))
                np.testing.assert_allclose(atlas.axes[0], rotation[0])
                for tool, hit in (('muscle', 0), ('fat', 0), ('bone', 2), ('cartilage', 2)):
                    edit = displacement(tool, atlas, points, normals, points[hit],
                                        .8, 1, np.zeros(4), None)
                    self.assertGreater(edit[hit, 2], 0)
                    np.testing.assert_array_equal(edit[-1], 0)

    def test_body_regions_respect_joint_support_and_missing_pairs(self):
        from anatomy_brush import fit_body

        for proximal, distal, joint_has_cartilage in (
            ('thigh_l', 'calf_l', True),
            ('calf_r', 'foot_r', True),
            ('foot_l', 'ball_l', True),
            ('lowerarm_r', 'hand_r', True),
            ('hand_l', 'middle_01_l', True),
            ('index_01_r', 'index_02_r', True),
            ('pelvis', 'spine_01', False),
            ('spine_03', 'spine_04', False),
            ('neck_02', 'head', False),
        ):
            with self.subTest(proximal=proximal):
                rest = np.array([[.5, .1, 0], [1., .1, 0], [.5, -.1, 0]])
                normals = np.tile([0., 0, 1], (3, 1))
                end = np.eye(4)
                end[3, 0] = 1
                args = (rest, normals, [proximal, distal, 'unrelated'],
                        np.arange(3).reshape(-1, 1), np.ones((3, 1)))
                atlas = fit_body(*args, {proximal: np.eye(4), distal: end})
                self.assertGreater(atlas.regions[0, 0], 0)
                self.assertGreater(atlas.bone[1], 0)
                self.assertEqual(bool(atlas.cartilage[1]), joint_has_cartilage)
                self.assertEqual(atlas.regions[2, 0], 0)
                self.assertIsNone(fit_body(*args, {proximal: np.eye(4)}))
