import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel

from anatomy_brush import displacement, build_atlas, expression_protection, FaceAtlas


class AnatomyBrushTest(unittest.TestCase):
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
        self.assertGreater(results['muscle'][1, 0], 0)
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
        points[:] += dab('fat', -4)
        np.testing.assert_allclose(points[:3, 2], -.02)
        np.testing.assert_allclose(dab('fat', -4), 0, atol=1e-15)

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
