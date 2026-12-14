import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel

from anatomy_brush import displacement, facial_regions


class AnatomyBrushTest(unittest.TestCase):
    def test_skin_regions(self):
        stage = Usd.Stage.CreateInMemory()
        skeleton = UsdSkel.Skeleton.Define(stage, '/Rig')
        skeleton.CreateJointsAttr(['head', 'head/FACIAL_L_CheekOuter', 'head/FACIAL_C_Jaw'])
        prim = UsdGeom.Mesh.Define(stage, '/Skin').GetPrim()
        self.assertIsNone(facial_regions(prim, 2))
        binding = UsdSkel.BindingAPI.Apply(prim)
        binding.CreateSkeletonRel().SetTargets(['/Rig'])
        binding.CreateJointIndicesPrimvar(False, 2).Set([0, 1, 1, 2])
        binding.CreateJointWeightsPrimvar(False, 2).Set([0.5, 0.5, 0.25, 0.75])
        np.testing.assert_allclose(facial_regions(prim, 2), [[0.5, 0, 0], [0.25, 0.75, 0]])
        self.assertIsNone(facial_regions(prim, 3))

    def test_profiles_and_protection(self):
        points = np.zeros((5, 3), dtype=np.float32)
        points[:, 0] = [0, 0.2, 0.3, 0.4, 2]
        normals = np.array([[0, 0, 1], [0.6, 0, 0.8], [0, 0, 1],
                            [0, 0, -1], [0, 0, 1]], dtype=np.float32)
        regions = np.tile(np.array([0.3, 0.6, 0], dtype=np.float32), (5, 1))
        mask = np.array([0, 0, 1, 0, 0], dtype=np.float32)
        results = {}
        for tool in ('muscle', 'fat', 'bone'):
            def dab(strength):
                return displacement(tool, regions, points, normals, points[0], 1,
                                    strength, mask, -normals[0])
            results[tool] = dab(1)
            np.testing.assert_allclose(dab(-1), -results[tool])
            np.testing.assert_array_equal(results[tool][2:], 0)
        self.assertGreater(results['fat'][1, 0], results['muscle'][1, 0])
        self.assertGreater(results['muscle'][1, 0], 0)
        self.assertEqual(results['bone'][1, 0], 0)
        self.assertGreater(results['bone'][1, 2], 0)
