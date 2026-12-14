import unittest

import numpy as np

from cache_symmetry import mirror_delta, mirror_pairs


class CacheSymmetryTest(unittest.TestCase):
    def test_pairs_use_rest_mesh_and_reject_unmatched_points(self):
        rest = np.array([[-1., 0, 0], [1., 0, 0], [0., 0, 0], [1., 1, 0]])
        np.testing.assert_array_equal(mirror_pairs(rest), [1, 0, 2, -1])

    def test_reflects_rest_delta_into_the_other_posed_frame(self):
        pairs = np.array([1, 0, 2])
        frames = np.array([np.eye(3), [[0., 1, 0], [-1, 0, 0], [0, 0, 1]], np.eye(3)])
        delta = np.array([[1., 0, 0], [0, 0, 0], [1, 2, 0]])
        result = mirror_delta(delta, pairs, frames, np.linalg.inv(frames), np.array([0, .5, 0]))
        np.testing.assert_allclose(result, [[1, 0, 0], [0, -.5, 0], [0, 2, 0]])
        np.testing.assert_allclose(mirror_delta(np.array([-.5, -.2, .1]), pairs), [-.5, -.5, .1])
