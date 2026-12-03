import unittest

import numpy as np

from trajectory_aware_z_pairs import make_skeleton_graph


class TrajectoryCostTests(unittest.TestCase):
    def test_aligned_edges_cost_less_than_crosswise_edges(self):
        skeleton = np.zeros((12, 12), dtype=bool)
        skeleton[5, 2:10] = True
        coherence = np.ones((12, 12), dtype=np.float32)
        tangent_r = np.zeros_like(coherence)
        tangent_c = np.ones_like(coherence)
        fields = [(coherence, tangent_r, tangent_c)]
        _, graph = make_skeleton_graph(skeleton, fields, anisotropy=3)
        self.assertAlmostEqual(graph[3][4]['weight'], 1.0)

    def test_isotropic_control_ignores_orientation(self):
        skeleton = np.zeros((8, 8), dtype=bool)
        skeleton[3, 1:6] = True
        coherence = np.ones((8, 8), dtype=np.float32)
        fields = [(coherence, np.ones_like(coherence), np.zeros_like(coherence))]
        _, graph = make_skeleton_graph(skeleton, fields, anisotropy=0)
        self.assertAlmostEqual(graph[1][2]['weight'], 1.0)

    def test_misaligned_edges_get_a_higher_cost(self):
        skeleton = np.zeros((12, 12), dtype=bool)
        skeleton[2:10, 5] = True
        coherence = np.ones((12, 12), dtype=np.float32)
        tangent_r = np.zeros_like(coherence)
        tangent_c = np.ones_like(coherence)
        _, graph = make_skeleton_graph(
            skeleton, [(coherence, tangent_r, tangent_c)], anisotropy=3)
        self.assertAlmostEqual(graph[2][3]['weight'], 4.0)

    def test_empty_skeleton_returns_empty_graph(self):
        pixels, graph = make_skeleton_graph(np.zeros((5, 5), dtype=bool), [], 1)
        self.assertEqual(len(pixels), 0)
        self.assertEqual(len(graph), 0)


if __name__ == '__main__':
    unittest.main()
