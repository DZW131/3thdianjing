import unittest

import numpy as np

from public_sarcomere_geometry import parameter_stability_edges


class PublicSarcomereGeometryTests(unittest.TestCase):
    def test_straight_periodic_chain_has_stable_local_edges(self):
        points = np.array([[i * 2.4, 0.0, 0.0] for i in range(5)])
        normals = np.tile([1.0, 0.0, 0.0], (len(points), 1))
        rows = parameter_stability_edges(points, normals)
        stable = {(r["node_i"], r["node_j"]) for r in rows if r["support"] >= 0.75}
        self.assertEqual(stable, {(0, 1), (1, 2), (2, 3), (3, 4)})

    def test_parallel_bundle_does_not_cross_when_same_track_is_clear(self):
        points = np.array([[x, y, 0.0] for y in (0.0, 0.4) for x in (0.0, 2.4, 4.8)])
        normals = np.tile([1.0, 0.0, 0.0], (len(points), 1))
        rows = parameter_stability_edges(points, normals)
        stable = {(r["node_i"], r["node_j"]) for r in rows if r["support"] >= 0.75}
        expected = {(0, 1), (1, 2), (3, 4), (4, 5)}
        self.assertEqual(stable, expected)

    def test_input_shape_and_zero_normals_are_rejected(self):
        with self.assertRaises(ValueError):
            parameter_stability_edges([[0, 0]], [[1, 0, 0]])
        with self.assertRaises(ValueError):
            parameter_stability_edges([[0, 0, 0]], [[0, 0, 0]])


if __name__ == "__main__":
    unittest.main()
