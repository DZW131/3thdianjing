import unittest

import numpy as np

from sarcgraph_physical_constraints import (
    contact_on_z,
    count_boundary_crossings,
    score_sarcgraph_edges,
)


def zrow(particle, y):
    return dict(particle=particle, x=20., y=float(y),
                p1_x=14., p1_y=float(y), p2_x=26., p2_y=float(y))


class SarcGraphPhysicalConstraintTests(unittest.TestCase):
    def test_candidate_axis_splits_long_z_into_local_contact(self):
        point, residual, method = contact_on_z(np.array([10., 20.]),
                                               np.array([50., 20.]),
                                               np.array([30., 10.]),
                                               np.array([30., 30.]))
        np.testing.assert_allclose(point, [30., 20.])
        self.assertEqual(residual, 0.)
        self.assertEqual(method, 'intersection')

    def test_nearest_fallback_returns_point_on_fragmented_z_segment(self):
        point, residual, method = contact_on_z(np.array([10., 20.]),
                                               np.array([50., 20.]),
                                               np.array([30., 25.]),
                                               np.array([30., 35.]))
        np.testing.assert_allclose(point, [30., 25.])
        self.assertAlmostEqual(residual, np.sqrt(425.))
        self.assertEqual(method, 'nearest_segment_fallback')

    def test_texture_and_spacing_follow_sarcgraph_centroid_axis(self):
        tangent = np.zeros((64, 64, 2), np.float32)
        tangent[:] = np.array([1., 2.], np.float32) / np.sqrt(5.)
        quality = np.ones((64, 64), np.float32)
        z_rows = [
            dict(particle=0, x=10., y=10., p1_x=10., p1_y=15., p2_x=10., p2_y=17.),
            dict(particle=1, x=50., y=30., p1_x=30., p1_y=28., p2_x=30., p2_y=32.),
        ]
        edges = [dict(sarc_id=0, length=50., zdiscs='0,1')]
        row = score_sarcgraph_edges(edges, z_rows, tangent, quality, scale=1.)[0]
        self.assertAlmostEqual(row['texture_direction_alignment'], 1.)
        self.assertAlmostEqual(row['candidate_axis_length_grid_px'], np.sqrt(2000.))

    def test_texture_curve_crossings_are_reported_as_soft_warning(self):
        boundary = [dict(track_id=2, points_rc_grid=[[8, 15], [32, 15]])]
        count, ids = count_boundary_crossings(np.array([20., 5.]), np.array([20., 25.]), boundary)
        self.assertEqual(count, 1)
        self.assertEqual(ids, [2])

    def test_sarcgraph_edges_are_preserved_and_direction_scored(self):
        h, w = 80, 48
        tangent = np.zeros((h, w, 2), np.float32)
        tangent[..., 0] = 1.
        quality = np.ones((h, w), np.float32)
        z_rows = [zrow(i, y) for i, y in enumerate([10, 30, 50, 70])]
        edges = [dict(sarc_id=i, length=20., zdiscs=f'{i},{i+1}') for i in range(3)]
        rows = score_sarcgraph_edges(edges, z_rows, tangent, quality, scale=1.)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row['candidate_source'] == 'SarcGraph' for row in rows))
        self.assertTrue(all(row['status'] == 'candidate_requires_review' for row in rows))
        self.assertTrue(all(row['direction_flag'] == 'supported' for row in rows))
        self.assertTrue(all(row['geometry_flag'] == 'Z_contact_geometry_consistent' for row in rows))
        self.assertEqual(rows[1]['period_status'], 'locally_consistent')
        self.assertEqual(rows[1]['local_period_ratio'], 1.)

    def test_period_is_relative_not_a_fixed_physiological_threshold(self):
        h, w = 100, 48
        tangent = np.zeros((h, w, 2), np.float32)
        tangent[..., 0] = 1.
        quality = np.ones((h, w), np.float32)
        z_rows = [zrow(i, y) for i, y in enumerate([10, 30, 70, 90])]
        edges = [dict(sarc_id=0, length=20., zdiscs='0,1'),
                 dict(sarc_id=1, length=40., zdiscs='1,2'),
                 dict(sarc_id=2, length=20., zdiscs='2,3')]
        rows = score_sarcgraph_edges(edges, z_rows, tangent, quality, scale=1.)
        self.assertEqual(rows[1]['period_status'], 'local_spacing_outlier')
        self.assertAlmostEqual(rows[1]['local_period_ratio'], 2.)


if __name__ == '__main__':
    unittest.main()
