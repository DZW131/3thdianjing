import unittest
import numpy as np
from sarcomere_region_routes import route_pair, path_owner_support
from sarcomere_sequence_optimizer import optimize_sequences


def fixture():
    components = np.zeros((100, 150), np.uint16)
    components[20:80, 10:140] = 1
    fragments = [dict(fragment_id=i, parent_z=i, region_id=1, row=50., col=float(c),
                      p1_rc=[25., float(c)], p2_rc=[75., float(c)])
                 for i, c in enumerate([25, 70, 115])]
    segments = np.array([[f['p1_rc'], f['p2_rc']] for f in fragments])
    return components, fragments, segments


class RouteTests(unittest.TestCase):
    def test_straight_interior_not_spur(self):
        components, fragments, segments = fixture()
        before = components.copy()
        row = route_pair(fragments[0], fragments[1], components, 1., segments)
        self.assertTrue(row['eligible'])
        path = np.array(row['backbone_rc_native'])
        self.assertTrue(np.all(components[tuple(path.astype(int).T)] == 1))
        self.assertLess(row['backbone_length_px'], 1.02*row['length_px'])
        np.testing.assert_array_equal(components, before)

    def test_intervening_z_not_skipped(self):
        components, fragments, segments = fixture()
        row = route_pair(fragments[0], fragments[2], components, 1., segments)
        self.assertEqual(row['reason'], 'intervening_z')

    def test_disconnection_and_owner(self):
        components, fragments, segments = fixture()
        components[:, 45:55] = 0
        row = route_pair(fragments[0], fragments[1], components, 1., segments)
        self.assertFalse(row['eligible'])
        fragments[1]['region_id'] = 2
        self.assertEqual(route_pair(fragments[0], fragments[1], components, 1., segments)['reason'], 'cross_region')

    def test_same_z_rejected(self):
        components, fragments, segments = fixture()
        fragments[1]['parent_z'] = 0
        self.assertEqual(route_pair(fragments[0], fragments[1], components, 1., segments)['reason'], 'same_parent_z')

    def test_fractional_contact_does_not_create_shared_grid_stub(self):
        components, fragments, segments = fixture()
        for f in fragments:
            f['row'] += .23
            f['col'] += .31
            f['p1_rc'][0] += .23
            f['p2_rc'][0] += .23
            f['p1_rc'][1] += .31
            f['p2_rc'][1] += .31
        segments = np.array([[f['p1_rc'], f['p2_rc']] for f in fragments])
        edges = [route_pair(fragments[i], fragments[i+1], components, 1., segments) for i in range(2)]
        self.assertTrue(all(e['eligible'] for e in edges))
        self.assertTrue(all(e['nearest_grid_attachments_normalized'] == 2 for e in edges))
        graph = dict(fragments=fragments, edges=[])
        result = optimize_sequences(graph, edges)
        self.assertEqual(len(result['edges']), 2)
        self.assertEqual(len(result['sequences']), 1)
        self.assertEqual(result['sequences'][0]['parent_z_ids'], [0, 1, 2])

    def test_foreign_contact_strip_is_not_silently_snapped(self):
        components, fragments, segments = fixture()
        components[:, 24:26] = 2
        row = route_pair(fragments[0], fragments[1], components, 1., segments)
        self.assertFalse(row['eligible'])
        self.assertEqual(row['reason'], 'off_owner_attachment_or_route')
        self.assertLess(row['full_path_owner_support'], 1.)

    def test_full_path_sampling_includes_between_vertices(self):
        components = np.ones((30, 30), np.uint16)
        components[:, 14:16] = 2
        self.assertLess(path_owner_support([[10, 5], [10, 25]], components, 1., 1), 1.)


if __name__ == '__main__':
    unittest.main()
