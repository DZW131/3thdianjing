import unittest
import numpy as np
from bundle_z_geodesics import local_geodesic_order


def example():
    mask = np.zeros((160, 140), bool)
    mask[0:150, 10:70] = True
    fragments = [dict(fragment_id=i, parent_z=i, region_id=1, row=float(y), col=40.,
                      p1_rc=[float(y), 20.], p2_rc=[float(y), 60.]) for i, y in enumerate([30, 70, 110])]
    segments = np.array([[f['p1_rc'], f['p2_rc']] for f in fragments])
    return fragments, mask, segments


class LocalGeodesicTests(unittest.TestCase):
    def test_three_z_form_two_adjacent_links(self):
        fragments, mask, segments = example()
        selected, audit, paths = local_geodesic_order(fragments, mask, 1, segments)
        self.assertEqual({(r['z1'], r['z2']) for r in selected}, {(0, 1), (1, 2)})
        skipped = next(r for r in audit if (r['z1'], r['z2']) == (0, 2))
        self.assertEqual(skipped['reason'], 'intervening_z')
        for path in paths:
            self.assertTrue(mask[tuple(np.rint(path).astype(int).T)].all())

    def test_side_branch_does_not_reject_entire_region(self):
        fragments, mask, segments = example()
        mask[65:76, 70:130] = True
        selected, _, _ = local_geodesic_order(fragments, mask, 1, segments)
        self.assertGreater(len(selected), 0)

    def test_disconnected_region_does_not_bridge(self):
        fragments, mask, segments = example()
        mask[50:60] = False
        selected, _, _ = local_geodesic_order(fragments, mask, 1, segments)
        self.assertNotIn((0, 1), {(r['z1'], r['z2']) for r in selected})

    def test_same_parent_cannot_form_sarcomere(self):
        fragments, mask, segments = example()
        for f in fragments:
            f['parent_z'] = 0
        selected, _, _ = local_geodesic_order(fragments, mask, 1, segments)
        self.assertFalse(selected)

    def test_input_not_modified(self):
        fragments, mask, segments = example()
        before = mask.copy(); source = segments.copy()
        local_geodesic_order(fragments, mask, 1, segments)
        np.testing.assert_array_equal(mask, before)
        np.testing.assert_array_equal(segments, source)


if __name__ == '__main__':
    unittest.main()
