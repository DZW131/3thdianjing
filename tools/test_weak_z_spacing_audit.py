import unittest

import numpy as np

from audit_weak_z_spacing import components, derive_mutual_pairs


class WeakZSpacingTests(unittest.TestCase):
    def test_parallel_z_fragments_make_only_a_weak_mutual_pair(self):
        mask = np.zeros((320, 320), dtype=bool)
        mask[30:170, 45:50] = True
        mask[30:170, 195:200] = True
        found = components(mask, min_area=20)
        pairs = derive_mutual_pairs(found, um_per_px=0.01, min_um=0.6, max_um=4.0)
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0]["weak_gap_um"], 1.5, delta=0.02)
        self.assertEqual(pairs[0]["component_a"] < pairs[0]["component_b"], True)

    def test_unaligned_fragments_do_not_form_a_pair(self):
        mask = np.zeros((320, 320), dtype=bool)
        mask[30:170, 45:50] = True
        mask[45:50, 30:170] = True
        found = components(mask, min_area=20)
        self.assertEqual(derive_mutual_pairs(found, 0.01), [])


if __name__ == "__main__":
    unittest.main()
