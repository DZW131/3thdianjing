import unittest

import numpy as np

from tools.pilot_sarcgraph_local_z_slot_support import boundary_samples, local_axes


class LocalZSlotSupportTests(unittest.TestCase):
    def test_boundary_samples_are_ordered(self):
        z = {"p1_y": "0", "p1_x": "0", "p2_y": "0", "p2_x": "20"}
        samples = boundary_samples(z, scale=1, spacing=5)
        self.assertEqual([round(s[0], 3) for s in samples], [0, 5, 10, 15, 20])
        self.assertTrue(all(np.allclose(s[2], [-1, 0]) for s in samples))

    def test_local_axis_handles_signless_orientation(self):
        shape = (32, 32)
        c = np.ones(shape, np.float32)
        tr = np.zeros(shape, np.float32)
        tc = np.ones(shape, np.float32)
        q, tangent = local_axes([(c, tr, tc)], np.array([16., 16.]),
                                np.array([1., 0.]))[0]
        self.assertGreater(q, .99)
        self.assertAlmostEqual(abs(tangent[1]), 1., places=5)


if __name__ == "__main__":
    unittest.main()
