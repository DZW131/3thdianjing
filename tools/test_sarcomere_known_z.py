import unittest
import numpy as np
from audit_sarcomere_known_z import known_z_coverage


class KnownZTests(unittest.TestCase):
    def test_missing_prediction_not_covered_by_array_border(self):
        gt = np.zeros((30, 30), np.uint8)
        gt[1:20, 2] = 10
        stats, _, _ = known_z_coverage(gt, np.zeros_like(gt))
        self.assertEqual(stats['known_z_centerline_coverage_radius16'], 0.)

    def test_unannotated_prediction_does_not_change_known_coverage(self):
        gt = np.zeros((30, 30), np.uint8)
        gt[5:20, 10] = 10
        pred = gt.copy()
        a, _, _ = known_z_coverage(gt, pred)
        pred[5:20, 25] = 10
        b, _, _ = known_z_coverage(gt, pred)
        self.assertEqual(a['known_z_centerline_coverage_radius4'], b['known_z_centerline_coverage_radius4'])
        self.assertEqual(a['known_z_centerline_coverage_radius4'], 1.)

    def test_absent_gt_is_null_not_perfect(self):
        gt = np.zeros((20, 20), np.uint8)
        stats, _, _ = known_z_coverage(gt, gt)
        self.assertIsNone(stats['known_z_centerline_coverage_radius4'])


if __name__ == '__main__':
    unittest.main()
