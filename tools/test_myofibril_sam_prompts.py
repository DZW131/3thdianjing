import unittest
import numpy as np
from pilot_myofibril_sam_prompts import make_prompts, make_local_prompts


class PromptTests(unittest.TestCase):
    def test_points_in_own_region_and_xy_scaling(self):
        labels = np.zeros((40, 80), np.uint8)
        labels[10:30, 20:60] = 1
        labels[15:20, 61:64] = 2
        rows = make_prompts(labels, (160, 320, 3))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        for (x, y), positive in zip(row['points_xy_native'], row['point_labels']):
            r, c = int(y//4), int(x//4)
            self.assertEqual(labels[r, c], 1 if positive else 2)
        x1, y1, x2, y2 = row['box_xyxy_native']
        self.assertTrue(0 <= x1 < x2 < 320 and 0 <= y1 < y2 < 160)

    def test_empty_and_invalid(self):
        self.assertEqual(make_prompts(np.zeros((20, 20)), (80, 80, 3)), [])
        with self.assertRaises(ValueError):
            make_prompts(np.zeros((20, 20, 3)), (80, 80, 3))

    def test_limit_and_determinism(self):
        labels = np.zeros((80, 80), np.uint8)
        labels[0:20, 0:20] = 1
        labels[40:65, 40:65] = 1
        a = make_prompts(labels, (320, 320, 3), maximum=1)
        self.assertEqual(a, make_prompts(labels, (320, 320, 3), maximum=1))
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]['input_region_grid_pixels'], 625)

    def test_local_prompts_do_not_span_huge_component(self):
        labels = np.ones((160, 240), np.uint8)
        labels[20:40, 80:100] = 2
        rows = make_local_prompts(labels, (640, 960, 3), maximum=1, radius=24)
        self.assertEqual(len(rows), 1)
        xy = np.array(rows[0]['points_xy_native'])
        self.assertTrue(np.all(np.ptp(xy, axis=0) <= 49*4))
        lo, hi = np.array(rows[0]['local_window_grid_rc'])
        self.assertTrue(np.all(hi-lo <= 49))


if __name__ == '__main__':
    unittest.main()
