import unittest

from tools.render_sarcgraph_changed_edge_crops import crop_box, grid_xy_to_source, z_xy_to_source


class ChangedEdgeCropTests(unittest.TestCase):
    def test_crop_bounds_are_clipped_to_image(self):
        self.assertEqual(crop_box((100, 80), [(-5, 20), (90, 100)], 30), (0, 0, 100, 80))

    def test_grid_coordinates_map_to_source_pixels(self):
        self.assertEqual(grid_xy_to_source(10, 20, .25), (80.0, 40.0))

    def test_z_endpoints_are_already_in_source_pixels(self):
        self.assertEqual(z_xy_to_source(40, 80), (80.0, 40.0))


if __name__ == '__main__':
    unittest.main()
