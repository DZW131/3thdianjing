import unittest

from audit_sarcgraph_slot_perturbation_stability import support_sets, transform
from PIL import Image


def profile(zid, arc, neighbor):
    return {"z_id": str(zid), "arc_grid_px": str(arc),
            "best_neighbor": str(neighbor), "scale_agreement": "True",
            "quality_mean": ".4", "best_score": ".4", "margin": ".2"}


class SlotPerturbationStabilityTests(unittest.TestCase):
    def test_two_ended_support_and_transverse_pair(self):
        profiles = {
            ("c", 1): [profile(1, a, 2) for a in (0, 4, 8)],
            ("c", 2): [profile(2, a, 1) for a in (0, 4, 8)],
        }
        zmap = {"c": {
            1: {"p1_x": "10", "p1_y": "0", "p2_x": "10", "p2_y": "40"},
            2: {"p1_x": "30", "p1_y": "0", "p2_x": "30", "p2_y": "40"},
        }}
        relations = [("c", 1, 2, "dev")]
        results, reciprocal, passing = support_sets(profiles, relations, zmap)
        self.assertTrue(results[("c", 1, 2)]["reciprocal"])
        self.assertEqual(len(reciprocal), 1)
        self.assertEqual(len(passing), 1)

    def test_one_sided_support_does_not_count_as_reciprocal(self):
        profiles = {("c", 1): [profile(1, a, 2) for a in (0, 4, 8)],
                    ("c", 2): [profile(2, a, 9) for a in (0, 4, 8)]}
        zmap = {"c": {
            1: {"p1_x": "10", "p1_y": "0", "p2_x": "10", "p2_y": "40"},
            2: {"p1_x": "30", "p1_y": "0", "p2_x": "30", "p2_y": "40"},
        }}
        results, reciprocal, passing = support_sets(profiles, [("c", 1, 2, "dev")], zmap)
        self.assertFalse(results[("c", 1, 2)]["reciprocal"])
        self.assertEqual(reciprocal, set())
        self.assertEqual(passing, set())

    def test_intensity_transform_preserves_image_dimensions(self):
        image = Image.new("RGB", (8, 5), (120, 100, 80))
        for name in ("brightness_0.9", "contrast_0.8", "contrast_1.2", "gamma_0.9", "gamma_1.1"):
            transformed = transform(image, name)
            self.assertEqual(transformed.size, image.size)
            self.assertEqual(transformed.mode, "L")


if __name__ == "__main__":
    unittest.main()
