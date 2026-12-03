import unittest

from audit_sarcgraph_two_ended_slot_reciprocity import (
    canonical_slot_key, eligible, persistent_runs, slot_point, transverse_score,
)


def row(arc, neighbor, ok=True):
    return {
        "arc_grid_px": str(arc), "best_neighbor": str(neighbor),
        "scale_agreement": str(ok), "quality_mean": "0.3",
        "best_score": "0.3", "margin": "0.1",
    }


class TwoEndedSlotAuditTests(unittest.TestCase):
    def test_persistent_runs_require_three_consecutive_eligible_samples(self):
        rows = [row(0, 4), row(4, 4), row(8, 4), row(12, 5),
                row(16, 5), row(20, 5), row(24, 4, False),
                row(28, 4), row(32, 4)]
        runs = persistent_runs(rows)
        self.assertEqual([[int(r["best_neighbor"]) for r in run] for run in runs],
                         [[4, 4, 4], [5, 5, 5]])

    def test_ineligible_or_nonreciprocal_rows_are_not_support(self):
        self.assertFalse(eligible(row(0, 7, False)))
        self.assertEqual(persistent_runs([row(0, 7), row(4, 7)]), [])

    def test_slot_point_uses_scaled_boundary_coordinates(self):
        z = {"p1_x": "10", "p1_y": "20", "p2_x": "10", "p2_y": "60"}
        point, arc = slot_point(z, [row(8, 2), row(12, 2), row(16, 2)], .25)
        self.assertAlmostEqual(arc, 12)
        self.assertAlmostEqual(point[0], 2.5)
        self.assertAlmostEqual(point[1], 5+12)

    def test_transverse_score_is_zero_for_normal_crossing(self):
        horizontal_z = {"p1_x": "0", "p1_y": "0", "p2_x": "10", "p2_y": "0"}
        self.assertAlmostEqual(transverse_score((5, -2), (5, 2), horizontal_z), 0.)
        self.assertAlmostEqual(transverse_score((0, 2), (10, 2), horizontal_z), 1.)

    def test_reversed_pair_has_same_canonical_slot_key(self):
        forward = {"case": "x", "parent_z": 2, "target_z": 9,
                   "source_slot_arc_grid_px": 12, "target_slot_arc_grid_px": 30}
        reverse = {"case": "x", "parent_z": 9, "target_z": 2,
                   "source_slot_arc_grid_px": 30, "target_slot_arc_grid_px": 12}
        self.assertEqual(canonical_slot_key(forward), canonical_slot_key(reverse))


if __name__ == "__main__":
    unittest.main()
