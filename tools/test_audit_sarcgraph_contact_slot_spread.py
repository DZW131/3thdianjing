import unittest

from tools.audit_sarcgraph_contact_slot_spread import count_slots, projected_arclength


class ContactSlotSpreadTests(unittest.TestCase):
    def test_projected_arclength_clamps_to_finite_segment(self):
        self.assertEqual(projected_arclength((5, 2), ((0, 0), (10, 0))), 5)
        self.assertEqual(projected_arclength((-2, 0), ((0, 0), (10, 0))), 0)

    def test_near_duplicate_centroid_contacts_form_one_slot(self):
        self.assertEqual(len(count_slots([15, 15.000001, 15.2], tolerance=8)), 1)

    def test_distant_positions_form_distinct_slots(self):
        self.assertEqual(len(count_slots([5, 6, 24, 26], tolerance=8)), 2)


if __name__ == '__main__':
    unittest.main()
