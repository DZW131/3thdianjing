import unittest

from render_sarcgraph_reselection_diff import edge_key, edge_evidence, summarize_case


class ReselectionDiffTests(unittest.TestCase):
    def test_edge_key_is_undirected(self):
        self.assertEqual(edge_key({'case': 'x', 'z1': '9', 'z2': '2'}), ('x', 2, 9))

    def test_evidence_labels_are_not_collapsed(self):
        row = {
            'geometry_flag': 'Z_contact_geometry_consistent',
            'direction_flag': 'supported',
            'period_status': 'locally_consistent',
        }
        self.assertEqual(edge_evidence(row), (True, True))
        row['period_status'] = 'unknown'
        self.assertEqual(edge_evidence(row), (True, False))

    def test_reports_added_and_removed_separately(self):
        rows = [
            {'case': 'x', 'z1': '1', 'z2': '2', 'geometry_flag': 'Z_contact_geometry_consistent',
             'direction_flag': 'supported', 'period_status': 'locally_consistent'},
            {'case': 'x', 'z1': '2', 'z2': '3', 'geometry_flag': 'bad',
             'direction_flag': 'unsupported', 'period_status': 'unknown'},
        ]
        result = summarize_case('x', rows, {('x', 1, 2)}, {('x', 2, 3)})
        self.assertEqual(result['retained_edges'], 0)
        self.assertEqual(result['added_all_three'], 0)
        self.assertEqual(result['removed_all_three'], 1)


if __name__ == '__main__':
    unittest.main()
