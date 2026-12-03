import unittest

from audit_sarcgraph_graph_topology import audit_graph


class SarcGraphTopologyAuditTests(unittest.TestCase):
    def test_open_chain_is_not_reported_as_anatomical_truth(self):
        result = audit_graph({'case': ['a', 'b', 'c', 'isolated']},
                             {'case': [('a', 'b'), ('b', 'c')]})
        summary = result['summary']
        self.assertEqual(summary['component_type_counts'], {'path': 1})
        self.assertEqual(summary['isolated_z_objects'], 1)
        self.assertIn('Candidate graph topology only', summary['claim'])

    def test_cycle_and_branch_are_distinguished(self):
        result = audit_graph(
            {'cycle': ['a', 'b', 'c'], 'branch': ['a', 'b', 'c', 'd']},
            {'cycle': [('a', 'b'), ('b', 'c'), ('c', 'a')],
             'branch': [('a', 'b'), ('a', 'c'), ('a', 'd')]})
        self.assertEqual(result['summary']['component_type_counts'],
                         {'cycle': 1, 'branched_or_non_simple': 1})


if __name__ == '__main__':
    unittest.main()
