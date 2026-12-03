import unittest

import networkx as nx

from capture_sarcgraph_pruning_candidates import edge_rows_from_graph, pair_key


class SarcGraphPrePruneCaptureTests(unittest.TestCase):
    def test_pair_key_is_order_invariant(self):
        self.assertEqual(pair_key(7, 2), pair_key(2, 7))

    def test_candidate_export_keeps_upstream_edge_score_and_ids(self):
        graph = nx.Graph()
        graph.add_node(0, particle_id=3, pos=[0., 0.])
        graph.add_node(1, particle_id=9, pos=[3., 4.])
        graph.add_edge(0, 1, score=1.25)
        row = edge_rows_from_graph(graph, 'sample')[0]
        self.assertEqual((row['z1'], row['z2']), (3, 9))
        self.assertEqual(row['length'], 5.)
        self.assertEqual(row['upstream_score'], 1.25)


if __name__ == '__main__':
    unittest.main()
