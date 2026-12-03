import unittest

from tools.render_sarcgraph_local_z_slot_hypotheses import persistent_rows


class PersistentSlotVisualizationTests(unittest.TestCase):
    def row(self, arc, neighbor):
        return {'arc_grid_px': str(arc), 'best_neighbor': str(neighbor),
                'scale_agreement': 'True', 'quality_mean': '.5',
                'best_score': '.4', 'margin': '.2'}

    def test_only_persistent_runs_are_visualized(self):
        rows = [self.row(0, 4), self.row(4, 4), self.row(8, 4),
                self.row(12, 5), self.row(16, 5)]
        runs = persistent_rows(rows, min_run=3)
        self.assertEqual(len(runs), 1)
        self.assertEqual([r['best_neighbor'] for r in runs[0]], ['4', '4', '4'])


if __name__ == '__main__':
    unittest.main()
