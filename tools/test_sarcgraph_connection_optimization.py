import unittest
import numpy as np
import pandas as pd
from optimize_sarcgraph_connections import intersection, optimize


def nodes_at(columns):
    return pd.DataFrame([dict(x=50., y=float(col), p1_x=30., p1_y=float(col),
                              p2_x=70., p2_y=float(col)) for col in columns])


class ConnectionTests(unittest.TestCase):
    def test_proper_intersection(self):
        result = intersection(*map(np.array, [[0, 0], [10, 10], [0, 10], [10, 0]]))
        np.testing.assert_allclose(result, [.5, .5])

    def test_shared_endpoint_not_crossing(self):
        self.assertIsNone(intersection(*map(np.array, [[0, 0], [10, 10], [10, 10], [10, 0]])))

    def test_chain_and_intervening_z(self):
        nodes = nodes_at([20, 100, 180])
        original = pd.DataFrame([dict(z1=0, z2=2)])
        before = nodes.copy(deep=True)
        records = optimize(nodes, original)
        selected = {(r['z1'], r['z2']) for r in records if r['selected']}
        self.assertEqual(selected, {(0, 1), (1, 2)})
        self.assertEqual(next(r for r in records if (r['z1'], r['z2']) == (0, 2))['reason'], 'intervening_z')
        pd.testing.assert_frame_equal(nodes, before)

    def test_missing_region_does_not_remove_geometry_chain(self):
        nodes = nodes_at([20, 100, 180])
        original = pd.DataFrame(columns=['z1', 'z2'])
        probs = np.zeros((3, 100, 220)); probs[0] = 1
        a = optimize(nodes, original)
        b = optimize(nodes, original, probs, scale=1)
        keys = lambda rows: {(r['z1'], r['z2']) for r in rows if r['selected']}
        self.assertEqual(keys(a), keys(b))

    def test_single_node(self):
        self.assertEqual(optimize(nodes_at([20]), pd.DataFrame(columns=['z1', 'z2'])), [])


if __name__ == '__main__':
    unittest.main()
