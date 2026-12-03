"""Small deterministic CPU-only tests for the independent candidate optimizer."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np

try:
    from tools import sarcomere_sequence_optimizer as optimizer
except ModuleNotFoundError:
    import sarcomere_sequence_optimizer as optimizer


def fragment(fid, row, col, parent=None, region=1, length=8, flip=False):
    ends = [[row-length/2, col], [row+length/2, col]]
    if flip:
        ends.reverse()
    return dict(fragment_id=fid, index=fid, row=row, col=col,
                parent_z=fid if parent is None else parent, region_id=region,
                p1_rc=ends[0], p2_rc=ends[1])


def edge(a, b, cost=0., **kwargs):
    return dict(fragment1=a, fragment2=b, cost=cost, **kwargs)


def unfiltered_crossing(path_a, path_b):
    """Small scalar oracle without either bounding-box filter."""
    def cross(a, b):
        return a[0]*b[1]-a[1]*b[0]

    for a, b in zip(path_a[:-1], path_a[1:]):
        r = b-a
        if np.linalg.norm(r) < 1e-9:
            continue
        for c, d in zip(path_b[:-1], path_b[1:]):
            s, q = d-c, c-a
            if np.linalg.norm(s) <= 1e-9:
                continue
            denominator = cross(r, s)
            if abs(denominator) > 1e-9:
                t, u = cross(q, s)/denominator, cross(q, r)/denominator
                if -1e-9 <= t <= 1+1e-9 and -1e-9 <= u <= 1+1e-9:
                    return True
            elif abs(cross(q, r)) < 1e-9:
                lo, hi = sorted((q @ r/(r @ r), (d-a) @ r/(r @ r)))
                if max(0., lo) <= min(1., hi)+1e-9:
                    return True
    return False


class OptimizerTests(unittest.TestCase):
    def check_safe(self, result, fragments):
        by_id = {f['fragment_id']: f for f in fragments}
        graph, slots = nx.Graph(), set()
        for e in result['edges']:
            a, b = e['fragment1'], e['fragment2']
            self.assertEqual(by_id[a]['region_id'], by_id[b]['region_id'])
            self.assertNotEqual(by_id[a]['parent_z'], by_id[b]['parent_z'])
            audit = result['audit'][e['optimizer_candidate_index']]
            for node, side in zip((a, b), audit['canonical_sides']):
                self.assertNotIn((node, side), slots)
                slots.add((node, side))
            graph.add_edge(a, b)
        self.assertFalse(nx.cycle_basis(graph))
        self.assertTrue(all(d <= 2 for _, d in graph.degree()))
        for component in nx.connected_components(graph):
            parents = [by_id[n]['parent_z'] for n in component]
            self.assertEqual(len(parents), len(set(parents)))
        for seq in result['sequences']:
            self.assertEqual(len(seq['fragment_ids']), len(seq['parent_z_ids']))
            self.assertTrue(all(graph.has_edge(a, b) for a, b in
                                zip(seq['fragment_ids'], seq['fragment_ids'][1:])))

    def test_straight_four_z_chain_and_no_mutation(self):
        fs = [fragment(i, 0, i*30) for i in range(4)]
        candidates = [edge(i, i+1, eligible=True, selected=False) for i in range(3)]
        graph = dict(fragments=fs, boundary_fragments=deepcopy(fs), edges=[candidates[0]])
        original, original_candidates = deepcopy(graph), deepcopy(candidates)
        result = optimizer.optimize_sequences(graph, candidates)
        self.assertEqual(len(result['edges']), 3)
        self.assertEqual(result['sequences'][0]['fragment_ids'], [0, 1, 2, 3])
        self.assertEqual(result['sequences'][0]['spacing_native_px'], [30., 30., 30.])
        self.assertEqual(graph, original)
        self.assertEqual(candidates, original_candidates)
        self.assertTrue(result['diagnostics']['converged'])
        self.assertTrue(all(r['status'] == 0 and r['optimal'] for r in result['diagnostics']['solver_runs']))
        result['edges'][0]['cost'] = 99
        self.assertEqual(candidates, original_candidates)
        self.check_safe(result, fs)

    def test_unequal_z_lengths_and_normal_sign_flips(self):
        fs = [fragment(i, 0, i*30, length=[3, 80, 17, 130][i], flip=i % 2 == 1) for i in range(4)]
        candidates = []
        for i in range(3):
            # Upstream normal is [-tangent_col, tangent_row].
            candidates.append(edge(i, i+1, side1=-1 if i % 2 else 1,
                                   side2=1 if (i+1) % 2 else -1))
        result = optimizer.optimize_sequences(dict(fragments=fs), candidates)
        self.assertEqual(len(result['edges']), 3)
        derived = optimizer.optimize_sequences(dict(fragments=fs), [edge(i, i+1) for i in range(3)])
        self.assertEqual([a['canonical_sides'] for a in result['audit']],
                         [a['canonical_sides'] for a in derived['audit']])
        self.check_safe(result, fs)

    def test_crossing_pairs(self):
        fs = [fragment(0, -10, -10), fragment(1, 10, 10),
              fragment(2, 10, -10), fragment(3, -10, 10)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(2, 3, cost=1)])
        self.assertEqual([(e['fragment1'], e['fragment2']) for e in result['edges']], [(0, 1)])
        self.check_safe(result, fs)

    def test_backbone_crossing_despite_disjoint_chords(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 20),
              fragment(2, 10, 0), fragment(3, 10, 20)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [
            edge(0, 1, backbone_rc_native=[[0, 0], [15, 10], [0, 20]]), edge(2, 3, cost=1)])
        self.assertEqual(len(result['edges']), 1)

    def test_cross_region_and_same_z_rejection(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30, region=2), fragment(2, 0, 60, parent=0)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(0, 2)])
        self.assertFalse(result['edges'])
        self.assertEqual([a['reason'] for a in result['audit']], ['cross_region', 'same_parent_z'])

    def test_branch_side_capacity(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30), fragment(2, 0, 60), fragment(3, 5, 60)]
        result = optimizer.optimize_sequences(dict(fragments=fs),
                                              [edge(0, 1), edge(1, 2), edge(1, 3, cost=2)])
        self.assertEqual(len(result['edges']), 2)
        self.assertEqual(result['sequences'][0]['fragment_ids'], [0, 1, 2])
        self.check_safe(result, fs)

    def test_cycle_cut(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30), fragment(2, 30, 15)]
        # Tangent at each contact bisects its two outward directions, so its
        # normal sees the two incident edges on opposite sides.
        for i, f in enumerate(fs):
            center = np.array([f['row'], f['col']], dtype=float)
            tangent = sum((np.array([g['row'], g['col']])-center) /
                          np.linalg.norm(np.array([g['row'], g['col']])-center)
                          for j, g in enumerate(fs) if j != i)
            f.update(p1_rc=(center-tangent).tolist(), p2_rc=(center+tangent).tolist())
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(1, 2), edge(2, 0)])
        self.assertGreater(result['diagnostics']['cuts_added'], 0)
        self.check_safe(result, fs)

    def test_repeated_nonadjacent_parent_z_cut(self):
        fs = [fragment(i, 0, i*30, parent=0 if i == 3 else i) for i in range(4)]
        result = optimizer.optimize_sequences(dict(fragments=fs),
                                              [edge(0, 1), edge(1, 2), edge(2, 3, cost=1)])
        self.assertGreater(result['diagnostics']['cuts_added'], 0)
        self.assertLess(len(result['edges']), 3)
        self.check_safe(result, fs)

    def test_empty(self):
        result = optimizer.optimize_sequences({})
        self.assertEqual(result['edges'], [])
        self.assertEqual(result['sequences'], [])
        self.assertEqual(result['audit'], [])
        self.assertEqual(result['diagnostics']['solver_runs'], [])

    def test_ambiguous_parallel_candidates_abstain_but_keep_shared_prefix(self):
        fs = [fragment(0, 0, -30), fragment(1, 0, 0),
              fragment(2, -1, 30), fragment(3, 1, 30)]
        candidates = [edge(0, 1), edge(1, 2), edge(1, 3)]
        result = optimizer.optimize_sequences(dict(fragments=fs), candidates)
        self.assertEqual([(e['fragment1'], e['fragment2']) for e in result['edges']], [(0, 1)])
        self.assertEqual(result['diagnostics']['ambiguous_candidate_indices'], [1, 2])
        again = optimizer.optimize_sequences(dict(fragments=fs), candidates)
        self.assertEqual(result['edges'], again['edges'])
        self.check_safe(result, fs)

    def test_sequence_consistency_breaks_pair_tie(self):
        fs = [fragment(0, 0, -30), fragment(1, 0, 0),
              fragment(2, 0, 30), fragment(3, 20, 60)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(1, 2), edge(1, 3)])
        self.assertEqual([(e['fragment1'], e['fragment2']) for e in result['edges']], [(0, 1), (1, 2)])

    def test_near_equivalent_parallel_candidates_abstain(self):
        fs = [fragment(0, 0, 0), fragment(1, -1, 30), fragment(2, 1, 30)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(0, 2, cost=.005)])
        self.assertFalse(result['edges'])
        self.assertEqual(result['diagnostics']['ambiguous_candidate_indices'], [0, 1])

    def test_crossing_geometry_vertex_overlap_and_shared_contact(self):
        a = np.array([[0., 0.], [0., 10.], [0., 20.]])
        self.assertTrue(optimizer._crossing(a, np.array([[-5., 10.], [5., 10.]])))
        self.assertTrue(optimizer._crossing(a, np.array([[0., 5.], [0., 15.]])))
        shared = np.array([0., 20.])
        self.assertFalse(optimizer._crossing(a, np.array([[0., 20.], [0., 30.]]), shared))
        self.assertTrue(optimizer._crossing(a, np.array([[0., 20.], [0., 5.]]), shared))

    def test_invalid_geometry_and_missing_ownership_rejected(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30)]
        fs[1].pop('parent_z')
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1)])
        self.assertEqual(result['audit'][0]['reason'], 'missing_parent_z')
        fs[1]['parent_z'] = 1
        fs[1].pop('region_id')
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1)])
        self.assertEqual(result['audit'][0]['reason'], 'missing_region')
        fs[1]['region_id'] = 1
        fs[1]['p2_rc'] = fs[1]['p1_rc']
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1)])
        self.assertEqual(result['audit'][0]['reason'], 'invalid_candidate')

    def test_baseline_fallback_csv_flags_missing_cost_and_invalid_ownership(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30)]
        result = optimizer.optimize_sequences(dict(fragments=fs, edges=[dict(fragment1=0, fragment2=1)]))
        self.assertEqual(len(result['edges']), 1)
        self.assertTrue(result['audit'][0]['cost_missing'])
        self.assertNotIn('cost', result['edges'][0])
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1, eligible='False'),
            edge(0, 1, z1=999), edge(0, 1, side1=-1), edge(0, 1, eligible='True')])
        self.assertEqual(len(result['edges']), 1)
        self.assertEqual(result['audit'][0]['reason'], 'upstream_ineligible')
        self.assertEqual(result['audit'][1]['reason'], 'invalid_candidate')
        self.assertEqual(result['audit'][2]['reason'], 'invalid_candidate')

    def test_time_limited_incumbent_is_not_optimal(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30)]
        incumbent = SimpleNamespace(status=1, message='Time limit reached', x=np.array([1.]), fun=-1.)
        with patch.object(optimizer, 'milp', return_value=incumbent):
            result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1)])
        self.assertFalse(result['edges'])
        self.assertFalse(result['diagnostics']['converged'])
        self.assertFalse(result['diagnostics']['solver_runs'][0]['optimal'])
        self.assertEqual(result['diagnostics']['solver_runs'][0]['status'], 1)

    def test_limits_fail_closed(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30)]
        with patch.object(optimizer, 'MAX_CANDIDATES', 1):
            result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(0, 1)])
        self.assertEqual(result['diagnostics']['termination'], 'candidate_limit_abstention')
        with patch.object(optimizer, 'MAX_SOLVES', 1):
            result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1)])
        self.assertFalse(result['edges'])
        self.assertFalse(result['diagnostics']['converged'])

    def test_many_long_backbones_do_not_exhaust_cartesian_budget(self):
        fs = [fragment(i, 0, i*100) for i in range(62)]
        candidates = [edge(i, i+1, backbone_rc_native=np.column_stack(
            [np.zeros(101), np.linspace(i*100, (i+1)*100, 101)]).tolist()) for i in range(61)]
        # The old Cartesian debit exceeds 18 million, despite only neighboring
        # path endpoints touching. Keep the production 2-million budget intact.
        self.assertGreater(61*60//2*102**2, optimizer.MAX_SEGMENT_COMPARISONS)
        result = optimizer.optimize_sequences(dict(fragments=fs), candidates)
        self.assertEqual(len(result['edges']), 61)
        self.assertTrue(result['diagnostics']['converged'])
        geo = result['diagnostics']['geometry']
        self.assertGreater(geo['polyline_aabb_pairs_pruned'], 1000)
        self.assertLess(geo['exact_segment_comparisons'], 1000)
        self.check_safe(result, fs)

    def test_segment_boxes_prune_inside_overlapping_polyline_boxes(self):
        a = np.column_stack([np.arange(100.), np.arange(100.)])
        b = a + [0., 10.]
        ga, gb = optimizer._path_geometry(a), optimizer._path_geometry(b)
        self.assertFalse(optimizer._disjoint(ga['bounds'], gb['bounds']))
        stats = dict(segment_aabb_tests=0, exact_segment_comparisons=0)
        self.assertEqual(optimizer._crossing_details(ga, gb, stats=stats), (False, False))
        self.assertEqual(stats['segment_aabb_tests'], 99**2)
        self.assertEqual(stats['exact_segment_comparisons'], 0)

    def test_independent_regions_pruned_but_overlapping_regions_checked(self):
        fs = [fragment(0, 0, 0), fragment(1, 0, 30),
              fragment(2, 100, 0, region=2), fragment(3, 100, 30, region=2)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(2, 3)])
        self.assertEqual(len(result['edges']), 2)
        self.assertEqual(result['diagnostics']['geometry']['independent_region_pairs_skipped'], 1)
        fs = [fragment(0, -10, -10), fragment(1, 10, 10),
              fragment(2, 10, -10, region=2), fragment(3, -10, 10, region=2)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(2, 3, cost=1)])
        self.assertEqual(len(result['edges']), 1)
        self.assertEqual(result['diagnostics']['geometry']['independent_region_pairs_skipped'], 0)

    def test_shared_skeleton_overlap_remains_excluded_and_visible(self):
        fs = [fragment(i, 0, i*30) for i in range(3)]
        result = optimizer.optimize_sequences(dict(fragments=fs), [
            edge(0, 1, backbone_rc_native=[[0, 0], [0, 35], [0, 30]]),
            edge(1, 2, cost=1, backbone_rc_native=[[0, 30], [0, 60]])])
        self.assertEqual(len(result['edges']), 1)
        geo = result['diagnostics']['geometry']
        self.assertEqual(geo['shared_contact_overlap_count'], 1)
        self.assertIn('suppress valid same-chain', geo['warning'])
        self.assertEqual(geo['crossing_incompatibilities'][0]['shared_contact'], 1)
        self.assertTrue(all(a['geometry_conflicts'][0]['kind'] == 'collinear_overlap' for a in result['audit']))

    def test_broadphase_matches_unfiltered_geometry(self):
        rng = np.random.default_rng(49)
        for trial in range(120):
            a = rng.integers(-10, 11, (6, 2)).astype(float)
            b = rng.integers(-10, 11, (6, 2)).astype(float)
            if trial % 2:
                b += [0, 40]
            self.assertEqual(optimizer._crossing(a, b), unfiltered_crossing(a, b))
        # Broadphase padding must retain the existing narrow-phase endpoint
        # tolerance even for long segments and near-collinear tiny segments.
        cases = [(np.array([[0., 0.], [0., 1e6]]),
                  np.array([[-1., 1e6+1e-4], [1., 1e6+1e-4]])),
                 (np.array([[0., 0.], [0., 1e-8]]),
                  np.array([[.01, 0.], [.01, 1e-8]]))]
        for a, b in cases:
            self.assertTrue(unfiltered_crossing(a, b))
            self.assertTrue(optimizer._crossing(a, b))
        self.assertFalse(optimizer._crossing(np.zeros((3, 2)), np.ones((3, 2))))

    def test_narrow_phase_budget_still_fails_closed(self):
        fs = [fragment(0, -10, -10), fragment(1, 10, 10),
              fragment(2, 10, -10), fragment(3, -10, 10)]
        with patch.object(optimizer, 'MAX_SEGMENT_COMPARISONS', 0):
            result = optimizer.optimize_sequences(dict(fragments=fs), [edge(0, 1), edge(2, 3)])
        self.assertFalse(result['edges'])
        self.assertEqual(result['diagnostics']['termination'], 'geometry_budget_abstention')


if __name__ == '__main__':
    unittest.main()
