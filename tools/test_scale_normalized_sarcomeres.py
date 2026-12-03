import json
import unittest
import numpy as np
from pilot_scale_normalized_sarcomeres import resolve_scale, normalized_candidates
from sarcomere_region_routes import region_candidates


def example(distance=500.):
    fs = [dict(fragment_id=i, parent_z=i, region_id=1, row=200., col=100.+i*distance,
               p1_rc=[160.,100.+i*distance], p2_rc=[240.,100.+i*distance]) for i in range(2)]
    graph = dict(fragments=fs, edges=[])
    components = np.ones((100, 200), np.uint16)
    segments = np.array([[f['p1_rc'], f['p2_rc']] for f in fs])
    return graph, components, segments


class PhysicalPriorTests(unittest.TestCase):
    def test_reference_identity(self):
        graph, components, segments = example(200.)
        expected, _ = region_candidates(graph, components, segments)
        actual, _ = normalized_candidates(graph, components, segments, .01, .01)
        self.assertEqual(len(expected), len(actual))
        for a,b in zip(actual,expected):
            self.assertEqual(a['backbone_rc_native'],b['backbone_rc_native'])
            self.assertEqual(a['cost'],b['cost'])

    def test_higher_resolution_does_not_hit_same_pixel_cutoff(self):
        graph, components, segments = example()
        before=json.dumps(graph)
        pixel_only, _ = region_candidates(graph, components, segments)
        physical, audit = normalized_candidates(graph, components, segments, .005, .01)
        self.assertEqual(pixel_only, [])
        self.assertEqual(len(physical),1)
        self.assertAlmostEqual(physical[0]['length_px'],500.)
        self.assertAlmostEqual(physical[0]['apparent_contact_distance_um'],2.5)
        self.assertAlmostEqual(audit[0]['length_px'],500.)
        self.assertAlmostEqual(audit[0]['reference_frame_length_px'],250.)
        self.assertFalse(physical[0]['physical_length_is_validated'])
        self.assertEqual(json.dumps(graph),before)

    def test_exact_hash_and_accepted_status(self):
        rows=[dict(image_sha256='abc',status='needs_review',um_per_pixel=.01)]
        self.assertEqual(resolve_scale(rows,'abc'),(None,'needs_review'))
        self.assertEqual(resolve_scale(rows,'other'),(None,'no_exact_image_hash'))
        rows[0]['status']='auto_consensus'
        rows[0].update(scale_bar_um=1.,scale_bar_px=100.)
        self.assertEqual(resolve_scale(rows,'abc')[1],'accepted_exact_image_hash')

    def test_conflicting_or_inconsistent_calibration_rejected(self):
        a=dict(image_sha256='abc',status='auto_consensus',um_per_pixel=.01)
        b=dict(a,um_per_pixel=.02)
        with self.assertRaises(ValueError):resolve_scale([a,b],'abc')
        a.update(scale_bar_um=1.,scale_bar_px=200.)
        with self.assertRaises(ValueError):resolve_scale([a],'abc')


if __name__ == '__main__':
    unittest.main()
