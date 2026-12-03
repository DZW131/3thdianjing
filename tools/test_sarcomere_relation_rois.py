import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from prepare_sarcomere_relation_rois import IGNORE, build, overlap, select_boxes, sha, unknown_instances, validate_template
from sarcomere_relation_targets import affinity_targets


class RelationRoiTests(unittest.TestCase):
    def fixture(self, root):
        inputs, prepared = root/'inputs', root/'prepared'
        a, b = inputs/'dev00', prepared/'dev00'
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        Image.new('RGB', (256, 256), 'gray').save(a/'image.jpg')
        gt = np.zeros((256, 256), np.uint8)
        gt[20:80, 24] = 10
        Image.fromarray(gt).save(a/'annotation.png')
        Image.fromarray(gt).save(a/'prediction.png')
        for name in ['image.jpg', 'prediction.png']:
            (b/name).write_bytes((a/name).read_bytes())
        Image.fromarray(np.ones((64, 64), np.uint16)).save(b/'region_ids.tif')
        (b/'frozen_graph.json').write_text(json.dumps(dict(fragments=[])))
        (b/'eligible_candidates.json').write_text('[]')
        (b/'effective_z_nodes.csv').write_text('x,y\n')
        spec = dict(case='dev00', snapshot_sha256={p.name: sha(p) for p in b.iterdir()})
        (prepared/'manifest.json').write_text(json.dumps(dict(complete=True, cases=[spec])))
        sample = dict(case='group00', sample_id='source00', development_id='dev00',
            sha256={k: sha(a/n) for k, n in [('image', 'image.jpg'), ('annotation', 'annotation.png'),
                                            ('prediction', 'prediction.png')]})
        (inputs/'manifest.json').write_text(json.dumps(dict(samples=[sample])))
        return inputs, prepared

    def test_export_integrity_and_no_training_truth(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inputs, prepared = self.fixture(root)
            before = sha(inputs/'dev00/annotation.png')
            result = build(inputs, prepared, root/'out', 96)
            self.assertEqual(result['rois'], 2)
            self.assertFalse(result['ready_for_training'])
            self.assertEqual(before, sha(inputs/'dev00/annotation.png'))
            with self.assertRaises(ValueError):
                build(inputs, prepared, root/'out', 96)

    def test_tampered_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inputs, prepared = self.fixture(root)
            (inputs/'dev00/annotation.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                build(inputs, prepared, root/'out', 96)

    def test_tampered_baseline_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inputs, prepared = self.fixture(root)
            (prepared/'dev00/frozen_graph.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Frozen source changed'):
                build(inputs, prepared, root/'out', 96)

    def test_ignore_not_background(self):
        mask = unknown_instances((64, 80))
        self.assertEqual(mask.dtype, np.uint16)
        self.assertTrue(np.all(mask == 65535))

    def test_half_open_overlap(self):
        self.assertEqual(overlap([0, 0, 10, 10], [10, 0, 20, 10]), 0)
        self.assertEqual(overlap([0, 0, 10, 10], [0, 0, 10, 10]), 1)

    def test_deterministic_distinct_selection(self):
        gt = np.zeros((256, 256), np.uint8)
        gt[20:80, 24] = 10
        regions = np.ones_like(gt)
        first = select_boxes(gt, gt, regions, 96)
        self.assertEqual(first, select_boxes(gt, gt, regions, 96))
        self.assertLessEqual(overlap(first[0][1]['box'], first[1][1]['box']), .35)

    def test_no_prediction_is_a_miss(self):
        gt = np.zeros((256, 256), np.uint8)
        gt[20:80, 24] = 10
        row = select_boxes(gt, np.zeros_like(gt), gt, 96)[0][1]
        self.assertEqual(row['missed_known_z_pixels'], 60)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            select_boxes(np.zeros((80, 80)), np.zeros((81, 80)), np.zeros((80, 80)), 32)

    def test_too_small_rejected(self):
        with self.assertRaises(ValueError):
            select_boxes(*[np.zeros((32, 32))]*3, 64)

    def test_empty_known_labels_no_fabrication(self):
        a = np.zeros((256, 256), np.uint8)
        for _, row in select_boxes(a, a, a, 96):
            self.assertEqual(row['missed_known_z_pixels'], 0)

    def test_template_roundtrip_and_background_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            Image.new('RGB', (64, 64)).save(path/'raw.png')
            spec = dict(review_status='unreviewed', reviewer='', objects=[], relations=[])
            (path/'annotation_template.json').write_text(json.dumps(spec))
            Image.fromarray(unknown_instances((64, 64))).save(path/'bundle_instances_UNKNOWN.tif')
            validate_template(path)
            Image.fromarray(np.zeros((64, 64), np.uint16)).save(path/'bundle_instances_UNKNOWN.tif')
            with self.assertRaises(ValueError):
                validate_template(path)

    def test_unknown_pairs_never_supervised(self):
        labels, valid = affinity_targets(unknown_instances((32, 32)))
        self.assertFalse(valid.any())
        self.assertFalse(labels.any())

    def test_affinity_same_split_background_unknown(self):
        ids = np.array([[1, 1, 2, 0, IGNORE]], dtype=np.uint16)
        labels, valid = affinity_targets(ids, [(0, 1)])
        np.testing.assert_array_equal(valid[0, 0], [True, True, True, False, False])
        np.testing.assert_array_equal(labels[0, 0], [1, 0, 0, 0, 0])

    def test_negative_offset_and_boundary(self):
        ids = np.ones((3, 3), dtype=np.uint16)
        labels, valid = affinity_targets(ids, [(-1, 0), (0, -1), (99, 0)])
        self.assertEqual(int(valid.sum()), 12)
        self.assertEqual(int(labels.sum()), 12)
        self.assertFalse(valid[0, 0].any())

    def test_background_background_ignored(self):
        _, valid = affinity_targets(np.zeros((32, 32), np.uint16))
        self.assertFalse(valid.any())

    def test_invalid_affinity_inputs(self):
        for array in [np.zeros((4, 4), np.float32), np.array([[-1]], np.int32)]:
            with self.assertRaises(ValueError):
                affinity_targets(array)
        with self.assertRaises(ValueError):
            affinity_targets(np.ones((4, 4), np.uint16), [(0, 0)])


if __name__ == '__main__':
    unittest.main()
