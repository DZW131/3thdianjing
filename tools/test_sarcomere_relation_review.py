from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from prepare_sarcomere_relation_rois import IGNORE, sha, write_json
from sarcomere_relation_review import import_reviews, proposals, rasterize, validate_relations


def polygon(label, points, reviewed=True):
    return dict(label=label, points=points, flags=dict(reviewed=reviewed), shape_type='polygon')


def document(shapes):
    return dict(imagePath='raw.png', imageHeight=32, imageWidth=32, shapes=shapes)


class ReviewTests(unittest.TestCase):
    def test_adjacent_candidate_ids_not_merged(self):
        mask = np.zeros((40, 40), np.uint16)
        mask[5:35, 2:20] = 1
        mask[5:35, 20:38] = 2
        shapes = proposals(mask, 'bundle', minimum=1)
        self.assertEqual(len(shapes), 2)
        self.assertTrue(all(s['flags']['reviewed'] is False for s in shapes))

    def test_unreviewed_is_unknown(self):
        maps, objects, skipped = rasterize(document([polygon('bundle:1', [[1,1],[8,1],[8,8]], False)]), (32, 32))
        self.assertTrue(np.all(maps['bundle'] == IGNORE))
        self.assertFalse(objects)
        self.assertEqual(skipped, 1)

    def test_separate_z_and_bundle_maps(self):
        shapes = [polygon('bundle:1', [[1,1],[20,1],[20,20],[1,20]]),
                  polygon('z:1', [[4,4],[6,4],[6,12],[4,12]])]
        maps, objects, _ = rasterize(document(shapes), (32, 32))
        self.assertEqual(maps['bundle'][5,5], 1)
        self.assertEqual(maps['z'][5,5], 1)
        self.assertEqual(maps['z'][0,0], IGNORE)
        self.assertEqual(objects, {'bundle:1', 'z:1'})

    def test_conflicting_polygons_rejected(self):
        pts = [[1,1],[8,1],[8,8]]
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            rasterize(document([polygon('bundle:1', pts), polygon('bundle:2', pts)]), (32,32))

    def test_background_is_explicit(self):
        maps, _, _ = rasterize(document([polygon('bundle_background', [[1,1],[8,1],[8,8]])]), (32,32))
        self.assertEqual(maps['bundle'][2,3], 0)
        self.assertEqual(maps['bundle'][0,0], IGNORE)

    def test_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            rasterize(document([polygon('bundle:1', [[-1,1],[8,1],[8,8]])]), (32,32))

    def test_adjacency_requires_bundle(self):
        relation = dict(object1='z:1', object2='z:2', type='adjacent_sarcomere', decision='yes')
        with self.assertRaises(ValueError):
            validate_relations([relation], {'z:1', 'z:2'})

    def test_uncertain_not_supervised(self):
        relation = dict(object1='z:1', object2='bundle:1', type='z_in_bundle', decision='uncertain')
        result = validate_relations([relation], {'z:1','bundle:1'})
        self.assertFalse(result[0]['supervised'])

    def test_reverse_duplicate_rejected(self):
        relation = dict(object1='z:1', object2='z:2', type='same_z_boundary', decision='yes')
        reverse = dict(relation, object1='z:2', object2='z:1', decision='no')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_relations([relation, reverse], {'z:1','z:2'})

    def fixture(self, root):
        src = root/'source'
        roi = src/'dev00_roi00'
        roi.mkdir(parents=True)
        Image.new('RGB', (32, 32)).save(roi/'raw.png')
        write_json(roi/'raw.json', document([polygon('bundle:1', [[1,1],[8,1],[8,8]])]))
        write_json(roi/'review_record.json', dict(reviewed=True, reviewer='SYNTHETIC_TEST_ONLY',
            reviewed_at=datetime.now(timezone.utc).isoformat(), provenance='human_review',
            annotation_sha256=sha(roi/'raw.json'), image_sha256=sha(roi/'raw.png'), relations=[]))
        write_json(src/'manifest.json', dict(rois=[dict(roi_id=roi.name, case_group='test_group',
            raw_sha256=sha(roi/'raw.png'))]))
        return src, roi

    def test_reviewed_roundtrip_is_not_training_ready(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, _ = self.fixture(root)
            result = import_reviews(src, root/'out')
            self.assertEqual(result['reviewed'], 1)
            self.assertFalse(result['ready_for_training'])
            with np.load(root/'out/dev00_roi00/supervision.npz') as target:
                self.assertTrue(target['affinity_valid'].any())
                self.assertEqual(target['bundle_ids'][0,0], IGNORE)

    def test_annotation_changed_after_review_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, roi = self.fixture(root)
            (roi/'raw.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                import_reviews(src, root/'out')

    def test_unreviewed_is_pending(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, roi = self.fixture(root)
            write_json(roi/'review_record.json', dict(reviewed=False))
            result = import_reviews(src, root/'out')
            self.assertEqual(result['reviewed'], 0)
            self.assertEqual(result['pending'], 1)


if __name__ == '__main__':
    unittest.main()
