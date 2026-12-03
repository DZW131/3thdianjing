"""Build an unreviewed relation-annotation queue, never pseudo instance truth."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


IGNORE = 65535


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding='utf-8')


def unknown_instances(shape):
    return np.full(shape, IGNORE, dtype=np.uint16)


def overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return x*y / min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))


def select_boxes(annotation, prediction, regions, size=768):
    """Two reproducible sampling proxies; no anatomical error classification."""
    if annotation.ndim != 2 or annotation.shape != prediction.shape or regions.shape != annotation.shape:
        raise ValueError('Matching 2D masks required')
    h, w = annotation.shape
    if size < 32 or min(h, w) < size:
        raise ValueError('Crop size must fit the image and be >=32')
    known, pred = annotation == 10, prediction == 10
    distance = ndi.distance_transform_edt(~pred) if pred.any() else np.full(pred.shape, np.inf)
    missed = known & (distance > 8)
    # Avoid the usual footer during sampling only; retain the entire source image hash.
    bottom = max(size, int(h*.88))
    ys = sorted(set(list(range(0, bottom-size+1, size//2)) + [bottom-size]))
    xs = sorted(set(list(range(0, w-size+1, size//2)) + [w-size]))
    candidates = []
    for y in ys:
        for x in xs:
            s = np.s_[y:y+size, x:x+size]
            r = regions[s]
            ids = np.unique(r[r > 0])
            candidates.append(dict(box=[x, y, x+size, y+size],
                known_z_pixels=int(known[s].sum()), missed_known_z_pixels=int(missed[s].sum()),
                predicted_z_pixels=int(pred[s].sum()), region_count=len(ids),
                region_foreground_pixels=int((r > 0).sum())))
    first = max(candidates, key=lambda c: (c['missed_known_z_pixels'], c['known_z_pixels']))
    remaining = [c for c in candidates if overlap(c['box'], first['box']) <= .35]
    if not remaining:
        raise ValueError('Image cannot supply two sufficiently distinct crops')
    second = max(remaining, key=lambda c: (c['predicted_z_pixels']*c['region_foreground_pixels'],
                                         c['region_count']))
    return [('known_z_gap_proxy', first), ('region_z_context_proxy', second)]


def validate_template(directory):
    spec = json.loads((directory/'annotation_template.json').read_text(encoding='utf-8'))
    mask = np.asarray(Image.open(directory/'bundle_instances_UNKNOWN.tif'))
    with Image.open(directory/'raw.png') as raw:
        shape = (raw.height, raw.width)
    if mask.shape != shape or mask.dtype != np.uint16:
        raise ValueError('Invalid unknown template geometry/type')
    if not np.all(mask == IGNORE) or spec['review_status'] != 'unreviewed':
        raise ValueError('Expected untouched unknown template, not training truth')
    if spec['objects'] or spec['relations'] or spec['reviewer']:
        raise ValueError('Review fields must be empty at export')


def build(inputs, prepared, output, size=768):
    if output.exists():
        raise ValueError('Use a fresh output directory')
    source_manifest = inputs/'manifest.json'
    frozen_manifest = prepared/'manifest.json'
    manifest_hashes = {str(p.resolve()): sha(p) for p in [source_manifest, frozen_manifest]}
    samples = json.loads(source_manifest.read_text(encoding='utf-8'))['samples']
    frozen = json.loads(frozen_manifest.read_text(encoding='utf-8'))
    if not frozen.get('complete'):
        raise ValueError('Complete frozen baseline required')
    by_case = {s['case']: s for s in frozen['cases']}
    audits, rois, hashes, tiles = [], [], manifest_hashes, []
    output.mkdir(parents=True)
    for sample in sorted(samples, key=lambda s: s['development_id']):
        case = sample['development_id']
        spec = by_case[case]
        directory = prepared/case
        for name, expected in spec['snapshot_sha256'].items():
            path = directory/name
            if sha(path) != expected:
                raise ValueError(f'Frozen source changed: {path}')
            hashes[str(path.resolve())] = expected
        paths = {k: inputs/case/name for k, name in [('image', 'image.jpg'),
                 ('annotation', 'annotation.png'), ('prediction', 'prediction.png')]}
        for key, path in paths.items():
            actual = sha(path)
            if actual != sample['sha256'][key]:
                raise ValueError(f'Input manifest hash mismatch: {path}')
            hashes[str(path.resolve())] = actual
        if sha(paths['image']) != spec['snapshot_sha256']['image.jpg'] or sha(paths['prediction']) != spec['snapshot_sha256']['prediction.png']:
            raise ValueError('Development input and frozen baseline do not match')
        raw = Image.open(paths['image']).convert('RGB')
        annotation = np.asarray(Image.open(paths['annotation']))
        prediction = np.asarray(Image.open(paths['prediction']))
        region = Image.open(directory/'region_ids.tif').resize(raw.size, Image.Resampling.NEAREST)
        regions = np.asarray(region)
        if annotation.shape != (raw.height, raw.width):
            raise ValueError('Annotation/image shape mismatch')
        values, counts = np.unique(annotation, return_counts=True)
        audits.append(dict(development_id=case, case_group=sample['case'],
            original_sample_id=sample['sample_id'], width=raw.width, height=raw.height,
            annotation_class_counts={str(int(v)): int(n) for v, n in zip(values, counts)},
            annotation_provenance='Physician semantic labels, non-exhaustive',
            verified_bundle_instances=False, verified_adjacency=False,
            split='development_only_not_independent_test'))
        graph = json.loads((directory/'frozen_graph.json').read_text())
        fragments = graph['fragments']
        for index, (reason, candidate) in enumerate(select_boxes(annotation, prediction, regions, size)):
            roi_id = f'{case}_roi{index:02d}'
            dest = output/roi_id
            dest.mkdir()
            box = candidate['box']
            x0, y0, x1, y1 = box
            s = np.s_[y0:y1, x0:x1]
            crop = raw.crop(box)
            crop.save(dest/'raw.png')
            Image.fromarray(annotation[s]).save(dest/'physician_partial_semantic.png')
            Image.fromarray(prediction[s]).save(dest/'model_semantic_CANDIDATE.png')
            region.crop(box).save(dest/'model_bundle_CANDIDATE.tif')
            Image.fromarray(unknown_instances((size, size))).save(dest/'bundle_instances_UNKNOWN.tif')
            template = dict(schema_version=1, roi_id=roi_id, review_status='unreviewed', reviewer='',
                coordinate_order='xy', coordinates='ROI native pixels; source_xy=roi_xy+[x0,y0]',
                source_box_xyxy=box, objects=[], relations=[],
                fully_reviewed_areas=[], unknown_value=IGNORE, verified_background_value=0,
                instance_ids='1..65534: locally reviewed bundle segments; split at real branches',
                object_types=['local_bundle_segment', 'z_boundary'],
                relation_types=['same_z_boundary', 'same_local_bundle', 'adjacent_sarcomere', 'branch'],
                relation_fields=['object1', 'object2', 'type', 'decision: yes/no/uncertain'],
                policy='AI candidates are not GT; unreviewed areas ignored, including unmarked background')
            write_json(dest/'annotation_template.json', template)
            contacts = [dict(fragment_id=f['fragment_id'], parent_z=f['parent_z'],
                candidate_region_id=f['region_id'], x=f['col']-x0, y=f['row']-y0,
                source='baseline proposal, NOT verified identity') for f in fragments
                if y0 <= f['row'] < y1 and x0 <= f['col'] < x1]
            write_json(dest/'candidate_contacts.json', contacts)
            partial = np.asarray(crop).copy()
            known = annotation[s] == 10
            partial[known & ~ndi.binary_erosion(known)] = [30, 240, 80]
            pred_panel = np.asarray(crop).copy()
            zp = prediction[s] == 10
            pred_panel[zp & ~ndi.binary_erosion(zp)] = [0, 220, 240]
            boundary = (regions[s] > 0) & (ndi.maximum_filter(regions[s], 3) != ndi.minimum_filter(regions[s], 3))
            pred_panel[boundary] = [255, 200, 50]
            sheet = Image.new('RGB', (size*3, size+48), 'white')
            for j, (panel, title) in enumerate([(crop, 'Raw TEM'), (Image.fromarray(partial), 'Existing Z labels (partial)'),
                     (Image.fromarray(pred_panel), 'AI Z + bundle boundary CANDIDATES')]):
                sheet.paste(panel, (j*size, 48))
                ImageDraw.Draw(sheet).text((j*size+8, 10), f'{roi_id}: {title}', fill='black')
            sheet.save(dest/'review.png')
            thumb = sheet.copy()
            thumb.thumbnail((960, 340))
            tiles.append(thumb)
            validate_template(dest)
            files = {p.name: sha(p) for p in sorted(dest.iterdir()) if p.is_file()}
            rois.append(dict(roi_id=roi_id, development_id=case, case_group=sample['case'],
                sample_id=sample['sample_id'], source_box_xyxy=box, sampling_reason=reason,
                sampling_proxy=candidate, split='development_only_not_independent_test',
                review_status='unreviewed', ready_for_training=False, files_sha256=files))
    for path, expected in hashes.items():
        if sha(path) != expected:
            raise ValueError(f'Source mutated during export: {path}')
    width, height = max(t.width for t in tiles), max(t.height for t in tiles)
    contact = Image.new('RGB', (width*2, height*((len(tiles)+1)//2)), 'white')
    for i, tile in enumerate(tiles):
        contact.paste(tile, ((i%2)*width, (i//2)*height))
    contact.save(output/'contact_sheet.jpg', quality=90)
    with (output/'review_queue.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['roi_id', 'case_group', 'sampling_reason', 'reviewer',
             'review_status', 'actual_failure_type', 'notes'])
        writer.writeheader()
        for row in rois:
            writer.writerow({k: row.get(k, '') for k in writer.fieldnames})
    write_json(output/'label_audit.json', dict(scope='Eight cached development images only; not full server inventory',
        samples=audits, limitations=['Original labels do not establish complete bundle identities/adjacency',
            'Development ROIs must not be reported as independent test performance']))
    result = dict(complete=True, rois=rois, count=len(rois), case_groups=len(audits),
        reviewed_rois=0, ready_for_training=False, unknown_instance_value=IGNORE,
        candidate_regions='Nearest-neighbor upsampling of frozen, repaired AI region IDs; NOT anatomical instances',
        sampling='Deterministic proxy selection, not confirmed failure categories; 8px diagnostic only, not physical tolerance',
        source_sha256=hashes, script_sha256=sha(__file__))
    write_json(output/'manifest.json', result)
    return dict(rois=len(rois), case_groups=len(audits), reviewed_rois=0, ready_for_training=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--size', type=int, default=768)
    args = parser.parse_args()
    print(json.dumps(build(args.inputs, args.prepared, args.output, args.size)))


if __name__ == '__main__':
    main()
