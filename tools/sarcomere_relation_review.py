"""Local LabelMe proposal export and explicitly reviewed supervision import."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import approximate_polygon, find_contours

from prepare_sarcomere_relation_rois import IGNORE, sha, write_json
from sarcomere_relation_targets import affinity_targets


def proposals(mask, prefix, minimum=80, limit=8):
    result = []
    components = np.zeros(mask.shape, np.int32)
    candidates = []
    offset = 0
    for original_id in np.unique(mask[mask > 0]):
        local, n = ndi.label(mask == original_id)
        for component in range(1, n+1):
            area = int((local == component).sum())
            candidates.append((offset+component, area, int(original_id)))
        components[local > 0] = local[local > 0]+offset
        offset += n
    for identity in sorted(candidates, key=lambda x: (-x[1], x[0]))[:limit]:
        if identity[1] < minimum:
            continue
        binary = components == identity[0]
        loops = find_contours(np.pad(binary, 1), .5)
        if not loops:
            continue
        rc = approximate_polygon(max(loops, key=len), tolerance=2)-1
        rc[:, 0] = np.clip(rc[:, 0], 0, mask.shape[0]-1)
        rc[:, 1] = np.clip(rc[:, 1], 0, mask.shape[1]-1)
        if len(rc) < 4:
            continue
        result.append(dict(label=f'{prefix}:{len(result)+1}', points=rc[:, ::-1].tolist(),
            group_id=None, shape_type='polygon', flags={'reviewed': False},
            description=f'Unreviewed source ID {identity[2]}; exterior only. Check holes, joins, identity.'))
    return result


def rasterize(document, shape):
    h, w = shape
    if document.get('imageHeight') != h or document.get('imageWidth') != w or document.get('imagePath') != 'raw.png':
        raise ValueError('Image path/dimensions do not match frozen ROI')
    maps = {'bundle': np.full(shape, IGNORE, np.uint16), 'z': np.full(shape, IGNORE, np.uint16)}
    objects, skipped = set(), 0
    for obj in document['shapes']:
        if obj.get('flags', {}).get('reviewed') is not True:
            skipped += 1
            continue
        label = obj['label']
        if label in ['bundle_background', 'z_background']:
            kind, value = label.split('_')[0], 0
        else:
            match = re.fullmatch(r'(bundle|z):([1-9][0-9]*)', label)
            if not match or not 1 <= int(match[2]) < IGNORE:
                raise ValueError(f'Unsupported reviewed label: {label}')
            kind, value = match[1], int(match[2])
            objects.add(label)
        xy = np.asarray(obj['points'], dtype=float)
        if obj.get('shape_type') != 'polygon' or xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all():
            raise ValueError('Finite polygons with >=3 points required')
        if np.any(xy < 0) or np.any(xy[:, 0] > w-1) or np.any(xy[:, 1] > h-1):
            raise ValueError('Polygon outside ROI')
        canvas = Image.new('1', (w, h))
        ImageDraw.Draw(canvas).polygon([tuple(p) for p in xy], fill=1)
        selected = np.asarray(canvas, dtype=bool)
        current = maps[kind]
        if np.any(selected & (current != IGNORE) & (current != value)):
            raise ValueError('Conflicting reviewed polygons; fix overlap explicitly')
        current[selected] = value
    return maps, objects, skipped


def validate_relations(relations, objects):
    output, seen = [], set()
    types = {'same_z_boundary': ('z', 'z'), 'same_local_bundle': ('bundle', 'bundle'),
             'z_in_bundle': ('z', 'bundle'), 'adjacent_sarcomere': ('z', 'z'),
             'branch': ('bundle', 'bundle')}
    for relation in relations:
        a, b = relation['object1'], relation['object2']
        kind, decision = relation['type'], relation['decision']
        if kind not in types or decision not in ['yes', 'no', 'uncertain']:
            raise ValueError('Invalid relation type/decision')
        if a == b or a not in objects or b not in objects:
            raise ValueError('Relation must reference distinct reviewed objects')
        if (a.split(':')[0], b.split(':')[0]) != types[kind]:
            raise ValueError('Relation object types do not match')
        if kind == 'adjacent_sarcomere' and relation.get('bundle') not in objects:
            raise ValueError('Adjacency requires a reviewed bundle reference')
        if kind == 'adjacent_sarcomere' and not relation['bundle'].startswith('bundle:'):
            raise ValueError('Adjacency bundle reference must be a bundle')
        endpoints = (a, b) if kind == 'z_in_bundle' else tuple(sorted([a, b]))
        key = (kind, endpoints, relation.get('bundle'))
        if key in seen:
            raise ValueError('Duplicate/contradictory relation')
        seen.add(key)
        output.append({**relation, 'supervised': decision != 'uncertain'})
    return output


def export(rois, output):
    manifest = json.loads((rois/'manifest.json').read_text())
    if output.exists():
        raise ValueError('Use a fresh output directory')
    output.mkdir(parents=True)
    rows = []
    for row in manifest['rois']:
        identity = row['roi_id']
        if not re.fullmatch(r'dev[0-9]+_roi[0-9]+', identity):
            raise ValueError('Unsafe ROI identifier')
        src, dst = rois/identity, output/identity
        for name, expected in row['files_sha256'].items():
            if Path(name).name != name or sha(src/name) != expected:
                raise ValueError('ROI source modified before proposal export')
        dst.mkdir()
        shutil.copyfile(src/'raw.png', dst/'raw.png')
        shutil.copyfile(src/'review.png', dst/'reference.png')
        with Image.open(src/'raw.png') as raw:
            w, h = raw.size
        bundles = np.asarray(Image.open(src/'model_bundle_CANDIDATE.tif'))
        doctor = np.asarray(Image.open(src/'physician_partial_semantic.png'))
        shapes = proposals(bundles, 'bundle', minimum=256, limit=6)
        shapes += proposals(doctor == 10, 'z', minimum=30, limit=12)
        document = dict(version='5.0.1', flags={}, shapes=shapes, imagePath='raw.png',
                        imageData=None, imageHeight=h, imageWidth=w)
        write_json(dst/'raw.json', document)
        write_json(dst/'review_record.json', dict(reviewed=False, reviewer='', reviewed_at='',
            provenance='human_review', annotation_sha256='', image_sha256=sha(dst/'raw.png'),
            relations=[], note='Fill only after actual local review. Unchecked shapes stay ignored.'))
        rows.append(dict(roi_id=identity, case_group=row['case_group'],
            development_only=True, raw_sha256=sha(dst/'raw.png'),
            proposal_sha256=sha(dst/'raw.json'), proposal_count=len(shapes)))
    write_json(output/'manifest.json', dict(rois=rows, source_manifest_sha256=sha(rois/'manifest.json'),
        provenance='Unreviewed AI/partial-physician exterior proposals, NOT training truth',
        warnings=['Proposal count capped per ROI; absence is not negative',
                  'Exterior contours omit holes and can merge touching regions; correct manually',
                  'LabelMe editor itself not installed or interactively verified in this environment'],
        script_sha256=sha(__file__)))
    return dict(rois=len(rows), proposals=sum(r['proposal_count'] for r in rows), reviewed=0)


def import_reviews(source, output):
    manifest = json.loads((source/'manifest.json').read_text())
    if output.exists():
        raise ValueError('Use a fresh output directory')
    output.mkdir(parents=True)
    accepted, pending = [], []
    for row in manifest['rois']:
        identity = row['roi_id']
        if not re.fullmatch(r'dev[0-9]+_roi[0-9]+', identity):
            raise ValueError('Unsafe ROI identifier')
        directory = source/identity
        record = json.loads((directory/'review_record.json').read_text())
        if record.get('reviewed') is not True:
            pending.append(identity)
            continue
        annotation = directory/'raw.json'
        if not str(record.get('reviewer', '')).strip() or record.get('provenance') != 'human_review':
            raise ValueError('Explicit human review provenance required')
        date = datetime.fromisoformat(record.get('reviewed_at', ''))
        if date.tzinfo is None:
            raise ValueError('Review time must include timezone')
        if record['annotation_sha256'] != sha(annotation) or record['image_sha256'] != row['raw_sha256'] or sha(directory/'raw.png') != row['raw_sha256']:
            raise ValueError('Reviewed image/annotation hash mismatch')
        with Image.open(directory/'raw.png') as raw:
            shape = (raw.height, raw.width)
        document = json.loads(annotation.read_text(encoding='utf-8'))
        maps, objects, skipped = rasterize(document, shape)
        if not np.any(maps['bundle'] != IGNORE):
            raise ValueError('Review has no confirmed bundle/background pixels')
        relations = validate_relations(record.get('relations', []), objects)
        labels, valid = affinity_targets(maps['bundle'])
        target = output/identity
        target.mkdir()
        np.savez_compressed(target/'supervision.npz', bundle_ids=maps['bundle'],
            z_ids=maps['z'], affinity=labels, affinity_valid=valid,
            offsets_rc=np.array([[0, 1], [1, 0], [0, 16], [16, 0]]))
        shutil.copyfile(directory/'raw.png', target/'raw.png')
        shutil.copyfile(annotation, target/'reviewed_labelme.json')
        shutil.copyfile(directory/'review_record.json', target/'review_record.json')
        write_json(target/'relations.json', relations)
        accepted.append(dict(roi_id=identity, case_group=row['case_group'], development_only=True,
            ignored_candidate_shapes=skipped, reviewed_bundle_pixels=int((maps['bundle'] != IGNORE).sum()),
            positive_affinity_pairs=int((labels[valid] == 1).sum()), negative_affinity_pairs=int((labels[valid] == 0).sum()),
            supervised_relations=sum(r['supervised'] for r in relations),
            source_annotation_sha256=sha(annotation), source_image_sha256=row['raw_sha256'],
            target_sha256=sha(target/'supervision.npz')))
    write_json(output/'manifest.json', dict(reviewed=accepted, pending=pending,
        ready_for_training=False, reason='Case-level split and independent validation not established',
        source_manifest_sha256=sha(source/'manifest.json'), script_sha256=sha(__file__)))
    return dict(reviewed=len(accepted), pending=len(pending), ready_for_training=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'import'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps((export if args.action == 'export' else import_reviews)(args.source, args.output)))


if __name__ == '__main__':
    main()
