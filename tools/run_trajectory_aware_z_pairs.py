"""Compare isotropic and myofibril-texture-aware local Z-pair paths."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize

from model_bundle_local_z import local_fragments, region_ids
from sarcgraph_texture import texture_fields
from trajectory_aware_z_pairs import pair_candidates


def _write_rows(path, rows):
    fields = sorted({key for row in rows for key in row if key != 'path_rc'})
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ['status'])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value for key, value in row.items() if key != 'path_rc'})


def _draw(image, segments, selected, title):
    canvas = image.copy().convert('RGB')
    draw = ImageDraw.Draw(canvas)
    for row in selected:
        path = np.asarray(row['path_rc'], dtype=float)
        xy = [(float(point[1]), float(point[0])) for point in path]
        if len(xy) >= 2:
            draw.line(xy, fill=(255, 205, 35), width=4)
    for segment in segments:
        a, b = segment
        draw.line([(float(a[1]), float(a[0])), (float(b[1]), float(b[0]))],
                  fill=(0, 235, 240), width=3)
    canvas.thumbnail((1000, 1000))
    panel = Image.new('RGB', (1020, 1050), 'white')
    panel.paste(canvas, (10, 35))
    ImageDraw.Draw(panel).text((10, 10), title, fill='black')
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--nodes', type=Path, required=True)
    parser.add_argument('--regions', type=Path, required=True,
                        help='folder containing <case>_effective_region_labels.png')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', default=[f'dev{i:02d}' for i in range(8)])
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--anisotropy', type=float, default=3.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output directory must not exist; refusing to overwrite')
    args.output.mkdir(parents=True)
    summaries = []

    for case in args.cases:
        image = Image.open(args.inputs / case / 'image.jpg').convert('RGB')
        objects = pd.read_csv(args.nodes / case / 'prediction' / 'z_objects.csv')
        segments = objects[['p1_x', 'p1_y', 'p2_x', 'p2_y']].to_numpy(float).reshape(-1, 2, 2)
        labels = np.asarray(Image.open(args.regions / f'{case}_effective_region_labels.png'))
        if labels.ndim == 3:
            labels = labels[..., 0]
        if abs(labels.shape[0] / image.height - args.scale) > .01 or abs(labels.shape[1] / image.width - args.scale) > .01:
            raise ValueError(f'{case}: region scale does not match --scale={args.scale}')
        components = region_ids(labels)
        small_gray = np.asarray(image.convert('L').resize((labels.shape[1], labels.shape[0]),
                                                          Image.Resampling.BILINEAR))
        fields = texture_fields(small_gray, scales=(1.5, 3.0))
        fragments = local_fragments(segments, components, args.scale)
        by_setting = {}
        for setting, anisotropy in [('region_geodesic', 0.0),
                                    ('trajectory_weighted', args.anisotropy)]:
            selected_all, audit_all = [], []
            for region_id in range(1, int(components.max()) + 1):
                mask = skeletonize(components == region_id)
                members = [fragment for fragment in fragments if fragment['region_id'] == region_id]
                if len(members) < 2:
                    continue
                chosen, audit, _ = pair_candidates(members, mask, fields, segments,
                                                   anisotropy=anisotropy, scale=args.scale)
                for row in audit:
                    row['region_id'] = region_id
                audit_all.extend(audit)
                selected_all.extend(chosen)
            by_setting[setting] = (selected_all, audit_all)
            _write_rows(args.output / f'{case}_{setting}_pairs.csv', audit_all)
            (args.output / f'{case}_{setting}_paths.json').write_text(
                json.dumps(selected_all, indent=2), encoding='utf-8')

        panels = []
        for setting in ['region_geodesic', 'trajectory_weighted']:
            selected = by_setting[setting][0]
            panels.append(_draw(image, segments, selected,
                                f'{case}: {setting} | {len(selected)} candidate links, NOT validated'))
        comparison = Image.new('RGB', (2040, 1050), 'white')
        comparison.paste(panels[0], (0, 0))
        comparison.paste(panels[1], (1020, 0))
        comparison.save(args.output / f'{case}_comparison.png')
        summaries.append({
            'case': case,
            'z_nodes': len(objects),
            'local_fragments': len(fragments),
            'region_geodesic_selected': len(by_setting['region_geodesic'][0]),
            'trajectory_weighted_selected': len(by_setting['trajectory_weighted'][0]),
            'region_geodesic_eligible_pairs': sum(bool(r.get('eligible')) for r in by_setting['region_geodesic'][1]),
            'trajectory_weighted_eligible_pairs': sum(bool(r.get('eligible')) for r in by_setting['trajectory_weighted'][1]),
            'status': 'development-only candidate comparison; no pair-level ground truth',
        })
        print(json.dumps(summaries[-1]), flush=True)

    (args.output / 'summary.json').write_text(json.dumps({
        'experiment': 'local myofibril trajectory cost on fixed region skeleton and Z fragments',
        'settings': {'control': 'isotropic region shortest path',
                     'test': 'coherence-weighted tangent alignment path cost',
                     'anisotropy_penalty': args.anisotropy,
                     'orientation_scales_grid_px': [1.5, 3.0],
                     'region_scale': args.scale},
        'cases': summaries,
        'limitations': [
            'texture tangent is only a weak proxy for myofibril trajectory',
            'predicted semantic regions are not validated myofibril instances',
            'selected links are candidate adjacent pairs, not confirmed anatomy',
            'no independent pair-level adjacency ground truth is available',
            'candidate counts cannot establish accuracy or improvement',
        ],
    }, indent=2), encoding='utf-8')
    (args.output / 'README.md').write_text(
        '# Local Z-pair trajectory experiment\n\n'
        'Research-only comparison of isotropic paths and paths penalized for disagreement '
        'with local structure-tensor tangent. Cyan: fitted Z components; yellow: selected '
        'candidate paths. No source masks or checkpoints are modified. Review CSVs include '
        'pair-level path/orientation evidence; no adjacency labels are supplied, so the output '
        'must not be reported as accuracy or validated sarcomere reconstruction.\n',
        encoding='utf-8')


if __name__ == '__main__':
    main()
