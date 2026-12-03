"""Render pixel-resolution crops around SarcGraph edges changed by re-selection."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from render_sarcgraph_reselection_diff import edge_key, read_csv, sha256


def crop_box(image_size, points, padding=120):
    width, height = image_size
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0 = max(0, int(min(xs) - padding))
    y0 = max(0, int(min(ys) - padding))
    x1 = min(width, int(max(xs) + padding + 1))
    y1 = min(height, int(max(ys) + padding + 1))
    return x0, y0, x1, y1


def grid_xy_to_source(row, col, grid_scale):
    return float(col) / grid_scale, float(row) / grid_scale


def z_xy_to_source(row, col):
    return float(col), float(row)


def render_edge_crop(case, dev_id, image_path, edge, z_rows, kind, output_path,
                     grid_scale=.25, padding=160):
    with Image.open(image_path) as source:
        gray = source.convert('L')
        a = grid_xy_to_source(edge['candidate1_row_grid'], edge['candidate1_col_grid'], grid_scale)
        b = grid_xy_to_source(edge['candidate2_row_grid'], edge['candidate2_col_grid'], grid_scale)
        box = crop_box(gray.size, [a, b], padding)
        crop = gray.crop(box).convert('RGB')
    header, gap = 48, 8
    canvas = Image.new('RGB', (crop.width * 2 + gap, crop.height + header), (18, 18, 18))
    canvas.paste(crop, (0, header))
    canvas.paste(crop, (crop.width + gap, header))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    edge_id = f"Z{edge['z1']}-Z{edge['z2']}"
    changed_color = (255, 215, 0) if kind == 'added' else (255, 65, 65)
    draw.text((5, 4), f'{dev_id} {edge_id} | frozen baseline', fill='white', font=font)
    draw.text((crop.width + gap + 5, 4), f'{dev_id} {edge_id} | soft re-selection',
              fill='white', font=font)
    left_state = 'edge absent' if kind == 'added' else 'edge present (removed)'
    right_state = 'added candidate (unverified)' if kind == 'added' else 'edge absent after re-selection'
    draw.text((5, 23), f'{left_state} | cyan: predicted Z fragments',
              fill=(220, 220, 220), font=font)
    draw.text((crop.width + gap + 5, 23), f'{right_state} | changed edge: {"yellow" if kind == "added" else "red"}',
              fill=(220, 220, 220), font=font)
    offset1, offset2 = (0, header), (crop.width + gap, header)
    for z in z_rows:
        p1 = z_xy_to_source(z['p1_y'], z['p1_x'])
        p2 = z_xy_to_source(z['p2_y'], z['p2_x'])
        local1 = (p1[0] - box[0], p1[1] - box[1])
        local2 = (p2[0] - box[0], p2[1] - box[1])
        for ox, oy in (offset1, offset2):
            draw.line((local1[0] + ox, local1[1] + oy,
                       local2[0] + ox, local2[1] + oy), fill=(0, 235, 245), width=3)
    for ox, oy in [offset2] if kind == 'added' else [offset1]:
        p1 = (a[0] - box[0] + ox, a[1] - box[1] + oy)
        p2 = (b[0] - box[0] + ox, b[1] - box[1] + oy)
        draw.line((*p1, *p2), fill=changed_color, width=4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=95)


def run(inputs, candidates_path, z_objects_path, baseline_path, selected_path,
        output_path, grid_scale=.25, padding=160):
    inputs, output_path = Path(inputs), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f'Output must be new: {output_path}')
    candidates = read_csv(Path(candidates_path))
    z_objects = read_csv(Path(z_objects_path))
    baseline_rows = read_csv(Path(baseline_path))
    selected_rows = read_csv(Path(selected_path))
    candidate_lookup = {edge_key(row): row for row in candidates}
    baseline = {edge_key(row) for row in baseline_rows}
    selected = {edge_key(row) for row in selected_rows}
    manifest = json.loads((inputs / 'manifest.json').read_text(encoding='utf-8'))
    dev_by_case = {sample['sample_id']: sample['development_id'] for sample in manifest['samples']}
    z_by_case = defaultdict(list)
    for row in z_objects:
        z_by_case[row['case']].append(row)
    image_by_case = {}
    changed = []
    for key in sorted(baseline ^ selected):
        case = key[0]
        dev_id = dev_by_case.get(case)
        if dev_id is None:
            continue
        edge = candidate_lookup[key]
        kind = 'added' if key in selected else 'removed'
        filename = f'{dev_id}_{kind}_z{key[1]}_z{key[2]}.jpg'
        image_path = inputs / dev_id / 'image.jpg'
        image_by_case[case] = image_path
        render_edge_crop(case, dev_id, image_path, edge, z_by_case[case], kind,
                         output_path / filename, grid_scale, padding)
        changed.append({
            'case': case, 'development_id': dev_id, 'change': kind,
            'z1': key[1], 'z2': key[2],
            'geometry_flag': edge['geometry_flag'],
            'direction_flag': edge['direction_flag'],
            'period_status': edge['period_status'],
            'crop': filename,
        })
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / 'changed_edges.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(changed[0]) if changed else ['case'])
        writer.writeheader()
        writer.writerows(changed)
    inputs_hashes = {
        'dev_manifest': inputs / 'manifest.json',
        'candidate_pool': Path(candidates_path),
        'z_objects': Path(z_objects_path),
        'baseline_edges': Path(baseline_path),
        'reselected_edges': Path(selected_path),
    }
    (output_path / 'input_manifest.json').write_text(json.dumps({
        'inputs': {key: {'path': str(path), 'sha256': sha256(path)}
                   for key, path in inputs_hashes.items()},
        'grid_scale': grid_scale, 'padding_source_px': padding,
        'changed_edges_rendered': len(changed),
        'coordinate_notes': 'Candidate endpoints are grid coordinates and are scaled to source pixels; Z object endpoints are already in source-image pixels.',
        'interpretation': 'Local image review aid only; changed edges remain unverified candidates.',
    }, indent=2), encoding='utf-8')
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--z-objects', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--grid-scale', type=float, default=.25)
    parser.add_argument('--padding', type=int, default=160)
    args = parser.parse_args()
    result = run(args.inputs, args.candidates, args.z_objects, args.baseline,
                 args.selected, args.output, args.grid_scale, args.padding)
    print(json.dumps({'changed_edges_rendered': len(result), 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
