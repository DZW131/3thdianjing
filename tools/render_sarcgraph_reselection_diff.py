"""Compare frozen SarcGraph edges with soft-evidence re-selection on dev images."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read_csv(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def edge_key(row):
    a, b = sorted((int(row['z1']), int(row['z2'])))
    return row['case'], a, b


def edge_evidence(row):
    geometry = row['geometry_flag'] == 'Z_contact_geometry_consistent'
    direction = row['direction_flag'] == 'supported'
    all_three = geometry and direction and row['period_status'] == 'locally_consistent'
    return geometry and direction, all_three


def summarize_case(case, candidate_rows, baseline_keys, selected_keys):
    lookup = {edge_key(row): row for row in candidate_rows if row['case'] == case}
    added = selected_keys - baseline_keys
    removed = baseline_keys - selected_keys

    def counts(keys):
        evidence = [edge_evidence(lookup[key]) for key in keys if key in lookup]
        return len(keys), sum(gd for gd, _ in evidence), sum(all3 for _, all3 in evidence)

    return {
        'case': case,
        'baseline_edges': len(baseline_keys),
        'reselected_edges': len(selected_keys),
        'retained_edges': len(baseline_keys & selected_keys),
        'added_edges': counts(added)[0],
        'added_geometry_direction': counts(added)[1],
        'added_all_three': counts(added)[2],
        'removed_edges': counts(removed)[0],
        'removed_geometry_direction': counts(removed)[1],
        'removed_all_three': counts(removed)[2],
    }


def draw_z(draw, z_rows, scale, x_offset, y_offset):
    for row in z_rows:
        a = (float(row['p1_x']) * scale + x_offset,
             float(row['p1_y']) * scale + y_offset)
        b = (float(row['p2_x']) * scale + x_offset,
             float(row['p2_y']) * scale + y_offset)
        draw.line((*a, *b), fill=(0, 235, 245), width=2)


def draw_edge(draw, row, scale, x_offset, y_offset, color, width=2):
    a = (float(row['candidate1_col_grid']) * scale + x_offset,
         float(row['candidate1_row_grid']) * scale + y_offset)
    b = (float(row['candidate2_col_grid']) * scale + x_offset,
         float(row['candidate2_row_grid']) * scale + y_offset)
    draw.line((*a, *b), fill=color, width=width)


def render_case(case, image_path, z_rows, edge_rows, baseline_keys,
                selected_keys, output_path, scale=.25):
    with Image.open(image_path) as source:
        gray = source.convert('L')
        size = (round(gray.width * scale), round(gray.height * scale))
        image = gray.resize(size, Image.Resampling.BILINEAR).convert('RGB')
    header, gap = 52, 8
    panel_w, panel_h = size
    canvas = Image.new('RGB', (panel_w * 2 + gap, panel_h + header), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    left = (0, header)
    right = (panel_w + gap, header)
    canvas.paste(image, left)
    canvas.paste(image, right)
    draw.text((6, 5), f'{case} | frozen SarcGraph baseline', fill='white', font=font)
    draw.text((panel_w + gap + 6, 5), 'soft re-selection difference (unverified)',
              fill='white', font=font)
    draw.text((6, 24), 'Z cyan | links green', fill=(220, 220, 220), font=font)
    draw.text((panel_w + gap + 6, 24), 'retained green | added yellow | removed red',
              fill=(220, 220, 220), font=font)
    draw_z(draw, z_rows, scale, *left)
    draw_z(draw, z_rows, scale, *right)
    row_by_key = {edge_key(row): row for row in edge_rows if row['case'] == case}
    for key in sorted(baseline_keys):
        draw_edge(draw, row_by_key[key], scale, *left, (40, 240, 115), 2)
    for key in sorted(baseline_keys & selected_keys):
        draw_edge(draw, row_by_key[key], scale, *right, (40, 240, 115), 2)
    for key in sorted(selected_keys - baseline_keys):
        draw_edge(draw, row_by_key[key], scale, *right, (255, 220, 0), 3)
    for key in sorted(baseline_keys - selected_keys):
        draw_edge(draw, row_by_key[key], scale, *right, (255, 65, 65), 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)


def run(inputs, candidates_path, z_objects_path, baseline_path, selected_path,
        output_path, scale=.25, max_cases=8):
    inputs, output_path = Path(inputs), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f'Output must be new: {output_path}')
    candidate_rows = read_csv(Path(candidates_path))
    z_rows_all = read_csv(Path(z_objects_path))
    baseline_rows = read_csv(Path(baseline_path))
    selected_rows = read_csv(Path(selected_path))
    candidate_by_case = defaultdict(list)
    z_by_case = defaultdict(list)
    for row in candidate_rows:
        candidate_by_case[row['case']].append(row)
    for row in z_rows_all:
        z_by_case[row['case']].append(row)
    baseline_by_case, selected_by_case = defaultdict(set), defaultdict(set)
    for row in baseline_rows:
        baseline_by_case[row['case']].add(edge_key(row))
    for row in selected_rows:
        selected_by_case[row['case']].add(edge_key(row))

    manifest = json.loads((inputs / 'manifest.json').read_text(encoding='utf-8'))
    sample_by_dev = {sample['development_id']: sample['sample_id']
                     for sample in manifest['samples']}
    changes = []
    for dev_id, case in sorted(sample_by_dev.items()):
        base, selected = baseline_by_case[case], selected_by_case[case]
        if base == selected:
            continue
        result = summarize_case(case, candidate_by_case[case], base, selected)
        result['development_id'] = dev_id
        changes.append(result)
    changes.sort(key=lambda row: (row['added_all_three'] + row['removed_all_three'],
                                  row['added_edges'] + row['removed_edges']), reverse=True)
    image_field = 'image.jpg'
    for row in changes[:max_cases]:
        case, dev_id = row['case'], row['development_id']
        render_case(case, inputs / dev_id / image_field, z_by_case[case],
                    candidate_by_case[case], baseline_by_case[case], selected_by_case[case],
                    output_path / f'{dev_id}_{case}.jpg', scale)
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / 'dev_case_differences.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(changes[0]) if changes else ['case'])
        writer.writeheader()
        writer.writerows(changes)
    manifest_inputs = {
        'dev_manifest': inputs / 'manifest.json',
        'candidate_pool': Path(candidates_path),
        'z_objects': Path(z_objects_path),
        'baseline_edges': Path(baseline_path),
        'reselected_edges': Path(selected_path),
    }
    (output_path / 'input_manifest.json').write_text(json.dumps({
        'inputs': {name: {'path': str(path), 'sha256': sha256(path)}
                   for name, path in manifest_inputs.items()},
        'scale': scale,
        'rendered_cases': [row['case'] for row in changes[:max_cases]],
        'interpretation': 'Visual candidate comparison only; no link is anatomically confirmed.',
    }, indent=2), encoding='utf-8')
    (output_path / 'README.txt').write_text(
        'Unverified SarcGraph re-selection comparison. Cyan=predicted Z fragments; '
        'green=retained links; yellow=added links; red=removed baseline links. '
        'Soft geometry/texture/period scores are exploratory and are not anatomical truth.\n',
        encoding='utf-8')
    return changes[:max_cases]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='Frozen dev input folder')
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--z-objects', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--max-cases', type=int, default=8)
    args = parser.parse_args()
    result = run(args.inputs, args.candidates, args.z_objects, args.baseline,
                 args.selected, args.output, args.scale, args.max_cases)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
