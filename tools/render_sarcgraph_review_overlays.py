"""Render review overlays with Z fragments and frozen SarcGraph candidates."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


COLORS = {
    'geometry_conflict': (255, 50, 45),
    'direction_supported': (255, 230, 0),
    'period_outlier': (255, 70, 210),
    'candidate_other': (245, 245, 245),
    'z_fragment': (0, 245, 240),
}


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def render_case(case, image_path, edge_rows, z_by_id, output_path, scale=.25):
    image = Image.open(image_path).convert('L')
    size = (round(image.width * scale), round(image.height * scale))
    base = image.resize(size, Image.Resampling.BILINEAR).convert('RGB')
    header_h = 38
    canvas = Image.new('RGB', (size[0], size[1] + header_h), (20, 20, 20))
    canvas.paste(base, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    legend = 'Z fragment cyan | centroid-axis conflict red | texture-support yellow | spacing-outlier magenta | other white'
    draw.text((6, 5), f'{case} | ' + legend, fill='white', font=font)
    offset = header_h

    seen = set()
    for edge in edge_rows:
        for field in ('z1', 'z2'):
            z_id = edge.get(field, '')
            if not z_id or z_id in seen or z_id not in z_by_id:
                continue
            seen.add(z_id)
            z = z_by_id[z_id]
            a = (float(z['p1_x']) * scale, float(z['p1_y']) * scale + offset)
            b = (float(z['p2_x']) * scale, float(z['p2_y']) * scale + offset)
            draw.line((a, b), fill=COLORS['z_fragment'], width=3)

    for edge in edge_rows:
        a = (float(edge['candidate1_col_grid']), float(edge['candidate1_row_grid']) + offset)
        b = (float(edge['candidate2_col_grid']), float(edge['candidate2_row_grid']) + offset)
        if edge['geometry_flag'] == 'Z_axis_not_transverse_to_link':
            color = COLORS['geometry_conflict']
        elif edge['direction_flag'] == 'supported':
            color = COLORS['direction_supported']
        elif edge['period_status'] == 'local_spacing_outlier':
            color = COLORS['period_outlier']
        else:
            color = COLORS['candidate_other']
        draw.line((a, b), fill=color, width=2)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--z-objects', type=Path, required=True)
    parser.add_argument('--audit-csv', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    args = parser.parse_args()

    z_rows = read_csv(args.z_objects)
    edge_rows = read_csv(args.audit_csv)
    z_by_case = defaultdict(dict)
    for row in z_rows:
        z_by_case[row['case']][str(int(float(row['particle'])))] = row
    edges_by_case = defaultdict(list)
    for row in edge_rows:
        if row.get('status') != 'abstained':
            edges_by_case[row['case']].append(row)

    rendered = 0
    for case, edges in sorted(edges_by_case.items()):
        image_path = args.images / f'{case}.jpg'
        if not image_path.exists():
            for suffix in ('.jpeg', '.png', '.tif', '.tiff'):
                candidate = args.images / f'{case}{suffix}'
                if candidate.exists():
                    image_path = candidate
                    break
        if not image_path.exists():
            raise FileNotFoundError(f'No source image for {case}')
        render_case(case, image_path, edges, z_by_case[case],
                    args.output / f'{case}.jpg', args.scale)
        rendered += 1
    print(f'rendered={rendered} output={args.output}')


if __name__ == '__main__':
    main()
