"""Render SarcGraph's selected links beside physically supported KNN alternatives."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def render(case, image_path, edge_rows, z_by_id, output_path, scale):
    with Image.open(image_path) as image:
        gray = image.convert('L')
        size = (round(gray.width*scale), round(gray.height*scale))
        base = gray.resize(size, Image.Resampling.BILINEAR).convert('RGB')
    header_h = 44
    canvas = Image.new('RGB', (size[0], size[1]+header_h), (16, 16, 16))
    canvas.paste(base, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((5, 4), f'{case} | Z cyan | SarcGraph selected green | supported alternative yellow',
              fill='white', font=font)
    draw.text((5, 20), 'Alternative lines are unverified; texture and period are soft diagnostics only',
              fill=(220, 220, 220), font=font)
    offset = header_h

    used = set()
    for edge in edge_rows:
        for key in ('z1', 'z2'):
            ident = str(edge[key])
            if ident in used or ident not in z_by_id:
                continue
            used.add(ident)
            z = z_by_id[ident]
            a = (float(z['p1_x'])*scale, float(z['p1_y'])*scale+offset)
            b = (float(z['p2_x'])*scale, float(z['p2_y'])*scale+offset)
            draw.line((a, b), fill=(0, 245, 240), width=3)

    for edge in edge_rows:
        selected = str(edge['selected_by_upstream']).lower() == 'true'
        supported = (edge['geometry_flag'] == 'Z_contact_geometry_consistent'
                     and edge['direction_flag'] == 'supported')
        all_three = supported and edge['period_status'] == 'locally_consistent'
        if selected:
            color, width = (0, 240, 115), 3
        elif all_three:
            color, width = (255, 225, 0), 2
        elif supported:
            color, width = (255, 145, 25), 2
        else:
            continue
        a = (float(edge['candidate1_col_grid']), float(edge['candidate1_row_grid'])+offset)
        b = (float(edge['candidate2_col_grid']), float(edge['candidate2_row_grid'])+offset)
        draw.line((a, b), fill=color, width=width)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--z-objects', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--per-case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--max-cases', type=int, default=16)
    parser.add_argument('--cases', nargs='*')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output directory required')
    z_by_case, edge_by_case = defaultdict(dict), defaultdict(list)
    for row in read_csv(args.z_objects):
        z_by_case[row['case']][str(int(float(row['particle'])))] = row
    for row in read_csv(args.candidates):
        edge_by_case[row['case']].append(row)
    if args.cases:
        cases = args.cases
    else:
        candidates = read_csv(args.per_case)
        candidates.sort(key=lambda row: (int(row['all_three_alternatives']),
                                         int(row['supported_alternatives'])), reverse=True)
        cases = [row['case'] for row in candidates
                 if int(row['all_three_alternatives']) > 0][:args.max_cases]
    image_map = {p.stem: p for p in args.images.iterdir()
                 if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff'}}
    for case in cases:
        if case not in image_map:
            raise FileNotFoundError(f'Image missing for {case}')
        render(case, image_map[case], edge_by_case[case], z_by_case[case],
               args.output/f'{case}.jpg', args.scale)
    print(f'rendered={len(cases)} output={args.output}')


if __name__ == '__main__':
    main()
