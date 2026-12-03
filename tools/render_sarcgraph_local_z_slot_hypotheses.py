"""Visualize persistent local neighbor hypotheses along complete Z boundaries."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


COLORS = [(255, 195, 0), (40, 220, 255), (255, 70, 150), (95, 255, 100),
          (180, 120, 255), (255, 130, 45), (90, 210, 170), (255, 90, 90)]


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def persistent_rows(rows, min_run=3):
    rows = sorted(rows, key=lambda row: float(row['arc_grid_px']))
    runs, current = [], []
    for row in rows:
        eligible = (row['scale_agreement'].lower() == 'true'
                    and float(row['quality_mean']) >= .1
                    and float(row['best_score']) >= .1
                    and float(row['margin']) >= .05)
        neighbor = int(row['best_neighbor']) if eligible else None
        if neighbor is None or (current and int(current[-1]['best_neighbor']) != neighbor):
            if current:
                runs.append(current)
            current = []
        if neighbor is not None:
            current.append(row)
    if current:
        runs.append(current)
    return [run for run in runs if len(run) >= min_run]


def render(case, dev_id, z_id, runs, image_path, z_by_id, output_path, scale=.25):
    with Image.open(image_path) as source:
        gray = source.convert('L')
    parent = z_by_id[z_id]
    pa = (float(parent['p1_x']), float(parent['p1_y']))
    pb = (float(parent['p2_x']), float(parent['p2_y']))
    p1rc = (float(parent['p1_y']), float(parent['p1_x']))
    p2rc = (float(parent['p2_y']), float(parent['p2_x']))
    delta = (p2rc[0]-p1rc[0], p2rc[1]-p1rc[1])
    length = max((delta[0]**2+delta[1]**2)**.5, 1e-9)
    tangent = (delta[0]/length, delta[1]/length)
    targets = sorted({int(r['best_neighbor']) for run in runs for r in run})
    edge_colors = {target: COLORS[i % len(COLORS)] for i, target in enumerate(targets)}
    target_rows = [z_by_id[target] for target in targets]
    xs = [pa[0], pb[0]] + [float(z[k]) for z in target_rows for k in ('p1_x','p2_x')]
    ys = [pa[1], pb[1]] + [float(z[k]) for z in target_rows for k in ('p1_y','p2_y')]
    margin = 160
    x0, y0 = max(0, int(min(xs)-margin)), max(0, int(min(ys)-margin))
    x1, y1 = min(gray.width, int(max(xs)+margin+1)), min(gray.height, int(max(ys)+margin+1))
    box = (x0, y0, x1, y1)
    canvas = gray.crop(box).convert('RGB')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.line((pa[0]-x0, pa[1]-y0, pb[0]-x0, pb[1]-y0), fill=(0, 240, 245), width=3)
    for target in targets:
        z = z_by_id[target]
        draw.line((float(z['p1_x'])-x0, float(z['p1_y'])-y0,
                   float(z['p2_x'])-x0, float(z['p2_y'])-y0),
                  fill=edge_colors[target], width=2)
        center = (float(z['x'])-x0, float(z['y'])-y0)
        draw.ellipse((center[0]-3, center[1]-3, center[0]+3, center[1]+3),
                     fill=edge_colors[target])
        draw.text((center[0]+4, center[1]+2), f'Z{target}', fill=edge_colors[target], font=font)
    for run in runs:
        target = int(run[0]['best_neighbor'])
        color = edge_colors[target]
        center = (float(z_by_id[target]['x'])*scale, float(z_by_id[target]['y'])*scale)
        for row in run:
            arc = float(row['arc_grid_px'])
            source_arc = arc/scale
            contact = ((p1rc[1]+tangent[1]*source_arc-x0),
                       (p1rc[0]+tangent[0]*source_arc-y0))
            draw.line((*contact, *center), fill=color, width=1)
            draw.ellipse((contact[0]-2, contact[1]-2, contact[0]+2, contact[1]+2), fill=color)
    header = Image.new('RGB', (canvas.width, 36), (20, 20, 20))
    draw_header = ImageDraw.Draw(header)
    neighbor_text = ', '.join(f'Z{n}' for n in targets)
    draw_header.text((4, 4), f'{dev_id} | parent Z{z_id} cyan | candidate neighbors: {neighbor_text}; unverified',
                     fill='white', font=font)
    result = Image.new('RGB', (canvas.width, canvas.height+header.height), (0, 0, 0))
    result.paste(header, (0, 0)); result.paste(canvas, (0, header.height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path, quality=94)


def run(inputs, profile_path, z_path, output, scale=.25, max_cases=12):
    inputs, output = Path(inputs), Path(output)
    if output.exists():
        raise FileExistsError(f'Fresh output directory required: {output}')
    manifest = json.loads((inputs/'manifest.json').read_text(encoding='utf-8'))
    dev_cases = {sample['sample_id']: sample['development_id'] for sample in manifest['samples']}
    z_by_case = defaultdict(dict)
    for row in read_csv(z_path):
        z_by_case[row['case']][int(row['particle'])] = row
    grouped = defaultdict(list)
    for row in read_csv(profile_path):
        grouped[(row['case'], int(row['z_id']))].append(row)
    items = []
    for (case, z_id), rows in grouped.items():
        runs = persistent_rows(rows)
        if len({int(run[0]['best_neighbor']) for run in runs}) >= 2:
            items.append((sum(map(len, runs)), case, z_id, runs))
    items.sort(reverse=True, key=lambda item: item[0])
    chosen = items[:max_cases]
    output.mkdir(parents=True)
    for _, case, z_id, runs in chosen:
        dev_id = dev_cases[case]
        render(case, dev_id, z_id, runs, inputs/dev_id/'image.jpg', z_by_case[case],
               output/f'{dev_id}_z{z_id}_slot_hypotheses.jpg', scale)
    with (output/'review_manifest.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=['case','development_id','parent_z',
                                                     'persistent_samples','neighbors','status'])
        writer.writeheader()
        for count, case, z_id, runs in chosen:
            writer.writerow({'case':case,'development_id':dev_cases[case],'parent_z':z_id,
                             'persistent_samples':count,
                             'neighbors':','.join(str(int(run[0]['best_neighbor'])) for run in runs),
                             'status':'unverified_slot_hypothesis'})
    hashes = {'dev_manifest': inputs/'manifest.json', 'slot_profiles': Path(profile_path),
              'z_objects': Path(z_path)}
    (output/'input_manifest.json').write_text(json.dumps({
        'inputs': {name: {'path': str(path), 'sha256': sha256(path)}
                   for name, path in hashes.items()},
        'scale': scale, 'crop_source': 'original-resolution source images',
        'meaning': 'Visualization of unverified local neighbor hypotheses only.'
    }, indent=2), encoding='utf-8')
    return len(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--z-objects', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    args = parser.parse_args()
    print(f'rendered={run(args.inputs,args.profiles,args.z_objects,args.output,args.scale)}')


if __name__ == '__main__':
    main()
