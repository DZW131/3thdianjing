"""Measure coverage of existing annotated Z centerlines without assuming exhaustive GT."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def known_z_coverage(annotation, prediction, z_class=10, radii=(4, 8, 16)):
    if annotation.shape != prediction.shape or annotation.ndim != 2:
        raise ValueError('Matching 2D class-ID masks required')
    known = skeletonize(annotation == z_class)
    raw = prediction == z_class
    distance = ndi.distance_transform_edt(~raw) if raw.any() else np.full(raw.shape, np.inf)
    n = int(known.sum())
    counts = {f'covered_centerline_pixels_radius{r:g}': int((distance[known] <= r).sum()) for r in radii}
    recalls = {f'known_z_centerline_coverage_radius{r:g}': counts[f'covered_centerline_pixels_radius{r:g}']/n if n else None
               for r in radii}
    return dict(known_z_centerline_pixels=n, predicted_z_pixels=int(raw.sum()), **counts, **recalls), known, distance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=[f'dev{i:02d}' for i in range(8)])
    p.add_argument('--z-class', type=int, default=10)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use fresh output directory')
    args.output.mkdir(parents=True)
    rows, hashes = [], {}
    for case in args.cases:
        directory = args.inputs/case
        paths = [directory/'annotation.png', directory/'prediction.png', directory/'image.jpg']
        gt, pred = [np.asarray(Image.open(path)) for path in paths[:2]]
        result, known, distance = known_z_coverage(gt, pred, args.z_class)
        rows.append(dict(case=case, **result))
        hashes.update({str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
        rgb = np.array(Image.open(paths[2]).convert('RGB'))
        raw = pred == args.z_class
        outline = raw & ~ndi.binary_erosion(raw)
        rgb[outline] = [0, 210, 230]
        rgb[ndi.binary_dilation(known & (distance <= 8))] = [50, 220, 80]
        rgb[ndi.binary_dilation(known & (distance > 8))] = [255, 60, 60]
        panel = Image.fromarray(rgb)
        panel.thumbnail((1000, 1000))
        sheet = Image.new('RGB', (panel.width, panel.height+50), 'white')
        sheet.paste(panel, (0, 50))
        ImageDraw.Draw(sheet).text((10, 10), f'{case}: known Z centerline green=within8px / red=missed; cyan=prediction', fill='black')
        sheet.save(args.output/f'{case}_known_z_coverage.png')
    pd.DataFrame(rows).to_csv(args.output/'known_z_coverage.csv', index=False)
    total = sum(r['known_z_centerline_pixels'] for r in rows)
    summary = dict(total_known_z_centerline_pixels=total,
        pooled_coverage={str(radius): sum(r[f'covered_centerline_pixels_radius{radius}'] for r in rows)/total if total else None
                         for radius in [4, 8, 16]},
        macro_coverage={str(radius): float(np.mean([r[f'known_z_centerline_coverage_radius{radius}'] for r in rows
                                                 if r['known_z_centerline_pixels']])) if total else None
                        for radius in [4, 8, 16]},
        units='native pixels, not micrometers', z_class=args.z_class,
        definition='Fraction of physician-annotated Z skeleton pixels within a radius of predicted Z pixels',
        limitations=['Partial annotations: no precision, Dice or complete-detection recall inferred',
                     'Selected development images, NOT independent held-out validation',
                     'GT-derived centerline coverage does not establish correct bundle ownership or adjacency'],
        input_sha256=hashes, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'input_sha256'}), flush=True)


if __name__ == '__main__':
    main()
