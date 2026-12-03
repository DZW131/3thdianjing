"""Extract geometric Z-line nodes from semantic prediction masks for graph review."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import label, regionprops


def objects_from_mask(mask: np.ndarray, class_id: int, min_area: int) -> pd.DataFrame:
    rows = []
    for region in regionprops(label(mask == class_id, connectivity=2)):
        if region.area < min_area or len(region.coords) < 2:
            continue
        center = region.coords.mean(axis=0)
        _, _, vectors = np.linalg.svd(region.coords - center, full_matrices=False)
        axis = vectors[0]
        projection = (region.coords - center) @ axis
        p1 = center + projection.min() * axis
        p2 = center + projection.max() * axis
        rows.append(dict(
            frame=0, x=center[0], y=center[1],
            p1_x=p1[0], p1_y=p1[1], p2_x=p2[0], p2_y=p2[1],
            particle=len(rows), area_px=int(region.area),
            touches_border=bool(np.any(region.coords == 0) or
                np.any(region.coords[:, 0] == mask.shape[0] - 1) or
                np.any(region.coords[:, 1] == mask.shape[1] - 1)),
        ))
    return pd.DataFrame(rows, columns=[
        'frame', 'x', 'y', 'p1_x', 'p1_y', 'p2_x', 'p2_y',
        'particle', 'area_px', 'touches_border',
    ])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True,
                        help='case folders containing prediction.png')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--z-class', type=int, default=10)
    parser.add_argument('--min-area', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')

    cases = sorted(p for p in args.inputs.iterdir() if p.is_dir())
    if not cases:
        parser.error('No case folders found')
    args.output.mkdir(parents=True)
    rows = []
    for case in cases:
        mask_path = case / 'prediction.png'
        if not mask_path.is_file():
            rows.append(dict(case=case.name, status='missing_prediction', nodes=0))
            continue
        with Image.open(mask_path) as image:
            mask = np.asarray(image)
        nodes = objects_from_mask(mask, args.z_class, args.min_area)
        target = args.output / case.name / 'prediction' / 'z_objects.csv'
        target.parent.mkdir(parents=True)
        nodes.to_csv(target, index=False)
        rows.append(dict(case=case.name, status='ok', nodes=len(nodes),
                         z_class=args.z_class, min_area=args.min_area,
                         prediction_sha256=sha256(mask_path)))
        if len(rows) % 50 == 0 or len(rows) == len(cases):
            print(f'[{len(rows)}/{len(cases)}] {case.name}: {len(nodes)} Z nodes', flush=True)
    pd.DataFrame(rows).to_csv(args.output / 'manifest.csv', index=False)
    (args.output / 'summary.json').write_text(json.dumps(dict(
        cases=len(cases), successful=sum(r['status'] == 'ok' for r in rows),
        total_nodes=sum(r.get('nodes', 0) for r in rows),
        z_class=args.z_class, min_area=args.min_area,
        coordinate_convention='x=row, y=column; endpoints are PCA extrema',
        limitation='Connected-component PCA nodes are geometric candidates, not verified Z-disc instances.'
    ), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
