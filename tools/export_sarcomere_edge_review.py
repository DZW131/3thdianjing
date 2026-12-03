"""Export balanced changed-edge crops with existing, non-exhaustive Z annotations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from benchmark_sarcomere_sequences import graph_overlay


def truth(value):
    return str(value).strip().lower() == 'true'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-category', type=int, default=2)
    args = p.parse_args()
    if args.output.exists() or args.per_category < 1:
        p.error('Fresh output directory and positive count required')
    args.output.mkdir(parents=True)
    queue = pd.read_csv(args.comparison/'human_review_queue.csv')
    results, hashes = [], {}
    for case in sorted(queue.case.unique()):
        rows = queue[queue.case == case].to_dict('records')
        groups = [[], [], []]
        for row in rows:
            old, new = truth(row['baseline_selected']), truth(row['optimized_selected'])
            if new and not old:
                groups[0].append(row)
            elif old and not new:
                groups[1].append(row)
            elif 'ambiguous' in row['reason']:
                groups[2].append(row)
        selected = [(name, row) for name, group in zip(['added', 'removed', 'ambiguous'], groups)
                    for row in group[:args.per_category]]
        if not selected:
            continue
        source = args.prepared/case/'frozen_graph.json'
        proposed = args.comparison/case/'optimized_graph.json'
        annotation = args.annotations/case/'annotation.png'
        for path in [source, proposed, annotation]:
            hashes[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        old = json.loads(source.read_text())
        new = json.loads(proposed.read_text())
        image = Image.open(args.prepared/case/'image.jpg').convert('RGB')
        gt = np.array(Image.open(annotation)) == 10
        rgb = np.array(image)
        rgb[gt & ~ndi.binary_erosion(gt)] = [40, 255, 80]
        gt_panel = Image.fromarray(rgb)
        old_panel, new_panel = graph_overlay(image, old), graph_overlay(image, new)
        fragments = {f['fragment_id']: f for f in old['fragments']}
        for category, row in selected:
            i, j = int(row['fragment1']), int(row['fragment2'])
            points = np.array([[fragments[k]['row'], fragments[k]['col']] for k in [i, j]])
            lo = np.maximum(0, np.floor(points.min(0)).astype(int)-70)
            hi = np.minimum([image.height, image.width], np.ceil(points.max(0)).astype(int)+71)
            box = (int(lo[1]), int(lo[0]), int(hi[1]), int(hi[0]))
            width = 500
            height = max(100, round((hi[0]-lo[0])*width/(hi[1]-lo[1])))
            sheet = Image.new('RGB', (width*3, height+60), 'white')
            for column, (panel, title) in enumerate([(gt_panel, 'Existing Z annotation: green (partial)'),
                    (old_panel, 'Previous graph'), (new_panel, 'Proposed candidate graph')]):
                crop = panel.crop(box).resize((width, height))
                draw = ImageDraw.Draw(crop)
                for point in points:
                    x = (point[1]-lo[1])*width/(hi[1]-lo[1])
                    y = (point[0]-lo[0])*height/(hi[0]-lo[0])
                    draw.ellipse((x-7, y-7, x+7, y+7), outline='#FF52B2', width=3)
                sheet.paste(crop, (column*width, 60))
                ImageDraw.Draw(sheet).text((column*width+8, 10), f'{case} contact {i}-{j}: {category}', fill='black')
                ImageDraw.Draw(sheet).text((column*width+8, 30), title, fill='black')
            name = f'{case}_{category}_{i}_{j}.png'
            sheet.save(args.output/name)
            results.append({**row, 'category': category, 'crop': name,
                'reviewer_decision': '', 'reviewer_notes': '',
                'annotation_warning': 'Existing Z only, NOT exhaustive region/adjacency GT'})
    pd.DataFrame(results).to_csv(args.output/'review.csv', index=False)
    (args.output/'manifest.json').write_text(json.dumps(dict(crops=len(results),
        sampling='first deterministic up-to-N added / removed / ambiguous edges per case; not best-case selection',
        unreviewed=True, input_sha256=hashes,
        limitations=['Pink circles mark the candidate endpoints, not verified correct links',
                     'Frames are local review crops, not biological instance boxes',
                     'Existing Z annotation is incomplete and provides no adjacency truth'],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))
    print(json.dumps(dict(crops=len(results), output=str(args.output))))


if __name__ == '__main__':
    main()
