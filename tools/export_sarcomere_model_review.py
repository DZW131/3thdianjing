"""Export inspectable full-image development inference/modeling results."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from model_bundle_local_z import main as model_main
from stitch_z_continuations import main as stitch_main, center


def invoke(main, arguments):
    original = sys.argv
    try:
        sys.argv = ['review-run', *map(str, arguments)]
        main()
    finally:
        sys.argv = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--nodes', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=['dev01', 'dev02', 'dev03', 'dev04', 'dev05'])
    a = p.parse_args()
    if a.output.exists():
        p.error('Use new output directory')
    a.output.mkdir(parents=True)
    summaries, tiles = [], []
    for case in a.cases:
        graph_dir = a.output/case/'graph'
        stitch_dir = a.output/case/'continuation'
        invoke(model_main, ['--inputs', a.inputs, '--nodes', a.nodes, '--regions', a.regions,
            '--output', graph_dir, '--cases', case, '--repair-z-gaps', '--ordering', 'boundary-geodesic',
            '--merge-z-fragments', '--bridge-region-boundaries', '--allow-mito-overwrite',
            '--z-gap-radius', '12', '--boundary-gap', '32', '--restore-z-extent'])
        invoke(stitch_main, ['--inputs', a.inputs, '--graph-dir', graph_dir,
            '--case', case, '--output', stitch_dir, '--max-shift', '80'])
        data = json.loads((stitch_dir/'stitched_graph.json').read_text())
        graph = data['original_graph']
        with Image.open(a.inputs/case/'image.jpg') as source:
            image = source.convert('RGB')
        image.save(a.output/case/'original.jpg', quality=95)
        z_mask = np.array(Image.open(a.inputs/case/'prediction.png')) == 10
        outline = z_mask & ~ndi.binary_erosion(z_mask)
        rgb = np.array(image); rgb[outline] = [0, 255, 255]
        segmentation = Image.fromarray(rgb)
        segmentation.save(a.output/case/'raw_z_prediction_overlay.png')
        modeled = image.copy(); draw = ImageDraw.Draw(modeled)
        for b in graph['boundary_fragments']:
            draw.line([(q[1], q[0]) for q in [b['p1_rc'], b['p2_rc']]], fill='cyan', width=3)
        for edge in graph['edges']:
            draw.line([(q[1], q[0]) for q in edge['backbone_rc_native']], fill='yellow', width=3)
        for r in data['continuation_audit']:
            if r['accepted']:
                points = [center(graph['fragments'][i]) for i in [r['contact1'], r['contact2']]]
                draw.line([(q[1], q[0]) for q in points], fill='#FF52B2', width=6)
        modeled.save(a.output/case/'structure_overlay_full.png')
        width = 900; height = round(image.height*width/image.width)
        sheet = Image.new('RGB', (width*3, height+45), 'white')
        for i, (im, title) in enumerate([(image, 'Original TEM'), (segmentation, 'Raw Z mask prediction'),
                 (modeled, 'Candidate model: cyan Z / yellow paths / pink continuation')]):
            sheet.paste(im.resize((width, height)), (i*width, 45))
            ImageDraw.Draw(sheet).text((i*width+10, 12), f'{case}: {title}', fill='black')
        sheet.save(a.output/case/'comparison.png')
        tile = modeled.resize((600, 600))
        panel = Image.new('RGB', (600, 640), 'white'); panel.paste(tile, (0, 40))
        summary = json.loads((stitch_dir/'summary.json').read_text())
        ImageDraw.Draw(panel).text((10, 10), f'{case}: {summary["existing_sarcomere_links"]} paths / {summary["accepted_continuations"]} continuations', fill='black')
        tiles.append(panel)
        summaries.append(dict(case=case, paths=summary['existing_sarcomere_links'],
                              continuations=summary['accepted_continuations'], sequences=summary['sequences_after'],
                              longest_distinct_z=summary['longest_distinct_z_after'],
                              original_image_sha256=hashlib.sha256((a.inputs/case/'image.jpg').read_bytes()).hexdigest()))
        print('Review exported:', case, flush=True)
    pd.DataFrame(summaries).to_csv(a.output/'summary.csv', index=False)
    sheet = Image.new('RGB', (1800, 640*((len(tiles)+2)//3)), 'white')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i%3)*600, (i//3)*640))
    sheet.save(a.output/'overview.png')
    manifest = dict(cases=a.cases, region_inputs=str(a.regions),
                    region_inference_manifest=json.loads((a.regions/'manifest.json').read_text()),
                    source='Existing model predictions reused; region-constrained graph recomputed in this run',
                    warning='Development candidates, not anatomically verified sarcomeres; no clinical measurements',
                    parameters=dict(scale=.25, z_gap_radius_grid_px=12, boundary_gap_grid_px=32, continuation_shift_native_px=80),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
