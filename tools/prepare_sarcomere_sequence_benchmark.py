"""Freeze complete-Z/contact graphs and eligible candidates for a matched study."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

from bundle_z_geodesics import local_geodesic_order
from model_bundle_local_z import main as model_main


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


SNAPSHOT_NAMES = ('frozen_graph.json', 'eligible_candidates.json', 'region_ids.tif',
                  'effective_z_nodes.csv', 'image.jpg', 'prediction.png')


def verify_frozen_case(directory, spec):
    hashes = spec.get('snapshot_sha256', {})
    if set(hashes) != set(SNAPSHOT_NAMES):
        raise ValueError('Missing complete frozen snapshots; prepare once without --frozen-input')
    for name in SNAPSHOT_NAMES:
        path = Path(directory)/name
        if not path.is_file() or digest(path) != hashes[name]:
            raise ValueError(f'Frozen snapshot missing or changed: {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--nodes', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--cached-review', type=Path, required=True)
    p.add_argument('--frozen-input', type=Path, help='Reuse a completed preparation manifest without regenerating graphs')
    p.add_argument('--candidate-mode', choices=['skeleton', 'region-interior'], default='skeleton')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=[f'dev{i:02d}' for i in range(8)])
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output directory')
    args.output.mkdir(parents=True)
    rows = []
    frozen = {}
    if args.frozen_input:
        previous = json.loads((args.frozen_input/'manifest.json').read_text())
        if not previous.get('complete'):
            raise ValueError('Frozen preparation is incomplete or legacy; prepare without --frozen-input')
        frozen = {r['case']: r for r in previous['cases']}
    for case in args.cases:
        directory = args.cached_review/case/'graph'
        graph_file = directory/f'{case}_local_z_graph.json'
        if args.frozen_input:
            if case not in frozen:
                raise ValueError(f'Case missing from frozen preparation: {case}')
            directory = args.frozen_input/case
            verify_frozen_case(directory, frozen[case])
            graph_file = directory/'frozen_graph.json'
        cached = graph_file.exists()
        if not cached:
            directory = args.output/case/'generated_graph'
            old_argv = sys.argv
            try:
                sys.argv = ['prepare-review', '--inputs', str(args.inputs), '--nodes', str(args.nodes),
                    '--regions', str(args.regions), '--output', str(directory), '--cases', case,
                    '--repair-z-gaps', '--ordering', 'boundary-geodesic', '--merge-z-fragments',
                    '--bridge-region-boundaries', '--allow-mito-overwrite', '--z-gap-radius', '12',
                    '--boundary-gap', '32', '--restore-z-extent']
                model_main()
            finally:
                sys.argv = old_argv
            graph_file = directory/f'{case}_local_z_graph.json'
        components_path = directory/('region_ids.tif' if args.frozen_input else f'{case}_region_ids.tif')
        nodes_path = directory/('effective_z_nodes.csv' if args.frozen_input else f'{case}_effective_z_nodes.csv')
        image_path = directory/'image.jpg' if args.frozen_input else args.inputs/case/'image.jpg'
        prediction_path = directory/'prediction.png' if args.frozen_input else args.inputs/case/'prediction.png'
        paths = [graph_file, nodes_path, components_path, image_path, prediction_path]
        if not args.frozen_input:
            paths.append(args.regions/f'{case}_scale0.25_labels.png')
        source_hashes = {str(path.resolve()): digest(path) for path in paths}
        graph = json.loads(graph_file.read_text())
        before = json.dumps(graph, sort_keys=True)
        components = np.array(Image.open(components_path))
        nodes = pd.read_csv(nodes_path)
        segments = nodes[['p1_x', 'p1_y', 'p2_x', 'p2_y']].to_numpy().reshape(-1, 2, 2)
        candidates = []
        if args.candidate_mode == 'region-interior':
            from sarcomere_region_routes import region_candidates
            candidates, audit = region_candidates(graph, components, segments, .25)
            pd.DataFrame([{k: v for k, v in r.items() if k != 'backbone_rc_native'}
                          for r in audit]).to_csv(args.output/f'{case}_route_audit.csv', index=False)
        else:
            for owner in sorted({f['region_id'] for f in graph['fragments']}):
                fragments = [f for f in graph['fragments'] if f['region_id'] == owner]
                _, audit, _ = local_geodesic_order(fragments, components == owner, .25, segments)
                candidates.extend(r for r in audit if r['eligible'])
        if json.dumps(graph, sort_keys=True) != before:
            raise RuntimeError('Candidate generation mutated source graph')
        out = args.output/case
        out.mkdir(exist_ok=True)
        (out/'frozen_graph.json').write_text(json.dumps(graph, indent=2))
        (out/'eligible_candidates.json').write_text(json.dumps(candidates, indent=2))
        for source, name in [(components_path, 'region_ids.tif'), (nodes_path, 'effective_z_nodes.csv'),
                             (image_path, 'image.jpg'), (prediction_path, 'prediction.png')]:
            shutil.copyfile(source, out/name)
        for path, expected in source_hashes.items():
            if digest(path) != expected:
                raise RuntimeError(f'Source changed while freezing: {path}')
        row = dict(case=case, source_graph=(frozen[case]['source_graph'] if args.frozen_input else str(graph_file.resolve())),
            frozen_graph_sha256=digest(out/'frozen_graph.json'),
            eligible_candidates_sha256=digest(out/'eligible_candidates.json'),
            cached_graph_reused=cached, baseline_edges=len(graph['edges']),
            eligible_candidates=len(candidates), contact_nodes=len(graph['fragments']),
            image=str((out/'image.jpg').resolve()),
            prediction=str((out/'prediction.png').resolve()),
            input_sha256=source_hashes,
            snapshot_sha256={name: digest(out/name) for name in SNAPSHOT_NAMES})
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ['input_sha256', 'snapshot_sha256']}), flush=True)
        (args.output/'manifest.json').write_text(json.dumps(dict(cases=rows,
            status='cached segmentation; no new neural inference or anatomical GT',
            candidate_mode=args.candidate_mode, scale=.25, script_sha256=digest(__file__),
            complete=len(rows) == len(args.cases),
            candidate_generator_sha256=digest(Path(__file__).with_name(
                'sarcomere_region_routes.py' if args.candidate_mode == 'region-interior' else 'bundle_z_geodesics.py'))), indent=2))


if __name__ == '__main__':
    main()
