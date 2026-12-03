"""Compare cached graphs, isolated upstream growth and constrained selection.

Diagnostic counts are not anatomical accuracy. No ground-truth labels are
silently inferred from agreement between model predictions.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from sarcasm_research_adapter import run_growth
from sarcomere_sequence_optimizer import optimize_sequences
from stitch_z_continuations import stitch
from prepare_sarcomere_sequence_benchmark import verify_frozen_case
from sarcomere_region_routes import path_owner_support


def topology(data):
    fragments = {f['fragment_id']: f for f in data['fragments']}
    g = nx.Graph()
    invalid_region, same_z = 0, 0
    for e in data['edges']:
        i, j = e['fragment1'], e['fragment2']
        invalid_region += fragments[i]['region_id'] != fragments[j]['region_id']
        same_z += fragments[i]['parent_z'] == fragments[j]['parent_z']
        g.add_edge(i, j)
    repeated = 0
    for group in nx.connected_components(g):
        parents = [fragments[i]['parent_z'] for i in group]
        repeated += len(parents)-len(set(parents))
    return dict(edges=len(data['edges']), sequences=nx.number_connected_components(g),
        longest_distinct_z=max((len({fragments[i]['parent_z'] for i in group})
                               for group in nx.connected_components(g)), default=0),
        cross_region_edges=int(invalid_region), same_z_sarcomere_edges=int(same_z),
        branching_nodes=sum(d > 2 for _, d in g.degree()), cycles=len(nx.cycle_basis(g)),
        repeated_z_in_components=repeated)


def graph_overlay(image, data, continuation=None):
    panel = image.copy()
    draw = ImageDraw.Draw(panel)
    for f in data.get('boundary_fragments', []):
        draw.line([(q[1], q[0]) for q in [f['p1_rc'], f['p2_rc']]], fill='#00DCDC', width=3)
    for e in data['edges']:
        draw.line([(q[1], q[0]) for q in e['backbone_rc_native']], fill='#FFE33B', width=3)
    if continuation:
        by_id = {f['fragment_id']: f for f in data['fragments']}
        for row in continuation:
            if row['accepted']:
                points = [(by_id[i]['col'], by_id[i]['row']) for i in [row['contact1'], row['contact2']]]
                draw.line(points, fill='#FF52B2', width=5)
    return panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--upstream-source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--skip-upstream-baselines', action='store_true',
                   help='Skip the separate SarcAsM core comparison for large review batches.')
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output directory')
    manifest_path = args.prepared/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get('complete'):
        raise ValueError('A complete snapshot preparation is required')
    scripts = [Path(__file__).name, 'sarcomere_sequence_optimizer.py',
               'sarcasm_research_adapter.py', 'stitch_z_continuations.py',
               'prepare_sarcomere_sequence_benchmark.py', 'sarcomere_region_routes.py']
    script_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in scripts}
    args.output.mkdir(parents=True)
    rows, overview, review = [], [], []
    for spec in manifest['cases']:
        case = spec['case']
        case_dir = args.output/case
        case_dir.mkdir()
        source = args.prepared/case/'frozen_graph.json'
        candidate_file = args.prepared/case/'eligible_candidates.json'
        verify_frozen_case(args.prepared/case, spec)
        for path, key in [(source, 'frozen_graph_sha256'), (candidate_file, 'eligible_candidates_sha256')]:
            if key not in spec:
                raise ValueError('Preparation manifest lacks frozen artifact hashes; re-run preparation')
            if hashlib.sha256(path.read_bytes()).hexdigest() != spec[key]:
                raise ValueError(f'Frozen artifact checksum mismatch: {path}')
        data = json.loads(source.read_text())
        before = json.dumps(data, sort_keys=True)
        candidates = json.loads(candidate_file.read_text())
        with Image.open(args.prepared/case/'prediction.png') as mask_image:
            z_mask = np.asarray(mask_image) == 10
        with Image.open(args.prepared/case/'image.jpg') as im:
            image = im.convert('RGB')
        with Image.open(args.prepared/case/'region_ids.tif') as im:
            region_ids = np.asarray(im)
        optimized = optimize_sequences(data, candidates)
        proposed = deepcopy(data)
        proposed['edges'], proposed['sequences'] = optimized['edges'], optimized['sequences']
        (case_dir/'optimizer.json').write_text(json.dumps(optimized, indent=2))
        (case_dir/'optimized_graph.json').write_text(json.dumps(proposed, indent=2))
        for name, graph in [('baseline', data), ('optimized', proposed)]:
            counts = topology(graph)
            by_id = {f['fragment_id']: f for f in graph['fragments']}
            support = []
            for edge in graph['edges']:
                a, b = [by_id[edge[k]] for k in ['fragment1', 'fragment2']]
                path = [[a['row'], a['col']], *edge['backbone_rc_native'], [b['row'], b['col']]]
                support.append(path_owner_support(path, region_ids, .25, a['region_id']))
            counts['paths_with_off_owner_samples'] = sum(s < 1. for s in support)
            if name == 'optimized' and manifest.get('candidate_mode') == 'region-interior' and counts['paths_with_off_owner_samples']:
                raise RuntimeError('A selected dense path leaves its frozen predicted owner')
            if name == 'optimized' and any(counts[k] for k in
                    ['cross_region_edges', 'same_z_sarcomere_edges', 'branching_nodes', 'cycles', 'repeated_z_in_components']):
                raise RuntimeError(f'{case}: optimizer violated a structural constraint')
            continuation, sequences = stitch(graph, z_mask, max_shift=80.)
            (case_dir/f'{name}_continuation.json').write_text(json.dumps(dict(
                audit=continuation, sequences=sequences), indent=2))
            counts.update(case=case, method=name,
                continuations=sum(r['accepted'] for r in continuation),
                sequences_after_stitch=len(sequences),
                longest_distinct_z_after_stitch=max((s['distinct_z_count'] for s in sequences), default=0),
                anatomical_accuracy='UNVERIFIED_NO_EDGE_GT')
            if name == 'optimized':
                counts.update(solver_termination=optimized['diagnostics']['termination'],
                              solver_converged=optimized['diagnostics']['converged'])
            rows.append(counts)
            graph_overlay(image, graph, continuation).save(case_dir/f'{name}_overlay.png')
        if args.skip_upstream_baselines:
            official = None
            (case_dir/'upstream_comparison_skipped.json').write_text(json.dumps(dict(
                status='skipped_for_full_batch',
                reason='This non-target-domain upstream baseline is not required for current structure review.'
            ), indent=2))
        else:
            official = run_growth(data, args.upstream_source, tolerance=30., region_gated=False)
            gated = run_growth(data, args.upstream_source, tolerance=30., region_gated=True)
            (case_dir/'upstream_unconstrained.json').write_text(json.dumps(official, indent=2))
            (case_dir/'upstream_region_gated.json').write_text(json.dumps(gated, indent=2))
            for name, result in [('upstream_core', official), ('upstream_core_region_gated', gated)]:
                rows.append(dict(case=case, method=name, **result['summary'],
                                 anatomical_accuracy='UNVERIFIED_NO_EDGE_GT'))
        raw = image.copy()
        rgb = np.asarray(raw).copy()
        from scipy.ndimage import binary_erosion
        rgb[z_mask & ~binary_erosion(z_mask)] = [0, 220, 220]
        raw = Image.fromarray(rgb)
        columns = [(raw, 'Raw Z prediction'),
            (Image.open(case_dir/'baseline_overlay.png'), 'Previous candidate graph')]
        if official is not None:
            upstream_image = graph_overlay(image, data)
            draw = ImageDraw.Draw(upstream_image)
            points = official['points_rc_native']
            for line in official['lines']:
                draw.line([(points[i][1], points[i][0]) for i in line], fill='#FF52B2', width=5)
            upstream_image.save(case_dir/'upstream_overlay.png')
            columns.append((upstream_image, 'Upstream core on cached vectors'))
        columns.append((Image.open(case_dir/'optimized_overlay.png'), 'Constrained candidate graph'))
        w = 650
        h = round(image.height*w/image.width)
        sheet = Image.new('RGB', (len(columns)*w, h+55), 'white')
        for index, (panel, title) in enumerate(columns):
            sheet.paste(panel.resize((w, h)), (index*w, 55))
            ImageDraw.Draw(sheet).text((index*w+10, 10), f'{case}: {title}', fill='black')
        sheet.save(case_dir/'comparison.png')
        thumb = sheet.resize((1300, (h+55)//2))
        overview.append(thumb)
        baseline_pairs = {tuple(sorted((e['fragment1'], e['fragment2']))) for e in data['edges']}
        selected_pairs = {tuple(sorted((e['fragment1'], e['fragment2']))) for e in proposed['edges']}
        fragments = {f['fragment_id']: f for f in data['fragments']}
        audited_pairs = set()
        for audit in optimized['audit']:
            e = audit['source']
            i, j = e['fragment1'], e['fragment2']
            pair = tuple(sorted((i, j)))
            audited_pairs.add(pair)
            review.append(dict(case=case, candidate_index=audit['candidate_index'],
                fragment1=i, fragment2=j, parent_z1=fragments[i]['parent_z'],
                parent_z2=fragments[j]['parent_z'], region_id=fragments[i]['region_id'],
                baseline_selected=pair in baseline_pairs, optimized_selected=pair in selected_pairs,
                reason=audit['reason'], reviewer_decision='', reviewer_notes=''))
        for i, j in sorted(baseline_pairs-audited_pairs):
            review.append(dict(case=case, candidate_index=None,
                fragment1=i, fragment2=j, parent_z1=fragments[i]['parent_z'],
                parent_z2=fragments[j]['parent_z'], region_id=fragments[i]['region_id'],
                baseline_selected=True, optimized_selected=False,
                reason='baseline_edge_excluded_from_new_candidate_pool',
                reviewer_decision='', reviewer_notes=''))
        if json.dumps(data, sort_keys=True) != before:
            raise RuntimeError('Source graph changed during comparison')
        print(json.dumps(dict(case=case, baseline=len(data['edges']), optimized=len(proposed['edges']),
            upstream_lines=None if official is None else official['summary']['upstream_lines'],
            solver=optimized['diagnostics']['termination'])), flush=True)
    pd.DataFrame(rows).to_csv(args.output/'comparison.csv', index=False)
    pd.DataFrame(review).to_csv(args.output/'human_review_queue.csv', index=False)
    canvas = Image.new('RGB', (1300, sum(im.height for im in overview)), 'white')
    y = 0
    for im in overview:
        canvas.paste(im, (0, y))
        y += im.height
    canvas.save(args.output/'overview.png')
    if script_hashes != {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in scripts}:
        raise RuntimeError('A pipeline script changed during comparison; use a fresh, stable run')
    (args.output/'manifest.json').write_text(json.dumps(dict(
        prepared_manifest=manifest, prepared_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        complete=True,
        skip_upstream_baselines=args.skip_upstream_baselines,
        scripts_sha256=script_hashes,
        limitations=['Candidate generation AND sequence selection changed; neural masks were not changed',
            'This is a pipeline comparison, not a selection-only ablation',
            'Upstream line counts use edge midpoints and differ from Z graph sequence counts',
            'No independently reviewed edge/region GT; count changes are not accuracy gains',
            'Existing development region repair can overwrite auxiliary predicted mitochondria',
            'Blank review queue is not completed anatomical validation']), indent=2))


if __name__ == '__main__':
    main()
