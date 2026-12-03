"""Run a pinned upstream grow_line function on cached TEM candidate vectors.

This adapter does not distribute SarcAsM or run its fluorescence detector. The
separately downloaded source retains its original restricted research license.
"""
import argparse
import ast
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


UPSTREAM_COMMIT = '49c8d5bfc25eb029274bab35305efaec2d3c2eda'
UPSTREAM_SHA256 = 'd3cdbb72d62b06bd39430e83df994bd1ce63752ef1937258d08b26da690d6e53'


class GrowthLimitError(RuntimeError):
    pass


def load_upstream(source_path):
    """Load only the unmodified, hash-pinned function, not a heavy GUI package."""
    source_path = Path(source_path)
    source = source_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != UPSTREAM_SHA256:
        raise ValueError('Upstream source checksum mismatch; do not execute unknown code')
    if not (source_path.parent/'LICENSE').is_file():
        raise ValueError('The original upstream LICENSE must accompany the source')
    tree = ast.parse(source.decode('utf-8'), filename=str(source_path))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'grow_line']
    if len(functions) != 1:
        raise ValueError('Expected exactly one upstream grow_line function')
    scope = {'np': np, 'deque': deque}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source_path), 'exec'), scope)
    return scope['grow_line']


def vectors_from_graph(data):
    by_id = {f['fragment_id']: f for f in data['fragments']}
    points, lengths, angles, regions, parents = [], [], [], [], []
    for edge in data['edges']:
        a, b = [by_id[edge[k]] for k in ['fragment1', 'fragment2']]
        ca, cb = [np.array([f['row'], f['col']], float) for f in [a, b]]
        delta = cb-ca
        length = float(np.linalg.norm(delta))
        if length <= 0 or a['region_id'] != b['region_id']:
            raise ValueError('Input graph contains a degenerate or cross-region edge')
        points.append((ca+cb)/2)
        lengths.append(length)
        # Upstream step is (+cos(theta+pi/2), -sin(theta+pi/2)).
        angles.append(float(np.arctan2(-delta[1], delta[0])-np.pi/2))
        regions.append(a['region_id'])
        parents.append([a['parent_z'], b['parent_z']])
    return (np.asarray(points).reshape(-1, 2), np.asarray(lengths),
            np.asarray(angles), np.asarray(regions), parents)


def bounded_grow(function, seed, points, lengths, angles, tree, tolerance, persistence=4):
    """Keep the upstream implementation unchanged; stop runaway/repeated growth."""
    previous_trace = sys.gettrace()
    steps = 0

    def trace(frame, event, arg):
        nonlocal steps
        if frame.f_code is function.__code__ and event == 'line':
            steps += 1
            current = frame.f_locals.get('line_i')
            if current is not None and len(current) > len(points)+1:
                raise GrowthLimitError('upstream_repeated_or_runaway_growth')
            if steps > 1000+500*len(points):
                raise GrowthLimitError('upstream_instruction_budget')
        return trace

    try:
        sys.settrace(trace)
        return function(seed, points, lengths, angles, tree, tolerance, 1., persistence)
    finally:
        sys.settrace(previous_trace)


def run_growth(data, source, tolerance=30., region_gated=False):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Positive finite pixel tolerance required')
    function = load_upstream(source)
    points, lengths, angles, regions, parents = vectors_from_graph(data)
    groups = ([np.flatnonzero(regions == r) for r in sorted(set(regions))]
              if region_gated else [np.arange(len(points))])
    lines, seen, seed_audit, link_audit = [], set(), [], []
    for indices in groups:
        if not len(indices):
            continue
        tree = cKDTree(points[indices])
        for seed in range(len(indices)):
            try:
                local = bounded_grow(function, seed, points[indices], lengths[indices],
                                     angles[indices], tree, tolerance)
            except GrowthLimitError as error:
                seed_audit.append(dict(seed_edge=int(indices[seed]), reason=str(error)))
                continue
            sequence = tuple(int(indices[i]) for i in local)
            if len(set(sequence)) != len(sequence):
                seed_audit.append(dict(seed_edge=int(indices[seed]), reason='repeated_edge_in_upstream_line'))
                continue
            key = min(sequence, sequence[::-1])
            if len(key) < 2 or key in seen:
                continue
            seen.add(key)
            line_id = len(lines)
            lines.append(list(key))
            for i, j in zip(key[:-1], key[1:]):
                shared = sorted(set(parents[i]) & set(parents[j]))
                link_audit.append(dict(line_id=line_id, edge1=i, edge2=j,
                    same_predicted_region=bool(regions[i] == regions[j]),
                    shared_parent_z=shared,
                    distance_px=float(np.linalg.norm(points[i]-points[j])),
                    review_needed=True))
    return dict(lines=lines, seed_audit=seed_audit, link_audit=link_audit,
        points_rc_native=points.tolist(),
        summary=dict(input_sarcomere_candidates=len(points), upstream_lines=len(lines),
            longest_candidate_vectors=max(map(len, lines), default=0),
            unique_vectors_in_lines=len({i for line in lines for i in line}),
            cross_region_steps=sum(not a['same_predicted_region'] for a in link_audit),
            steps_without_shared_z=sum(not a['shared_parent_z'] for a in link_audit),
            aborted_seeds=len(seed_audit)),
        parameters=dict(tolerance_native_px=tolerance, persistence=4, all_seeds=True,
            region_gated=region_gated, pixelsize_argument=1.,
            units='abstract pixel units, NOT calibrated micrometers'),
        upstream=dict(commit=UPSTREAM_COMMIT, source_sha256=UPSTREAM_SHA256,
            scope='Unchanged grow_line core only; not full SarcAsM detection or feature pipeline',
            license='Academic/non-commercial research only; see accompanying upstream LICENSE'),
        limitations=['Existing TEM candidate edge midpoints replace upstream detected sarcomere vectors',
            'Overlapping upstream lines are not a disjoint instance partition',
            'Region gate is an adapter control, not an upstream anatomical constraint',
            'All outputs need anatomical review; no target-domain accuracy measured'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--upstream-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tolerance', type=float, default=30.)
    parser.add_argument('--region-gated', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output directory')
    data = json.loads(args.graph.read_text())
    result = run_growth(data, args.upstream_source, args.tolerance, args.region_gated)
    result['input_sha256'] = hashlib.sha256(args.graph.read_bytes()).hexdigest()
    args.output.mkdir(parents=True)
    (args.output/'upstream_growth.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result['summary']))


if __name__ == '__main__':
    main()
