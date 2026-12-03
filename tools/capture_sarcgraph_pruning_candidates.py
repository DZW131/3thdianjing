"""Capture SarcGraph's KNN graph before its final mutual-best pruning."""
from __future__ import annotations

import argparse
import csv
import contextlib
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from global_sarcomere_trajectories import texture_orientation
from sarcgraph_physical_constraints import score_sarcgraph_edges
from texture_bundle_trajectories import consensus_tangent


def pair_key(a, b):
    return tuple(sorted((int(a), int(b))))


def edge_rows_from_graph(graph, case):
    rows = []
    for u, v, data in graph.edges(data=True):
        a = int(graph.nodes[u]['particle_id'])
        b = int(graph.nodes[v]['particle_id'])
        pa = np.asarray(graph.nodes[u]['pos'], dtype=np.float64)
        pb = np.asarray(graph.nodes[v]['pos'], dtype=np.float64)
        rows.append(dict(case=case, z1=a, z2=b,
                         sarc_id=len(rows), length=float(np.linalg.norm(pb-pa)),
                         upstream_score=float(data.get('score', 0.0))))
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--sarcgraph-results', type=Path, required=True,
                        help='Frozen result directory with z_objects.csv and candidate_pairs.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sarcgraph-source', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--neighbors', type=int, default=3)
    parser.add_argument('--min-length-px', type=float, default=20.)
    parser.add_argument('--avg-length-px', type=float, default=150.)
    parser.add_argument('--max-length-px', type=float, default=400.)
    parser.add_argument('--cases', nargs='*', default=None)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output directory required')
    sys.path.insert(0, str(args.sarcgraph_source.resolve()))
    from sarcgraph import SarcGraph

    class CaptureBeforePrune(SarcGraph):
        def _prune_graph(self, graph):
            self.pre_prune_graph = graph.copy()
            result = super()._prune_graph(graph)
            self.final_graph = result.copy()
            return result

    z_path = args.sarcgraph_results/'z_objects.csv'
    pairs_path = args.sarcgraph_results/'candidate_pairs.csv'
    z_rows = read_csv(z_path)
    pairs = read_csv(pairs_path)
    z_by_case, final_by_case = defaultdict(list), defaultdict(set)
    for row in z_rows:
        z_by_case[row['case']].append(row)
    for row in pairs:
        final_by_case[row['case']].add(pair_key(row['z1'], row['z2']))
    image_map = {path.stem: path for path in args.images.iterdir()
                 if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}}
    cases = sorted(args.cases if args.cases is not None else z_by_case)
    missing = [case for case in cases if case not in z_by_case or case not in image_map]
    if missing:
        parser.error(f'Missing Z objects or image for cases: {missing[:10]}')

    args.output.mkdir(parents=True)
    scored_rows, summaries, image_hashes = [], [], {}
    for case_index, case in enumerate(cases, 1):
        objects = pd.DataFrame(z_by_case[case])
        for col in ['frame', 'x', 'y', 'p1_x', 'p1_y', 'p2_x', 'p2_y', 'particle']:
            objects[col] = pd.to_numeric(objects[col])
        objects['frame'] = objects['frame'].astype(int)
        objects['particle'] = objects['particle'].astype(int)
        if len(objects) < 3:
            summaries.append(dict(case=case, z_objects=len(objects), knn_edges=0,
                                  upstream_selected=0, exact_final_match=False,
                                  reason='fewer_than_three_z_objects'))
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            sg = CaptureBeforePrune(input_type='image', output_dir=str(args.output), save_output=False,
                                    num_neighbors=min(args.neighbors, len(objects)-1))
            sg.config.max_sarc_length = max(args.max_length_px, args.avg_length_px+1)
            sg.config.avg_sarc_length = args.avg_length_px
            sg.config.min_sarc_length = args.min_length_px
            sg.config.max_sarc_length = args.max_length_px
            tracked_objects = objects[['frame', 'x', 'y', 'p1_x', 'p1_y', 'p2_x', 'p2_y', 'particle']]
            _, _ = sg.sarcomere_detection(tracked_zdiscs=tracked_objects.copy())
        candidate_rows = edge_rows_from_graph(sg.pre_prune_graph, case)
        reconstructed_final = {
            pair_key(sg.final_graph.nodes[u]['particle_id'], sg.final_graph.nodes[v]['particle_id'])
            for u, v in sg.final_graph.edges
        }
        frozen_final = final_by_case[case]
        for row in candidate_rows:
            key = pair_key(row['z1'], row['z2'])
            row['selected_by_upstream'] = key in reconstructed_final
            row['in_frozen_final_output'] = key in frozen_final
        image_hashes[case] = sha256(image_map[case])
        with Image.open(image_map[case]) as im:
            gray = im.convert('L').resize((round(im.width*args.scale), round(im.height*args.scale)),
                                          Image.Resampling.BILINEAR)
        fields = texture_orientation(np.asarray(gray))
        tangent, quality, _ = consensus_tangent(fields)
        to_score = [dict(sarc_id=i, length=row['length'], zdiscs=f"{row['z1']},{row['z2']}")
                    for i, row in enumerate(candidate_rows)]
        physical = score_sarcgraph_edges(to_score, z_by_case[case], tangent, quality,
                                         scale=args.scale)
        for base, features in zip(candidate_rows, physical):
            row = dict(base)
            row.update({key: value for key, value in features.items()
                        if key not in {'case', 'sarc_id', 'z1', 'z2', 'sarcgraph_length_px',
                                       'candidate_source', 'status'}})
            row['candidate_source'] = 'SarcGraph KNN before mutual-best pruning'
            row['status'] = 'unverified_candidate'
            scored_rows.append(row)
        exact_match = reconstructed_final == frozen_final
        summaries.append(dict(case=case, z_objects=len(objects),
                              knn_edges=len(candidate_rows),
                              upstream_selected=len(reconstructed_final),
                              frozen_final_edges=len(frozen_final),
                              exact_final_match=exact_match,
                              additional_alternatives=len(set(pair_key(r['z1'], r['z2']) for r in candidate_rows)
                                                          - frozen_final),
                              geometry_consistent=sum(r['geometry_flag']=='Z_contact_geometry_consistent' for r in physical),
                              direction_supported=sum(r['direction_flag']=='supported' for r in physical),
                              period_consistent=sum(r['period_status']=='locally_consistent' for r in physical)))
        if case_index % 50 == 0:
            print(json.dumps(dict(processed=case_index, total=len(cases))), flush=True)

    edge_fields = sorted({key for row in scored_rows for key in row})
    with (args.output/'preprune_candidate_pool.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=edge_fields)
        writer.writeheader(); writer.writerows(scored_rows)
    with (args.output/'per_case_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]) if summaries else ['case'])
        writer.writeheader(); writer.writerows(summaries)
    manifest = dict(method='capture SarcGraph KNN graph before _prune_graph; no new link is confirmed',
                    upstream_commit='d335e5729acb1e7de55233fb269e88d8672471f4',
                    parameters=dict(scale=args.scale, neighbors=args.neighbors,
                                    min_length_px=args.min_length_px, avg_length_px=args.avg_length_px,
                                    max_length_px=args.max_length_px),
                    inputs=dict(z_objects_sha256=sha256(z_path),
                                final_candidate_pairs_sha256=sha256(pairs_path),
                                image_sha256=image_hashes),
                    counts=dict(cases=len(summaries), cases_exactly_reproduced=sum(r.get('exact_final_match') is True for r in summaries),
                                preprune_edges=len(scored_rows), frozen_final_edges=sum(len(final_by_case[c]) for c in cases),
                                unverified=True))
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest['counts']), flush=True)


if __name__ == '__main__':
    main()
