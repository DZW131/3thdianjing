"""Sensitivity-test SarcGraph's mutual-best pruning with soft physical evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def evidence_score(row):
    z_parallel = [float(row['z1_parallel_to_link']), float(row['z2_parallel_to_link'])]
    geometry = 1.0 - max(z_parallel)
    direction = (float(row['texture_direction_alignment'])
                 + float(row['texture_support_fraction'])) / 2.0
    terms = [float(np.clip(geometry, 0., 1.)), float(np.clip(direction, 0., 1.))]
    period_deviation = row.get('local_period_log_deviation', '')
    if period_deviation not in ('', None) and np.isfinite(float(period_deviation)):
        terms.append(math.exp(-abs(float(period_deviation))))
    return float(np.mean(terms)), len(terms) / 3.0


def reselect_case(rows, weight, score_threshold=.1, angle_threshold=1.2):
    nodes = {}
    adjacency = defaultdict(list)
    by_pair = {}
    for index, row in enumerate(rows):
        a, b = int(row['z1']), int(row['z2'])
        pa = np.array([float(row['candidate1_row_grid']), float(row['candidate1_col_grid'])])
        pb = np.array([float(row['candidate2_row_grid']), float(row['candidate2_col_grid'])])
        nodes[a], nodes[b] = pa, pb
        prior = float(row['upstream_score'])
        physical, coverage = evidence_score(row)
        score = prior + weight * physical
        key = tuple(sorted((a, b)))
        by_pair[key] = dict(index=index, row=row, score=score, prior=prior,
                            physical=physical, evidence_coverage=coverage)
        adjacency[a].append((b, key))
        adjacency[b].append((a, key))

    votes = Counter()
    for node in sorted(adjacency):
        neighbors = adjacency[node]
        scores = np.asarray([by_pair[key]['score'] for _, key in neighbors], dtype=np.float64)
        if not len(scores) or float(np.max(scores)) <= score_threshold:
            continue
        order = np.argsort(scores)[::-1]
        best_neighbor, best_key = neighbors[int(order[0])]
        best_vector = nodes[best_neighbor] - nodes[node]
        best_length = max(float(np.linalg.norm(best_vector)), 1e-12)
        votes[best_key] += 1
        for order_index in order[1:]:
            neighbor, key = neighbors[int(order_index)]
            score = by_pair[key]['score']
            vector = nodes[neighbor] - nodes[node]
            length = max(float(np.linalg.norm(vector)), 1e-12)
            cosine = float(np.clip(np.dot(vector, best_vector) / (length * best_length), -1., 1.))
            theta = math.acos(cosine) / (math.pi / 2.)
            if theta > angle_threshold and score > score_threshold:
                votes[key] += 1
                break
    selected = {key for key, count in votes.items() if count >= 2}
    return selected, by_pair


def graph_stats(edges):
    adjacency = defaultdict(set)
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    seen, sizes, branched = set(), [], 0
    for seed in adjacency:
        if seed in seen:
            continue
        queue, comp = [seed], []
        seen.add(seed)
        while queue:
            node = queue.pop()
            comp.append(node)
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        sizes.append(len(comp))
        branched += any(len(adjacency[node]) > 2 for node in comp)
    return dict(components=len(sizes), branched_components=branched,
                component_nodes_median=float(np.median(sizes)) if sizes else 0.,
                component_nodes_max=max(sizes, default=0))


def run(rows, weights):
    cases = defaultdict(list)
    for row in rows:
        cases[row['case']].append(row)
    global_results, per_case, selected_tables = [], [], {}
    for weight in weights:
        all_selected = set()
        lambda_summary = dict(weight=weight, cases=len(cases), candidate_edges=0,
                              selected_edges=0, retained_upstream=0,
                              dropped_upstream=0, added_over_upstream=0,
                              selected_geometry_consistent=0,
                              selected_direction_supported=0,
                              selected_all_three=0, baseline_exact_cases=0)
        for case, case_rows in sorted(cases.items()):
            baseline = {tuple(sorted((int(r['z1']), int(r['z2']))))
                        for r in case_rows if str(r['selected_by_upstream']).lower() == 'true'}
            selected, scored = reselect_case(case_rows, weight)
            retained = selected & baseline
            dropped = baseline - selected
            added = selected - baseline
            lambda_summary['candidate_edges'] += len(case_rows)
            lambda_summary['selected_edges'] += len(selected)
            lambda_summary['retained_upstream'] += len(retained)
            lambda_summary['dropped_upstream'] += len(dropped)
            lambda_summary['added_over_upstream'] += len(added)
            lambda_summary['baseline_exact_cases'] += selected == baseline
            selected_rows = [scored[key]['row'] for key in selected]
            lambda_summary['selected_geometry_consistent'] += sum(
                row['geometry_flag'] == 'Z_contact_geometry_consistent' for row in selected_rows)
            lambda_summary['selected_direction_supported'] += sum(
                row['direction_flag'] == 'supported' for row in selected_rows)
            lambda_summary['selected_all_three'] += sum(
                row['geometry_flag'] == 'Z_contact_geometry_consistent'
                and row['direction_flag'] == 'supported'
                and row['period_status'] == 'locally_consistent' for row in selected_rows)
            topology = graph_stats(selected)
            per_case.append(dict(case=case, weight=weight, candidate_edges=len(case_rows),
                                 upstream_edges=len(baseline), selected_edges=len(selected),
                                 retained=len(retained), dropped=len(dropped), added=len(added),
                                 selected_all_three=sum(
                                     scored[key]['row']['geometry_flag'] == 'Z_contact_geometry_consistent'
                                     and scored[key]['row']['direction_flag'] == 'supported'
                                     and scored[key]['row']['period_status'] == 'locally_consistent'
                                     for key in selected),
                                 **topology))
            all_selected.update((case, *key) for key in selected)
        lambda_summary.update(graph_stats({((case, a), (case, b)) for case, a, b in all_selected}))
        global_results.append(lambda_summary)
        selected_tables[weight] = all_selected
    return global_results, per_case, selected_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', nargs='+', type=float, default=[0., .25, .5, 1.])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output directory')
    rows = read_csv(args.candidates)
    global_results, per_case, selected_tables = run(rows, args.weights)
    # At lambda=0 the implementation must reproduce the frozen SarcGraph output.
    baseline_row = next((row for row in global_results if row['weight'] == 0.), None)
    if baseline_row is not None and baseline_row['baseline_exact_cases'] != baseline_row['cases']:
        raise RuntimeError('weight=0 failed exact reproduction; do not interpret the sweep')
    args.output.mkdir(parents=True)
    for weight, selected in selected_tables.items():
        path = args.output/f'selected_edges_lambda_{weight:g}.csv'
        with path.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=['case', 'z1', 'z2'])
            writer.writeheader()
            writer.writerows(dict(case=case, z1=a, z2=b) for case, a, b in sorted(selected))
    with (args.output/'per_case_sensitivity.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_case[0]) if per_case else ['case'])
        writer.writeheader(); writer.writerows(per_case)
    (args.output/'summary.json').write_text(json.dumps(global_results, indent=2), encoding='utf-8')
    (args.output/'input_manifest.json').write_text(json.dumps({
        'candidates_path': str(args.candidates), 'candidates_sha256': sha256(args.candidates),
        'weights': args.weights,
        'note': 'Equal-weight soft evidence sensitivity sweep, not calibrated accuracy; no edge is anatomically confirmed.'
    }, indent=2), encoding='utf-8')
    print(json.dumps(global_results, indent=2), flush=True)


if __name__ == '__main__':
    main()
