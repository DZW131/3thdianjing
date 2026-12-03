"""Audit topology of the final SarcGraph candidate graph, not anatomy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def audit_graph(nodes_by_case, edges_by_case):
    per_case, components = [], []
    global_types = Counter()
    global_degrees = Counter()
    total_edges = total_nodes = total_isolated = 0
    for case in sorted(set(nodes_by_case) | set(edges_by_case)):
        nodes = set(nodes_by_case.get(case, ()))
        adjacency = {node: set() for node in nodes}
        for a, b in edges_by_case.get(case, ()):
            nodes.update((a, b))
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
        degrees = {node: len(adjacency[node]) for node in nodes}
        degree_counts = Counter(degrees.values())
        global_degrees.update(degree_counts)
        total_edges += len(edges_by_case.get(case, ()))
        total_nodes += len(nodes)
        isolated = sum(value == 0 for value in degrees.values())
        total_isolated += isolated
        seen = set()
        local_types = Counter()
        local_components = 0
        max_component_nodes = 0
        for seed in sorted(nodes):
            if seed in seen or degrees[seed] == 0:
                continue
            stack, members = [seed], []
            seen.add(seed)
            while stack:
                current = stack.pop()
                members.append(current)
                for neighbor in adjacency[current]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)
            edge_count = sum(degrees[node] for node in members) // 2
            max_degree = max(degrees[node] for node in members)
            if edge_count == len(members) - 1 and max_degree <= 2:
                kind = 'path'
            elif edge_count == len(members) and max_degree == 2:
                kind = 'cycle'
            else:
                kind = 'branched_or_non_simple'
            local_types[kind] += 1
            global_types[kind] += 1
            local_components += 1
            max_component_nodes = max(max_component_nodes, len(members))
            components.append(dict(case=case, component_id=local_components,
                                   nodes=len(members), edges=edge_count,
                                   max_degree=max_degree, type=kind))
        per_case.append(dict(case=case, z_objects=len(nodes), edges=len(edges_by_case.get(case, ())),
                             linked_z_nodes=sum(value > 0 for value in degrees.values()),
                             isolated_z_nodes=isolated, components=local_components,
                             path_components=local_types['path'],
                             cycle_components=local_types['cycle'],
                             branched_or_non_simple_components=local_types['branched_or_non_simple'],
                             max_degree=max(degrees.values(), default=0),
                             max_component_nodes=max_component_nodes))
    return dict(per_case=per_case, components=components,
                summary=dict(cases=len(per_case), z_objects=total_nodes,
                             candidate_edges=total_edges, isolated_z_objects=total_isolated,
                             linked_z_objects=total_nodes-total_isolated,
                             degree_histogram={str(key): value for key, value in sorted(global_degrees.items())},
                             component_type_counts=dict(global_types),
                             claim='Candidate graph topology only; no anatomical correctness is implied.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--z-objects', type=Path, required=True)
    parser.add_argument('--edges', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-cases', type=int, default=652)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output directory')
    nodes_by_case = defaultdict(list)
    for row in read_rows(args.z_objects):
        nodes_by_case[row['case']].append(str(int(float(row['particle']))))
    edges_by_case = defaultdict(list)
    for row in read_rows(args.edges):
        edges_by_case[row['case']].append((str(row['z1']), str(row['z2'])))
    result = audit_graph(nodes_by_case, edges_by_case)
    if result['summary']['cases'] != args.expected_cases:
        parser.error(f"Expected {args.expected_cases} cases; got {result['summary']['cases']}")
    args.output.mkdir(parents=True)
    (args.output/'input_manifest.json').write_text(json.dumps({
        'z_objects': {'path': str(args.z_objects), 'sha256': sha256(args.z_objects)},
        'edges': {'path': str(args.edges), 'sha256': sha256(args.edges)},
    }, indent=2), encoding='utf-8')
    (args.output/'summary.json').write_text(json.dumps(result['summary'], indent=2), encoding='utf-8')
    for name, rows in [('per_case.csv', result['per_case']), ('components.csv', result['components'])]:
        with (args.output/name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['case'])
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result['summary']), flush=True)


if __name__ == '__main__':
    main()
