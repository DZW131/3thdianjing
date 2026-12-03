"""Pair adjacent Z fragments along local myofibril-region trajectories.

Research-only comparison. Orientation is a weak image prior, not anatomical GT.
"""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from bundle_z_geodesics import path_crosses_z


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _angle(a, b):
    return math.degrees(math.acos(float(np.clip(abs(_unit(a) @ _unit(b)), 0, 1))))


def _field_at(field, point):
    r, c = np.rint(point).astype(int)
    r = int(np.clip(r, 0, field[0].shape[0] - 1))
    c = int(np.clip(c, 0, field[0].shape[1] - 1))
    coherence, tr, tc = field
    return float(coherence[r, c]), np.array([tr[r, c], tc[r, c]], dtype=float)


def make_skeleton_graph(skeleton, orientation_fields, anisotropy=0.0):
    """Create an 8-neighbor skeleton graph with optional local-orientation cost."""
    pixels = np.argwhere(np.asarray(skeleton, dtype=bool))
    graph = nx.Graph()
    graph.add_nodes_from(range(len(pixels)))
    if not len(pixels):
        return pixels, graph
    lookup = {tuple(p): i for i, p in enumerate(pixels)}
    for i, point in enumerate(pixels):
        r, c = map(int, point)
        for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
            j = lookup.get((r + dr, c + dc))
            if j is None:
                continue
            delta = pixels[j].astype(float) - point
            length = float(np.linalg.norm(delta))
            direction = delta / length
            evidence = []
            for field in orientation_fields:
                coherence, tangent = _field_at(field, (point + pixels[j]) / 2)
                if coherence >= 0.1 and np.linalg.norm(tangent) > 1e-8:
                    alignment = abs(float(direction @ _unit(tangent)))
                    evidence.append((coherence, alignment))
            if evidence:
                total = sum(c for c, _ in evidence)
                penalty = sum(c * (1 - a) for c, a in evidence) / total
                support = min(1.0, total / len(orientation_fields))
            else:
                penalty, support = 0.0, 0.0
            cost = length * (1 + anisotropy * support * penalty)
            graph.add_edge(i, j, weight=cost, length=length,
                           orientation_penalty=float(penalty),
                           orientation_support=float(support))
    return pixels, graph


def pair_candidates(fragments, skeleton, orientation_fields, all_z_segments,
                    anisotropy=0.0, min_distance=20.0, max_distance=400.0,
                    max_normal_deviation=35.0, max_parallel_angle=30.0,
                    max_anchor_distance=8.0, ambiguity_margin=0.05, scale=0.25):
    """Score local Z-fragment pairs, then select reciprocal best neighbors."""
    pixels, graph = make_skeleton_graph(skeleton, orientation_fields, anisotropy)
    empty = [], [], []
    if len(pixels) < 2 or len(fragments) < 2:
        return empty
    tree = cKDTree(pixels)
    anchors = {}
    for f in fragments:
        d, idx = tree.query(np.array([f['row'], f['col']]) * scale)
        if d <= max_anchor_distance:
            anchors[int(f['fragment_id'])] = int(idx)
    rows = []
    by_id = {int(f['fragment_id']): f for f in fragments}
    for pos, a in enumerate(fragments):
        aid = int(a['fragment_id'])
        if aid not in anchors:
            continue
        distances, paths = nx.single_source_dijkstra(graph, anchors[aid], weight='weight')
        for b in fragments[pos + 1:]:
            bid = int(b['fragment_id'])
            r = dict(fragment1=aid, fragment2=bid, z1=int(a['parent_z']),
                     z2=int(b['parent_z']), selected=False, reason='')
            ca = np.array([a['row'], a['col']], dtype=float)
            cb = np.array([b['row'], b['col']], dtype=float)
            delta = cb - ca
            straight = float(np.linalg.norm(delta))
            va = _unit(np.asarray(a['p2_rc']) - np.asarray(a['p1_rc']))
            vb = _unit(np.asarray(b['p2_rc']) - np.asarray(b['p1_rc']))
            dev_a = math.degrees(math.asin(float(np.clip(abs(va @ delta) / max(straight, 1e-9), 0, 1))))
            dev_b = math.degrees(math.asin(float(np.clip(abs(vb @ delta) / max(straight, 1e-9), 0, 1))))
            parallel = _angle(va, vb)
            target = anchors.get(bid)
            reason = ('same_parent_z' if a['parent_z'] == b['parent_z'] else
                      'length_range' if not min_distance <= straight <= max_distance else
                      'local_z_direction_conflict' if max(dev_a, dev_b) > max_normal_deviation or parallel > max_parallel_angle else
                      'disconnected_region_path' if target not in distances else '')
            path = None
            if not reason:
                path = pixels[paths[target]].astype(float) / scale
                weighted_length = float(distances[target] / scale)
                geometric_length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                detour = geometric_length / max(straight, 1e-9)
                if detour > 1.7 or detour < 0.4:
                    reason = 'path_detour_or_collapse'
                else:
                    full_path = np.vstack([ca, path, cb])
                    for z_id, segment in enumerate(all_z_segments):
                        if z_id in (int(a['parent_z']), int(b['parent_z'])):
                            continue
                        if path_crosses_z(full_path, segment):
                            reason = 'intervening_z'
                            break
                if path is not None and len(path) > 1:
                    alignments, supports = [], []
                    for p, q in zip(path[:-1], path[1:]):
                        direction = _unit(q - p)
                        local = [_field_at(field, (p + q) / 2) for field in orientation_fields]
                        valid = [(coh, abs(float(direction @ _unit(tan))))
                                 for coh, tan in local if coh >= 0.1 and np.linalg.norm(tan) > 1e-8]
                        if valid:
                            denom = sum(coh for coh, _ in valid)
                            alignments.append(sum(coh * align for coh, align in valid) / denom)
                            supports.append(min(1.0, denom / len(orientation_fields)))
                    align = float(np.average(alignments, weights=supports)) if alignments and sum(supports) else float('nan')
                    support = float(np.mean(supports)) if supports else 0.0
                else:
                    align, support = float('nan'), 0.0
                r.update(path_rc=path.tolist(), straight_px=straight,
                         path_length_px=geometric_length, weighted_path_cost=weighted_length,
                         detour_ratio=detour, normal_deviation_deg=max(dev_a, dev_b),
                         z_parallel_deg=parallel, trajectory_alignment=align,
                         trajectory_support=support)
            r.update(reason=reason, eligible=not reason)
            if not reason:
                r['cost'] = (straight / max_distance + max(dev_a, dev_b) / max_normal_deviation * .3 +
                             max(0.0, detour - 1) * .2 +
                             (anisotropy * (1 - align) * support if np.isfinite(align) else 0.0))
                r['side1'] = 1 if np.array([-va[1], va[0]]) @ delta > 0 else -1
                r['side2'] = 1 if np.array([-vb[1], vb[0]]) @ (-delta) > 0 else -1
            rows.append(r)

    slots = {}
    for idx, r in enumerate(rows):
        if r['eligible']:
            slots.setdefault((r['fragment1'], r['side1']), []).append((r['cost'], idx))
            slots.setdefault((r['fragment2'], r['side2']), []).append((r['cost'], idx))
    best, ambiguous = {}, set()
    for slot, choices in slots.items():
        choices.sort()
        best[slot] = choices[0][1]
        if len(choices) > 1 and choices[1][0] - choices[0][0] < ambiguity_margin:
            ambiguous.add(slot)
    selected = []
    for idx, r in sorted(enumerate(rows), key=lambda x: (x[1].get('cost', float('inf')), x[0])):
        if not r['eligible']:
            continue
        slots_used = ((r['fragment1'], r['side1']), (r['fragment2'], r['side2']))
        if any(slot in ambiguous for slot in slots_used):
            r['reason'] = 'ambiguous_neighbor'
        elif not all(best.get(slot) == idx for slot in slots_used):
            r['reason'] = 'not_mutual_best'
        else:
            crossing = False
            a, b = [np.array([by_id[f]['row'], by_id[f]['col']])
                    for f in (r['fragment1'], r['fragment2'])]
            for other in selected:
                if len({r['fragment1'], r['fragment2'], other['fragment1'], other['fragment2']}) < 4:
                    continue
                c, d = [np.array([by_id[f]['row'], by_id[f]['col']])
                        for f in (other['fragment1'], other['fragment2'])]
                # Strict crossing test is performed on local center links.
                from optimize_sarcgraph_connections import intersection
                if intersection(a, b, c, d) is not None:
                    crossing = True
                    break
            if crossing:
                r['reason'] = 'crossing_local_link'
            else:
                r['selected'] = True
                r['reason'] = 'selected_candidate_not_verified_anatomy'
                selected.append(r)
    paths = [np.asarray(r['path_rc'], dtype=float) for r in selected]
    return selected, rows, paths
