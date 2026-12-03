"""Conservative geometric graph optimization on fixed Z nodes (development only)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from annotate_sarcgraph_with_regions import region_evidence
from sarcgraph_geometry import axis, bundle_audit
from analyze_sarcomere_sarcgraph import direction_audit


def intersection(a, b, c, d):
    """Return parameters of a proper intersection; shared endpoints excluded."""
    matrix = np.column_stack([b-a, c-d])
    if abs(np.linalg.det(matrix)) < 1e-8:
        return None
    t, u = np.linalg.solve(matrix, c-a)
    return (float(t), float(u)) if 1e-6 < t < 1-1e-6 and 1e-6 < u < 1-1e-6 else None


def optimize(nodes, original, probabilities=None, scale=.25, region_weight=.15, ambiguity=.05):
    centers = nodes[['x', 'y']].to_numpy(float)
    segments = nodes[['p1_x', 'p1_y', 'p2_x', 'p2_y']].to_numpy().reshape(-1, 2, 2)
    originals = {tuple(sorted([int(e.z1), int(e.z2)])) for e in original.itertuples()}
    keys = set(cKDTree(centers).query_pairs(400)) | originals
    candidates = pd.DataFrame([dict(z1=i, z2=j, length_px=float(np.linalg.norm(centers[i]-centers[j])),
                                    status='candidate') for i, j in sorted(keys)])
    if candidates.empty:
        return []
    audit = bundle_audit(nodes, direction_audit(nodes, candidates))
    records = []
    for row in audit.to_dict('records'):
        i, j = int(row['z1']), int(row['z2'])
        delta = centers[j]-centers[i]
        blocked = [k for k, seg in enumerate(segments) if k not in (i, j)
                   and intersection(centers[i], centers[j], seg[0], seg[1]) is not None]
        sides = []
        for source, target in [(i, j), (j, i)]:
            tangent = axis(nodes.iloc[source])
            normal = np.array([-tangent[1], tangent[0]])
            sides.append(1 if (centers[target]-centers[source])@normal > 0 else -1)
        evidence = region_evidence(centers[i], centers[j], probabilities, scale) if probabilities is not None else dict(region_support_score=0.)
        deviation = max(row['normal_deviation_z1_deg'], row['normal_deviation_z2_deg'])
        # Relative geometric score; no uncalibrated biological length prior.
        cost = (row['length_px']/400 + deviation/30*.3 + row['parallel_angle_deg']/30*.2
                + (1-min(row['lateral_overlap_fraction'], 1))*.2
                - region_weight*evidence['region_support_score'])
        reason = ('length_range' if not 20 <= row['length_px'] <= 400 else
                  'geometry_conflict' if not row['bundle_geometry_pass'] else
                  'intervening_z' if blocked else '')
        row.update(**evidence, original=(i, j) in originals, side_z1=sides[0], side_z2=sides[1],
                   intervening_z_ids=';'.join(map(str, blocked)), cost=float(cost),
                   eligible=not reason, selected=False, reason=reason)
        records.append(row)
    choices = {}
    for index, row in enumerate(records):
        if row['eligible']:
            for node, side in [(row['z1'], row['side_z1']), (row['z2'], row['side_z2'])]:
                choices.setdefault((node, side), []).append((row['cost'], index))
    best, ambiguous = {}, set()
    for slot, options in choices.items():
        options.sort()
        best[slot] = options[0][1]
        if len(options) > 1 and options[1][0]-options[0][0] < ambiguity:
            ambiguous.add(slot)
    mutual = []
    for index, row in enumerate(records):
        if not row['eligible']:
            continue
        slots = [(row['z1'], row['side_z1']), (row['z2'], row['side_z2'])]
        if any(slot in ambiguous for slot in slots):
            row['reason'] = 'ambiguous_same_side'
        elif not all(best[slot] == index for slot in slots):
            row['reason'] = 'not_mutual_best'
        else:
            mutual.append(index)
    selected = []
    for index in sorted(mutual, key=lambda k: (records[k]['cost'], records[k]['z1'], records[k]['z2'])):
        row = records[index]; i, j = row['z1'], row['z2']
        crossing = False
        for other in selected:
            u, v = records[other]['z1'], records[other]['z2']
            if len({i, j, u, v}) == 4 and intersection(centers[i], centers[j], centers[u], centers[v]) is not None:
                crossing = True; break
        row.update(selected=not crossing, reason='crossing_selected_edge' if crossing else 'selected')
        if not crossing:
            selected.append(index)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--graphs', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=['dev00', 'dev05'])
    p.add_argument('--scale', type=float, default=.25)
    a = p.parse_args()
    if a.output.exists():
        p.error('Use a fresh output directory')
    a.output.mkdir(parents=True)
    summaries = []
    input_hashes = {}
    for case in a.cases:
        root = a.graphs/case/'prediction'
        nodes = pd.read_csv(root/'z_objects.csv')
        original = pd.read_csv(root/'candidate_pairs.csv')
        image = Image.open(a.inputs/case/'image.jpg').convert('RGB')
        probability_path = a.regions/f'{case}_scale{a.scale}_probabilities.npy'
        for path in [root/'z_objects.csv', root/'candidate_pairs.csv', probability_path]:
            input_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        probabilities = np.load(probability_path)
        if probabilities.shape != (3, int(image.height*a.scale), int(image.width*a.scale)):
            raise ValueError('Scale/coordinate mismatch')
        panels = []
        for mode in ['original', 'geometry', 'geometry_region']:
            records = optimize(nodes, original, probabilities if mode == 'geometry_region' else None, a.scale)
            table = pd.DataFrame(records)
            if mode != 'original':
                table.to_csv(a.output/f'{case}_{mode}_audit.csv', index=False)
                table[table.selected].to_csv(a.output/f'{case}_{mode}_selected.csv', index=False)
                selected = [r for r in records if r['selected']]
                slots = [(r['z1'], r['side_z1']) for r in selected]+[(r['z2'], r['side_z2']) for r in selected]
                assert len(slots) == len(set(slots)), 'More than one edge on same normal side'
                assert all(r['eligible'] and not r['intervening_z_ids'] for r in selected)
                adjacent = {i: [] for i in range(len(nodes))}
                for r in selected:
                    adjacent[r['z1']].append(r['z2']); adjacent[r['z2']].append(r['z1'])
                groups, seen = [], set()
                for seed in range(len(nodes)):
                    if seed in seen or not adjacent[seed]:
                        continue
                    queue, group = [seed], []
                    while queue:
                        node = queue.pop()
                        if node in seen:
                            continue
                        seen.add(node); group.append(node); queue.extend(adjacent[node])
                    groups.append(dict(node_ids=sorted(group),
                                       edge_ids=[[r['z1'], r['z2']] for r in selected if r['z1'] in group],
                                       status='connected_candidate_graph_not_verified_myofibril'))
                (a.output/f'{case}_{mode}_graph.json').write_text(json.dumps(dict(
                    nodes=nodes.to_dict('records'), edges=selected, connected_groups=groups,
                    coordinates='x=row,y=column; native image pixels'), indent=2))
                summary = dict(case=case, method=mode, nodes=len(nodes), original_edges=len(original),
                               selected_edges=int(table.selected.sum()), retained=int((table.selected & table.original).sum()),
                               removed=int((~table.selected & table.original).sum()),
                               added=int((table.selected & ~table.original).sum()),
                               connected_groups=len(groups), isolated_nodes=len(nodes)-len(seen),
                               rejection_counts=table[~table.selected].reason.value_counts().to_dict())
                summaries.append(summary); print(json.dumps(summary), flush=True)
            canvas = image.copy(); draw = ImageDraw.Draw(canvas)
            for row in nodes.itertuples():
                draw.line([(row.p1_y, row.p1_x), (row.p2_y, row.p2_x)], fill='cyan', width=3)
            if mode == 'original':
                for row in original.itertuples():
                    pts = nodes.iloc[[int(row.z1), int(row.z2)]]
                    draw.line(list(zip(pts.y, pts.x)), fill='yellow', width=5)
            else:
                for row in records:
                    if row['selected']:
                        pts = nodes.iloc[[row['z1'], row['z2']]]
                        draw.line(list(zip(pts.y, pts.x)), fill='#46E385' if row['original'] else '#639DFF', width=5)
            canvas.thumbnail((760, 760))
            panel = Image.new('RGB', (780, 820), 'white'); panel.paste(canvas, (10, 45))
            count = len(original) if mode == 'original' else int(table.selected.sum())
            ImageDraw.Draw(panel).text((10, 10), f'{case} / {mode}: {count} edges', fill='black')
            panels.append(panel)
        sheet = Image.new('RGB', (2340, 820), 'white')
        for i, panel in enumerate(panels):
            sheet.paste(panel, (780*i, 0))
        sheet.save(a.output/f'{case}_optimization.png')
    pd.DataFrame([{k: v for k, v in row.items() if k != 'rejection_counts'} for row in summaries]).to_csv(a.output/'summary.csv', index=False)
    (a.output/'manifest.json').write_text(json.dumps(dict(results=summaries,
        input_sha256=input_hashes,
        parameters=dict(length_px=[20, 400], normal_deviation_deg=30, parallel_deg=30, overlap_fraction=.25,
                        region_weight=.15, ambiguity_cost_margin=.05, region_scale=a.scale),
        limitations=['Fixed-node single-neighbor-per-side chain approximation; real branches/long merged Z may be rejected',
                     'Pixel development thresholds, not physically calibrated biological constraints',
                     'No manual edge reference; fewer constraint violations does not establish better anatomy',
                     'Z missing detections and misclassified components can corrupt adjacency',
                     'Greedy crossing resolution with mutual ranking, not global optimum'],
        source_hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                       [Path(__file__), Path(__file__).with_name('sarcgraph_geometry.py'),
                        Path(__file__).with_name('annotate_sarcgraph_with_regions.py')]}), indent=2))


if __name__ == '__main__':
    main()
