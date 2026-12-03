"""Audit whether object-centroid SarcGraph edges provide distinct Z-local contacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def projected_arclength(point_rc, segment_rc):
    (r0, c0), (r1, c1) = segment_rc
    dr, dc = r1-r0, c1-c0
    length = math.hypot(dr, dc)
    t = max(0.0, min(1.0, ((point_rc[0]-r0)*dr + (point_rc[1]-c0)*dc) /
                              max(length*length, 1e-12)))
    return t*length


def count_slots(positions, tolerance=8.0):
    slots = []
    for position in sorted(positions):
        if not slots or position - slots[-1][-1] > tolerance:
            slots.append([position])
        else:
            slots[-1].append(position)
    return slots


def audit(candidate_rows, z_rows, scale=.25, slot_tolerance=8.0):
    z_by_id = {(row['case'], int(row['particle'])): row for row in z_rows}
    contacts = defaultdict(list)
    for edge in candidate_rows:
        for side in (1, 2):
            case, z_id = edge['case'], int(edge[f'z{side}'])
            z = z_by_id[(case, z_id)]
            segment = ((float(z['p1_y'])*scale, float(z['p1_x'])*scale),
                       (float(z['p2_y'])*scale, float(z['p2_x'])*scale))
            point = (float(edge[f'contact{side}_row_grid']),
                     float(edge[f'contact{side}_col_grid']))
            contacts[(case, z_id)].append({
                'arclength': projected_arclength(point, segment),
                'method': edge[f'contact{side}_method'],
                'neighbor': int(edge[f'z{3-side}']),
                'fit_residual': float(edge[f'contact{side}_fit_residual_grid_px'] or 0),
            })

    detail = []
    by_case = defaultdict(list)
    for (case, z_id), entries in sorted(contacts.items()):
        positions = [entry['arclength'] for entry in entries]
        slots = count_slots(positions, slot_tolerance)
        row = {
            'case': case, 'z_id': z_id, 'candidate_contacts': len(entries),
            'distinct_slots_at_tolerance': len(slots),
            'contact_spread_grid_px': max(positions)-min(positions) if positions else 0.0,
            'intersection_contacts': sum(entry['method'] == 'intersection' for entry in entries),
            'fallback_contacts': sum(entry['method'] != 'intersection' for entry in entries),
            'max_fit_residual_grid_px': max((entry['fit_residual'] for entry in entries), default=0.0),
            'neighbor_ids': ','.join(map(str, sorted({entry['neighbor'] for entry in entries}))),
        }
        detail.append(row)
        by_case[case].append(row)

    per_case = []
    for case, rows in sorted(by_case.items()):
        per_case.append({
            'case': case, 'z_objects_with_candidates': len(rows),
            'z_with_multiple_candidate_contacts': sum(r['candidate_contacts'] > 1 for r in rows),
            'z_with_multiple_spatial_slots': sum(r['distinct_slots_at_tolerance'] > 1 for r in rows),
            'max_contact_spread_grid_px': max(r['contact_spread_grid_px'] for r in rows),
        })
    summary = {
        'cases': len(per_case), 'z_objects_with_candidates': len(detail),
        'z_with_multiple_candidate_contacts': sum(r['candidate_contacts'] > 1 for r in detail),
        'z_with_multiple_spatial_slots': sum(r['distinct_slots_at_tolerance'] > 1 for r in detail),
        'z_with_multiple_spatial_slots_pct': (100*sum(r['distinct_slots_at_tolerance'] > 1 for r in detail)/len(detail)
                                               if detail else 0.0),
        'max_contact_spread_grid_px': max((r['contact_spread_grid_px'] for r in detail), default=0.0),
        'slot_tolerance_grid_px': slot_tolerance,
        'warning': 'This audits contact coordinates induced by centroid-to-centroid axes; slots are not anatomical labels.',
    }
    return summary, detail, per_case


def write_csv(path, rows):
    fields = list(rows[0]) if rows else []
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--z-objects', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--slot-tolerance', type=float, default=8.0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output directory required')
    candidate_rows, z_rows = read_csv(args.candidates), read_csv(args.z_objects)
    summary, detail, per_case = audit(candidate_rows, z_rows, args.scale, args.slot_tolerance)
    args.output.mkdir(parents=True)
    write_csv(args.output/'per_z_contact_slots.csv', detail)
    write_csv(args.output/'per_case_contact_slots.csv', per_case)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.output/'input_manifest.json').write_text(json.dumps({
        'candidate_pool': {'path': str(args.candidates), 'sha256': sha256(args.candidates)},
        'z_objects': {'path': str(args.z_objects), 'sha256': sha256(args.z_objects)},
        'scale': args.scale, 'slot_tolerance_grid_px': args.slot_tolerance,
    }, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
