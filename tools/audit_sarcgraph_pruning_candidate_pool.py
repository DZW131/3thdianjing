"""Quantify how physical soft evidence is distributed in SarcGraph's KNN pool."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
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


def yes(value):
    return str(value).strip().lower() == 'true'


def classify(row):
    return dict(selected=yes(row['selected_by_upstream']),
                geometry=row['geometry_flag'] == 'Z_contact_geometry_consistent',
                direction=row['direction_flag'] == 'supported',
                period=row['period_status'] == 'locally_consistent')


def summarize(rows):
    cases = defaultdict(list)
    cross = Counter()
    groups = {'all': rows, 'upstream_selected': [], 'upstream_rejected': []}
    summary = dict(total=len(rows))
    for row in rows:
        flags = classify(row)
        row['_flags'] = flags
        cases[row['case']].append(row)
        cross[(flags['selected'], flags['geometry'], flags['direction'], flags['period'])] += 1
        groups['upstream_selected' if flags['selected'] else 'upstream_rejected'].append(row)
    for group_name, group_rows in groups.items():
        features = [classify(row) for row in group_rows]
        summary[group_name] = dict(
            count=len(group_rows),
            geometry_consistent=sum(f['geometry'] for f in features),
            direction_supported=sum(f['direction'] for f in features),
            period_consistent=sum(f['period'] for f in features),
            geometry_and_direction=sum(f['geometry'] and f['direction'] for f in features),
            all_three=sum(f['geometry'] and f['direction'] and f['period'] for f in features))
    per_case = []
    for case, case_rows in sorted(cases.items()):
        selected = [r for r in case_rows if classify(r)['selected']]
        alternatives = [r for r in case_rows if not classify(r)['selected']]
        per_case.append(dict(case=case, candidate_pool=len(case_rows),
                             upstream_selected=len(selected), alternatives=len(alternatives),
                             supported_alternatives=sum(classify(r)['geometry'] and classify(r)['direction']
                                                        for r in alternatives),
                             all_three_alternatives=sum(classify(r)['geometry'] and classify(r)['direction']
                                                        and classify(r)['period'] for r in alternatives)))
    cross_rows = [dict(upstream_selected=selected, geometry_consistent=geometry,
                       direction_supported=direction, period_consistent=period, count=count)
                  for (selected, geometry, direction, period), count in sorted(cross.items())]
    return summary, per_case, cross_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output directory')
    rows = read_csv(args.candidates)
    summary, per_case, cross_rows = summarize(rows)
    args.output.mkdir(parents=True)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    manifest = dict(input_path=str(args.candidates), input_sha256=sha256(args.candidates),
                    note='Feature intersections are soft diagnostics, not accuracy or link confirmation.')
    (args.output/'input_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for name, data in [('per_case.csv', per_case), ('feature_cross_tab.csv', cross_rows)]:
        with (args.output/name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]) if data else ['case'])
            writer.writeheader(); writer.writerows(data)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
