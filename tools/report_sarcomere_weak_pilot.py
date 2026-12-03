"""Audit weak-pair imbalance and export diagnostic-only tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pilot_sarcomere_weak_relations import OFFSETS, digest, targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Fresh output required')
    a.output.mkdir(parents=True)
    report = json.loads((a.result/'report.json').read_text())
    manifest = json.loads((a.data/'manifest.json').read_text())
    positive = negative = different_ids = 0
    for row in manifest['rois']:
        if row['case_group'] not in report['validation_case_groups']:
            continue
        directory = a.data/row['roi_id']
        t, v, ids = targets(np.array(Image.open(directory/'physician_partial_semantic.png')),
            np.array(Image.open(directory/'model_bundle_CANDIDATE.tif')), z_all_known=True)
        positive += int((t[2:][v[2:]] == 1).sum())
        negative += int((t[2:][v[2:]] == 0).sum())
        h, w = ids.shape
        for dy, dx in OFFSETS:
            src, dst = ids[:h-dy, :w-dx], ids[dy:, dx:]
            different_ids += int(((src > 0) & (dst > 0) & (src != 65535) & (dst != 65535) & (src != dst)).sum())
    rows = []
    for arm, value in report['results'].items():
        for task, m in value['diagnostic_holdout'].items():
            tn = m['known']-m['tp']-m['fp']-m['fn']
            specificity = tn/(tn+m['fp']) if tn+m['fp'] else None
            rows.append(dict(arm=arm, task=task, scope='partial weak-label diagnostic, NOT anatomical validation',
                **m, tn=tn, specificity=specificity,
                balanced_accuracy=(specificity+m['recall'])/2 if specificity is not None and m['recall'] is not None else None))
    with (a.output/'diagnostic_metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = dict(positive_pairs=positive, negative_pairs=negative,
        different_nonzero_candidate_instance_pairs=different_ids,
        always_connect_dice=2*positive/(2*positive+negative),
        anatomical_reliability_verified=False, promote_to_production=False,
        report_sha256=digest(a.result/'report.json'),
        source_used_sha256=digest(a.result/'source_used.py'),
        checkpoint_hashes={p.name:digest(p) for p in a.result.glob('*_head.pt')},
        source_code_hash_matches_report=digest(a.result/'source_used.py') == report['script_sha256'],
        errata=['The raw report phrase no holdout tuning excludes epoch/threshold search only; '
                'v2 negative policy was informed by dev06 visualization. These are reused development diagnostics, NOT independent validation.'],
        limitations=['Most affinity negatives are foreground/known-mito, not cross-bundle examples',
            'Metrics ignore unmarked areas and operate on a 96x96 grid, not native whole-image segmentation',
            'No confirmation of every instance or adjacency is inferred from user viewing the proposals'])
    (a.output/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
