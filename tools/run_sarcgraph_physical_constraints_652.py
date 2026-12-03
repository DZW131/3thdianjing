"""Full 652-image soft-constraint audit of frozen SarcGraph candidates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from global_sarcomere_trajectories import texture_orientation
from sarcgraph_physical_constraints import score_sarcgraph_edges
from texture_bundle_trajectories import consensus_tangent


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_review_overlay(image_path, rows, output_path, scale=.25):
    image = Image.open(image_path).convert('L')
    grid = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.BILINEAR)
    canvas = Image.fromarray(np.repeat(np.asarray(grid)[..., None], 3, axis=-1))
    draw = ImageDraw.Draw(canvas)
    for row in rows:
        if row.get('status') == 'abstained' or 'contact1_row_grid' not in row:
            continue
        a = (float(row['contact1_col_grid']), float(row['contact1_row_grid']))
        b = (float(row['contact2_col_grid']), float(row['contact2_row_grid']))
        if row.get('geometry_flag') != 'Z_contact_geometry_consistent':
            color = (245, 55, 55)
        elif row.get('direction_flag') == 'supported':
            color = (255, 235, 30)
        elif row.get('period_status') == 'local_spacing_outlier':
            color = (255, 90, 190)
        else:
            color = (235, 235, 235)
        draw.line([a, b], fill=color, width=2)
    canvas.save(output_path, quality=91)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True,
                        help='Original TEM JPEGImages folder; filenames must match case keys')
    parser.add_argument('--sarcgraph-results', type=Path, required=True,
                        help='Directory containing candidate_pairs.csv and z_objects.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--review-cases', type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output directory required')
    pairs_path = args.sarcgraph_results/'candidate_pairs.csv'
    z_path = args.sarcgraph_results/'z_objects.csv'
    with pairs_path.open(encoding='utf-8-sig', newline='') as stream:
        pair_rows = list(csv.DictReader(stream))
    with z_path.open(encoding='utf-8-sig', newline='') as stream:
        all_z_rows = list(csv.DictReader(stream))
    pairs_by_case, z_by_case = {}, {}
    for row in pair_rows:
        pairs_by_case.setdefault(row['case'], []).append(row)
    for row in all_z_rows:
        z_by_case.setdefault(row['case'], []).append(row)
    image_paths = {path.stem: path for path in args.images.iterdir()
                   if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}}
    expected = set(pairs_by_case)
    missing = sorted(expected-set(image_paths))
    if missing:
        parser.error(f'{len(missing)} SarcGraph cases have no matching source image; first={missing[:5]}')
    if not expected or len(expected) != 652:
        parser.error(f'Expected exactly 652 cases, found {len(expected)}')

    args.output.mkdir(parents=True)
    all_scored, per_image, image_hashes = [], [], {}
    for case_index, case in enumerate(sorted(expected), 1):
        image_path = image_paths[case]
        image_hashes[case] = sha256(image_path)
        image = Image.open(image_path).convert('L')
        grid = image.resize((round(image.width*args.scale), round(image.height*args.scale)), Image.Resampling.BILINEAR)
        fields = texture_orientation(np.asarray(grid))
        tangent, quality, _ = consensus_tangent(fields)
        converted = []
        for index, row in enumerate(pairs_by_case.get(case, [])):
            converted.append(dict(sarc_id=index, length=row['length_px'],
                                  zdiscs=f"{row['z1']},{row['z2']}"))
        scored = score_sarcgraph_edges(converted, z_by_case.get(case, []), tangent,
                                       quality, boundary_tracks=None, scale=args.scale)
        for row in scored:
            row['case'] = case
        all_scored.extend(scored)
        geometry = Counter(row.get('geometry_flag', 'not_scored') for row in scored)
        direction = Counter(row.get('direction_flag', 'not_scored') for row in scored)
        period = Counter(row.get('period_status', 'not_scored') for row in scored)
        per_image.append(dict(case=case, width=image.width, height=image.height,
                              sarcgraph_candidates=len(scored),
                              geometry_consistent=geometry['Z_contact_geometry_consistent'],
                              geometry_conflict=geometry['Z_axis_not_transverse_to_link'],
                              direction_supported=direction['supported'],
                              direction_weak_or_conflicting=direction['weak_or_conflicting'],
                              period_locally_consistent=period['locally_consistent'],
                              period_outlier=period['local_spacing_outlier'],
                              period_insufficient_neighbors=period['insufficient_neighbor_edges'],
                              status='candidate_audit_only'))
        if case_index % 50 == 0:
            print(json.dumps(dict(processed=case_index, total=len(expected))), flush=True)

    fields_csv = sorted({key for row in all_scored for key in row})
    with (args.output/'sarcgraph_physical_constraints_652.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields_csv)
        writer.writeheader(); writer.writerows(all_scored)
    image_fields = list(per_image[0])
    with (args.output/'per_image_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=image_fields)
        writer.writeheader(); writer.writerows(per_image)

    warning_cases = sorted(per_image, key=lambda row: (-row['geometry_conflict'], -row['period_outlier'], row['case']))[:args.review_cases]
    overlay_dir = args.output/'review_overlays_geometry_warnings'
    overlay_dir.mkdir()
    for summary in warning_cases:
        rows = [row for row in all_scored if row['case'] == summary['case']]
        write_review_overlay(image_paths[summary['case']], rows,
                             overlay_dir/f"{summary['case']}.jpg", args.scale)

    global_counts = {
        'cases_expected': len(expected),
        'cases_processed': len(per_image),
        'cases_with_candidates': sum(row['sarcgraph_candidates'] > 0 for row in per_image),
        'sarcgraph_candidate_edges': len(all_scored),
        'geometry_consistent': sum(row['geometry_consistent'] for row in per_image),
        'geometry_conflict': sum(row['geometry_conflict'] for row in per_image),
        'direction_supported': sum(row['direction_supported'] for row in per_image),
        'direction_weak_or_conflicting': sum(row['direction_weak_or_conflicting'] for row in per_image),
        'period_locally_consistent': sum(row['period_locally_consistent'] for row in per_image),
        'period_outlier': sum(row['period_outlier'] for row in per_image),
        'period_insufficient_neighbors': sum(row['period_insufficient_neighbors'] for row in per_image),
        'boundary_crossing_evaluated': False,
        'confirmed_edges': 0,
    }
    manifest = dict(method='frozen SarcGraph centroid-to-centroid Z-Z candidates + local multiscale texture direction + relative graph spacing audit',
                    status='soft constraints only; no edge is anatomically verified or auto-accepted',
                    input=dict(images_dir=str(args.images), image_count=len(image_hashes),
                               candidate_csv_sha256=sha256(pairs_path), z_objects_csv_sha256=sha256(z_path),
                               per_image_sha256=image_hashes),
                    parameters=dict(scale=args.scale,
                                    candidate_axis='Z-component centroid to centroid (original SarcGraph edge)',
                                    direction_quality_min=.28,
                                    direction_alignment_min=.65, supported_fraction_min=.55,
                                    weighted_alignment_min=.75, relative_period_tolerance=.30,
                                    boundary_trace_audit='not run on all 652; missing per-image boundary-track validation'),
                    summary=global_counts,
                    limitations=['No exhaustive myofibril or Z-Z adjacency ground truth; partial annotations remain unknown',
                                 'No physical µm scale is used; all feature distances are pixels on the 0.25-resized image',
                                 'Relative period is a self-consistency diagnostic derived from SarcGraph candidate graph, not independent GT',
                                 'Direction field is an image-texture proxy, not a myofibril identity label',
                                 'Review overlays are selected by geometry/spacing warnings, not an unbiased accuracy sample'])
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(output=str(args.output), summary=global_counts)), flush=True)


if __name__ == '__main__':
    main()
