"""Run whole-view texture-only trajectory candidates on frozen development cases."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.measure import find_contours

from global_sarcomere_trajectories import texture_orientation
from texture_bundle_trajectories import localize_z_contacts, order_contacts, trace_texture_tracks


PALETTE = [(245, 215, 30), (245, 120, 35), (80, 200, 255), (255, 90, 165),
           (180, 130, 255), (100, 230, 190), (255, 170, 200), (80, 255, 130)]


def run_case(case_dir, output_dir, scale, seed_spacing, quality_threshold, min_length):
    image = Image.open(case_dir/'image.jpg').convert('L')
    grid = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.BILINEAR)
    gray = np.asarray(grid)
    fields = texture_orientation(gray)
    tangent, quality, agreement, tracks = trace_texture_tracks(
        fields, seed_spacing=seed_spacing, quality_threshold=quality_threshold,
        min_length=min_length)
    prediction = np.asarray(Image.open(case_dir/'prediction.png'))
    z_labels, contacts = localize_z_contacts(prediction == 10, tracks, quality,
                                             scale=scale, quality_threshold=quality_threshold)
    sequences, edges, edge_audit = order_contacts(contacts)
    case_out = output_dir/case_dir.name
    case_out.mkdir(parents=True)
    gray_rgb = np.repeat(gray[..., None], 3, axis=-1)
    quality_gate = quality >= quality_threshold
    green = np.zeros_like(gray_rgb)
    green[..., 1] = 180
    gray_rgb[quality_gate] = (.86*gray_rgb[quality_gate]+.14*green[quality_gate]).astype(np.uint8)
    canvas = Image.fromarray(gray_rgb)
    draw = ImageDraw.Draw(canvas)
    for track in tracks:
        points = [(float(p[1]), float(p[0])) for p in track['points_rc']]
        draw.line(points, fill=PALETTE[(track['track_id']-1) % len(PALETTE)], width=2)
    for contour in find_contours(z_labels > 0, .5):
        draw.line([(float(p[1]), float(p[0])) for p in contour], fill=(0, 230, 245), width=2)
    for edge in edges:
        a = (edge['contact1_col_grid'], edge['contact1_row_grid'])
        b = (edge['contact2_col_grid'], edge['contact2_row_grid'])
        draw.line([a, b], fill=(255, 245, 90), width=2)
    for row in contacts:
        point = (row['contact_col_grid'], row['contact_row_grid'])
        color = (60, 255, 100) if row['status'] == 'contact_candidate' else (255, 150, 65)
        draw.ellipse((point[0]-2, point[1]-2, point[0]+2, point[1]+2), fill=color)
    header = Image.new('RGB', (canvas.width, 38), 'white')
    ImageDraw.Draw(header).text((8, 7), f'{case_dir.name}: green tint=field support; cyan=Z; colored=tracks; yellow=unverified edge; green/orange dots=candidate/abstain', fill='black')
    out = Image.new('RGB', (canvas.width, canvas.height+38), 'white')
    out.paste(header, (0, 0)); out.paste(canvas, (0, 38))
    out.save(case_out/'texture_tracks.jpg', quality=93)
    track_rows = []
    for track in tracks:
        track_rows.append({k: v for k, v in track.items()
                           if k not in {'points_rc', 'arclength', 'tangents'}} |
                          {'points_rc_grid': track['points_rc'].round(2).tolist(),
                           'arclength_grid_px': track['arclength'].round(2).tolist()})
    (case_out/'tracks.json').write_text(json.dumps(track_rows, indent=2), encoding='utf-8')
    (case_out/'sequences.json').write_text(json.dumps(sequences, indent=2), encoding='utf-8')
    for name, rows in [('contacts.csv', contacts), ('edge_audit.csv', edge_audit)]:
        columns = sorted({key for row in rows for key in row}) or ['status']
        with (case_out/name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader(); writer.writerows(rows)
    Image.fromarray(z_labels.astype(np.uint16)).save(case_out/'z_parent_ids.tif')
    lengths = [track['path_length_grid_px'] for track in tracks]
    contact_counts = {}
    for row in contacts:
        contact_counts[row['status']] = contact_counts.get(row['status'], 0)+1
    return dict(case=case_dir.name, field_valid_fraction=float(np.mean(quality_gate)),
                median_quality=float(np.median(quality)), candidate_tracks=len(tracks),
                median_track_length_grid_px=float(np.median(lengths)) if lengths else 0,
                p90_track_length_grid_px=float(np.percentile(lengths, 90)) if lengths else 0,
                z_contacts=len(contacts), contact_status_counts=contact_counts,
                candidate_edges=len(edges), audited_adjacent_pairs=len(edge_audit),
                status='texture-derived trajectory hypotheses; not myofibril ground truth')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--seed-spacing', type=int, default=12)
    parser.add_argument('--quality-threshold', type=float, default=.28)
    parser.add_argument('--min-length', type=float, default=48)
    parser.add_argument('--case', action='append', default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output directory required')
    cases = sorted(p for p in args.inputs.iterdir() if (p/'image.jpg').is_file())
    if args.case:
        requested = set(args.case)
        cases = [p for p in cases if p.name in requested]
        if {p.name for p in cases} != requested:
            parser.error('Requested case not found under inputs')
    args.output.mkdir(parents=True)
    summaries = []
    for case in cases:
        row = run_case(case, args.output, args.scale, args.seed_spacing,
                       args.quality_threshold, args.min_length)
        summaries.append(row)
        print(json.dumps(row), flush=True)
    manifest = dict(method='multiscale structure-tensor consensus + bidirectional streamline integration',
                    interpretation='tracks are texture hypotheses only; no learned myofibril identity and no anatomical validation',
                    parameters=dict(scale=args.scale, seed_spacing=args.seed_spacing,
                                    quality_threshold=args.quality_threshold,
                                    min_track_length_grid_px=args.min_length),
                    cases=summaries)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(cases=len(summaries), output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
