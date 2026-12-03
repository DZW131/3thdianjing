"""Score existing SarcGraph edges using texture trend and relative periodicity."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from global_sarcomere_trajectories import texture_orientation
from sarcgraph_physical_constraints import score_sarcgraph_edges
from texture_bundle_trajectories import consensus_tangent


def render_case(case_dir, sarc_dir, boundary_tracks, rows, scale, path):
    image = Image.open(case_dir/'image.jpg').convert('L')
    grid = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.BILINEAR)
    base = np.repeat(np.asarray(grid)[..., None], 3, axis=-1)
    canvas = Image.fromarray(base)
    draw = ImageDraw.Draw(canvas)
    colors = [(245, 215, 30), (245, 120, 35), (80, 200, 255), (255, 90, 165),
              (180, 130, 255), (100, 230, 190), (255, 170, 200), (80, 255, 130)]
    for track in boundary_tracks:
        points = [(float(p[1]), float(p[0])) for p in track['points_rc_grid']]
        draw.line(points, fill=colors[(int(track['track_id'])-1) % len(colors)], width=1)
    for row in rows:
        if row['status'] == 'abstained':
            continue
        a = (float(row['contact1_col_grid']), float(row['contact1_row_grid']))
        b = (float(row['contact2_col_grid']), float(row['contact2_row_grid']))
        if row.get('geometry_flag') != 'Z_contact_geometry_consistent':
            color = (255, 60, 60)
        elif row.get('boundary_like_trace_crossings', 0):
            color = (255, 80, 190)
        elif row.get('direction_flag') == 'supported':
            color = (255, 245, 50)
        else:
            color = (235, 235, 235)
        draw.line([a, b], fill=color, width=2)
    header = Image.new('RGB', (canvas.width, 38), 'white')
    ImageDraw.Draw(header).text((8, 7), f'{case_dir.name}: colored=weak boundary traces; yellow=direction-supported SarcGraph edge; pink=crossing; red=Z geometry conflict', fill='black')
    out = Image.new('RGB', (canvas.width, canvas.height+38), 'white')
    out.paste(header, (0, 0)); out.paste(canvas, (0, 38)); out.save(path, quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--tracks', type=Path, required=True,
                        help='Texture-derived weak boundary-like traces, not centerlines')
    parser.add_argument('--sarcgraph', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--case', action='append', default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output directory required')
    cases = sorted(p for p in args.inputs.iterdir() if (p/'image.jpg').is_file())
    if args.case:
        requested = set(args.case)
        cases = [p for p in cases if p.name in requested]
        if {p.name for p in cases} != requested:
            parser.error('Requested case not found')
    args.output.mkdir(parents=True)
    summaries = []
    for case in cases:
        track_rows = json.loads((args.tracks/case.name/'tracks.json').read_text(encoding='utf-8'))
        pred_dir = args.sarcgraph/case.name/'prediction'
        with (pred_dir/'sarcgraph_raw.csv').open(encoding='utf-8-sig', newline='') as stream:
            sarc_rows = list(csv.DictReader(stream))
        with (pred_dir/'z_objects.csv').open(encoding='utf-8-sig', newline='') as stream:
            z_rows = list(csv.DictReader(stream))
        image = Image.open(case/'image.jpg').convert('L')
        grid = image.resize((round(image.width*args.scale), round(image.height*args.scale)), Image.Resampling.BILINEAR)
        fields = texture_orientation(np.asarray(grid))
        field_tangent, field_quality, _ = consensus_tangent(fields)
        rows = score_sarcgraph_edges(sarc_rows, z_rows, field_tangent, field_quality,
                                     track_rows, scale=args.scale)
        case_out = args.output/case.name; case_out.mkdir()
        columns = sorted({key for row in rows for key in row})
        with (case_out/'sarcgraph_physical_constraints.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader(); writer.writerows(rows)
        render_case(case, args.sarcgraph, track_rows, rows, args.scale,
                    case_out/'whole_view_constraint_overlay.jpg')
        direction = Counter(row.get('direction_flag', 'not_scored') for row in rows)
        geometry = Counter(row.get('geometry_flag', 'not_scored') for row in rows)
        boundaries = Counter(row.get('boundary_flag', 'not_scored') for row in rows)
        periods = Counter(row.get('period_status', 'not_scored') for row in rows)
        summary = dict(case=case.name, sarcgraph_candidates=len(sarc_rows),
                       direction_flags=dict(direction), geometry_flags=dict(geometry),
                       boundary_flags=dict(boundaries), relative_period_flags=dict(periods),
                       review_priority_top_n=min(10, len(rows)),
                       status='SarcGraph proposals retained; physical fields are soft audit features')
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    manifest = dict(method='SarcGraph candidate graph + local texture direction + relative spacing + soft boundary-crossing audit',
                    candidate_edges_preserved=True,
                    constraints_are_not_ground_truth=True,
                    parameters=dict(scale=args.scale, direction_quality_min=.28,
                                    direction_alignment_min=.65,
                                    supported_fraction_min=.55,
                                    weighted_alignment_min=.75,
                                    relative_period_tolerance=.30,
                                    boundary_trace_provenance='weak texture-derived curves; used as soft cross-bundle warning only'),
                    cases=summaries)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(cases=len(summaries), output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
