"""Transfer an existing pixel search prior through hash-matched scale calibration.

This is a candidate-generation pilot. It is not a new clinical length standard,
not full scale normalization of all graph stages, and never promotes a model.
"""
import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from benchmark_sarcomere_sequences import graph_overlay, topology
from prepare_sarcomere_sequence_benchmark import verify_frozen_case
from sarcomere_region_routes import region_candidates, path_owner_support
from sarcomere_sequence_optimizer import optimize_sequences


ACCEPTED = {'auto_consensus', 'auto_recovered', 'manual_verified', 'verified'}


def resolve_scale(rows, image_hash):
    matches = [r for r in rows if str(r.get('image_sha256', '')).strip().lower() == image_hash.lower()]
    accepted = []
    for row in matches:
        if row.get('status') not in ACCEPTED:
            continue
        value = float(row['um_per_pixel'])
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Invalid accepted scale value')
        bar_um, bar_px = float(row.get('scale_bar_um', np.nan)), float(row.get('scale_bar_px', np.nan))
        if np.isfinite(bar_um) and np.isfinite(bar_px):
            if bar_um <= 0 or bar_px <= 0 or not np.isclose(bar_um/bar_px, value, rtol=1e-8, atol=0):
                raise ValueError('Inconsistent bar and pixel scale')
        accepted.append(row)
    if not accepted:
        return None, 'needs_review' if matches else 'no_exact_image_hash'
    values = [float(row['um_per_pixel']) for row in accepted]
    if not np.allclose(values, values[0], rtol=1e-8, atol=0):
        raise ValueError('Conflicting accepted calibrations for identical image')
    return accepted[0], 'accepted_exact_image_hash'


def normalized_candidates(graph, components, segments, um_per_pixel, reference_um_per_pixel, scale=.25):
    ratio = um_per_pixel/reference_um_per_pixel
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError('Positive finite calibration ratio required')
    normalized = deepcopy(graph)
    for f in normalized['fragments']:
        for key in ['row', 'col']:
            f[key] *= ratio
        for key in ['p1_rc', 'p2_rc']:
            f[key] = (np.asarray(f[key])*ratio).tolist()
    _, audit = region_candidates(normalized, components, np.asarray(segments)*ratio, scale/ratio)
    native = []
    for row in audit:
        if 'backbone_rc_native' in row:
            row['backbone_rc_native'] = (np.asarray(row['backbone_rc_native'])/ratio).tolist()
        for key in ['length_px', 'backbone_length_px']:
            if key in row:
                row[f'reference_frame_{key}'] = row[key]
                row[key] /= ratio
        row['distance_units'] = 'native_pixels'
        if not row['eligible']:
            continue
        a = graph['fragments'][row['fragment1']]
        b = graph['fragments'][row['fragment2']]
        path = [[a['row'], a['col']], *row['backbone_rc_native'], [b['row'], b['col']]]
        if path_owner_support(path, components, scale, row['region_id']) < 1.:
            row.update(eligible=False, reason='native_roundtrip_owner_check_failed')
            continue
        row.update(um_per_pixel=um_per_pixel, reference_um_per_pixel=reference_um_per_pixel,
            apparent_contact_distance_um=row['length_px']*um_per_pixel,
            candidate_backbone_length_um=row['backbone_length_px']*um_per_pixel,
            physical_length_is_validated=False,
            prior_source='Existing 20..400 pixel bounds transferred from reference image; NOT clinical standards')
        native.append(row)
    return native, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--reference-case', default='dev04')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Fresh output required')
    manifest = json.loads((args.prepared/'manifest.json').read_text())
    if not manifest.get('complete'):
        raise ValueError('A complete snapshot preparation is required')
    calibration_bytes = args.calibration.read_bytes()
    rows = pd.read_csv(io.BytesIO(calibration_bytes)).to_dict('records')
    reference_path = args.prepared/args.reference_case/'image.jpg'
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    reference, status = resolve_scale(rows, reference_hash)
    if reference is None:
        raise ValueError('Reference calibration is not accepted for this exact image')
    reference_value = float(reference['um_per_pixel'])
    args.output.mkdir(parents=True)
    (args.output/'calibration_used.csv').write_bytes(calibration_bytes)
    summary, calibration_audit = [], []
    for spec in manifest['cases']:
        case = spec['case']
        directory = args.prepared/case
        verify_frozen_case(directory, spec)
        image_hash = hashlib.sha256((directory/'image.jpg').read_bytes()).hexdigest()
        record, status = resolve_scale(rows, image_hash)
        calibration_audit.append(dict(case=case, status=status, image_sha256=image_hash,
            calibration_status=None if record is None else record['status'],
            um_per_pixel=None if record is None else float(record['um_per_pixel'])))
        if record is None:
            summary.append(dict(case=case, skipped=status, default_scale_used=False))
            continue
        graph = json.loads((directory/'frozen_graph.json').read_text())
        old = json.loads((args.comparison/case/'optimized_graph.json').read_text())
        before = json.dumps(graph, sort_keys=True)
        components = np.array(Image.open(directory/'region_ids.tif'))
        nodes = pd.read_csv(directory/'effective_z_nodes.csv')
        segments = nodes[['p1_x', 'p1_y', 'p2_x', 'p2_y']].to_numpy().reshape(-1, 2, 2)
        candidates, audit = normalized_candidates(graph, components, segments, float(record['um_per_pixel']), reference_value)
        optimized = optimize_sequences(graph, candidates)
        proposed = deepcopy(graph)
        proposed['edges'], proposed['sequences'] = optimized['edges'], optimized['sequences']
        proposed['calibration'] = dict(image_sha256=image_hash, status=record['status'],
            um_per_pixel=float(record['um_per_pixel']), reference_um_per_pixel=reference_value,
            scope='Candidate length/cost normalization only, NOT all graph stages or validated measurements')
        if json.dumps(graph, sort_keys=True) != before:
            raise RuntimeError('Input graph changed')
        out = args.output/case
        out.mkdir()
        (out/'candidates.json').write_text(json.dumps(candidates, indent=2))
        (out/'normalized_graph.json').write_text(json.dumps(proposed, indent=2))
        (out/'optimizer.json').write_text(json.dumps(optimized, indent=2))
        pd.DataFrame([{k: v for k, v in row.items() if k != 'backbone_rc_native'} for row in audit]).to_csv(out/'pair_audit.csv', index=False)
        base_pairs = {(e['fragment1'], e['fragment2']) for e in old['edges']}
        new_pairs = {(e['fragment1'], e['fragment2']) for e in proposed['edges']}
        row = dict(case=case, um_per_pixel=float(record['um_per_pixel']),
            normalization_ratio=float(record['um_per_pixel'])/reference_value,
            pixel_only_edges=len(old['edges']), normalized_edges=len(proposed['edges']),
            eligible_candidates=len(candidates), same_selected_pairs=base_pairs == new_pairs,
            solver_termination=optimized['diagnostics']['termination'],
            selected_apparent_contact_distances_um=[e['apparent_contact_distance_um'] for e in proposed['edges']],
            source_frozen_graph_sha256=hashlib.sha256((directory/'frozen_graph.json').read_bytes()).hexdigest())
        row['source_pixel_only_graph_sha256'] = hashlib.sha256((args.comparison/case/'optimized_graph.json').read_bytes()).hexdigest()
        summary.append(row)
        with Image.open(directory/'image.jpg') as source:
            image = source.convert('RGB')
        panels = [image, graph_overlay(image, old), graph_overlay(image, proposed)]
        sheet = Image.new('RGB', (2100, 750), 'white')
        for index, (panel, label) in enumerate(zip(panels, ['Original', 'Pixel-only candidate pipeline', 'Calibrated candidate-length prior'])):
            panel.thumbnail((700, 700))
            sheet.paste(panel, (index*700, 50))
            ImageDraw.Draw(sheet).text((index*700+8, 12), f'{case}: {label}', fill='black')
        sheet.save(out/'comparison.png')
        print(json.dumps(row), flush=True)
    pd.DataFrame(calibration_audit).to_csv(args.output/'calibration_audit.csv', index=False)
    (args.output/'summary.json').write_text(json.dumps(dict(results=summary,
        reference_case=args.reference_case, reference_um_per_pixel=reference_value,
        candidate_search_window_um=[20*reference_value, 400*reference_value],
        input_manifest_sha256=hashlib.sha256((args.prepared/'manifest.json').read_bytes()).hexdigest(),
        calibration_sha256=hashlib.sha256(calibration_bytes).hexdigest(),
        dependency_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                           for name in ['sarcomere_region_routes.py','sarcomere_sequence_optimizer.py']},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        automatic_promotion=False, limitations=[
            'No clinical length-range assertion: bounds transferred from existing reference heuristic',
            'Accepted OCR calibration matched by exact image hash, not by case/group or default1um',
            'Unaccepted scales skipped, not silently replaced by reference scale',
            'Only candidate-length prior and costs normalized, not all upstream repair/stitch parameters',
            'Apparent2D contact/backbone distances of candidate paths are NOT validated sarcomere measurements',
            'No new region/Z segmentation or anatomical accuracy verification']), indent=2))


if __name__ == '__main__':
    main()
