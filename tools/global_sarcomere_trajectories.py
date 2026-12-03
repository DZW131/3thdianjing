"""Whole-view candidate myofibril tracks and local Z-contact sequences.

The CellSMB-distilled region network and texture field are weak, uncalibrated
priors. Outputs are review candidates, never verified anatomy or measurements.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import structure_tensor
from skimage.measure import find_contours
from skimage.morphology import skeletonize

from pilot_myofibril_region_learning import RegionUNet, normalize, predict


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def texture_orientation(image: np.ndarray, scales=(2.0, 4.0, 8.0)):
    """Return coherence and sign-invariant texture tangents at multiple scales."""
    gray = np.asarray(image, dtype=np.float32)
    if gray.ndim == 3:
        gray = gray[..., :3] @ np.array([.2126, .7152, .0722], np.float32)
    lo, hi = np.percentile(gray, [1, 99])
    gray = np.clip((gray - lo) / max(float(hi - lo), 1e-6), 0, 1)
    jrr, jrc, jcc = structure_tensor(gray, sigma=1.0, order='rc')
    fields = []
    for scale in scales:
        a, b, c = (ndi.gaussian_filter(v, scale) for v in (jrr, jrc, jcc))
        delta = np.sqrt((a-c)**2 + 4*b*b)
        coherence = np.clip(delta / (a+c+1e-8), 0, 1)
        theta = .5*np.arctan2(2*b, a-c)
        tangent = np.stack((-np.sin(theta), np.cos(theta)), axis=-1)
        fields.append((coherence.astype(np.float32), tangent.astype(np.float32)))
    return fields


def _edge_key(a: int, b: int):
    return (a, b) if a < b else (b, a)


def skeleton_paths(mask: np.ndarray):
    """Split a skeleton at endpoints/junctions; do not force a path through a fork."""
    pixels = np.argwhere(np.asarray(mask, dtype=bool))
    if not len(pixels):
        return [], []
    lookup = {tuple(point): i for i, point in enumerate(pixels)}
    neighbors = [[] for _ in pixels]
    for i, (r, c) in enumerate(pixels):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                j = lookup.get((int(r+dr), int(c+dc)))
                if j is not None:
                    neighbors[i].append(j)
    critical = {i for i, ns in enumerate(neighbors) if len(ns) != 2}
    visited = set()
    paths, junction_flags = [], []
    for start in sorted(critical):
        for nxt in sorted(neighbors[start]):
            edge = _edge_key(start, nxt)
            if edge in visited:
                continue
            visited.add(edge)
            ids = [start, nxt]
            previous, current = start, nxt
            while current not in critical:
                options = [j for j in neighbors[current] if j != previous]
                if not options:
                    break
                following = min(options)
                edge = _edge_key(current, following)
                if edge in visited:
                    break
                visited.add(edge)
                ids.append(following)
                previous, current = current, following
            if len(ids) >= 2:
                paths.append(pixels[ids].astype(np.float32))
                junction_flags.append(len(neighbors[start]) > 2 or len(neighbors[current]) > 2)
    # A component with degree two everywhere is a loop. Emit one closed traversal,
    # then let the caller abstain from assigning contacts near the closure.
    for i, ns in enumerate(neighbors):
        for j in sorted(ns):
            edge = _edge_key(i, j)
            if edge in visited:
                continue
            ids = [i, j]
            visited.add(edge)
            previous, current = i, j
            while current != i:
                options = [k for k in neighbors[current] if k != previous]
                if not options:
                    break
                following = min(options)
                edge = _edge_key(current, following)
                if edge in visited:
                    break
                visited.add(edge)
                ids.append(following)
                previous, current = current, following
            if len(ids) >= 3:
                paths.append(pixels[ids].astype(np.float32))
                junction_flags.append(True)
    return paths, junction_flags


def _path_geometry(path: np.ndarray):
    path = np.asarray(path, dtype=np.float32)
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    tangents = np.zeros_like(path)
    if len(path) > 1:
        tangents[0] = path[1]-path[0]
        tangents[-1] = path[-1]-path[-2]
        if len(path) > 2:
            tangents[1:-1] = path[2:]-path[:-2]
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)
    return cumulative, tangents


def extract_tracks(region_prob: np.ndarray, fields, *, threshold=.5, min_area=64):
    """Make local trajectory segments from candidate region support."""
    region_mask = np.asarray(region_prob >= threshold, dtype=bool)
    labels, count = ndi.label(region_mask, structure=np.ones((3, 3), np.uint8))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= int(min_area)
    keep[0] = False
    labels = np.where(keep[labels], labels, 0).astype(np.int32)
    tracks = []
    track_id = 1
    for region_id in range(1, int(labels.max())+1):
        component = labels == region_id
        paths, junctions = skeleton_paths(skeletonize(component))
        for path, touches_junction in zip(paths, junctions):
            cumulative, tangents = _path_geometry(path)
            length = float(cumulative[-1])
            if len(path) < 4 or length <= 0:
                continue
            rr = np.clip(np.rint(path[:, 0]).astype(int), 0, region_prob.shape[0]-1)
            cc = np.clip(np.rint(path[:, 1]).astype(int), 0, region_prob.shape[1]-1)
            support = float(np.mean(region_prob[rr, cc]))
            coh_values, align_values = [], []
            for coherence, tangent_field in fields:
                local_coh = coherence[rr, cc]
                local_tangent = tangent_field[rr, cc]
                align = np.abs(np.einsum('ij,ij->i', tangents, local_tangent))
                valid = local_coh >= .1
                if valid.any():
                    coh_values.extend(local_coh[valid].tolist())
                    align_values.extend(align[valid].tolist())
            coherence = float(np.mean(coh_values)) if coh_values else 0.
            alignment = float(np.mean(align_values)) if align_values else 0.
            length_support = min(1., length/24.)
            junction_factor = .72 if touches_junction else 1.
            confidence = junction_factor*(.32*support + .24*coherence +
                                           .28*alignment + .16*length_support)
            tracks.append(dict(track_id=track_id, region_id=region_id,
                               points_rc=path, arclength=cumulative, tangents=tangents,
                               path_length_grid_px=length, mean_region_probability=support,
                               texture_coherence=coherence, texture_alignment=alignment,
                               touches_junction=bool(touches_junction),
                               confidence=float(np.clip(confidence, 0, 1))))
            track_id += 1
    return labels, tracks


def _component_axis(coords):
    coords = np.asarray(coords, dtype=np.float64)
    center = coords.mean(axis=0)
    _, singular, vectors = np.linalg.svd(coords-center, full_matrices=False)
    axis = vectors[0]
    projection = (coords-center) @ axis
    return center, axis, projection, float(singular[0] / max(singular[-1], 1e-8))


def split_z_contacts(z_mask: np.ndarray, region_labels: np.ndarray, region_prob: np.ndarray,
                     tracks, scale=.25, max_probe_grid=8):
    """Split each parent Z component into left/right local bundle contacts."""
    zlabels, n_z = ndi.label(np.asarray(z_mask, dtype=bool), structure=np.ones((3, 3), np.uint8))
    by_region = {}
    track_trees = {}
    for track in tracks:
        by_region.setdefault(track['region_id'], []).append(track)
        track_trees[track['track_id']] = cKDTree(track['points_rc'])
    rows = []
    h, w = region_labels.shape
    z_slices = ndi.find_objects(zlabels)
    for parent_z, z_slice in enumerate(z_slices, start=1):
        if z_slice is None:
            continue
        local_coords = np.argwhere(zlabels[z_slice] == parent_z)
        coords_native = local_coords + np.array([z_slice[0].start, z_slice[1].start])
        if len(coords_native) < 4:
            continue
        center, axis, projection, elongation = _component_axis(coords_native)
        lo, hi = float(projection.min()), float(projection.max())
        if hi-lo < 8/max(scale, 1e-6):
            continue
        count = max(3, int(np.ceil((hi-lo)*scale*2))+1)
        samples_native = center + np.linspace(lo, hi, count)[:, None]*axis
        samples_grid = samples_native*scale
        z_tangent = axis / max(float(np.linalg.norm(axis)), 1e-8)
        z_normal_grid = np.array([-z_tangent[1], z_tangent[0]], dtype=float)
        per_side = {1: [], -1: []}
        for sample_index, point in enumerate(samples_grid):
            for side in (-1, 1):
                owner, chosen, distance = 0, None, None
                for radius in range(1, max_probe_grid+1):
                    q = np.rint(point + side*z_normal_grid*radius).astype(int)
                    if np.any(q < 0) or q[0] >= h or q[1] >= w:
                        break
                    owner = int(region_labels[q[0], q[1]])
                    if owner:
                        chosen, distance = q.astype(float), float(radius)
                        break
                per_side[side].append(dict(index=sample_index, owner=owner,
                                           point=chosen, probe_distance=distance,
                                           probability=float(region_prob[tuple(np.rint(chosen).astype(int))]) if chosen is not None else 0.))
        for side, records in per_side.items():
            run = []
            def emit(items):
                if len(items) < 2:
                    return
                owner = items[0]['owner']
                if not owner:
                    return
                points = np.stack([item['point'] for item in items])
                contact = points.mean(axis=0)
                candidates = []
                for track in by_region.get(owner, []):
                    distance, index = track_trees[track['track_id']].query(contact)
                    tangent = track['tangents'][int(index)]
                    z_dot = abs(float(z_tangent @ tangent))
                    candidates.append((float(distance), z_dot, track, int(index)))
                candidates.sort(key=lambda item: (item[0], item[2]['track_id']))
                row = dict(parent_z=int(parent_z), side=int(side), region_id=int(owner),
                           contact_row_native=float(contact[0]/scale),
                           contact_col_native=float(contact[1]/scale),
                           contact_run_grid_px=float(np.linalg.norm(points[-1]-points[0])),
                           probe_distance_grid_px=float(np.mean([i['probe_distance'] for i in items])),
                           region_probability=float(np.mean([i['probability'] for i in items])),
                           z_component_elongation=elongation, status='abstain_no_track',
                           reason='no_candidate_track')
                if candidates:
                    best = candidates[0]
                    tied = len(candidates) > 1 and candidates[1][0]-best[0] < 1.0
                    distance, z_dot, track, index = best
                    orientation_score = float(1-z_dot)
                    track_confidence = float(track['confidence'])
                    proximity = float(np.exp(-distance/4.))
                    run_support = min(1., len(items)/8.)
                    confidence = (.30*track_confidence + .25*row['region_probability'] +
                                  .25*orientation_score + .12*proximity + .08*run_support)
                    row.update(track_id=int(track['track_id']), track_distance_grid_px=distance,
                               z_track_tangent_dot=z_dot, orientation_score=orientation_score,
                               track_confidence=track_confidence, heuristic_confidence=float(confidence),
                               arclength_grid_px=float(track['arclength'][index]))
                    if tied:
                        row.update(status='abstain_ambiguous_tracks', reason='nearest_track_tie')
                    elif z_dot > .65:
                        row.update(status='abstain_tangential_contact', reason='Z_parallel_to_track')
                    elif distance > 5:
                        row.update(status='abstain_off_track', reason='contact_too_far_from_track')
                    elif confidence < .58:
                        row.update(status='abstain_low_confidence', reason='heuristic_confidence_below_threshold')
                    else:
                        row.update(status='contact_candidate', reason='same_track_contact_requires_review')
                else:
                    row.update(track_id=None, track_distance_grid_px=None, heuristic_confidence=0.)
                rows.append(row)
            for item in records:
                if item['owner'] == 0:
                    if run and run[-1]['index'] + 1 < item['index']:
                        emit(run); run = []
                    continue
                if not run or (item['owner'] == run[-1]['owner'] and item['index']-run[-1]['index'] <= 2):
                    if run and item['owner'] != run[-1]['owner']:
                        emit(run); run = [item]
                    else:
                        run.append(item)
                else:
                    emit(run); run = [item]
            emit(run)
    return zlabels, rows


def build_sequences(contacts, confidence_threshold=.58):
    """Order contacts on each trajectory and connect only consecutive high-confidence nodes."""
    by_track = {}
    for row in contacts:
        if row.get('track_id') is not None:
            by_track.setdefault(int(row['track_id']), []).append(row)
    sequences, edges, audits = [], [], []
    for track_id, rows in sorted(by_track.items()):
        rows.sort(key=lambda row: (float(row.get('arclength_grid_px', 0)), row['parent_z'], row['side']))
        ordered = []
        for parent in sorted({int(row['parent_z']) for row in rows}):
            same_z = [row for row in rows if int(row['parent_z']) == parent]
            positions = [float(row.get('arclength_grid_px', 0)) for row in same_z]
            if max(positions)-min(positions) <= 2.5:
                representative = max(same_z, key=lambda row: float(row.get('heuristic_confidence', 0)))
                representative['merged_boundary_sides'] = sorted({int(row['side']) for row in same_z})
                ordered.append(representative)
                for row in same_z:
                    if row is not representative:
                        row['status'] = 'collapsed_same_boundary_contact'
                        row['reason'] = 'same_parent_Z_same_track_contact'
            else:
                representative = max(same_z, key=lambda row: float(row.get('heuristic_confidence', 0))).copy()
                representative['arclength_grid_px'] = float(np.mean(positions))
                representative['status'] = 'abstain_duplicate_parent_z'
                representative['reason'] = 'multiple_separated_contacts_from_same_Z_on_track'
                ordered.append(representative)
                for row in same_z:
                    row['status'] = 'abstain_duplicate_parent_z'
                    row['reason'] = 'multiple_separated_contacts_from_same_Z_on_track'
        ordered.sort(key=lambda row: (float(row.get('arclength_grid_px', 0)), int(row['parent_z'])))
        for a, b in zip(ordered[:-1], ordered[1:]):
            distance = float(b['arclength_grid_px']-a['arclength_grid_px'])
            accepted = (a['status'] == 'contact_candidate' and b['status'] == 'contact_candidate' and
                        a['parent_z'] != b['parent_z'] and distance > 0 and
                        min(float(a['heuristic_confidence']), float(b['heuristic_confidence'])) >= confidence_threshold)
            reason = 'adjacent_on_candidate_track_requires_review' if accepted else 'abstain_endpoint_or_order_uncertain'
            record = dict(track_id=track_id, z1=int(a['parent_z']), z2=int(b['parent_z']),
                          contact1_row_native=float(a['contact_row_native']),
                          contact1_col_native=float(a['contact_col_native']),
                          contact2_row_native=float(b['contact_row_native']),
                          contact2_col_native=float(b['contact_col_native']),
                          track_spacing_grid_px=distance, heuristic_confidence=float(min(
                              a.get('heuristic_confidence', 0), b.get('heuristic_confidence', 0))),
                          status='candidate_requires_anatomical_review' if accepted else 'abstained',
                          reason=reason)
            audits.append(record)
            if accepted:
                edges.append(record)
        if rows:
            sequences.append(dict(track_id=track_id,
                                  ordered_z_ids=[int(r['parent_z']) for r in ordered],
                                  ordered_contact_status=[r['status'] for r in ordered],
                                  sequence_status='candidate_requires_anatomical_review'))
    return sequences, edges, audits


def _render(image, region_prob, region_labels, tracks, zlabels, contacts, edges, scale, path, case):
    gray = np.asarray(image.convert('L').resize((region_labels.shape[1], region_labels.shape[0]), Image.Resampling.BILINEAR))
    rgb = np.repeat(gray[..., None], 3, axis=2)
    region = region_prob >= .5
    rgb[region] = (.66*rgb[region] + .34*np.array([25, 165, 95])).astype(np.uint8)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    palette = [(245, 215, 30), (245, 120, 35), (80, 200, 255), (255, 90, 165),
               (180, 130, 255), (100, 230, 190), (255, 170, 200)]
    by_id = {int(t['track_id']): t for t in tracks}
    for track in tracks:
        points = [(float(p[1]), float(p[0])) for p in track['points_rc']]
        if len(points) >= 2:
            draw.line(points, fill=palette[(track['track_id']-1) % len(palette)], width=2)
    z_grid = np.asarray(Image.fromarray((zlabels > 0).astype(np.uint8)).resize(
        (region_labels.shape[1], region_labels.shape[0]), Image.Resampling.NEAREST)) > 0
    for contour in find_contours(z_grid, .5):
        xy = [(float(p[1]), float(p[0])) for p in contour]
        if len(xy) > 1:
            draw.line(xy, fill=(0, 230, 245), width=2)
    for edge in edges:
        a = np.array([edge['contact1_row_native'], edge['contact1_col_native']])*scale
        b = np.array([edge['contact2_row_native'], edge['contact2_col_native']])*scale
        draw.line([(a[1], a[0]), (b[1], b[0])], fill=(255, 245, 90), width=2)
    for row in contacts:
        p = np.array([row['contact_row_native'], row['contact_col_native']])*scale
        color = (60, 255, 100) if row['status'] == 'contact_candidate' else (255, 150, 65)
        rad = 2
        draw.ellipse((p[1]-rad, p[0]-rad, p[1]+rad, p[0]+rad), fill=color)
    header = Image.new('RGB', (canvas.width, 44), 'white')
    ImageDraw.Draw(header).text((8, 6), f'{case}: green=region candidate; colored=track; cyan=Z; yellow=sequence candidates; orange=abstain', fill='black')
    output = Image.new('RGB', (canvas.width, canvas.height+44), 'white')
    output.paste(header, (0, 0)); output.paste(canvas, (0, 44))
    output.save(path, quality=92)


def run_case(case_dir: Path, model, output_dir: Path, scale=.25, threshold=.5, min_area=64):
    image_path, pred_path = case_dir/'image.jpg', case_dir/'prediction.png'
    image = Image.open(image_path).convert('RGB')
    gray = np.asarray(image.convert('L'))
    grid = np.asarray(image.convert('L').resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.BILINEAR))
    normalized = normalize(grid)
    probability = predict(model, normalized)
    region_prob = probability[1]
    fields = texture_orientation(grid)
    region_labels, tracks = extract_tracks(region_prob, fields, threshold=threshold, min_area=min_area)
    prediction = np.asarray(Image.open(pred_path))
    if prediction.shape != gray.shape:
        raise ValueError(f'{case_dir.name}: image/prediction shape mismatch')
    zlabels, contacts = split_z_contacts(prediction == 10, region_labels, region_prob,
                                         tracks, scale=scale)
    sequences, edges, edge_audit = build_sequences(contacts)
    case_out = output_dir/case_dir.name
    case_out.mkdir()
    (case_out/'tracks.json').write_text(json.dumps([
        {k: v for k, v in t.items() if k not in {'points_rc', 'arclength', 'tangents'}} |
        {'points_rc_grid': t['points_rc'].round(3).tolist(),
         'arclength_grid_px': t['arclength'].round(3).tolist()}
        for t in tracks], indent=2), encoding='utf-8')
    (case_out/'sequences.json').write_text(json.dumps(sequences, indent=2), encoding='utf-8')
    for name, rows in [('contacts.csv', contacts), ('edge_audit.csv', edge_audit)]:
        fields_csv = sorted({k for row in rows for k in row}) or ['status']
        with (case_out/name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields_csv)
            writer.writeheader(); writer.writerows(rows)
    Image.fromarray(region_labels.astype(np.uint16)).save(case_out/'bundle_track_ids.tif')
    Image.fromarray(zlabels.astype(np.uint16)).save(case_out/'z_parent_ids.tif')
    _render(image, region_prob, region_labels, tracks, zlabels, contacts, edges,
            scale, case_out/'whole_view_sequences.jpg', case_dir.name)
    status_counts = {}
    for row in contacts:
        status_counts[row['status']] = status_counts.get(row['status'], 0)+1
    return dict(case=case_dir.name, image_id=case_dir.name,
                image_sha256=sha256(image_path), prediction_sha256=sha256(pred_path),
                grid_shape=list(region_labels.shape), candidate_bundle_tracks=len(tracks),
                contact_fragments=len(contacts), contact_status_counts=status_counts,
                candidate_sequence_edges=len(edges), audited_adjacent_pairs=len(edge_audit),
                longest_candidate_sequence=max((len(s['ordered_z_ids']) for s in sequences), default=0),
                status='whole-view research candidates; anatomy unverified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=.25)
    parser.add_argument('--region-threshold', type=float, default=.5)
    parser.add_argument('--min-region-area-grid', type=int, default=64)
    parser.add_argument('--device', choices=['cpu'], default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output directory required')
    if not 0 < args.scale <= 1 or args.min_region_area_grid < 1:
        parser.error('Invalid scale or component area')
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = RegionUNet(); model.load_state_dict(state['model']); model.eval()
    model.to(torch.device(args.device))
    cases = sorted(p for p in args.inputs.iterdir() if p.is_dir() and
                   (p/'image.jpg').is_file() and (p/'prediction.png').is_file())
    if not cases:
        parser.error('No paired image.jpg/prediction.png cases found')
    args.output.mkdir(parents=True)
    summaries = []
    for case in cases:
        summary = run_case(case, model, args.output, args.scale,
                           args.region_threshold, args.min_region_area_grid)
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    manifest = dict(method='weak public-output myofibril region support + multiscale structure tensor + local Z contacts + within-track ordering',
                    provenance='CellSMB published segmentation outputs distilled into a small pilot; not manual GT',
                    status='research_only_not_anatomically_validated',
                    thresholds=dict(scale=args.scale, region_probability=args.region_threshold,
                                    min_region_area_grid_px=args.min_region_area_grid,
                                    contact_confidence=.58, max_z_probe_grid_px=8),
                    checkpoint_sha256=sha256(args.checkpoint), cases=summaries,
                    limitations=['The region model was trained on one public SBF-SEM volume and only qualitatively transferred to TEM',
                                 'Texture orientation coherence is not a myofibril identity or calibrated confidence',
                                 'Connected semantic support is split at skeleton junctions but can still merge adjacent bundles',
                                 'Z masks are existing predicted masks and are not exhaustive; missing Z may create skipped intervals',
                                 'All output edges are unverified review candidates; no link is called anatomically confirmed',
                                 'No physical length is reported without accepted per-image scale calibration'])
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(cases=len(summaries), output=str(args.output)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
