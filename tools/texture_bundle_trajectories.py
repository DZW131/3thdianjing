"""Conservative whole-view texture-field trajectories (research candidates)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _sample(array: np.ndarray, point: np.ndarray):
    r, c = map(float, point)
    h, w = array.shape[:2]
    if r < 0 or c < 0 or r >= h-1 or c >= w-1:
        return None
    r0, c0 = int(r), int(c)
    dr, dc = r-r0, c-c0
    return ((1-dr)*(1-dc)*array[r0, c0] + dr*(1-dc)*array[r0+1, c0]
            + (1-dr)*dc*array[r0, c0+1] + dr*dc*array[r0+1, c0+1])


def consensus_tangent(fields):
    """Fuse unoriented tangents using doubled-angle statistics."""
    coherences = np.stack([np.asarray(item[0], np.float32) for item in fields])
    tangents = np.stack([np.asarray(item[1], np.float32) for item in fields])
    angles = np.arctan2(tangents[..., 0], tangents[..., 1])
    weights = np.clip(coherences, 0, 1)
    x = np.sum(weights*np.cos(2*angles), axis=0)
    y = np.sum(weights*np.sin(2*angles), axis=0)
    total = np.sum(weights, axis=0)+1e-8
    angle = .5*np.arctan2(y, x)
    tangent = np.stack([np.sin(angle), np.cos(angle)], axis=-1).astype(np.float32)
    coherence = np.mean(weights, axis=0)
    agreement = np.clip(np.hypot(x, y)/total, 0, 1)
    quality = (coherence*agreement).astype(np.float32)
    return tangent, quality, agreement.astype(np.float32)


def _direction(tangent_field, quality_field, point, previous, threshold):
    tangent = _sample(tangent_field, point)
    quality = _sample(quality_field, point)
    if tangent is None or quality is None or float(quality) < threshold:
        return None, 0.0
    tangent = np.asarray(tangent, np.float64)
    tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
    if previous is not None and tangent @ previous < 0:
        tangent = -tangent
    return tangent, float(quality)


def _trace_one(seed, sign, tangent_field, quality_field, step, threshold,
               max_turn_degrees, max_steps):
    point = np.asarray(seed, np.float64)
    tangent, quality = _direction(tangent_field, quality_field, point, None, threshold)
    if tangent is None:
        return np.empty((0, 2), np.float32), []
    tangent *= sign
    points = [point.copy()]
    scores = [quality]
    max_turn_cos = np.cos(np.deg2rad(max_turn_degrees))
    for _ in range(max_steps):
        half = point + tangent*(step*.5)
        next_tangent, next_quality = _direction(tangent_field, quality_field, half, tangent, threshold)
        if next_tangent is None or next_tangent @ tangent < max_turn_cos:
            break
        proposal = point + next_tangent*step
        endpoint_tangent, endpoint_quality = _direction(
            tangent_field, quality_field, proposal, next_tangent, threshold)
        if endpoint_tangent is None or endpoint_tangent @ next_tangent < max_turn_cos:
            break
        points.append(proposal.copy())
        scores.append((next_quality+endpoint_quality)*.5)
        point, tangent = proposal, endpoint_tangent
    return np.asarray(points, np.float32), scores


def trace_texture_tracks(fields, *, seed_spacing=12, step=2.0, quality_threshold=.28,
                         min_length=48.0, max_turn_degrees=25.0,
                         duplicate_distance=4.0, max_steps=800):
    """Trace both directions from a deterministic seed grid, abstaining at weak field.

    Tracks are orientation hypotheses, not myofibril instance segmentations.
    A seed is retained only if the bidirectional path is long enough. Nearby
    duplicate traces are removed without joining separate trajectories.
    """
    tangent, quality, agreement = consensus_tangent(fields)
    h, w = quality.shape
    tracks = []
    tree_points = []
    track_id = 1
    margin = max(2, int(seed_spacing//2))
    for r in range(margin, h-margin, seed_spacing):
        for c in range(margin, w-margin, seed_spacing):
            if float(quality[r, c]) < quality_threshold:
                continue
            backward, qb = _trace_one((r, c), -1, tangent, quality, step,
                                      quality_threshold, max_turn_degrees, max_steps)
            forward, qf = _trace_one((r, c), 1, tangent, quality, step,
                                     quality_threshold, max_turn_degrees, max_steps)
            points = np.concatenate([backward[::-1], forward[1:]], axis=0)
            length = float(step*max(0, len(points)-1))
            if length < min_length or len(points) < 3:
                continue
            if tree_points:
                existing = cKDTree(np.concatenate(tree_points, axis=0))
                distance, _ = existing.query(points[::max(1, len(points)//40)])
                if float(np.mean(distance <= duplicate_distance)) > .30:
                    continue
            local_quality = np.asarray(qb[::-1]+qf[1:], np.float32)
            delta = np.diff(points, axis=0)
            lengths = np.linalg.norm(delta, axis=1)
            arclength = np.r_[0., np.cumsum(lengths)].astype(np.float32)
            tangents = np.zeros_like(points)
            tangents[0] = points[1]-points[0]
            tangents[-1] = points[-1]-points[-2]
            if len(points) > 2:
                tangents[1:-1] = points[2:]-points[:-2]
            tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)
            tracks.append(dict(track_id=track_id, points_rc=points, arclength=arclength,
                               tangents=tangents,
                               path_length_grid_px=length,
                               mean_field_quality=float(np.mean(local_quality)),
                               min_field_quality=float(np.min(local_quality)),
                               mean_multiscale_agreement=float(np.mean(
                                   [_sample(agreement, p) for p in points[::max(1, len(points)//40)]]))))
            tree_points.append(points[::max(1, len(points)//80)])
            track_id += 1
    return tangent, quality, agreement, tracks


def localize_z_contacts(z_mask, tracks, quality_field, *, scale=.25,
                        max_distance=4.0, tie_margin=1.0,
                        quality_threshold=.28, min_component_length=8.0):
    """Split each predicted Z component into local crossings with texture tracks."""
    z_native = np.asarray(z_mask, dtype=bool)
    h, w = quality_field.shape
    z_grid = np.asarray(ImageNearest(z_native, (w, h)), dtype=bool)
    z_labels, n_z = ndi.label(z_grid, structure=np.ones((3, 3), np.uint8))
    trees = {int(t['track_id']): cKDTree(t['points_rc']) for t in tracks}
    track_by_id = {int(t['track_id']): t for t in tracks}
    components = ndi.find_objects(z_labels)
    contacts = []
    for parent_z, bbox in enumerate(components, 1):
        if bbox is None:
            continue
        coords = np.argwhere(z_labels[bbox] == parent_z).astype(np.float64)
        coords += np.array([bbox[0].start, bbox[1].start])
        if len(coords) < 4:
            continue
        center = coords.mean(axis=0)
        _, singular, vectors = np.linalg.svd(coords-center, full_matrices=False)
        axis = vectors[0]
        projection = (coords-center) @ axis
        lo, hi = float(projection.min()), float(projection.max())
        if hi-lo < min_component_length:
            continue
        sample_count = max(3, int(np.ceil((hi-lo)*2)+1))
        samples = center + np.linspace(lo, hi, sample_count)[:, None]*axis
        z_tangent = axis/max(float(np.linalg.norm(axis)), 1e-8)
        records = []
        for sample_index, point in enumerate(samples):
            candidates = []
            for track in tracks:
                distance, index = trees[int(track['track_id'])].query(point)
                tangent_dot = abs(float(z_tangent @ track['tangents'][int(index)]))
                candidates.append((float(distance), tangent_dot, int(track['track_id']),
                                   int(index), float(quality_field[tuple(np.clip(
                                       np.rint(point).astype(int), [0, 0], [h-1, w-1]))])))
            if candidates:
                candidates.sort(key=lambda row: (row[0], row[2]))
                best = candidates[0]
                tied = len(candidates) > 1 and candidates[1][0]-best[0] < tie_margin
                if best[0] <= max_distance:
                    records.append(dict(index=sample_index, point=point, distance=best[0],
                                        z_track_dot=best[1], track_id=best[2],
                                        track_index=best[3], local_quality=best[4], tied=tied))
                else:
                    records.append(dict(index=sample_index, point=point, distance=best[0],
                                        z_track_dot=best[1], track_id=None,
                                        track_index=None, local_quality=best[4], tied=False))
            else:
                records.append(dict(index=sample_index, point=point, distance=np.inf,
                                    z_track_dot=1., track_id=None, track_index=None,
                                    local_quality=0., tied=False))
        groups, current = [], []
        for row in records:
            if (current and (row['track_id'] != current[-1]['track_id'] or
                             row['index']-current[-1]['index'] > 2)):
                groups.append(current); current = []
            if row['track_id'] is not None:
                current.append(row)
        if current:
            groups.append(current)
        for group_index, group in enumerate(groups):
            if len(group) < 2:
                continue
            track_id = int(group[0]['track_id'])
            track = track_by_id[track_id]
            contact = np.mean([r['point'] for r in group], axis=0)
            best_index = int(np.median([r['track_index'] for r in group]))
            mean_quality = float(np.mean([r['local_quality'] for r in group]))
            mean_distance = float(np.mean([r['distance'] for r in group]))
            mean_dot = float(np.mean([r['z_track_dot'] for r in group]))
            is_tied = any(r['tied'] for r in group)
            if is_tied:
                status, reason = 'abstain_ambiguous_tracks', 'nearest_tracks_too_close'
            elif mean_dot > .65:
                status, reason = 'abstain_tangential_contact', 'Z_parallel_to_track'
            elif mean_distance > max_distance:
                status, reason = 'abstain_off_track', 'contact_too_far_from_track'
            elif mean_quality < quality_threshold:
                status, reason = 'abstain_low_field_quality', 'texture_consensus_below_threshold'
            else:
                status, reason = 'contact_candidate', 'track_contact_requires_review'
            contacts.append(dict(parent_z=int(parent_z), segment_index=int(group_index),
                                 track_id=track_id, contact_row_grid=float(contact[0]),
                                 contact_col_grid=float(contact[1]),
                                 contact_row_native=float(contact[0]/scale),
                                 contact_col_native=float(contact[1]/scale),
                                 arclength_grid_px=float(track['arclength'][best_index]),
                                 track_length_grid_px=float(track['path_length_grid_px']),
                                 local_quality=mean_quality,
                                 track_mean_quality=float(track['mean_field_quality']),
                                 track_distance_grid_px=mean_distance,
                                 z_track_tangent_dot=mean_dot,
                                 z_component_elongation=float(singular[0]/max(singular[-1], 1e-8)),
                                 status=status, reason=reason))
    return z_labels, contacts


def ImageNearest(mask, size):
    """Nearest-neighbor resize without introducing a runtime image dependency."""
    h, w = mask.shape
    rows = np.minimum((np.arange(size[1])*(h/size[1])).astype(int), h-1)
    cols = np.minimum((np.arange(size[0])*(w/size[0])).astype(int), w-1)
    return mask[rows[:, None], cols[None, :]]


def order_contacts(contacts, confidence_threshold=None, duplicate_distance=3.0):
    """Order contacts per track; ambiguity/low quality blocks neighboring links."""
    grouped = {}
    for row in contacts:
        grouped.setdefault(int(row['track_id']), []).append(row)
    sequences, edges, audit = [], [], []
    for track_id, rows in sorted(grouped.items()):
        ordered = []
        for parent in sorted({int(r['parent_z']) for r in rows}):
            same = [r for r in rows if int(r['parent_z']) == parent]
            positions = [float(r['arclength_grid_px']) for r in same]
            if max(positions)-min(positions) <= duplicate_distance:
                representative = max(same, key=lambda r: float(r['local_quality']))
                ordered.append(representative)
                for row in same:
                    if row is not representative:
                        row['status'] = 'collapsed_same_boundary_contact'
                        row['reason'] = 'same_Z_same_track_contact'
            else:
                representative = dict(max(same, key=lambda r: float(r['local_quality'])))
                representative['arclength_grid_px'] = float(np.mean(positions))
                representative['status'] = 'abstain_duplicate_parent_z'
                representative['reason'] = 'separated_contacts_from_same_Z_on_track'
                ordered.append(representative)
                for row in same:
                    row['status'] = 'abstain_duplicate_parent_z'
                    row['reason'] = 'separated_contacts_from_same_Z_on_track'
        ordered.sort(key=lambda r: (float(r['arclength_grid_px']), int(r['parent_z'])))
        for a, b in zip(ordered[:-1], ordered[1:]):
            accepted = (a['status'] == 'contact_candidate' and b['status'] == 'contact_candidate'
                        and int(a['parent_z']) != int(b['parent_z']))
            row = dict(track_id=track_id, z1=int(a['parent_z']), z2=int(b['parent_z']),
                       contact1_row_grid=float(a['contact_row_grid']),
                       contact1_col_grid=float(a['contact_col_grid']),
                       contact2_row_grid=float(b['contact_row_grid']),
                       contact2_col_grid=float(b['contact_col_grid']),
                       spacing_grid_px=float(b['arclength_grid_px']-a['arclength_grid_px']),
                       local_quality=min(float(a['local_quality']), float(b['local_quality'])),
                       status='candidate_requires_anatomical_review' if accepted else 'abstained',
                       reason='consecutive_on_texture_track_unverified' if accepted
                       else 'low_confidence_or_ambiguous_contact')
            audit.append(row)
            if accepted:
                edges.append(row)
        if ordered:
            sequences.append(dict(track_id=track_id,
                                  ordered_z_ids=[int(r['parent_z']) for r in ordered],
                                  contact_status=[r['status'] for r in ordered],
                                  status='unverified_texture_track_sequence'))
    return sequences, edges, audit
