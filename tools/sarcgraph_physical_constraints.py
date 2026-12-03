"""Add soft texture, boundary-crossing and local-spacing audits to SarcGraph edges."""
from __future__ import annotations

import math

import numpy as np


def _cross(a, b):
    return float(a[0]*b[1]-a[1]*b[0])


def _project(point, a, b):
    vector = b-a
    t = float(np.clip((point-a)@vector/max(float(vector@vector), 1e-9), 0, 1))
    return a+t*vector


def contact_on_z(candidate_a, candidate_b, z_a, z_b):
    """Intersect SarcGraph's candidate axis with a finite Z segment when possible."""
    d = candidate_b-candidate_a
    v = z_b-z_a
    denominator = _cross(d, v)
    if abs(denominator) > 1e-8:
        t = _cross(z_a-candidate_a, v)/denominator
        s = _cross(z_a-candidate_a, d)/denominator
        if 0 <= t <= 1 and 0 <= s <= 1:
            point = candidate_a+t*d
            return point, float(np.linalg.norm(point-_project(point, z_a, z_b))), 'intersection'
    # Fragmented Z masks may not reach the SarcGraph center axis; keep a
    # measurable nearest contact instead of silently using the whole-Z centroid.
    candidates = []
    for endpoint in (candidate_a, candidate_b):
        q = _project(endpoint, z_a, z_b)
        candidates.append((float(np.linalg.norm(endpoint-q)), q))
    distance, point = min(candidates, key=lambda row: row[0])
    return np.asarray(point), distance, 'nearest_segment_fallback'


def _sample(field, point):
    r, c = map(float, point)
    h, w = field.shape[:2]
    if r < 0 or c < 0 or r >= h-1 or c >= w-1:
        return None
    r0, c0 = int(r), int(c)
    dr, dc = r-r0, c-c0
    return ((1-dr)*(1-dc)*field[r0, c0] + dr*(1-dc)*field[r0+1, c0]
            + (1-dr)*dc*field[r0, c0+1] + dr*dc*field[r0+1, c0+1])


def _segments_intersect(a, b, c, d):
    ab, cd = b-a, d-c
    denominator = _cross(ab, cd)
    if abs(denominator) < 1e-8:
        return None
    t = _cross(c-a, cd)/denominator
    u = _cross(c-a, ab)/denominator
    if 0 <= t <= 1 and 0 <= u <= 1:
        return a+t*ab
    return None


def count_boundary_crossings(a, b, boundary_tracks, end_exclusion=5.0):
    """Count distinct weak boundary-like traces crossed by a SarcGraph edge."""
    crossed = set()
    for track in boundary_tracks:
        points = np.asarray(track['points_rc_grid'], np.float64)
        for p, q in zip(points[:-1], points[1:]):
            hit = _segments_intersect(a, b, p, q)
            if hit is not None:
                if min(float(np.linalg.norm(hit-a)), float(np.linalg.norm(hit-b))) > end_exclusion:
                    crossed.add(int(track['track_id']))
                    break
    return len(crossed), sorted(crossed)


def score_sarcgraph_edges(sarc_rows, z_rows, field_tangent, field_quality,
                          boundary_tracks=None, *, scale=.25,
                          min_quality=.28, alignment_threshold=.65,
                          period_tolerance=.30):
    """Keep SarcGraph as the candidate graph; attach independent soft constraints.

    No edge is automatically accepted. ``review_priority`` is only a sorting
    hint assembled from interpretable diagnostics, not a calibrated probability.
    """
    z_by_id = {int(float(row['particle'])): row for row in z_rows}
    work = []
    for edge in sarc_rows:
        z_ids = [int(v.strip()) for v in edge.get('zdiscs', '').split(',') if v.strip()]
        result = dict(sarc_id=int(float(edge['sarc_id'])),
                      sarcgraph_length_px=float(edge['length']), z1=z_ids[0] if z_ids else None,
                      z2=z_ids[1] if len(z_ids)>1 else None,
                      candidate_source='SarcGraph', status='candidate_requires_review')
        if len(z_ids) != 2 or any(i not in z_by_id for i in z_ids):
            result.update(status='abstained', reason='invalid_z_endpoint')
            work.append((result, None, None, None))
            continue
        za, zb = (z_by_id[i] for i in z_ids)
        # Coordinates are converted from (x=column,y=row) to grid (row,column).
        ca = np.array([float(za['y'])*scale, float(za['x'])*scale])
        cb = np.array([float(zb['y'])*scale, float(zb['x'])*scale])
        za0 = np.array([float(za['p1_y'])*scale, float(za['p1_x'])*scale])
        za1 = np.array([float(za['p2_y'])*scale, float(za['p2_x'])*scale])
        zb0 = np.array([float(zb['p1_y'])*scale, float(zb['p1_x'])*scale])
        zb1 = np.array([float(zb['p2_y'])*scale, float(zb['p2_x'])*scale])
        p1, residual1, method1 = contact_on_z(ca, cb, za0, za1)
        p2, residual2, method2 = contact_on_z(ca, cb, zb0, zb1)
        candidate_delta = cb-ca
        candidate_length = float(np.linalg.norm(candidate_delta))
        contact_spacing = float(np.linalg.norm(p2-p1))
        direction = candidate_delta/max(candidate_length, 1e-9)
        samples = np.linspace(ca, cb, max(3, int(math.ceil(candidate_length/2))+1))
        q_values, alignments = [], []
        for point in samples:
            tangent = _sample(field_tangent, point)
            quality = _sample(field_quality, point)
            if tangent is None or quality is None:
                continue
            q_values.append(float(quality))
            alignments.append(abs(float(direction@tangent/max(np.linalg.norm(tangent), 1e-9))))
        if q_values:
            q = np.asarray(q_values)
            align = np.asarray(alignments)
            valid = q >= min_quality
            supported = valid & (align >= alignment_threshold)
            support_fraction = float(np.mean(supported))
            direction_alignment = float(np.average(align, weights=q+1e-8))
            support_quality = float(np.mean(q))
        else:
            support_fraction, direction_alignment, support_quality = 0., 0., 0.
        if boundary_tracks is None:
            crossing_count, crossing_ids = None, []
        else:
            crossing_count, crossing_ids = count_boundary_crossings(ca, cb, boundary_tracks)
        za_axis = (za1-za0)/max(float(np.linalg.norm(za1-za0)), 1e-9)
        zb_axis = (zb1-zb0)/max(float(np.linalg.norm(zb1-zb0)), 1e-9)
        transverse_a, transverse_b = abs(float(za_axis@direction)), abs(float(zb_axis@direction))
        result.update(contact1_row_grid=float(p1[0]), contact1_col_grid=float(p1[1]),
                      contact2_row_grid=float(p2[0]), contact2_col_grid=float(p2[1]),
                      candidate1_row_grid=float(ca[0]), candidate1_col_grid=float(ca[1]),
                      candidate2_row_grid=float(cb[0]), candidate2_col_grid=float(cb[1]),
                      contact1_fit_residual_grid_px=residual1,
                      contact2_fit_residual_grid_px=residual2,
                      contact1_method=method1, contact2_method=method2,
                      candidate_axis_length_grid_px=candidate_length,
                      local_contact_spacing_grid_px=contact_spacing,
                      texture_direction_alignment=direction_alignment,
                      texture_support_fraction=support_fraction,
                      texture_mean_quality=support_quality,
                      z1_parallel_to_link=transverse_a, z2_parallel_to_link=transverse_b,
                      boundary_like_trace_crossings=crossing_count,
                      crossed_trace_ids=','.join(map(str, crossing_ids)),
                      period_status='pending_graph_neighbors', local_period_median_grid_px='',
                      local_period_ratio='', local_period_log_deviation='')
        if transverse_a > .65 or transverse_b > .65:
            result['geometry_flag'] = 'Z_axis_not_transverse_to_link'
        elif max(residual1, residual2) > 4:
            result['geometry_flag'] = 'SarcGraph_axis_misses_local_Z_segment'
        else:
            result['geometry_flag'] = 'Z_contact_geometry_consistent'
        result['direction_flag'] = ('supported' if support_fraction >= .55 and direction_alignment >= .75
                                    else 'weak_or_conflicting')
        result['boundary_flag'] = ('not_evaluated' if crossing_count is None else
                                   'crosses_boundary_like_trace' if crossing_count else 'no_trace_crossing_seen')
        result['review_priority'] = (0.50*direction_alignment + 0.30*support_fraction
                                     + 0.20*(1.0 if crossing_count is None else math.exp(-crossing_count)))
        work.append((result, p1, p2, candidate_length))

    # Estimate a local period only from neighboring SarcGraph edges sharing a Z
    # node. Index adjacency once; the full 652-image run contains ~32k edges.
    node_edges = {}
    for i, (row, _, _, length) in enumerate(work):
        if length is None or row['status'] == 'abstained':
            continue
        node_edges.setdefault(row['z1'], []).append(i)
        node_edges.setdefault(row['z2'], []).append(i)
    for i, (row, _, _, length) in enumerate(work):
        if length is None or row['status'] == 'abstained':
            continue
        neighbor_ids = set(node_edges.get(row['z1'], ())) | set(node_edges.get(row['z2'], ()))
        neighbor_ids.discard(i)
        neighbors = [work[j][3] for j in neighbor_ids if work[j][3] is not None]
        if len(neighbors) >= 2:
            median = float(np.median(neighbors))
            ratio = length/max(median, 1e-8)
            deviation = abs(math.log(max(ratio, 1e-8)))
            row.update(period_status='locally_consistent' if abs(ratio-1) <= period_tolerance
                       else 'local_spacing_outlier',
                       local_period_median_grid_px=median, local_period_ratio=ratio,
                       local_period_log_deviation=deviation)
            row['review_priority'] *= math.exp(-deviation)
        else:
            row['period_status'] = 'insufficient_neighbor_edges'

    return [row for row, _, _, _ in work]
