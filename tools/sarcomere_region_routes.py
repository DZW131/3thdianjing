"""Generate adjacent-Z candidates through region interiors, not medial spurs.

Uses scikit-image's established minimum-cost path solver. Ownership and missing
Z identities are not inferred here. All thresholds are development pixel rules.
"""
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi
from skimage.graph import route_through_array

from bundle_z_geodesics import path_crosses_z


def path_owner_support(path, components, scale, owner):
    """Sample the complete polyline, including attachments, at <=1/4 grid px."""
    path = np.asarray(path, float)
    samples = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(b-a)*scale*4))+1)
        samples.append(np.linspace(a, b, n))
    if not samples:
        return 0.
    grid = np.rint(np.vstack(samples)*scale).astype(int)
    valid = np.all((grid >= 0) & (grid < np.asarray(components.shape)), axis=1)
    supported = np.zeros(len(grid), bool)
    supported[valid] = components[tuple(grid[valid].T)] == owner
    return float(supported.mean())


def route_pair(a, b, components, scale, all_segments, padding=12):
    ca = np.array([a['row'], a['col']], float)
    cb = np.array([b['row'], b['col']], float)
    owner = a['region_id']
    record = dict(fragment1=a['fragment_id'], fragment2=b['fragment_id'],
        z1=a['parent_z'], z2=b['parent_z'], region_id=owner,
        eligible=False, selected=False, reason='', path_source='dense_same_region_MCP')
    if owner != b['region_id']:
        record['reason'] = 'cross_region'
        return record
    if a['parent_z'] == b['parent_z']:
        record['reason'] = 'same_parent_z'
        return record
    delta = cb-ca
    length = float(np.linalg.norm(delta))
    if not 20 <= length <= 400:
        record['reason'] = 'length_range'
        return record
    tangents = [np.asarray(f['p2_rc'], float)-np.asarray(f['p1_rc'], float) for f in [a, b]]
    if min(map(np.linalg.norm, tangents)) < 1e-9:
        record['reason'] = 'degenerate_tangent'
        return record
    va, vb = [v/np.linalg.norm(v) for v in tangents]
    deviation = max(np.degrees(np.arcsin(np.clip(abs(v@delta)/length, 0, 1))) for v in [va, vb])
    parallel = np.degrees(np.arccos(np.clip(abs(va@vb), 0, 1)))
    if deviation > 35 or parallel > 30:
        record['reason'] = 'local_direction_conflict'
        return record
    native = np.array([ca, cb])
    q = native*scale
    lo = np.maximum(0, np.floor(q.min(0)).astype(int)-padding)
    hi = np.minimum(components.shape, np.ceil(q.max(0)).astype(int)+padding+1)
    mask = components[lo[0]:hi[0], lo[1]:hi[1]] == owner
    points = np.argwhere(mask)
    if not len(points):
        record['reason'] = 'empty_owner'
        return record
    anchors = []
    for point in q-lo:
        distances = np.linalg.norm(points-point, axis=1)
        index = int(np.argmin(distances))
        if distances[index] > 3:
            record['reason'] = 'off_owner_contact'
            return record
        anchors.append(tuple(points[index]))
    if anchors[0] == anchors[1]:
        record['reason'] = 'collapsed_projection'
        return record
    rr, cc = np.indices(mask.shape)
    coords = np.stack([rr, cc], axis=-1).astype(float)
    axis = q[1]-q[0]
    direction = axis/np.linalg.norm(axis)
    offset = coords-(q[0]-lo)
    distance_to_chord = np.abs(offset[..., 0]*direction[1]-offset[..., 1]*direction[0])
    interior = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    costs = 1+.035*distance_to_chord+.4/(1+interior)
    costs[~mask] = np.inf
    try:
        path, _ = route_through_array(costs, anchors[0], anchors[1], fully_connected=True, geometric=True)
    except ValueError:
        record['reason'] = 'no_same_owner_route'
        return record
    path = (np.asarray(path)+lo)/scale
    normalized = 0
    for index, contact in [(0, ca), (-1, cb)]:
        # Replace only an exact nearest-grid rounding attachment, not a distant
        # owner snap. Otherwise adjacent paths share an artificial subpixel stub.
        if np.allclose(path[index]*scale, np.rint(contact*scale), atol=1e-8):
            if np.linalg.norm(path[index]-contact) <= np.sqrt(.5)/scale+1e-8:
                path[index] = contact
                normalized += 1
    full = np.vstack([ca, path, cb])
    support = path_owner_support(full, components, scale, owner)
    record['full_path_owner_support'] = support
    if support < 1.:
        record['reason'] = 'off_owner_attachment_or_route'
        return record
    path_length = float(np.linalg.norm(np.diff(full, axis=0), axis=1).sum())
    if path_length > 1.7*length:
        record['reason'] = 'route_detour'
        return record
    for z, segment in enumerate(all_segments):
        if z not in [a['parent_z'], b['parent_z']] and path_crosses_z(full, segment):
            record['reason'] = 'intervening_z'
            return record
    # The geodesic remains in the same predicted owner. This does not prove that
    # owner corresponds to a single anatomical myofibril.
    record.update(eligible=True, reason='eligible_dense_region_candidate',
        length_px=length, backbone_length_px=path_length, backbone_rc_native=path.tolist(),
        normal_deviation_deg=float(deviation), parallel_deg=float(parallel),
        side1=1 if np.array([-va[1], va[0]])@delta > 0 else -1,
        side2=1 if np.array([-vb[1], vb[0]])@(-delta) > 0 else -1,
        cost=float(length/400+deviation/35*.3+(path_length/length-1)*.2),
        nearest_grid_attachments_normalized=normalized,
        status='candidate_NOT_verified_anatomical_sarcomere')
    return record


def region_candidates(graph_data, components, all_segments, scale=.25):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Positive finite scale required')
    audit = []
    for owner in sorted({f['region_id'] for f in graph_data['fragments']}):
        members = [f for f in graph_data['fragments'] if f['region_id'] == owner]
        for a, b in combinations(members, 2):
            audit.append(route_pair(a, b, components, scale, all_segments))
    return [row for row in audit if row['eligible']], audit
