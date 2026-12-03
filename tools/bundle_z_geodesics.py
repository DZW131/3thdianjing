"""Recover local sequences inside imperfect region skeletons, not whole-region approval."""
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from optimize_sarcgraph_connections import intersection


def path_crosses_z(path, segment):
    """Include path vertices: a Z crossing can land exactly on a skeleton pixel."""
    path = np.asarray(path, dtype=float)
    c, d = np.asarray(segment, dtype=float)
    r, q, s = np.diff(path, axis=0), c-path[:-1], d-c
    cross = lambda a, b: a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    denominator = cross(r, s)
    valid = abs(denominator) >= 1e-8
    t = np.divide(cross(q, s), denominator, out=np.full(len(r), np.inf), where=valid)
    u = np.divide(cross(q, r), denominator, out=np.full(len(r), np.inf), where=valid)
    return bool(np.any(valid & (t >= -1e-6) & (t <= 1+1e-6) & (u > 1e-6) & (u < 1-1e-6)))


def boundary_contacts(boundaries, components, scale):
    """Build path/Z contact nodes while keeping complete boundary spans separately."""
    contacts = []
    for owner in sorted({b['region_id'] for b in boundaries}):
        pixels = np.argwhere(skeletonize(components == owner))
        if not len(pixels):
            continue
        for boundary in [b for b in boundaries if b['region_id'] == owner]:
            a, b = np.array(boundary['p1_rc'])*scale, np.array(boundary['p2_rc'])*scale
            delta = b-a; length = np.linalg.norm(delta)
            if length < 1:
                continue
            tangent = delta/length
            along = (pixels-a)@tangent
            projections = a+along[:, None]*tangent
            distances = np.linalg.norm(pixels-projections, axis=1)
            indices = np.flatnonzero((along >= 0) & (along <= length) & (distances <= 2.5))
            if not len(indices):
                continue
            # Separate distinct skeleton crossings; split very long tangential contacts into bins.
            graph = nx.Graph(); graph.add_nodes_from(range(len(indices)))
            graph.add_edges_from(cKDTree(pixels[indices]).query_pairs(np.sqrt(2)+1e-6))
            clusters = sorted(nx.connected_components(graph), key=lambda c: min(c))
            candidates = []
            for cluster in clusters:
                members = indices[sorted(cluster)]
                bins = np.floor((along[members]-along[members].min())/8).astype(int)
                for bin_id in sorted(set(bins)):
                    group = members[bins == bin_id]
                    index = min(group, key=lambda i: (distances[i], int(i)))
                    point = projections[index]/scale
                    v = tangent/scale*min(2., length/4)
                    candidates.append((float(distances[index]), float(along[index]), point, v, index))
            chosen = []
            tree = cKDTree(pixels)
            for distance, position, point, v, index in sorted(candidates, key=lambda c: (c[0], c[1])):
                    if any(abs(position-other) < 8 for other in chosen):
                        continue
                    neighborhood = pixels[tree.query_ball_point(pixels[index], 4.)]
                    if len(neighborhood) >= 3:
                        _, _, vectors = np.linalg.svd(neighborhood-neighborhood.mean(0), full_matrices=False)
                        # Reject a nearby spur that runs along Z rather than across it.
                        if abs(vectors[0]@tangent) > .87:
                            continue
                    chosen.append(position)
                    row = dict(boundary)
                    row.update(fragment_id=len(contacts), source_boundary_id=boundary['fragment_id'],
                               row=float(point[0]), col=float(point[1]),
                               p1_rc=(point-v).tolist(), p2_rc=(point+v).tolist(),
                               skeleton_contact_rc_native=(pixels[index]/scale).tolist(),
                               contact_distance_px=float(distances[index]/scale),
                               node_type='local_path_Z_contact_not_Z_midpoint')
                    contacts.append(row)
    return contacts


def local_geodesic_order(fragments, mask, scale, all_segments):
    pixels = np.argwhere(skeletonize(mask))
    if len(pixels) < 2 or len(fragments) < 2:
        return [], [], []
    graph = nx.Graph()
    graph.add_nodes_from(range(len(pixels)))
    for i, j in cKDTree(pixels).query_pairs(np.sqrt(2)+1e-6):
        graph.add_edge(i, j, weight=float(np.linalg.norm(pixels[i]-pixels[j])))
    tree = cKDTree(pixels)
    anchors = {}
    for f in fragments:
        distance, index = tree.query(np.array([f['row'], f['col']])*scale)
        if distance <= 8:
            anchors[f['fragment_id']] = int(index)
    audits = []
    by_id = {f['fragment_id']: f for f in fragments}
    for position, a in enumerate(fragments):
        if a['fragment_id'] not in anchors:
            continue
        distances, routes = nx.single_source_dijkstra(graph, anchors[a['fragment_id']], cutoff=400*scale*1.7)
        for b in fragments[position+1:]:
            record = dict(region_id=a['region_id'], fragment1=a['fragment_id'], fragment2=b['fragment_id'],
                          z1=a['parent_z'], z2=b['parent_z'], selected=False, reason='')
            center_a = np.array([a['row'], a['col']]); center_b = np.array([b['row'], b['col']])
            delta = center_b-center_a; length = float(np.linalg.norm(delta))
            va = np.array(a['p2_rc'])-a['p1_rc']; vb = np.array(b['p2_rc'])-b['p1_rc']
            va /= max(np.linalg.norm(va), 1e-9); vb /= max(np.linalg.norm(vb), 1e-9)
            deviations = [np.degrees(np.arcsin(np.clip(abs(v@delta)/max(length, 1e-9), 0, 1))) for v in [va, vb]]
            parallel = np.degrees(np.arccos(np.clip(abs(va@vb), 0, 1)))
            target = anchors.get(b['fragment_id'])
            reason = ('same_parent_z' if a['parent_z'] == b['parent_z'] else
                      'length_range' if not 20 <= length <= 400 else
                      'local_direction_conflict' if max(deviations) > 35 or parallel > 30 else
                      'off_or_disconnected_skeleton' if target not in routes else '')
            path = None
            if not reason:
                path = pixels[routes[target]]/scale
                path_length = distances[target]/scale
                if len(path) < 2 or path_length < .4*length or path_length > 1.7*length:
                    reason = 'skeleton_detour_or_collapsed_projection'
                else:
                    full = np.vstack([center_a, path, center_b])
                    for z, segment in enumerate(all_segments):
                        if z in [a['parent_z'], b['parent_z']]:
                            continue
                        if path_crosses_z(full, segment):
                            reason = 'intervening_z'; break
                record.update(backbone_length_px=float(path_length), backbone_rc_native=path.tolist())
            record.update(reason=reason, eligible=not reason, length_px=length,
                          normal_deviation_deg=float(max(deviations)), parallel_deg=float(parallel),
                          side1=1 if np.array([-va[1], va[0]])@delta > 0 else -1,
                          side2=1 if np.array([-vb[1], vb[0]])@(-delta) > 0 else -1)
            if not reason:
                record['cost'] = length/400+max(deviations)/35*.3+(record['backbone_length_px']/length-1)*.2
            audits.append(record)
    slots = {}
    for i, r in enumerate(audits):
        if r['eligible']:
            for f, side in [(r['fragment1'], r['side1']), (r['fragment2'], r['side2'])]:
                slots.setdefault((f, side), []).append((r['cost'], i))
    best, ambiguous = {}, set()
    for slot, choices in slots.items():
        choices.sort(); best[slot] = choices[0][1]
        if len(choices) > 1 and choices[1][0]-choices[0][0] < .05:
            ambiguous.add(slot)
    selected = []
    for index, r in sorted(enumerate(audits), key=lambda x: (x[1].get('cost', 1e9), x[0])):
        if not r['eligible']:
            continue
        endpoints = [(r['fragment1'], r['side1']), (r['fragment2'], r['side2'])]
        if any(s in ambiguous for s in endpoints):
            r['reason'] = 'ambiguous_same_side'; continue
        if not all(best[s] == index for s in endpoints):
            r['reason'] = 'not_mutual_best'; continue
        a, b = [np.array([by_id[f]['row'], by_id[f]['col']]) for f in [r['fragment1'], r['fragment2']]]
        crossing = False
        for other in selected:
            if len({r['fragment1'], r['fragment2'], other['fragment1'], other['fragment2']}) < 4:
                continue
            c, d = [np.array([by_id[f]['row'], by_id[f]['col']]) for f in [other['fragment1'], other['fragment2']]]
            if intersection(a, b, c, d) is not None:
                crossing = True; break
        if crossing:
            r['reason'] = 'crossing_local_link'; continue
        r.update(selected=True, reason='selected_local_sequence', status='within_component_candidate_not_verified_sarcomere')
        selected.append(r)
    paths = [np.array(r['backbone_rc_native'])*scale for r in selected]
    return selected, audits, paths
