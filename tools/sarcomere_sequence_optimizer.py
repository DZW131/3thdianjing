"""Independent, bounded research-only contact-sequence selection.

No candidate generation, Z completion, ownership repair, or calibration occurs.
Pass eligible *unselected* pair records explicitly to recover alternatives; with
candidate_edges=None only graph_data['edges'] is reconsidered. IDs reference
fragments, not boundary_fragments. Coordinates and spacing remain native pixels.

Binary MILP maximizes 1/(1+cost) evidence rewards with adjacent-edge direction
and relative-spacing penalties. These dimensionless heuristics are not learned
probabilities or calibrated biological thresholds. Lazy path/cycle cuts enforce
simple paths with unique parent Zs. Exclusion re-solves identify near-equivalent
solutions and retain only certified stable edges (no cardinality tie breaker).
All limits fail closed; a time-limited incumbent is never called optimal.
"""

from copy import deepcopy
from itertools import combinations
from time import monotonic

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


MAX_CANDIDATES = 128
MAX_PATH_POINTS = 512
MAX_SEGMENT_COMPARISONS = 2_000_000
MAX_SOLVES = 80
MAX_CUT_ROUNDS = 24
TIME_LIMIT_SECONDS = 10.0
AMBIGUITY_TOLERANCE = 0.02
STATUS = 'research_candidate_not_clinically_reliable'


def _point(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError('invalid point')
    return point


def _side(fragment, delta, supplied):
    tangent = _point(fragment['p2_rc']) - _point(fragment['p1_rc'])
    length = np.linalg.norm(tangent)
    if length <= 1e-9:
        raise ValueError('degenerate Z tangent')
    normal = np.array([-tangent[1], tangent[0]]) / length
    projection = float(normal @ delta)
    if abs(projection) <= 1e-9 * max(1., np.linalg.norm(delta)):
        raise ValueError('undefined normal side')
    raw_side = 1 if projection > 0 else -1
    # Audit signs use the original endpoint orientation. Reject stale signs;
    # canonicalize afterwards so endpoint reversal never changes capacity.
    if supplied is not None and (float(supplied) not in (-1., 1.) or
                                 int(float(supplied)) != raw_side):
        raise ValueError('inconsistent audit side')
    orientation = 1 if tangent[np.flatnonzero(abs(tangent) > 1e-9)[0]] > 0 else -1
    return raw_side * orientation


def _path_geometry(path):
    starts, ends = path[:-1], path[1:]
    lengths = np.linalg.norm(ends-starts, axis=1)
    valid = lengths >= 1e-9
    starts, ends, lengths = starts[valid], ends[valid], lengths[valid]
    if not len(lengths):
        empty = np.empty((0, 2))
        return dict(starts=starts, ends=ends, low=empty, high=empty,
                    bounds=(path.min(axis=0), path.max(axis=0)))
    # Conservative padding retains the narrow phase's endpoint-parameter and
    # collinearity tolerances, including short, nondegenerate segments.
    padding = (1e-7 + 1e-9*(lengths + 1/lengths))[:, None]
    low, high = np.minimum(starts, ends)-padding, np.maximum(starts, ends)+padding
    return dict(starts=starts, ends=ends, low=low, high=high,
                bounds=(low.min(axis=0), high.max(axis=0)))


def _disjoint(bounds_a, bounds_b):
    return bool(np.any(bounds_a[1] < bounds_b[0]) or np.any(bounds_b[1] < bounds_a[0]))


class _GeometryBudgetExceeded(Exception):
    pass


def _crossing_details(ga, gb, shared_point=None, stats=None):
    """Exact closed intersections after segment AABB filtering; report overlaps.

    A shared contact exempts only that point, not a common skeleton run. Budget
    units are narrow-phase segment pairs, not Cartesian bounding-box tests.
    """
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    possible = (np.all(ga['high'][:, None, :] >= gb['low'][None, :, :], axis=2) &
                np.all(gb['high'][None, :, :] >= ga['low'][:, None, :], axis=2))
    ia, ib = np.nonzero(possible)
    if stats is not None:
        stats['segment_aabb_tests'] += int(possible.size)
        stats['exact_segment_comparisons'] += len(ia)
        if stats['exact_segment_comparisons'] > MAX_SEGMENT_COMPARISONS:
            raise _GeometryBudgetExceeded
    if not len(ia):
        return False, False
    a, b, c, d = ga['starts'][ia], ga['ends'][ia], gb['starts'][ib], gb['ends'][ib]
    r, s, q = b-a, d-c, c-a
    den = cross(r, s)
    skew = abs(den) > 1e-9
    t = np.divide(cross(q, s), den, out=np.full(len(s), np.inf), where=skew)
    u = np.divide(cross(q, r), den, out=np.full(len(s), np.inf), where=skew)
    hits = skew & (t >= -1e-9) & (t <= 1+1e-9) & (u >= -1e-9) & (u <= 1+1e-9)
    if shared_point is not None:
        # Index first to avoid inf*0 warnings for parallel segment pairs.
        indices = np.flatnonzero(hits)
        hits[indices] &= np.linalg.norm(a[indices]+t[indices, None]*r[indices]-shared_point, axis=1) > 1e-7
    parallel = ~skew & (abs(cross(q, r)) < 1e-9)
    rr = np.einsum('ij,ij->i', r, r)
    p = np.einsum('ij,ij->i', q, r)/rr
    v = np.einsum('ij,ij->i', d-a, r)/rr
    lo, hi = np.maximum(0., np.minimum(p, v)), np.minimum(1., np.maximum(p, v))
    touching = parallel & (lo <= hi+1e-9)
    overlap = touching & (hi-lo > 1e-9)
    if shared_point is not None:
        touching &= overlap | (np.linalg.norm(a+lo[:, None]*r-shared_point, axis=1) > 1e-7)
    return bool(np.any(hits | touching)), bool(np.any(overlap))


def _crossing(path_a, path_b, shared_point=None):
    """Closed segment intersections, including overlap and vertex crossings."""
    ga, gb = _path_geometry(path_a), _path_geometry(path_b)
    if _disjoint(ga['bounds'], gb['bounds']):
        return False
    return _crossing_details(ga, gb, shared_point)[0]


def _violations(chosen, candidates, fragments):
    graph = nx.Graph()
    for i in sorted(chosen):
        a, b = candidates[i]['ends']
        graph.add_edge(a, b, candidate=i)
    cuts = []
    for cycle in nx.cycle_basis(graph):
        cuts.append([graph[a][b]['candidate'] for a, b in
                     zip(cycle, cycle[1:] + cycle[:1])])
    for component in nx.connected_components(graph):
        owners = {}
        for node in sorted(component, key=repr):
            owners.setdefault(fragments[node]['parent_z'], []).append(node)
        for nodes in owners.values():
            for a, b in combinations(nodes, 2):
                path = nx.shortest_path(graph, a, b)
                cuts.append([graph[u][v]['candidate'] for u, v in zip(path, path[1:])])
    return cuts


def optimize_sequences(graph_data, candidate_edges=None):
    """Return {edges, sequences, audit, diagnostics} without mutating inputs.

    Each audit row has candidate_index (input order), selected, and reason.
    Optional edge cost must be finite and nonnegative; absent cost is explicitly
    treated as equal evidence, never inferred calibration. CSV boolean strings
    are supported. Rejected input rows remain inspectable in audit. Duplicate
    endpoint pairs are rejected after the first, not rewarded multiple times.
    Limits are module constants, not inputs supplied in graph_data.
    """
    started = monotonic()
    diagnostics = dict(status=STATUS, solver='scipy.optimize.milp/HiGHS',
                       solver_runs=[], converged=False, cuts_added=0,
                       ambiguity_tolerance=AMBIGUITY_TOLERANCE,
                       objective_definition='sum 1/(1+cost) minus adjacent consistency penalties',
                       candidate_source='baseline_edges' if candidate_edges is None else 'explicit_candidates',
                       geometry=dict(pairs_considered=0, same_side_pairs_skipped=0,
                                     independent_region_pairs_skipped=0, polyline_aabb_pairs_pruned=0,
                                     segment_aabb_tests=0, exact_segment_comparisons=0,
                                     crossing_incompatibilities=[], shared_contact_conflict_count=0,
                                     shared_contact_overlap_count=0),
                       limits=dict(candidates=MAX_CANDIDATES, path_points=MAX_PATH_POINTS,
                                   segment_comparisons=MAX_SEGMENT_COMPARISONS,
                                   solves=MAX_SOLVES, cut_rounds=MAX_CUT_ROUNDS,
                                   seconds=TIME_LIMIT_SECONDS))
    output = dict(edges=[], sequences=[], audit=[], diagnostics=diagnostics)

    def finish(reason):
        if diagnostics['geometry']['shared_contact_conflict_count']:
            diagnostics['geometry']['warning'] = (
                'Shared-contact backbone conflicts remain hard exclusions. Shared skeleton '
                'overlap or projection connectors may suppress valid same-chain neighbors; '
                'these diagnostics do not establish biological invalidity.')
        diagnostics.update(termination=reason, elapsed_seconds=monotonic()-started,
                           selected_count=len(output['edges']))
        return output

    # Reading only a bounded prefix also handles large/generator candidate input.
    source = graph_data.get('edges', []) if candidate_edges is None else candidate_edges
    records = []
    for row in source:
        if len(records) == MAX_CANDIDATES:
            return finish('candidate_limit_abstention')
        records.append(deepcopy(row))
    fragments = {}
    for fragment in graph_data.get('fragments', []):
        fid = fragment.get('fragment_id', fragment.get('index'))
        if fid is None or fid in fragments:
            return finish('invalid_or_duplicate_fragment_id')
        fragments[fid] = fragment
    candidates, seen = [], set()
    for index, record in enumerate(records):
        audit = dict(candidate_index=index, source=record, selected=False, reason='')
        output['audit'].append(audit)
        try:
            if str(record.get('eligible', True)).strip().lower() not in ('true', '1'):
                audit['reason'] = 'upstream_ineligible'
                continue
            a, b = record['fragment1'], record['fragment2']
            fa, fb = fragments[a], fragments[b]
            if fa.get('region_id') is None or fb.get('region_id') is None:
                audit['reason'] = 'missing_region'
                continue
            if fa['region_id'] != fb['region_id']:
                audit['reason'] = 'cross_region'
                continue
            if record.get('region_id', fa['region_id']) != fa['region_id']:
                audit['reason'] = 'edge_region_mismatch'
                continue
            if fa.get('parent_z') is None or fb.get('parent_z') is None:
                audit['reason'] = 'missing_parent_z'
                continue
            if a == b or fa['parent_z'] == fb['parent_z']:
                audit['reason'] = 'same_parent_z'
                continue
            for key, actual in [('z1', fa['parent_z']), ('z2', fb['parent_z'])]:
                if key in record and record[key] != actual:
                    raise ValueError('edge parent ownership mismatch')
            ca, cb = _point([fa['row'], fa['col']]), _point([fb['row'], fb['col']])
            delta = cb-ca
            length = float(np.linalg.norm(delta))
            if length <= 1e-9:
                raise ValueError('coincident contacts')
            sides = (_side(fa, delta, record.get('side1')),
                     _side(fb, -delta, record.get('side2')))
            cost = float(record.get('cost', 0.))
            if not np.isfinite(cost) or cost < 0:
                raise ValueError('invalid cost')
            backbone = record.get('backbone_rc_native')
            if backbone is None:
                path = np.array([ca, cb])
            else:
                if len(backbone) > MAX_PATH_POINTS-2:
                    raise ValueError('path point limit')
                backbone = np.asarray(backbone, dtype=float)
                if backbone.ndim != 2 or backbone.shape[1] != 2 or not np.all(np.isfinite(backbone)):
                    raise ValueError('invalid backbone')
                # Accept either backbone traversal orientation.
                if len(backbone) and np.linalg.norm(backbone[-1]-ca) < np.linalg.norm(backbone[0]-ca):
                    backbone = backbone[::-1]
                path = np.vstack([ca, backbone, cb])
            pair = frozenset((a, b))
            if pair in seen:
                audit['reason'] = 'duplicate_pair'
                continue
            seen.add(pair)
            audit.update(reason='eligible', canonical_sides=list(sides), cost_missing='cost' not in record)
            candidates.append(dict(ends=(a, b), sides=sides, path=path, length=length,
                                   region=fa['region_id'], geometry=_path_geometry(path),
                                   reward=1/(1+cost), audit=index))
        except (KeyError, TypeError, ValueError, IndexError) as error:
            audit.update(reason='invalid_candidate', detail=str(error))
    n = len(candidates)
    diagnostics['eligible_count'] = n
    if not n:
        diagnostics['converged'] = True
        return finish('no_eligible_candidates')

    rows, penalties = [], []

    def constrain(terms, upper, lower=-np.inf):
        rows.append((terms, lower, upper))

    slots, incident = {}, {}
    for i, candidate in enumerate(candidates):
        for node, side in zip(candidate['ends'], candidate['sides']):
            slots.setdefault((node, side), []).append(i)
            incident.setdefault(node, []).append(i)
    for indices in slots.values():
        constrain({i: 1 for i in indices}, 1)
    for indices in incident.values():
        constrain({i: 1 for i in indices}, 2)
    geometry = diagnostics['geometry']
    region_bounds = {}
    for c in candidates:
        bounds = c['geometry']['bounds']
        if c['region'] not in region_bounds:
            region_bounds[c['region']] = bounds
        else:
            old = region_bounds[c['region']]
            region_bounds[c['region']] = (np.minimum(old[0], bounds[0]), np.maximum(old[1], bounds[1]))
    independent_regions = {frozenset((a, b)) for a, b in combinations(region_bounds, 2)
                           if _disjoint(region_bounds[a], region_bounds[b])}
    for i, j in combinations(range(n), 2):
        geometry['pairs_considered'] += 1
        if monotonic()-started > TIME_LIMIT_SECONDS:
            return finish('geometry_budget_abstention')
        ci, cj = candidates[i], candidates[j]
        if frozenset((ci['region'], cj['region'])) in independent_regions:
            geometry['independent_region_pairs_skipped'] += 1
            continue
        shared = set(ci['ends']) & set(cj['ends'])
        point = None
        if shared:
            node = next(iter(shared))
            if ci['sides'][ci['ends'].index(node)] == cj['sides'][cj['ends'].index(node)]:
                geometry['same_side_pairs_skipped'] += 1
                continue  # Already mutually exclusive.
            point = _point([fragments[node]['row'], fragments[node]['col']])
        if _disjoint(ci['geometry']['bounds'], cj['geometry']['bounds']):
            geometry['polyline_aabb_pairs_pruned'] += 1
            intersects, overlap = False, False
        else:
            try:
                intersects, overlap = _crossing_details(ci['geometry'], cj['geometry'], point, geometry)
            except _GeometryBudgetExceeded:
                return finish('geometry_budget_abstention')
        if monotonic()-started > TIME_LIMIT_SECONDS:
            return finish('geometry_budget_abstention')
        if intersects:
            kind = 'collinear_overlap' if overlap else 'point_intersection'
            conflict = dict(candidate_indices=[ci['audit'], cj['audit']], kind=kind,
                            shared_contact=next(iter(shared)) if shared else None)
            geometry['crossing_incompatibilities'].append(conflict)
            if shared:
                geometry['shared_contact_conflict_count'] += 1
                geometry['shared_contact_overlap_count'] += int(overlap)
            for c, other in ((ci, cj), (cj, ci)):
                output['audit'][c['audit']].setdefault('geometry_conflicts', []).append(
                    dict(candidate_index=other['audit'], kind=kind, shared_contact=bool(shared)))
            constrain({i: 1, j: 1}, 1)
            continue
        if shared:
            vectors = []
            for c in (ci, cj):
                other = next(v for v in c['ends'] if v != node)
                vectors.append(_point([fragments[other]['row'], fragments[other]['col']])-point)
            cosine = np.clip(vectors[0] @ vectors[1] / (ci['length']*cj['length']), -1., 1.)
            penalty = .35*(1+cosine)/2 + .25*abs(ci['length']-cj['length'])/max(ci['length'], cj['length'])
            if penalty > 1e-12:
                y = n + len(penalties)
                penalties.append(float(penalty))
                constrain({i: 1, j: 1, y: -1}, 1)
    objective = np.array([-c['reward'] for c in candidates] + penalties)
    dimension = len(objective)
    cut_keys = set()

    def solve(exclude=None):
        for _ in range(MAX_CUT_ROUNDS):
            remaining = TIME_LIMIT_SECONDS-(monotonic()-started)
            if remaining <= 0 or len(diagnostics['solver_runs']) >= MAX_SOLVES:
                return None, None, 'budget_exhausted'
            all_rows = rows + ([({exclude: 1}, -np.inf, 0)] if exclude is not None else [])
            rr, cc, vv = [], [], []
            for r, (terms, _, _) in enumerate(all_rows):
                for col, value in terms.items():
                    rr.append(r); cc.append(col); vv.append(value)
            matrix = coo_matrix((vv, (rr, cc)), shape=(len(all_rows), dimension)).tocsc()
            result = milp(objective, integrality=np.ones(dimension), bounds=Bounds(0, 1),
                          constraints=LinearConstraint(matrix, [r[1] for r in all_rows], [r[2] for r in all_rows]),
                          options=dict(time_limit=remaining, node_limit=10000, mip_rel_gap=0.))
            run = dict(excluded_candidate=None if exclude is None else candidates[exclude]['audit'],
                       status=int(result.status), message=str(result.message),
                       optimal=result.status == 0, objective=None if result.fun is None else float(result.fun))
            for name in ('mip_gap', 'mip_node_count', 'mip_dual_bound'):
                value = getattr(result, name, None)
                if value is not None:
                    run[name] = float(value)
            diagnostics['solver_runs'].append(run)
            if result.status != 0 or result.x is None:
                return None, None, 'solver_not_optimal'
            chosen = {i for i in range(n) if result.x[i] > .5}
            violations = _violations(chosen, candidates, fragments)
            run['sequence_constraints_valid'] = not violations
            if not violations:
                return chosen, float(result.fun), 'optimal'
            for indices in violations:
                key = tuple(sorted(indices))
                if key not in cut_keys:
                    cut_keys.add(key)
                    constrain({i: 1 for i in indices}, len(indices)-1)
                    diagnostics['cuts_added'] += 1
        return None, None, 'cut_round_limit'

    best, value, state = solve()
    if best is None:
        for c in candidates:
            output['audit'][c['audit']]['reason'] = 'solver_uncertified_abstention'
        return finish(state)
    diagnostics['certified_objective_before_abstention'] = value
    ambiguous, uncertified = set(), set()
    for i in sorted(best):
        alternative, alt_value, state = solve(exclude=i)
        if alternative is None:
            uncertified.add(i)
        elif alt_value <= value + AMBIGUITY_TOLERANCE + 1e-8:
            ambiguous.update(best ^ alternative)
    stable = best - ambiguous - uncertified
    diagnostics.update(converged=not uncertified, ambiguity_checked_count=len(best)-len(uncertified),
                       ambiguous_candidate_indices=sorted(candidates[i]['audit'] for i in ambiguous),
                       uncertified_candidate_indices=sorted(candidates[i]['audit'] for i in uncertified))
    graph = nx.Graph()
    for i, c in enumerate(candidates):
        audit = output['audit'][c['audit']]
        reason = ('ambiguous_equivalent_alternative' if i in ambiguous else
                  'ambiguity_uncertified_abstention' if i in uncertified else
                  'selected_stable_candidate' if i in stable else 'not_selected_by_optimizer')
        audit.update(selected=i in stable, reason=reason)
        if i in stable:
            edge = deepcopy(records[c['audit']])
            edge.update(selected=True, status=STATUS, optimizer_candidate_index=c['audit'])
            output['edges'].append(edge)
            graph.add_edge(*c['ends'], candidate_index=c['audit'])
    for component in sorted(nx.connected_components(graph), key=lambda ns: min(map(repr, ns))):
        start = min((v for v in component if graph.degree(v) == 1), key=repr)
        order, previous, current = [], None, start
        while current is not None:
            order.append(current)
            following = [v for v in graph[current] if v != previous]
            previous, current = current, following[0] if following else None
        lengths = [float(np.linalg.norm(_point([fragments[a]['row'], fragments[a]['col']]) -
                                        _point([fragments[b]['row'], fragments[b]['col']])))
                   for a, b in zip(order, order[1:])]
        output['sequences'].append(dict(sequence_id=len(output['sequences'])+1, fragment_ids=order,
                                        parent_z_ids=[fragments[v]['parent_z'] for v in order],
                                        region_id=fragments[start]['region_id'], spacing_native_px=lengths,
                                        status=STATUS))
    return finish('optimal_stable_subset' if not uncertified else 'partial_certification_abstention')
