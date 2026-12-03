"""Build parameter-stability Z-disc adjacency proposals from public 3D geometry."""

from itertools import product

import numpy as np


DEFAULT_SWEEP = {
    "max_axial_um": (2.4, 2.8, 3.2, 3.6),
    "max_lateral_um": (0.3, 0.5, 0.75, 1.0),
    "max_normal_angle_deg": (10.0, 20.0, 30.0),
}


def _canonical_normals(normals):
    normals = np.asarray(normals, dtype=float)
    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("normals must have shape (N, 3)")
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(np.isfinite(normals)) or np.any(lengths <= 1e-12):
        raise ValueError("normals must be finite and non-zero")
    normals = normals / lengths[:, None]

    # PCA eigenvectors have arbitrary signs. Align them to the dominant axis
    # of the sign-invariant orientation distribution for consistent side tests.
    _, vectors = np.linalg.eigh(normals.T @ normals)
    axis = vectors[:, -1]
    signs = np.where(normals @ axis < 0.0, -1.0, 1.0)
    return normals * signs[:, None]


def _setting_edges(projection_i, projection_j, axial_i, axial_j,
                   lateral_i, lateral_j, angles, max_axial,
                   max_lateral, max_angle):
    best = {}
    axial_mean = (axial_i + axial_j) / 2.0
    axial_mismatch = np.abs(axial_i - axial_j)
    lateral_max = np.maximum(lateral_i, lateral_j)

    valid = ((axial_mean > 0.5) & (axial_mean <= max_axial) &
             (lateral_max <= max_lateral) & (angles <= max_angle) &
             (axial_mismatch <= max(0.5, max_axial * 0.25)) &
             (projection_i * projection_j < 0.0))
    # A row/side slot may keep only its lowest-cost neighbor. This is a local
    # proposal rule; consensus across the sweep below determines stability.
    lateral_norm = lateral_max / max(max_lateral, 1e-9)
    angle_norm = angles / max(max_angle, 1e-9)
    mismatch_norm = axial_mismatch / max(max_axial, 1e-9)
    distance_norm = axial_mean / max(max_axial, 1e-9)
    costs = (0.55 * lateral_norm + 0.20 * angle_norm +
             0.15 * mismatch_norm + 0.10 * distance_norm)
    for i in range(len(axial_i)):
        for side in (-1, 1):
            indices = np.flatnonzero(valid[i] & (np.sign(projection_i[i]) == side))
            if len(indices):
                order = np.lexsort((indices, costs[i, indices]))
                best[(i, side)] = int(indices[order[0]])

    return {
        tuple(sorted((i, j)))
        for (i, side), j in best.items()
        if i < j and best.get((j, -side)) == i
    }


def parameter_stability_edges(points_um, normals, sweep=None):
    """Return per-edge support over a conservative geometry-parameter sweep.

    Support is a fraction of deterministic configurations, not a probability
    that an edge is anatomically correct. The method intentionally permits
    branch degrees in the union graph and does not force complete paths.
    """
    points = np.asarray(points_um, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_um must have shape (N, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("points_um must be finite")
    normals = _canonical_normals(normals)
    if len(points) != len(normals):
        raise ValueError("point and normal counts differ")
    sweep = DEFAULT_SWEEP if sweep is None else sweep

    delta = points[None, :, :] - points[:, None, :]
    projection_i = np.einsum("ijk,ik->ij", delta, normals)
    projection_j = -np.einsum("ijk,jk->ij", delta, normals)
    distance_sq = np.einsum("ijk,ijk->ij", delta, delta)
    axial_i = np.abs(projection_i)
    axial_j = np.abs(projection_j)
    lateral_i = np.sqrt(np.maximum(0.0, distance_sq - axial_i ** 2))
    lateral_j = np.sqrt(np.maximum(0.0, distance_sq - axial_j ** 2))
    normal_cos = np.clip(np.abs(normals @ normals.T), 0.0, 1.0)
    angles = np.degrees(np.arccos(normal_cos))

    settings = list(product(sweep["max_axial_um"], sweep["max_lateral_um"],
                            sweep["max_normal_angle_deg"]))
    counts = {}
    for max_axial, max_lateral, max_angle in settings:
        for edge in _setting_edges(projection_i, projection_j, axial_i, axial_j,
                                   lateral_i, lateral_j, angles, max_axial,
                                   max_lateral, max_angle):
            counts[edge] = counts.get(edge, 0) + 1

    rows = []
    for (i, j), count in sorted(counts.items()):
        vector = points[j] - points[i]
        ai = abs(float(vector @ normals[i]))
        aj = abs(float(vector @ normals[j]))
        rows.append({
            "node_i": i,
            "node_j": j,
            "support": count / len(settings),
            "support_count": count,
            "settings_count": len(settings),
            "axial_i_um": ai,
            "axial_j_um": aj,
            "axial_mean_um": (ai + aj) / 2.0,
            "lateral_i_um": float(np.sqrt(max(0.0, vector @ vector - ai * ai))),
            "lateral_j_um": float(np.sqrt(max(0.0, vector @ vector - aj * aj))),
            "normal_angle_deg": float(np.degrees(np.arccos(normal_cos[i, j]))),
        })
    return rows
