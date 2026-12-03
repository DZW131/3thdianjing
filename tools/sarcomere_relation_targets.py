"""Affinity supervision from reviewed local instance IDs, with explicit unknowns."""
import numpy as np


def affinity_targets(instances, offsets=((0, 1), (1, 0), (0, 16), (16, 0)), ignore=65535):
    """Return labels and validity masks; never derive identities from binary masks.

    Caller must establish reviewed provenance and case split separately. IDs are
    local segment identities, 0 is verified background, ignore is unreviewed.
    Unknown/out-of-image pairs and background/background pairs provide no loss.
    """
    ids = np.asarray(instances)
    if ids.ndim != 2 or ids.dtype.kind not in 'ui' or np.any(ids < 0) or np.any(ids > ignore):
        raise ValueError('Nonnegative 2D integer instance IDs required')
    offsets = tuple(offsets)
    if not offsets or any(len(o) != 2 or any(not isinstance(v, (int, np.integer)) for v in o)
                          or tuple(o) == (0, 0) for o in offsets):
        raise ValueError('Nonzero integer (row, col) offsets required')
    h, w = ids.shape
    labels = np.zeros((len(offsets), h, w), np.float32)
    valid = np.zeros_like(labels, dtype=bool)
    for k, (dy, dx) in enumerate(offsets):
        if abs(dy) >= h or abs(dx) >= w:
            continue
        src = (slice(max(0, -dy), min(h, h-dy)), slice(max(0, -dx), min(w, w-dx)))
        dst = (slice(max(0, dy), min(h, h+dy)), slice(max(0, dx), min(w, w+dx)))
        a, b = ids[src], ids[dst]
        valid[k][src] = (a != ignore) & (b != ignore) & ((a > 0) | (b > 0))
        labels[k][src] = (a == b) & (a > 0) & valid[k][src]
    return labels, valid
