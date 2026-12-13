"""Signed clearance to a horizontal support with an optional rectangular footprint."""
from __future__ import annotations

import numpy as np
import torch


def support_distance(points, height, xy=None):
    """Distance to the solid below the top, including its vertical sides and top edges.

    NumPy is used by the measured guard and exact certificate, torch by the optimizer.
    Old snapshots without measured bounds retain their infinite plane.
    """
    dz = points[..., 2] - height
    if xy is None:
        return dz
    xmin, xmax, ymin, ymax = xy
    dx = abs(points[..., 0] - (xmin + xmax) / 2) - (xmax - xmin) / 2
    dy = abs(points[..., 1] - (ymin + ymax) / 2) - (ymax - ymin) / 2
    if isinstance(dz, torch.Tensor):
        sides = torch.stack((dx, dy, dz), dim=-1)
        return torch.linalg.vector_norm(sides.clamp_min(0), dim=-1) + sides.amax(dim=-1).clamp_max(0)
    if (isinstance(dz, np.ndarray) and dz.dtype in (np.float32, np.float64)
            and dx.dtype == dy.dtype == dz.dtype and dx.shape == dy.shape == dz.shape):
        # Elementwise operations in x, y, z order match the three-term reduction.
        # Keep NumPy's promotion and accumulator rules for other dtypes below.
        inside = np.minimum(np.maximum(np.maximum(dx, dy), dz), 0)
        sq = np.square(np.maximum(dx, 0))
        sq += np.square(np.maximum(dy, 0))
        sq += np.square(np.maximum(dz, 0))
        return np.sqrt(sq) + inside
    sides = np.stack((dx, dy, dz), axis=-1)
    return np.linalg.norm(np.maximum(sides, 0), axis=-1) + np.minimum(sides.max(axis=-1), 0)


def support_witness(point, height, xy):
    """Closest point on a face of the measured support, including from its interior."""
    xmin, xmax, ymin, ymax = xy
    p = np.asarray(point, float)
    q = np.clip(p, [xmin, ymin, -np.inf], [xmax, ymax, height])
    if np.array_equal(p, q):
        distances = [p[0] - xmin, xmax - p[0], p[1] - ymin, ymax - p[1], height - p[2]]
        face = int(np.argmin(distances))
        axis = (0, 0, 1, 1, 2)[face]
        q[axis] = (xmin, xmax, ymin, ymax, height)[face]
    return q
