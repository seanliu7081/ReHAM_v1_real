"""Identify a newly exposed held surface when the material slips in stationary jaws."""
import numpy as np
from scipy.spatial import cKDTree

from reham.perception.evidence import independent_pair


def _pixels(frame, points):
    uv, depth = frame.project(points)
    h, w = frame.depth.shape
    x, y = np.floor(np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1)).astype(int).T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (depth > .02)
    x, y = np.clip(x, 0, w-1), np.clip(y, 0, h-1)
    visible = valid & ~frame.robot_mask[y, x] & (abs(frame.depth[y, x]-depth) <= .004)
    if "edge_mask" in frame.meta:
        visible &= ~frame.meta["edge_mask"][y, x]
    return x, y, visible


def held_surface_observation(runtime, part, frames, rotation, site, gap):
    """Require calibrated pad connectivity and a mask prompted on a different known load patch."""
    if not frames or any(not independent_pair(frame, prior, getattr(runtime, "dt_s", None))
                         for i, frame in enumerate(frames) for prior in frames[:i]):
        return None
    component = runtime.motion._pad_component(rotation, site, gap, frames=frames)
    if len(component) < 24 or component[:, 2].min() <= runtime.h.table_z + .019:
        return None
    tree = cKDTree(component)
    cloud = part.points
    if tree.query(cloud)[0].max() > .0065:
        return None
    known = runtime.grip_template @ rotation.T + site
    # Seeds must still agree with depth, belong to the known load and be spatially
    # distinct from the candidate. An adjacent object cannot nominate itself.
    known = known[(tree.query(known)[0] < .004) & (cKDTree(cloud).query(known)[0] > .018)]
    if len(known) < 12:
        return None
    supported = np.zeros(len(cloud), bool)
    views = []
    for frame in frames:
        x, y, visible = _pixels(frame, cloud)
        u, v, seeds = _pixels(frame, known)
        if not visible.any() or seeds.sum() < 12:
            continue
        seed_indices = np.flatnonzero(seeds)
        center = np.median(known[seeds], axis=0)
        seed = seed_indices[np.argmin(np.linalg.norm(known[seeds] - center, axis=1))]
        for mask, _ in runtime.tracker._point.predict(frame.rgb, (int(u[seed]), int(v[seed]))):
            if not mask[v[seed], u[seed]] or mask[v[seeds], u[seeds]].mean() < .65:
                continue
            # A mask that includes an unrelated surface outside the connected
            # load cannot establish membership by pixel overlap.
            pts, _ = frame.backproject(mask & ~frame.robot_mask, 2)
            if len(pts) < 12 or np.mean(tree.query(pts)[0] <= .008) < .90:
                continue
            supported |= visible & mask[y, x]
            views.append(frame.name)
            break
    if not supported.all():
        return None
    return dict(views=views, component_samples=len(component), supported_samples=int(supported.sum()))
