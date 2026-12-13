"""Keep the geometry of a lost incidental patch when a second rigid track explains its observations."""

from copy import copy

import numpy as np
from scipy.spatial import cKDTree

from reham.geometry import inv_T, transform_points
from reham.world.tracker import SE3_POSE, _chroma, pose_time
from reham.perception.frames import exposure
from reham.perception.evidence import independent_pair


def _common_motion(patch, support):
    steps = sorted(patch._poses.keys() & support._poses.keys())[-6:]
    if len(steps) < 3:
        return None
    times = [pose_time(patch, s) for s in steps]
    if (abs(times[-1] - patch.current_time) > 1e-7 or min(np.diff(times)) <= 0
            or max(np.diff(times[-3:])) > .4 + 1e-9
            or any(abs(pose_time(support, s) - t) > 1e-7 for s, t in zip(steps, times))):
        return None
    centers = np.array([transform_points(patch._poses[s], patch._origin) for s in steps])
    local = np.array([transform_points(inv_T(support._poses[s]), p) for p, s in zip(centers, steps)])
    excursion = float(np.linalg.norm(centers - centers[0], axis=1).max())
    residual = float(np.linalg.norm(local - local[-1], axis=1).max())
    if excursion < 0.005 or residual > min(0.004, 0.25 * excursion):
        return None
    return support.measured_transform @ inv_T(support._poses[steps[-1]]), dict(
        shared_steps=steps, shared_travel_m=excursion, max_rigid_residual_m=residual
    )


def _project_matches(frame, points, colors):
    uv, z = frame.project(points)
    x, y = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(int).T
    h, w = frame.depth.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0.02)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    depth = frame.depth[y, x]
    exclude = frame.robot_mask | frame.meta.get("held_mask", False)
    measured = frame.rgb[y, x].astype(float) / 255.0
    close = inside & ~exclude[y, x] & (abs(depth - z) < 0.0035)
    close &= np.linalg.norm(_chroma(measured) - _chroma(colors), axis=1) < 0.072
    close &= np.max(abs(measured - colors), axis=1) < 0.20
    return close, y * w + x


def _visible_patch(patch, delta, frame):
    # A fit must match actual depth and material appearance. Competing unchanged
    # geometry on a uniform surface does not identify the transported patch.
    reference = patch._reference
    if reference is None or patch._colors is None or not len(reference) or not len(patch.points):
        return None
    if len(reference) > 320:
        i = np.linspace(0, len(reference) - 1, 320, dtype=int)
        reference, colors = reference[i], patch._colors[i]
    else:
        colors = patch._colors
    old = transform_points(patch.measured_transform, reference)
    backed = cKDTree(patch.points).query(old)[0] < 0.003
    old, colors = old[backed], colors[backed]
    if len(old) < 7:
        return None
    points = transform_points(delta, old)
    close, pixels = _project_matches(frame, points, colors)
    unique = np.unique(pixels[close])
    fraction = float(close.mean())
    if len(unique) < 7 or fraction < 0.65:
        return None
    stationary_fraction = float(_project_matches(frame, old, colors)[0].mean())
    displacement = np.median(np.linalg.norm(points - old, axis=1))
    if displacement > 0.004 and stationary_fraction >= fraction - 0.12:
        return None
    yy, xx = np.divmod(unique, frame.depth.shape[1])
    zz = frame.depth[yy, xx]
    camera = np.c_[
        (xx + 0.5 - frame.K[0, 2]) * zz / frame.K[0, 0], (yy + 0.5 - frame.K[1, 2]) * zz / frame.K[1, 1], zz
    ]
    return transform_points(frame.T_wc, camera), dict(
        visible_camera=frame.name,
        registered_pixels=len(unique),
        visible_fraction=fraction,
        stationary_fraction=stationary_fraction,
    )


def reobserve_material(patch, tracks, head, fallback=None):
    """Test a proposed rigid motion using multiple joint observations and a fresh RGB-D frame."""
    proposals = []
    for support in tracks:
        if (
            support is patch
            or support.state != SE3_POSE
            or not support.ever_moved
            or abs(support.current_time - exposure(head, getattr(support, "dt_s", None))) > 1e-7
        ):
            continue
        pair = _common_motion(patch, support)
        if pair is None:
            continue
        delta, history = pair
        proposals.append((history["max_rigid_residual_m"], support, delta, history))
    proposals.sort(key=lambda item: item[0])
    for view in range(2 if fallback is not None else 1):
        if not proposals:
            break
        frame = head if view == 0 else (fallback() if callable(fallback) else fallback)
        if view and not independent_pair(head, frame, getattr(patch, "dt_s", None)):
            continue
        for _, support, delta, history in proposals:
            observed = _visible_patch(patch, delta, frame)
            if observed is None:
                continue
            live, detail = observed
            result = copy(patch)
            result.state, result.reason = SE3_POSE, None
            result.current_time = support.current_time
            result.measured_transform = delta @ patch.measured_transform
            result.points = transform_points(delta, patch.points)
            result.live_points = live
            result.center = transform_points(delta, patch.center)
            result.angular_velocity = support.angular_velocity.copy()
            result.linear_velocity = support.linear_velocity + np.cross(
                support.angular_velocity, result.center - support.center
            )
            return result, dict(
                support=support.anchor_id, retained_points=len(result.points), **history, **detail
            )
    return None
