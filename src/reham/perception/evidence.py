"""Optical independence and synchronization checks used before fusing evidence."""

from dataclasses import replace

import numpy as np

from .frames import exposure


def matches_capture(frames, q, step, dt_s):
    """Require a live encoder and clock match, even if every camera agrees."""
    if not frames or q is None or dt_s is None or not np.isfinite(dt_s) or dt_s <= 0:
        return False
    q = np.asarray(q)
    if not np.isfinite(q).all():
        return False
    try:
        return all(f.step == step and f.q is not None and np.shape(f.q) == q.shape
                   and np.allclose(f.q, q, atol=1.e-7, rtol=0)
                   and abs(exposure(f, dt_s) - step * dt_s) <= 1.e-7 for f in frames)
    except ValueError:
        return False


def independent_pair(first, second, dt_s=None):
    """Validate extrinsics and clock. Each consumer also verifies visibility of its own patch."""
    if first is None or second is None or not first.name or not second.name:
        return False
    if first.name == second.name or first.step != second.step:
        return False
    try:
        if abs(exposure(first, dt_s) - exposure(second, dt_s)) > 1e-7:
            return False
    except ValueError:
        return False
    for frame in (first, second):
        if frame.K.shape != (3, 3) or frame.T_wc.shape != (4, 4):
            return False
        if not np.isfinite(frame.K).all() or not np.isfinite(frame.T_wc).all():
            return False
        if min(frame.K[0, 0], frame.K[1, 1]) <= 0:
            return False
        R = frame.T_wc[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < 0:
            return False
    baseline = np.linalg.norm(first.T_wc[:3, 3] - second.T_wc[:3, 3])
    return (baseline > .001 and first.q.shape == second.q.shape
            and np.allclose(first.q, second.q, atol=1e-7, rtol=0))


def calibrated_pair(runtime, primary, secondary):
    if not independent_pair(primary, secondary, getattr(runtime, "dt_s", None)):
        return False
    names = getattr(runtime, "camera_pair", None)
    return not names or tuple(names) == (primary.name, secondary.name)


def raw_frame(frame):
    """Discard segmentation-dependent exclusions, preserving clock and sensor edge validity."""
    keys = ("t_phys_s", "edge_mask", "metric_center", "downsample_2x", "native_shape")
    return replace(frame, meta={k: frame.meta[k] for k in keys if k in frame.meta})


def center_sampled(frame):
    """A box average is not a measured ray, even with rescaled intrinsics."""
    native = frame.meta.get("native_shape")
    return (bool(frame.meta.get("metric_center")) and not frame.meta.get("downsample_2x")
            and (native is None or tuple(native) == frame.depth.shape))


def association_view(frame):
    """Exclude ambiguous depth and silhouette pixels while testing material ownership.

    A centered render can identify a single boundary sample. A processed or
    unspecified depth source needs a smooth local patch around each sample.
    Restrict this check to the association copy. Raw scene occupancy survives.
    """
    from scipy import ndimage
    out = raw_frame(frame)
    invalid = frame.robot_mask
    edge = frame.meta.get("edge_mask")
    if edge is not None:
        invalid = invalid | edge
    if not center_sampled(frame):
        depth = frame.depth
        valid = ~invalid & np.isfinite(depth) & (depth > .02) & (depth < 5.)
        stable = ndimage.minimum_filter(valid, size=3, mode="constant", cval=0)
        # A step or a blended boundary cannot continue the measured depth
        # surface in both raster directions.
        d = np.where(valid, depth, 0.)
        stable &= ndimage.maximum_filter(d, 3) - ndimage.minimum_filter(d, 3) <= .0035
        for axis in (0, 1):
            stable &= abs(np.roll(d, 1, axis) + np.roll(d, -1, axis) - 2*d) < .0005
        invalid = ~stable
    return replace(out, robot_mask=invalid)
