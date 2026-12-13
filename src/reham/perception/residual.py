"""Compare calibrated RGB-D exposures in the coordinates of the newer image."""
import numpy as np
from scipy import ndimage

from .frames import exposure


def unavailable(f):
    """Robot, mixed-depth edges and confirmed in-hand material cannot seed motion."""
    invalid = f.robot_mask | ~np.isfinite(f.depth) | (f.depth <= .02) | (f.depth >= 5.)
    for key in ("held_mask", "edge_mask"):
        mask = f.meta.get(key)
        if mask is not None:
            invalid |= mask
    return invalid


def motion_residual(old, new):
    """Pixels inconsistent with a static world after compensating the camera trajectory.

    Compare each measured surface to the earlier *ray* through the same point.
    Disoccluded and previously unobserved regions provide no evidence of motion.
    The full registration downstream decides whether a component is a moving body.
    """
    import cv2

    if old.name != new.name:
        raise ValueError("motion discovery requires successive exposures of one calibrated view")
    h, w = new.depth.shape
    if exposure(new) <= exposure(old) + 1.e-9:
        return np.zeros((h, w), bool)
    h0, w0 = old.depth.shape
    occluded = unavailable(new)
    invalid_old = unavailable(old)
    same_rays = (np.allclose(old.T_wc, new.T_wc, rtol=0., atol=1.e-8)
                 and np.allclose(old.K[:2] / [[w0], [h0]], new.K[:2] / [[w], [h]], rtol=0., atol=1.e-8))
    if same_rays:
        size = (w, h)
        reference = cv2.resize(old.rgb, size, interpolation=cv2.INTER_AREA)
        depth = cv2.resize(old.depth, size, interpolation=cv2.INTER_NEAREST)
        occluded |= cv2.resize(invalid_old.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        with np.errstate(invalid="ignore"):
            dz = depth - new.depth
    else:
        # Inverse warping at the new observed depth avoids holes when moving
        # towards a surface, and avoids blending different depth layers.
        points, rc = new.backproject(~occluded)
        uv, z = old.project(points)
        valid = ((z > .02) & (uv[:, 0] >= 0.) & (uv[:, 0] < w0)
                 & (uv[:, 1] >= 0.) & (uv[:, 1] < h0))
        u, v = uv[valid].astype(int).T
        y, x = rc[valid].T
        dz = np.zeros((h, w), dtype=np.float32)
        dz[y, x] = old.depth[v, u] - z[valid]
        reference = np.zeros_like(new.rgb)
        reference[y, x] = old.rgb[v, u]
        occluded.fill(True)
        occluded[y, x] = invalid_old[v, u] | (dz[y, x] < -.004)
    color = np.max(np.abs(reference.astype(np.int16) - new.rgb), axis=2)
    foreground = (dz > .004) | ((color > 22) & (dz > .0015))
    # Texture can rotate without a change in depth. Reject brightness-only shadows.
    before, after = reference.astype(np.float32) + 8., new.rgb.astype(np.float32) + 8.
    chroma = np.max(np.abs(before / before.sum(2, keepdims=True) - after / after.sum(2, keepdims=True)), axis=2)
    foreground |= (chroma > .12) & (color > 28) & (np.abs(dz) < .004)
    return foreground & ~ndimage.binary_dilation(occluded, iterations=2)
