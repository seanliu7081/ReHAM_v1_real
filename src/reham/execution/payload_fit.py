"""Two-view RGB-D material registration for a load slipping in closed jaws."""
from reham.perception.evidence import independent_pair, raw_frame
from reham.perception.frames import exposure

import cv2
import numpy as np
from scipy.spatial import cKDTree

from reham.geometry import transform_points
from .visual_payload import _pixels
from reham.world.tracker import TrackingLost, _appearance_cost, _contradicts_depth, _material_component, _project_mask


def _rigid(source, destination):
    x, y = source.mean(0), destination.mean(0)
    u, _, v = np.linalg.svd((source-x).T @ (destination-y))
    rotation = v.T @ u.T
    if np.linalg.det(rotation) < 0:
        v[-1] *= -1
        rotation = v.T @ u.T
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, y-rotation@x
    return transform


def _consensus(source, destination):
    """Reject degenerate or ambiguous fits before applying them to another surface."""
    if len(source) < 18:
        return None
    rng = np.random.default_rng(50)
    best = np.empty(0, int)
    for _ in range(128):
        idx = rng.choice(len(source), 3, replace=False)
        sides = source[idx[1:]]-source[idx[0]]
        if np.linalg.norm(np.cross(*sides)) < .00001:
            continue
        T = _rigid(source[idx], destination[idx])
        inliers = np.flatnonzero(np.linalg.norm(transform_points(T, source)-destination, axis=1) < .002)
        if len(inliers) > len(best):
            best = inliers
    if len(best) < max(18, .65*len(source)):
        return None
    T = _rigid(source[best], destination[best])
    center = source[best].mean(0)
    spread = np.linalg.svd(source[best]-center, compute_uv=False)/len(best)**.5
    err = np.linalg.norm(transform_points(T, source[best])-destination[best], axis=1)
    if spread[1] < .0035 or np.median(err) > .0013:
        return None
    return T, len(best), float(np.median(err))


def _subpixel_points(frame, uv):
    h, w = frame.depth.shape
    x, y = np.rint(uv).astype(int).T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    z = frame.depth[y, x]
    visible = valid & ~frame.robot_mask[y, x] & (z > .02) & (z < 5.)
    optical = np.column_stack(((uv[:, 0]+.5-frame.K[0, 2])*z/frame.K[0, 0],
                               (uv[:, 1]+.5-frame.K[1, 2])*z/frame.K[1, 1], z))
    return transform_points(frame.T_wc, optical), visible


def _optical_motion(before, after, known, excluded):
    gray = [cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY) for f in (before, after)]
    mask = _project_mask(before, known)
    corners = cv2.goodFeaturesToTrack(gray[0], 560, .003, 2, mask=mask.astype(np.uint8), blockSize=3)
    if corners is None or len(corners) < 18:
        return None
    options = dict(winSize=(15, 15), maxLevel=3)
    forward, a, _ = cv2.calcOpticalFlowPyrLK(*gray, corners, None, **options)
    back, b, _ = cv2.calcOpticalFlowPyrLK(gray[1], gray[0], forward, None, **options)
    source, visible0 = _subpixel_points(before, corners[:, 0])
    destination, visible1 = _subpixel_points(after, forward[:, 0])
    ok = visible0 & visible1 & a.ravel().astype(bool) & b.ravel().astype(bool)
    ok &= np.linalg.norm(corners[:, 0]-back[:, 0], axis=1) < .6
    ok &= np.linalg.norm(source-destination, axis=1) < .035
    # Even the dilated, depth-tested seed image cannot nominate the disputed patch.
    ok &= cKDTree(excluded).query(source)[0] > .018
    ok &= cKDTree(known).query(source)[0] < .006
    return _consensus(source[ok], destination[ok])


def _pad_seeds(runtime, frames, rotation, site, gap, candidate):
    component = runtime.motion._pad_component(rotation, site, gap, frames=frames)
    if len(component) < 24 or component[:, 2].min() <= runtime.h.table_z+.019:
        return None
    known = runtime.grip_template @ rotation.T + site
    separate = cKDTree(candidate).query(known)[0] > .018
    return known[separate & (cKDTree(component).query(known)[0] < .004)]


def _observed_material(runtime, frame, seeds, points, witnesses=None):
    """Positive surface evidence at each sample, prompted away from the candidate."""
    u, v, seen = _pixels(frame, seeds)
    result = np.zeros(len(points), bool)
    if seen.sum() < 12:
        return result
    center = np.median(seeds[seen], axis=0)
    idx = np.flatnonzero(seen)[np.argmin(np.linalg.norm(seeds[seen]-center, axis=1))]
    click = int(u[idx]), int(v[idx])
    x, y, visible = _pixels(frame, points)
    for mask, _ in runtime.tracker._point.predict(frame.rgb, click):
        if not mask[click[1], click[0]] or mask[v[seen], u[seen]].mean() < .65:
            continue
        surface, _ = frame.backproject(mask & ~frame.robot_mask)
        if len(surface) < 12:
            continue
        # Quantized pixels can be several mm apart in the external view. Require an
        # actual, unmasked sample on the prompted surface within the RGB-D tolerance.
        distance, index = cKDTree(surface).query(points)
        close = distance < .0035
        result = (visible & mask[y, x]) | close
        if witnesses is not None:
            uv, z = frame.project(points)
            inside = (z > .02) & (uv >= 0).all(1) & (uv < mask.shape[::-1]).all(1)
            keep = close & inside & mask[y, x] & ~frame.robot_mask[y, x]
            witnesses[keep] = surface[index[keep]]
        break
    return result


def _visible_extension(frame, known, unknown, witnesses=None):
    """Bridge a newly revealed point to a reobserved neighbor along measured surface pixels."""
    x, y, visible = _pixels(frame, known)
    u, v, new_visible = _pixels(frame, unknown)
    result = np.zeros(len(unknown), bool)
    if not visible.any():
        return result
    distances, indices = cKDTree(known[visible]).query(unknown)
    near_x, near_y = x[visible][indices], y[visible][indices]
    wx, wy = u.copy(), v.copy()
    if witnesses is not None:
        # A steep surface can project between two depth samples. Only use an
        # actual return already verified on the independently prompted surface.
        indices = np.flatnonzero(~new_visible & (np.linalg.norm(unknown-witnesses, axis=1) < .0035))
        if len(indices):
            px, py, seen = _pixels(frame, witnesses[indices])
            wx[indices], wy[indices] = px, py
            new_visible[indices] = seen
    for i in np.flatnonzero(new_visible & (distances < .006)):
        x0, x1 = min(u[i], near_x[i], wx[i]), max(u[i], near_x[i], wx[i])
        y0, y1 = min(v[i], near_y[i], wy[i]), max(v[i], near_y[i], wy[i])
        if x1-x0 > 2 or y1-y0 > 2:
            continue
        patch = np.zeros_like(frame.robot_mask)
        patch[y0:y1+1, x0:x1+1] = True
        try:
            connected = _material_component(frame, patch, (int(near_x[i]), int(near_y[i])))
        except TrackingLost:
            continue
        result[i] = connected[v[i], u[i]] and connected[wy[i], wx[i]]
    return result


def fit_held_surface(runtime, part, origin_frames, current_frames, rotation, site, gap):
    """Verify an optical load displacement and the membership of every candidate point."""
    before = {f.name: raw_frame(f) for f in origin_frames}
    after = {f.name: raw_frame(f) for f in current_frames}
    if len(before) < 2 or before.keys() != after.keys() or gap <= .002:
        return None
    t0, t1 = part._capture.step, next(iter(after.values())).step
    name, dt = part._capture.name, getattr(runtime, "dt_s", None)
    if name not in before or before[name].step != t0 or t1 <= t0:
        return None
    for views in (before, after):
        if not all(independent_pair(views[name], frame, dt) for key, frame in views.items() if key != name):
            return None
    elapsed = exposure(after[name], dt) - exposure(before[name], dt)
    if not 0 < elapsed <= .4 + 1e-9:
        return None
    R0, p0 = runtime.h.rm.site_pose(part._capture.q[None])
    old_gap = runtime.h.rb.measured_opening(part._capture.q)
    points = part.points
    old_template = transform_points(part._poses[t0], part._reference)
    if not len(points) or len(old_template) < 12 or old_gap <= .002:
        return None
    old_seeds = _pad_seeds(runtime, list(before.values()), R0[0], p0[0], old_gap, old_template)
    now_seeds = _pad_seeds(runtime, list(after.values()), rotation, site, gap, points)
    if old_seeds is None or now_seeds is None or min(len(old_seeds), len(now_seeds)) < 12:
        return None
    known = runtime.grip_template @ R0[0].T+p0[0]
    known = known[cKDTree(old_template).query(known)[0] > .018]
    fits = []
    for camera in before:
        if camera == name:
            continue
        fit = _optical_motion(before[camera], after[camera], known, old_template)
        if fit is not None:
            fits.append((*fit, camera))
    if not fits:
        return None
    fits.sort(key=lambda fit: -fit[1])
    T, inliers, error, camera = fits[0]
    predicted = transform_points(T, old_template)
    if any(np.max(np.linalg.norm(transform_points(other[0], old_template)-predicted, axis=1)) > .004
           for other in fits[1:]):
        return None
    # The object's independent RGB-D registration must agree with the optical
    # displacement at each observed patch sample. Test the static alternative too.
    observed = transform_points(part.measured_transform, part._reference)
    shape_evidence = {}
    if np.max(np.linalg.norm(observed-predicted, axis=1)) > .004:
        from .slip import verify_grasp_shape
        shape = verify_grasp_shape(runtime, part, before, after, camera, T, old_template, points)
        if shape is None:
            return None
        T, shape_evidence = shape
        predicted = transform_points(T, old_template)
    verifier = after[part._capture.name]
    if camera == verifier.name:
        return None
    moving = _appearance_cost(verifier, predicted, part._colors)
    static = _appearance_cost(verifier, old_template, part._colors)
    comparable = np.isfinite(moving) & np.isfinite(static)
    if comparable.sum() < 12:
        return None
    moving_cost, static_cost = (float(np.minimum(c[comparable], .35).mean()) for c in (moving, static))
    if moving_cost > .12 or static_cost-moving_cost < .012:
        return None
    origin = transform_points(np.linalg.inv(T), points)
    old_seen, now_seen = (np.zeros(len(points), bool) for _ in range(2))
    witnesses = {}
    for name in before:
        old_seen |= _observed_material(runtime, before[name], old_seeds, origin)
        if shape_evidence:
            witnesses[name] = np.full_like(points, np.nan)
        now_seen |= _observed_material(runtime, after[name], now_seeds, points, witnesses.get(name))
    common = old_seen & now_seen
    if common.sum() < 8 or not (old_seen | now_seen).all():
        return None
    new = ~old_seen
    if new.any():
        # A surface hidden in the old pair may enter through the current measurement
        # only if it forms a measured, contiguous extension of the observed moving patch.
        joined = np.zeros(new.sum(), bool)
        for name, f in after.items():
            measured = witnesses.get(name)
            joined |= _visible_extension(f, points[common], points[new],
                                         measured[new] if measured is not None else None)
        if (not joined.all() or any(_contradicts_depth(f, origin[new]).any() for f in before.values())
                or any(_contradicts_depth(f, points[new]).any() for f in after.values())):
            return None
    hidden = ~now_seen
    if hidden.any():
        # An occluded old sample may propagate only next to a directly remeasured
        # patch of this same material. A visible unexplained ray vetoes transfer.
        if cKDTree(points[now_seen]).query(points[hidden])[0].max() > .006:
            return None
        for f in after.values():
            if _pixels(f, points[hidden])[2].any() or _contradicts_depth(f, points[hidden]).any():
                return None
    return dict({"method": "two_view_rgbd_registration", **shape_evidence}, fit_camera=camera, confirmation_camera=verifier.name,
                fit_inliers=inliers, fit_median_m=error, template_motion_cost=moving_cost,
                template_static_cost=static_cost, origin_supported=int(old_seen.sum()),
                current_supported=int(now_seen.sum()), newly_visible=int(new.sum()), supported_samples=len(points))
