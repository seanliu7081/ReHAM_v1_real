"""Confirm a stationary material in the measured closing pads before its first lift."""

import numpy as np
from reham.perception.evidence import independent_pair
from scipy.spatial import cKDTree


def _fresh_material_near_pad(frame, track, source_tree, rotation, site, gap, geom):
    """Distinct live samples matched to the register of a named material, excluding robot/depth edges."""
    from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter
    from reham.geometry import transform_points
    from reham.world.tracker import _chroma

    if getattr(track, "_geometry", None) is None or not len(track._geometry):
        return 0
    depth = frame.depth
    valid = binary_erosion(~frame.robot_mask, iterations=2)
    valid &= maximum_filter(depth, 5) - minimum_filter(depth, 5) <= 0.0035
    samples, rc = frame.backproject(valid)
    local = (samples - site) @ rotation
    pad = (
        (abs(local[:, 0]) <= gap / 2 + 0.015)
        & (abs(local[:, 1]) <= geom["pad_y"] + 0.009)
        & (local[:, 2] >= geom["pad_z"][0] - 0.009)
        & (local[:, 2] <= geom["pad_z"][1] + 0.009)
    )
    samples, rc = samples[pad], rc[pad]
    if len(samples) < 3:
        return 0
    geometry = track._geometry
    model = transform_points(track.measured_transform, geometry[:, :3])
    k = min(12, len(geometry))
    distances, indices = cKDTree(model).query(samples, k=k)
    distances, indices = distances.reshape(-1, k), indices.reshape(-1, k)
    current_color = _chroma(frame.rgb[tuple(rc.T)] / 255.0)
    color_error = np.linalg.norm(geometry[indices, 3:] / 0.024 - current_color[:, None, :], axis=2)
    match = ((distances <= 0.0035) & (color_error <= 0.085)).any(axis=1)
    match &= (source_tree.query(samples)[0] <= 0.015) & (cKDTree(track.points).query(samples)[0] <= 0.0035)
    return len(np.unique(np.floor(samples[match] / 0.002), axis=0))


def guarded_load_contact(rt, anchor, t):
    """Is the active, hand-driven contact represented by a secured payload on this tick?

    During the first lift, the fingers can obscure the same material that just stopped
    both pads. Its full measured cloud then travels with the hand. This never certifies
    an unrelated missing surface, a new target, or a longer transit prediction.
    """
    secured = getattr(rt, "secured_grip", None)
    if not secured or anchor is not getattr(rt, "frame", None):
        return False
    ident = anchor.anchor_id
    if (ident != rt.hand_driven_id or ident not in secured[0] or ident not in rt.source_grip
            or not len(rt.source_grip[ident]) or rt.payload_local is None or not len(rt.payload_local)):
        return False
    machine = rt.release_machine
    motion = rt.motion
    if (machine.state not in ("CLOSING", "HELD") or machine.last_committed != "close"
            or motion.gripper_command != "close" or motion.gap_floor is None
            or getattr(motion, "_moving_frame_segment", None) is None
            or not rt.now - 1e-9 <= t <= rt.now + rt.dt_s + 1e-9):
        return False
    gap = rt.h.rb.finger_opening()
    return (gap > .002 and abs(gap - secured[1]) < .0025 and abs(gap - motion.gap_floor) <= .003
            and motion.holds_object() and np.isfinite(rt.payload_local).all())


def secure_static_material(rt, rotation, site):
    robot, geom = rt.h.rb, rt.h.gripper_geom
    gap = robot.finger_opening()
    if gap <= .002 or robot.measured_opening(robot.q(), conservative=True) <= .0008:
        return None
    source = np.vstack(list(rt.source_grip.values()))
    distance = cKDTree(source)
    fresh_views = {}
    period = getattr(rt, "dt_s", None) or getattr(robot, "dt_s", None)
    for ident in rt.source_grip:
        track = rt.tracks.get(ident)
        if (
            track is None
            or track.state == "UNTRACKED"
            or track._frame is None
            or not (period or getattr(track._frame, "dt_s", None))
            or not 0 <= (robot.steps - track._frame.step) * (period or track._frame.dt_s) <= .2 + 1e-9
            or track._frame.step <= rt.close_step
        ):
            continue
        if abs(robot.measured_opening(track._frame.q) - gap) > .0025:
            continue
        # Occlusion can hide one face. Require some newly measured surface near
        # the pads, in addition to the two-sided registered shape and encoders.
        live = (track.live_points - site) @ rotation
        live_near = (
            (abs(live[:, 0]) <= gap / 2 + 0.015)
            & (abs(live[:, 1]) <= geom["pad_y"] + 0.009)
            & (live[:, 2] >= geom["pad_z"][0] - 0.009)
            & (live[:, 2] <= geom["pad_z"][1] + 0.009)
        )
        recent = int(live_near.sum())
        evidence_view = getattr(track._frame, "name", None)
        # Each face needs support from the same optically identified material.
        # Current points must still lie in the source object's pre-close envelope.
        pts = track.points
        local = (pts - site) @ rotation
        pad = (
            (abs(local[:, 1]) <= geom["pad_y"] + 0.004)
            & (local[:, 2] >= geom["pad_z"][0] - 0.004)
            & (local[:, 2] <= geom["pad_z"][1] + 0.004)
        )
        pad &= distance.query(pts)[0] <= 0.015
        x = local[pad, 0]
        left = int(((x < 0) & (abs(x + gap / 2) < 0.003)).sum())
        right = int(((x > 0) & (abs(x - gap / 2) < 0.003)).sum())
        if min(left, right) >= 3:
            if recent < 3:
                if getattr(track, "_geometry", None) is None:
                    continue
                cameras = getattr(rt, "views", ()) or getattr(rt, "camera_pair", ())
                for other in cameras:
                    if other == evidence_view:
                        continue
                    if other not in fresh_views:
                        fresh_views[other] = robot.capture(other)
                    view = fresh_views[other]
                    if (not independent_pair(view, track._frame, period)
                            or view.step != robot.steps or view.name != other):
                        continue
                    count = _fresh_material_near_pad(view, track, distance, rotation, site, gap, geom)
                    if count >= 3:
                        recent, evidence_view = count, view.name
                        break
            if recent < 3:
                continue
            return (
                gap,
                source,
                dict(
                    pad_witness=ident,
                    left_pad_points=left,
                    right_pad_points=right,
                    recent_material_samples=recent,
                    evidence_view=evidence_view,
                    closure_step=rt.close_step,
                    observation_step=track._frame.step,
                ),
            )
    return None


def _visible_returns(frame):
    usable = ~frame.robot_mask
    for key in ("held_mask", "edge_mask", "dynamic_mask"):
        if frame.meta.get(key) is not None:
            usable &= ~frame.meta[key]
    return usable


def companion_returns(primary, mask, views, dt_s):
    """Retain synchronized returns of the selected material in other cameras.

    The source mask alone misses another camera's exact sample locations.
    Require agreement at the primary pixel, a nearby measured surface with
    matching chromaticity and independent extrinsics at the same exposure.
    These samples are solely for identifying pre-lift returns in the map.
    """
    from reham.world.tracker import _chroma

    support = mask & _visible_returns(primary)
    points, rc = primary.backproject(support)
    if len(points) < 3:
        return np.empty((0, 3))
    colors = _chroma(primary.rgb[tuple(rc.T)] / 255.)
    tree = cKDTree(points)
    samples = []
    for frame in views:
        if not independent_pair(primary, frame, dt_s):
            continue
        uv, z = frame.project(points)
        visible = np.isfinite(uv).all(axis=1) & (z > .03)
        if not visible.any():
            continue
        lo = np.maximum(0, np.floor(uv[visible].min(0)).astype(int) - 3)
        hi = np.minimum(frame.depth.shape[::-1], np.ceil(uv[visible].max(0)).astype(int) + 4)
        roi = np.zeros_like(frame.robot_mask)
        if (hi <= lo).any():
            continue
        roi[lo[1]:hi[1], lo[0]:hi[0]] = True
        other, rc = frame.backproject(roi & _visible_returns(frame))
        uv, z = primary.project(other)
        height, width = support.shape
        ids = np.flatnonzero((z > .03) & (uv[:, 0] >= 0.) & (uv[:, 0] < width)
                             & (uv[:, 1] >= 0.) & (uv[:, 1] < height))
        u, v = uv[ids].astype(int).T
        ids = ids[support[v, u] & (np.abs(primary.depth[v, u] - z[ids]) <= .002)]
        if not len(ids):
            continue
        d, idx = tree.query(other[ids], k=min(8, len(points)))
        observed = _chroma(frame.rgb[tuple(rc[ids].T)] / 255.)
        compatible = np.linalg.norm(colors[idx] - observed[:, None], axis=2) <= .085
        samples.append(other[ids[np.any((d <= .0035) & compatible, axis=1)]])
    return np.concatenate(samples) if samples else np.empty((0, 3))


def _reobserved_border(primary, mask, current, tracked, other, pose):
    """Verify one missed silhouette ray at a time. Never grow the segmentation.

    Require the measured surface to continue on two independent axes, with
    contrasting background behind it. The second exposure must identify the
    projected ray as the tracked material. Both must agree with an existing
    point independently registered by a second camera at acquisition.
    """
    from reham.geometry import transform_points
    from reham.perception.evidence import center_sampled
    from reham.world.tracker import _chroma, surface_continuation
    from scipy.ndimage import binary_dilation

    empty = np.empty((0, 3))
    if (not len(other) or primary.name == current.name or primary.step >= current.step
            or not center_sampled(primary) or not center_sampled(current)
            or np.linalg.norm(primary.T_wc[:3, 3] - current.T_wc[:3, 3]) <= .001):
        return empty
    visible = _visible_returns(primary)
    support = mask & visible
    points, rc = primary.backproject(binary_dilation(support) & ~mask & visible)
    y, x = rc.T
    height, width = mask.shape
    valid = (y > 1) & (y < height-2) & (x > 1) & (x < width-2)
    y, x, points = y[valid], x[valid], points[valid]
    if not len(points):
        return empty
    color = _chroma(primary.rgb[y, x] / 255.)
    depth = primary.depth[y, x]
    background = np.zeros(len(y), bool)
    for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        behind = np.ones(len(y), bool)
        for offset in (1, 2):
            v, u = y + dy * offset, x + dx * offset
            behind &= (visible[v, u] & ~mask[v, u] & (primary.depth[v, u] > depth + .008)
                       & (primary.depth[v, u] < 5.)
                       & (abs(primary.rgb[v, u].astype(float) - primary.rgb[y, x]).max(axis=1) > 22))
        background |= behind
    eligible = background & surface_continuation(primary, support, x, y)
    points, color = points[eligible], color[eligible]
    if not len(points):
        return empty
    world = transform_points(pose, points)
    uv, z = current.project(world)
    h, w = current.depth.shape
    ids = np.flatnonzero((z > .03) & (uv[:, 0] >= 0.) & (uv[:, 0] < w)
                         & (uv[:, 1] >= 0.) & (uv[:, 1] < h))
    u, v = uv[ids].astype(int).T
    depth = current.depth[v, u]
    ray = np.column_stack(((u+.5-current.K[0, 2])/current.K[0, 0],
                           (v+.5-current.K[1, 2])/current.K[1, 1], np.ones(len(u))))
    valid = (_visible_returns(current)[v, u] & tracked[v, u] & (depth > .03) & (depth < 5.)
             & (abs(depth - z[ids]) <= .002)
             & (np.linalg.norm(_chroma(current.rgb[v, u] / 255.) - color[ids], axis=1) <= .085))
    ids = ids[valid]
    measured = transform_points(current.T_wc, ray[valid] * depth[valid, None])
    distance, neighbor = cKDTree(other).query(measured)
    valid = ((distance <= .0035) & (np.linalg.norm(other[neighbor] - world[ids], axis=1) <= .0035)
             & (np.linalg.norm(measured - world[ids], axis=1) <= .0035))
    return points[ids[valid]]


class GraspMaterial:
    """Verified pre-close RGB-D surface samples with their original material color."""

    def __init__(self, tracks):
        from reham.geometry import transform_points, inv_T
        from reham.world.tracker import _chroma

        clouds, colors, geometry, measured = [], [], [], []
        self.reobserved_edges = []
        for a in tracks:
            if a._reference is None or a._colors is None:
                continue
            clouds.append(transform_points(a.measured_transform, a._reference))
            colors.append(_chroma(a._colors))
            observed = [(a._frame, a.mask, np.eye(4))]
            if getattr(a, "capture_mask", None) is not None:
                observed.append(
                    (a._capture, a.capture_mask, a.measured_transform @ inv_T(a._poses[a._capture.step]))
                )
            tree = cKDTree(a.points)
            companion = getattr(a, "companion_samples", None)
            # A newly stationary body may have been measured at a different
            # location before it moved. The old image can describe its shape
            # but cannot establish ownership of an obstacle there today.
            settled = getattr(a, "settled_map_step", None)
            if (companion is not None and len(companion)
                    and (settled is None or observed[-1][0].step >= settled)):
                registered = transform_points(observed[-1][2], companion)
                owned = tree.query(registered)[0] <= .004
                measured.append(companion[owned])
                if owned.any() and len(observed) == 2:
                    frame, mask, pose = observed[-1]
                    points = _reobserved_border(frame, mask, a._frame, a.mask, registered[owned], pose)
                    if len(points):
                        self.reobserved_edges.append((frame.step, cKDTree(points)))
            for frame, mask, pose in observed:
                cloud, rc = frame.backproject(
                    mask & ~frame.robot_mask & ~np.asarray(frame.meta.get("held_mask", False), bool)
                )
                registered = transform_points(pose, cloud)
                good = tree.query(registered)[0] <= 0.004
                # Keep measurements in their actual exposure pose separately
                # from the registered template. Only the former can match an
                # old scene return at the original grasp location.
                if settled is None or frame.step >= settled:
                    measured.append(cloud[good])
                clouds.append(registered[good])
                colors.append(_chroma(frame.rgb[tuple(rc[good].T)] / 255.0))
            if getattr(a, "_geometry", None) is not None and len(a._geometry):
                clouds.append(transform_points(a.measured_transform, a._geometry[:, :3]))
                colors.append(a._geometry[:, 3:] / 0.024)
            geometry.append(a.points)
        self.surface = cKDTree(np.concatenate(clouds) if clouds else np.empty((0, 3)))
        self.colors = np.concatenate(colors) if colors else np.empty((0, 3))
        self.geometry = cKDTree(np.concatenate(geometry) if geometry else np.empty((0, 3)))
        self.original_surface = cKDTree(np.concatenate(measured) if measured else np.empty((0, 3)))

    def membership(self, part, world):
        from reham.geometry import inv_T, transform_points
        from reham.world.tracker import _chroma

        mask = np.zeros(len(world), bool)
        if (
            not self.surface.n
            or not len(world)
            or part._capture is None
            or part._geometry is None
            or not len(part._geometry)
            or part._capture.step not in part._poses
        ):
            return mask
        canonical = transform_points(inv_T(part.measured_transform), world)
        birth = transform_points(part._poses[part._capture.step], canonical)
        witness, index = cKDTree(part._geometry[:, :3]).query(canonical)
        pigment = part._geometry[index, 3:] / 0.024
        # The sampling allowance covers the discrete RGB-D material template.
        # A patch spanning another body keeps every unsupported sample.
        dist, match = self.surface.query(birth, k=min(12, self.surface.n))
        dist, match = dist.reshape(len(world), -1), match.reshape(len(world), -1)
        pigment_error = np.linalg.norm(self.colors[match] - pigment[:, None], axis=2)
        same_color = pigment_error <= 0.085
        contradictory = (witness <= 0.0035) & ~((dist <= 0.0065) & (pigment_error <= 0.14)).any(axis=1)
        mask = ((dist <= 0.0065) & same_color).any(axis=1) & (witness <= 0.0035)
        # A newly measured inlier can be outside the sampled canonical cloud.
        # Use its own pixel color only when this view also supports its depth.
        for fr, observed, points in (
            (part._capture, getattr(part, "capture_mask", None), birth),
            (getattr(part, "_frame", None), getattr(part, "mask", None), world),
        ):
            if observed is None or fr is None:
                continue
            uv, z = fr.project(points)
            h, w = fr.depth.shape
            x, y = np.floor(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0)).astype(int).T
            valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0.02)
            x, y = x.clip(0, w - 1), y.clip(0, h - 1)
            seen = observed & ~fr.robot_mask & ~np.asarray(fr.meta.get("held_mask", False), bool)
            valid &= seen[y, x] & (abs(fr.depth[y, x] - z) <= 0.0035)
            rgb = _chroma(fr.rgb[y, x] / 255.0)
            same_color = np.linalg.norm(self.colors[match] - rgb[:, None], axis=2) <= 0.085
            mask |= ~contradictory & valid & ((dist <= 0.0065) & same_color).any(axis=1)
        return mask & (self.geometry.query(birth)[0] <= 0.0065)


def include_optical_payload(attached, points):
    """Restore measured material outside the native closed load after attachment or a rebuild."""
    from scipy.spatial import ConvexHull, QhullError
    from reham.world.scene import voxel_down

    if attached is None or points is None or not len(points):
        return 0
    shape = attached.pts_site
    # Checker uses a 4 mm covering radius for the native held-object samples.
    # Its native solid is closed by sampling the convex hull of its live model.
    outside = cKDTree(shape).query(points)[0] > 0.004
    if not outside.any():
        return 0
    candidates = points[outside]
    if not hasattr(attached, "_native_payload_facets"):
        try:
            attached._native_payload_facets = ConvexHull(shape).equations
        except QhullError:
            attached._native_payload_facets = None
    facets = attached._native_payload_facets
    if facets is not None:
        candidates = candidates[np.max(candidates @ facets[:, :3].T + facets[:, 3], axis=1) > 1.0e-7]
    if not len(candidates):
        return 0
    extra = voxel_down(candidates, 0.002)
    attached.pts_site = np.concatenate((shape, extra))
    observed = attached.model_site if attached.model_site is not None else shape
    attached.model_site = np.concatenate((observed, extra))
    attached.bottom_site = min(attached.bottom_site, float(extra[:, 2].min()))
    return len(extra)
