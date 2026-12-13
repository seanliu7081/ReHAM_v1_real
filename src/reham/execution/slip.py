"""Re-identify an occluded side of a slipping load from its pre-grasp RGB-D material."""
import numpy as np
from scipy.spatial import cKDTree

from reham.perception.evidence import independent_pair
from reham.geometry import transform_points
from .visual_payload import _pixels
from reham.world.stereo import _fit
from reham.world.tracker import _chroma


def _in_hand_pose(frame, component, source, colors, initial, excluded):
    """Use the known material, and a measured surface connected to the fingers, to initialize registration."""
    world, rc = frame.backproject(~frame.robot_mask)
    near_pad = cKDTree(component).query(world)[0] <= .007
    world, rc = world[near_pad], rc[near_pad]
    if len(world) < 32:
        return None
    _, chosen = np.unique(np.floor(world / .0018).astype(int), axis=0, return_index=True)
    chosen = chosen[cKDTree(excluded).query(world[chosen])[0] > .018]
    if len(chosen) < 32:
        return None
    measured = world[chosen]
    observed_color = _chroma(frame.rgb[tuple(rc[chosen].T)] / 255.)
    shape = cKDTree(np.column_stack((source, .024 * colors)))
    T = initial.copy()
    from .payload_fit import _rigid
    for _ in range(140):
        query = transform_points(np.linalg.inv(T), measured)
        distance, nearest = shape.query(np.column_stack((query, .024 * observed_color)))
        keep = distance < min(.008, np.quantile(distance, .87))
        if keep.sum() < 32:
            return None
        next_T = _rigid(source[nearest[keep]], measured[keep])
        delta = np.linalg.norm(transform_points(next_T, source[::20]) - transform_points(T, source[::20]), axis=1)
        T = next_T
        if delta.max() < .00002:
            break
    # Dense, full-rank, calibrated point-to-plane evidence refines the seed. This
    # checks free-space contradictions and normal residuals using the actual image.
    # A slipped part requires an absolute fit from its pregrasp template.
    # Give that seed more iterations to reach the same step-size convergence
    # and residual checks as the short-baseline stereo update.
    fit = _fit(frame, source, colors, T, max_iterations=14)
    if fit is None or fit[1] < .65:
        return None
    return fit


def _material_distance(world, pigment, dense):
    """Every point must agree with the previously observed geometry and pigment."""
    original, original_color = dense
    tree = cKDTree(original)
    distances, match = tree.query(world, k=min(40, len(original)))
    color_error = np.linalg.norm(original_color[match] - pigment[:, None], axis=2)
    agreed = np.where(color_error < .085, distances, np.inf).min(axis=1)
    if agreed.max() > .004:
        return None
    return float(agreed.max())


def verify_grasp_shape(runtime, part, before, after, fit_camera, optical_T, old_patch, points):
    """Independently register the shape at both times while the disputed side is hidden from the fitting camera."""
    material = getattr(runtime, "grip_material", None)
    close = getattr(getattr(runtime, "motion", None), "close_pose", None)
    if material is None or material.surface.n < 32 or close is None:
        return None
    verifier = part._capture.name
    if verifier == fit_camera or min(len(old_patch), len(points)) < 12:
        return None
    R_close, p_close = close
    local = (material.surface.data - p_close) @ R_close
    pigment = material.colors
    poses, dense, quality = [], [], []
    for views, excluded in ((before, old_patch), (after, points)):
        if not independent_pair(views.get(verifier), views.get(fit_camera), getattr(runtime, "dt_s", None)):
            return None
        wrist = views[fit_camera]
        if _pixels(wrist, excluded)[2].any():
            return None
        rotations, sites = runtime.h.rm.site_pose(wrist.q[None])
        R, site = rotations[0], sites[0]
        gap = runtime.h.rb.measured_opening(wrist.q)
        pad = runtime.motion._pad_component(R, site, gap, frames=list(views.values()))
        if len(pad) < 24 or pad[:, 2].min() <= runtime.h.table_z + .019:
            return None
        source = local @ R.T + site
        _, index = np.unique(np.floor(source/.0018).astype(int), axis=0, return_index=True)
        hand = np.eye(4)
        hand[:3,:3], hand[:3,3] = R, site
        # The earlier image and optical flow seed the second *absolute* shape fit.
        # Each fit independently needs geometric rank, support and visible empty-space consistency.
        initial = np.eye(4) if not poses else optical_T @ poses[0] @ np.linalg.inv(hand)
        fit = _in_hand_pose(wrist, pad, source[index], pigment[index], initial, excluded)
        if fit is None:
            return None
        poses.append(fit[0] @ hand)
        dense.append((transform_points(fit[0], source), pigment))
        quality.append(dict(visible_support=fit[1], median_plane_error_m=fit[2]))
    independently_moved = transform_points(optical_T, dense[0][0])
    disagreement = float(np.linalg.norm(dense[1][0]-independently_moved, axis=1).max())
    if disagreement > .004:
        return None
    # The other view must identify the same side at *both* calibrated poses.
    # Preserve occluded/unmatched candidates unless each can be tied to the same
    # historical material. The caller also checks independent prompt masks,
    # changed-vs-static head imagery and observed depth on both sides of time.
    delta = poses[1] @ np.linalg.inv(poses[0])
    origin = transform_points(np.linalg.inv(delta), points)
    birth_deviation = _material_distance(old_patch, _chroma(part._colors), dense[0])
    if birth_deviation is None:
        return None
    deviations = []
    initial_material = transform_points(np.linalg.inv(poses[0]), old_patch)
    color_index = cKDTree(initial_material)
    for view, observed, shape, absolute in zip((before, after), (origin, points), dense, poses):
        frame = view[verifier]
        x, y, visible = _pixels(frame, observed)
        if visible.sum() < 12:
            return None
        # A hidden sample carries the colour at its registered source. Its current
        # occluder's colour cannot establish load membership.
        canonical = transform_points(np.linalg.inv(absolute), observed)
        nearest = color_index.query(canonical)[1]
        colors = _chroma(part._colors[nearest]).copy()
        colors[visible] = _chroma(frame.rgb[y[visible], x[visible]] / 255.)
        error = _material_distance(observed, colors, shape)
        if error is None:
            return None
        deviations.append(error)
    return delta, dict(method="pregrasp_two_view_shape", pregrasp_points=len(local), absolute_fits=quality,
                       absolute_flow_disagreement_m=disagreement, capture_surface_residual_m=birth_deviation,
                       max_pigment_surface_residual_m=deviations)
