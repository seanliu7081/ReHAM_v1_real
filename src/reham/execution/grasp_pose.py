"""Register pregrasp material to the wrist exposure while a measured grasp persists."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from reham.geometry import inv_T, make_T, transform_points
from reham.world.scene import voxel_down
from .motion import REGISTRATION_VOXEL
from .payload_fit import _subpixel_points
from .slip import _in_hand_pose
from reham.world.stereo import _fit
from reham.world.tracker import _chroma, _contradicts_depth, _supported_depth
from reham.perception.frames import Frame
from reham.perception.evidence import association_view, calibrated_pair, independent_pair, raw_frame


@dataclass(frozen=True)
class RegisteredGraspPose:
    step: int
    world_from_material: np.ndarray
    surface: cKDTree
    colors: np.ndarray
    visible_support: float
    median_plane_error_m: float
    wrist: Frame | None = None

    def seed_exclusion(self, old, new, seeds, previous):
        return load_seed_mask(old, new, seeds, previous, self)


def _surface_evidence(frame, points, colors):
    uv, depth = frame.project(points)
    h, w = frame.depth.shape
    x, y = np.floor(np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1)).astype(int).T
    inside = (depth > .02) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    world, valid = _subpixel_points(frame, np.column_stack((x, y)))
    observable = inside & valid & (frame.depth[y, x] >= depth - .003)
    matched = (observable & (np.linalg.norm(world - points, axis=1) < .003)
               & (np.linalg.norm(_chroma(frame.rgb[y, x] / 255.) - colors, axis=1) < .085))
    return matched, observable


def _contradicts_motion(old, new, rc, transport):
    """A reciprocal optical correspondence on two observed surfaces vetoes incompatible motion."""
    import cv2

    xy = rc[:, ::-1].astype(np.float32).reshape(-1, 1, 2)
    first = cv2.cvtColor(old.rgb, cv2.COLOR_RGB2GRAY)
    last = cv2.cvtColor(new.rgb, cv2.COLOR_RGB2GRAY)
    params = dict(winSize=(15, 15), maxLevel=3)
    before, status, _ = cv2.calcOpticalFlowPyrLK(last, first, xy, None, **params)
    after, back_status, _ = cv2.calcOpticalFlowPyrLK(first, last, before, None, **params)
    p0, v0 = _subpixel_points(old, before[:, 0])
    p1, v1 = _subpixel_points(new, xy[:, 0])
    usable = v0 & v1 & status[:, 0].astype(bool) & back_status[:, 0].astype(bool)
    usable &= np.linalg.norm(after[:, 0] - xy[:, 0], axis=1) < .6
    u, v = before[:, 0].T
    h, w = old.depth.shape
    usable &= (u > 2) & (u < w - 3) & (v > 2) & (v < h - 3)
    ids = np.flatnonzero(usable)
    usable[ids] &= _supported_depth(old, ~old.robot_mask, p0[ids]) & _supported_depth(new, ~new.robot_mask, p1[ids])
    predicted = transform_points(transport, p0)
    error = np.linalg.norm(predicted - p1, axis=1)
    return usable & (error > .003) & (error > .5 * np.linalg.norm(predicted - p0, axis=1))


def load_seed_mask(old, new, seeds, previous, current):
    """Return individually observed load pixels solely for new motion seed selection."""
    owned = np.zeros_like(seeds)
    if (previous.step != old.step or current.step != new.step or old.depth.shape != new.depth.shape
            or old.name != new.name or (previous.wrist is not None and not independent_pair(old, previous.wrist))):
        return owned
    world, rc = new.backproject(seeds & ~new.robot_mask)
    if not len(world):
        return owned
    colors = _chroma(new.rgb[tuple(rc.T)] / 255.)
    neighbors = current.surface.query_ball_point(world, .003)
    matches = [bool(indices) and (np.linalg.norm(current.colors[indices] - color, axis=1) < .085).any()
               for indices, color in zip(neighbors, colors)]
    ids = np.flatnonzero(matches)
    if not len(ids):
        return owned
    world, colors, rc = world[ids], colors[ids], rc[ids]
    transport = current.world_from_material @ inv_T(previous.world_from_material)
    past = transform_points(inv_T(transport), world)
    moving = np.zeros(len(world), bool)
    ambiguous = np.zeros(len(world), bool)
    static_observable = np.zeros(len(world), bool)
    for frame in (raw_frame(old), previous.wrist):
        if frame is None:
            continue
        matching_origin, _ = _surface_evidence(frame, past, colors)
        stationary, observable = _surface_evidence(frame, world, colors)
        moving |= matching_origin
        static_observable |= observable
        ambiguous |= stationary | _contradicts_depth(frame, past)
    eligible = np.flatnonzero(moving & static_observable & ~ambiguous)
    if len(eligible):
        eligible = eligible[~_contradicts_motion(old, new, rc[eligible], transport)]
        owned[tuple(rc[eligible].T)] = True
    return owned


def _current_pad_contact(frames, tree, colors, rotation, site, gap, geom):
    """Require both material faces, fresh matching pad-region returns, and no visible free face."""
    local = (tree.data - site) @ rotation
    near = ((abs(local[:, 1]) <= geom["pad_y"] + .004)
            & (local[:, 2] >= geom["pad_z"][0] - .004)
            & (local[:, 2] <= geom["pad_z"][1] + .004))
    for sign in (-1, 1):
        face = tree.data[near & (sign * local[:, 0] > 0) & (abs(local[:, 0] - sign * gap / 2) < .003)]
        if len(np.unique(np.floor(face / .002), axis=0)) < 3:
            return False
        if any(_contradicts_depth(frame, face).any() for frame in frames):
            return False

    # Evaluate image stencils on the original raster. Robot boundaries and blended
    # foreground/background pixels cannot establish a point in the finger volume.
    corners = np.array(list(product(
        (-gap / 2 - .015, gap / 2 + .015), (-geom["pad_y"] - .009, geom["pad_y"] + .009),
        (geom["pad_z"][0] - .009, geom["pad_z"][1] + .009),
    ))) @ rotation.T + site
    contact_points = []
    for frame in frames:
        uv, z = frame.project(corners)
        h, w = frame.depth.shape
        if np.all(z > .03):
            lo = np.maximum(0, np.floor(uv.min(0)).astype(int) - 4)
            hi = np.minimum([w, h], np.ceil(uv.max(0)).astype(int) + 5)
            if np.any(hi <= lo):
                continue
            roi = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        else:
            roi = np.s_[:, :]
        valid = np.zeros_like(frame.robot_mask)
        depth = frame.depth[roi]
        valid[roi] = ndimage.binary_erosion(~frame.robot_mask[roi], iterations=2)
        valid[roi] &= ndimage.maximum_filter(depth, 5) - ndimage.minimum_filter(depth, 5) <= .0035
        samples, rc = frame.backproject(valid)
        coordinates = (samples - site) @ rotation
        pad = ((abs(coordinates[:, 0]) <= gap / 2 + .015)
               & (abs(coordinates[:, 1]) <= geom["pad_y"] + .009)
               & (coordinates[:, 2] >= geom["pad_z"][0] - .009)
               & (coordinates[:, 2] <= geom["pad_z"][1] + .009))
        samples, rc = samples[pad], rc[pad]
        rgb = _chroma(frame.rgb[tuple(rc.T)] / 255.)
        for point, candidates, color in zip(samples, tree.query_ball_point(samples, .0035), rgb):
            if candidates and (np.linalg.norm(colors[candidates] - color, axis=1) <= .085).any():
                contact_points.append(point)
    return len(contact_points) >= 3 and len(np.unique(np.floor(np.asarray(contact_points) / .002), axis=0)) >= 3


class GraspPoseTracker:
    """Each exposure needs a fresh absolute fit; the last positive shape supplements collision occupancy."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.material = None
        self.close_step = None
        self.conservative_local = None
        self._offset = np.eye(4)
        self._step = -1
        self._local = self._index = None
        self._poses = []

    def discovery_pair(self, old, new):
        if len(self._poses) == 2 and (self._poses[0].step, self._poses[1].step) == (old.step, new.step):
            return tuple(self._poses)
        return None

    def observe(self, runtime, head, wrist):
        pose = self._fit_exposure(runtime, head, wrist)
        if pose is None:
            pose = self._reacquire_secured(runtime, head, wrist)
        if pose is None:
            self._poses.clear()
        elif self._poses and self._poses[-1].step == pose.step:
            self._poses[-1] = pose
        else:
            self._poses = self._poses[-1:] + [pose]
        return pose

    def _reacquire_secured(self, runtime, head, wrist):
        """Retry an uncertain secured load with calibrated rays and the original hand-relative seed."""
        robot = getattr(runtime.h, "rb", None)
        if (runtime.opening_active or not runtime.secured_grip or self._local is None
                or np.array_equal(self._offset, np.eye(4))
                or not calibrated_pair(runtime, head, wrist)
                or head.step != getattr(robot, "steps", None)):
            return None
        previous = self._offset
        self._offset = np.eye(4)
        pose = None
        try:
            pose = self._fit_exposure(runtime, association_view(head), association_view(wrist))
            return pose
        finally:
            if pose is None:
                self._offset = previous

    def confirm_close(self, runtime, head, wrist):
        """Use fresh, synchronized pad geometry when a closing hand has occluded its tracked anchor."""
        gaps = runtime.motion.gaps
        if (runtime.motion.gap_floor is None or len(gaps) < 5 or min(gaps) <= .002
                or np.ptp(gaps) > .0006 or head.step != runtime.h.rb.steps
                or head.step <= runtime.close_step or runtime.h.rb.measured_opening(wrist.q, conservative=True) <= .0008):
            return None
        return self._fit_exposure(runtime, head, wrist, confirm_close=True)

    def _fit_exposure(self, runtime, head, wrist, *, confirm_close=False):
        if runtime.opening_active:
            return None
        material = runtime.grip_material
        if material is not self.material or runtime.close_step != self.close_step:
            self.reset()
            self.material = material
            self.close_step = runtime.close_step
        motion = runtime.motion
        if (material is None or material.surface.n < 32 or motion.close_pose is None
                or motion.gripper_command != "close" or not calibrated_pair(runtime, head, wrist)
                or head.step != wrist.step or head.step < self._step or not np.allclose(head.q, wrist.q, rtol=0, atol=1e-7)):
            return None
        self._step = head.step
        geom = runtime.h.gripper_geom
        gap = runtime.h.rb.measured_opening(wrist.q)
        if gap <= .002 or (runtime.secured_grip and gap > runtime.secured_grip[1] + .0025):
            return None
        if self._local is None:
            close_rotation, close_site = motion.close_pose
            self._local = (material.surface.data - close_site) @ close_rotation
            self._index = np.unique(np.floor(self._local / .0018), axis=0, return_index=True)[1]

        # Rendering masks may already contain a hand-rigid approximation of the
        # load. Only actual robot pixels occlude a material registration.
        head, wrist = raw_frame(head), raw_frame(wrist)
        rotations, sites = runtime.h.rm.site_pose(wrist.q[None])
        rotation, site = rotations[0], sites[0]
        hand = make_T(rotation, site)
        full_source = transform_points(hand, self._local)
        source, colors = full_source[self._index], material.colors[self._index]
        seed = hand @ self._offset @ inv_T(hand)
        fit = _fit(wrist, source, colors, seed, max_iterations=14)
        if fit is None or fit[1] < .65:
            pad = motion._pad_component(rotation, site, gap, frames=(head, wrist))
            if len(pad) < 32:
                return None
            fit = _in_hand_pose(wrist, pad, source, colors, seed, np.empty((0, 3)))
        if fit is None or fit[1] < .65:
            return None
        correction, support, error = fit
        pose = correction @ hand
        if not (runtime.secured_grip or confirm_close):
            # The closing sequence may warm-start registration before contact is established.
            self._offset = inv_T(hand) @ pose
            return None
        tree = cKDTree(transform_points(pose, self._local))
        if confirm_close and np.median(np.linalg.norm(tree.data - material.surface.data, axis=1)) > .015:
            return None
        if not _current_pad_contact((head, wrist), tree, material.colors, rotation, site, gap, geom):
            return None
        # Keep the most recently verified shape available to the collision guard
        # through visual dropout. Callers retain the native attachment envelope.
        self._offset = inv_T(hand) @ pose
        self.conservative_local = voxel_down((tree.data - site) @ rotation, REGISTRATION_VOXEL)
        return RegisteredGraspPose(head.step, pose, tree, material.colors, float(support), float(error), wrist)
