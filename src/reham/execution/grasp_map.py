"""Associate individual static-map RGB-D returns with a previously registered grasp."""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from reham.geometry import inv_T, transform_points
from .carried_face import FaceExposure, MeasuredFace, NORMAL_BASELINE_M, match_faces
from .grasp_pose import RegisteredGraspPose
from .carried_patch import CarriedPatch, HeldHistory
from .visual_payload import _pixels
from reham.world.tracker import _chroma, _contradicts_depth
from reham.perception.frames import Frame, exposure
from reham.perception.evidence import (association_view, calibrated_pair, independent_pair as _synchronized,
                                       matches_capture, raw_frame)


def _pose_for_pair(pose, first, second):
    if pose is None or pose.wrist is None or pose.step != first.step or not _synchronized(first, second):
        return False
    head, wrist = (first, second) if pose.wrist.name == second.name else (second, first)
    return (pose.wrist.name == wrist.name and _synchronized(head, pose.wrist)
            and np.allclose(pose.wrist.T_wc, wrist.T_wc, rtol=0, atol=1e-6)
            and np.allclose(pose.wrist.K, wrist.K, rtol=0, atol=1e-6))


def _stable_pixels(frame):
    depth = frame.depth
    visible = ndimage.binary_erosion(~frame.robot_mask, iterations=2)
    return visible & ((ndimage.maximum_filter(depth, 5) - ndimage.minimum_filter(depth, 5)) <= .0035)


@dataclass
class _Observation:
    """Reference pixels keep their own observed colors, positions and camera calibration."""
    frame: Frame
    points: cKDTree
    rc: np.ndarray

    @classmethod
    def from_frame(cls, frame):
        frame = association_view(frame)
        points, rc = frame.backproject(~frame.robot_mask)
        return cls(frame, cKDTree(points), rc)

    def foreground_color(self, rc):
        """A source at a depth edge must be photometrically distinguishable from its background."""
        # Evaluate unique source pixels once when a dense wrist acquisition revisits them.
        pixels, inverse = np.unique(rc, axis=0, return_inverse=True)
        result = np.ones(len(pixels), bool)
        image = self.frame
        height, width = image.depth.shape
        interior = ((pixels[:, 0] >= 2) & (pixels[:, 0] < height-2)
                    & (pixels[:, 1] >= 2) & (pixels[:, 1] < width-2))
        result[~interior] = False
        y, x = pixels.T
        visible_depth = np.where(image.robot_mask, -np.inf, image.depth)
        edge = ndimage.maximum_filter(visible_depth, 5)[y, x] > image.depth[y, x] + .008
        for i in np.flatnonzero(interior & edge):
            y, x = pixels[i]
            roi = np.s_[y-2:y+3, x-2:x+3]
            delta = image.depth[roi] - image.depth[y, x]
            valid = ~image.robot_mask[roi]
            foreground = valid & (abs(delta) < .008)
            foreground[2, 2] = False
            background = valid & (delta > .008)
            if foreground.sum() < 3 or background.sum() < 3:
                result[i] = False
                continue
            color = image.rgb[y, x].astype(float)
            fore = color - np.median(image.rgb[roi][foreground], axis=0)
            back = color - np.median(image.rgb[roi][background], axis=0)
            result[i] = (abs(fore).max() <= 22 and abs(back).max() > 22
                         and np.linalg.norm(fore) < .5*np.linalg.norm(back))
        return result[inverse]


def _matching_material(points, observed, original, past, previous, current):
    """Require the same pregrasp sample to explain both measured returns."""
    def matches(rows, indices):
        colors = current.colors[indices]
        return ((np.linalg.norm(colors - observed[rows, None], axis=2) < .085)
                & (np.linalg.norm(colors - original[rows, None], axis=2) < .085)
                & (np.linalg.norm(previous.surface.data[indices] - past[rows, None], axis=2) <= .004))

    # The usual single-pigment neighborhood needs one vectorized tree query.
    # Mixed or dense neighborhoods must be searched through the full 4 mm radius.
    distances, indices = current.surface.query(points, k=min(8, current.surface.n))
    indices = indices.reshape(len(points), -1)
    distances = distances.reshape(indices.shape)
    all_rows = np.arange(len(points))
    accepted = (matches(all_rows, indices) & (distances <= .004)).any(axis=1)
    more = np.flatnonzero(~accepted & (distances[:, -1] <= .004))
    for row, nearby in zip(more, current.surface.query_ball_point(points[more], .004)):
        if nearby:
            accepted[row] = matches(np.array([row]), np.asarray(nearby)[None]).any()
    return accepted


@dataclass
class _VerifiedReturns:
    step: int
    world: np.ndarray
    material: np.ndarray
    rgb: np.ndarray

    @classmethod
    def from_mask(cls, frame, mask, pose):
        points, rc = frame.backproject(mask)
        return cls(frame.step, points, transform_points(inv_T(pose.world_from_material), points),
                   frame.rgb[tuple(rc.T)].astype(float))

    def confirm_again(self, frame, other, pose, mask):
        """Reidentify a direct return only if both world and material coordinates still agree."""
        if not len(self.world):
            return
        x, y, visible = _pixels(frame, self.world)
        rows = np.flatnonzero(visible & ~mask[y, x])
        if not len(rows):
            return
        # Compare actual center rays in 3-D. At an oblique surface neighboring
        # pixels can have similar colors but correspond to widely separated material.
        rays = np.column_stack(((x[rows] + .5 - frame.K[0, 2]) / frame.K[0, 0],
                                (y[rows] + .5 - frame.K[1, 2]) / frame.K[1, 1], np.ones(len(rows))))
        camera_points = rays * frame.depth[y[rows], x[rows], None]
        world = transform_points(frame.T_wc, camera_points)
        predicted = transform_points(pose.world_from_material, self.material[rows])
        colors = frame.rgb[y[rows], x[rows]].astype(float)
        close = ((np.linalg.norm(world - self.world[rows], axis=1) < .00035)
                 & (np.linalg.norm(world - predicted, axis=1) < .002)
                 & (abs(colors - self.rgb[rows]).max(1) < 10))
        ids = np.flatnonzero(close)
        if len(ids):
            points = world[ids]
            distances, ix = pose.surface.query(points, distance_upper_bound=.004)
            pigment = pose.colors[np.minimum(ix, pose.surface.n - 1)]
            same = ((distances < .004) & (np.linalg.norm(_chroma(colors[ids] / 255.) - pigment, axis=1) < .085)
                    & ~_contradicts_depth(raw_frame(other), points))
            idx = rows[ids[same]]
            mask[y[idx], x[idx]] = True


@dataclass
class _MovingReturns:
    """External RGB-D samples identified against the original material at a measured hand pose."""
    step: int
    time_s: float
    site: np.ndarray
    world: np.ndarray
    local: np.ndarray
    colors: np.ndarray
    material_ids: np.ndarray
    rc: np.ndarray
    faces: tuple = ()

    @classmethod
    def measure(cls, runtime, head, wrist):
        h, material = runtime.h, runtime.grip_material
        motion = runtime.motion
        if (not runtime.secured_grip or runtime.opening_active or material is None
                or not material.surface.n or motion.close_pose is None or motion.gripper_command != "close"
                or h.checker.attached is None or head.step != h.rb.steps
                or not calibrated_pair(runtime, head, wrist)):
            return None
        gap = h.rb.measured_opening(head.q)
        if not (gap > .002 and abs(gap - runtime.secured_grip[1]) <= .0015):
            return None
        rotations, sites = h.rm.site_pose(head.q[None])
        rotation, site = rotations[0], sites[0]
        close_R, close_p = motion.close_pose
        if site[2] - close_p[2] < .012:
            return None
        head, wrist = association_view(head), association_view(wrist)

        # Project the measured material to bound the search. A projected silhouette
        # or the convex collision model alone grants no ownership.
        predicted = (material.surface.data - close_p) @ close_R @ rotation.T + site
        uv, z = head.project(predicted)
        uv = uv[(z > .03) & np.isfinite(uv).all(axis=1)]
        if not len(uv):
            return None
        lo = np.maximum(0, np.floor(uv.min(0)).astype(int) - 4)
        hi = np.minimum(head.depth.shape[::-1], np.ceil(uv.max(0)).astype(int) + 5)
        if np.any(hi <= lo):
            return None
        roi = np.zeros_like(head.robot_mask)
        roi[lo[1]:hi[1], lo[0]:hi[0]] = True
        world, rc = head.backproject(roi & ~head.robot_mask)
        local = (world - site) @ rotation
        pigment = _chroma(head.rgb[tuple(rc.T)] / 255.)
        d, i = material.surface.query(local @ close_R.T + close_p, k=4, distance_upper_bound=.004)
        samples = material.colors[np.minimum(i, material.surface.n-1)]
        matches = (d < .004) & (np.linalg.norm(samples - pigment[:, None], axis=2) < .085)
        pose = runtime.registered_grasp
        if pose is not None:
            # An independent fit can disprove the assumption of a rigid hold.
            if pose.step != head.step or pose.colors is not material.colors:
                return None
            fitted = pose.surface.data[np.minimum(i, material.surface.n-1)]
            matches &= np.linalg.norm(fitted - world[:, None], axis=2) < .004
        keep = matches.any(axis=1)
        keep[keep] &= ~_contradicts_depth(raw_frame(wrist), world[keep])
        if not keep.any():
            return None
        ids = np.where(matches[keep], i[keep], -1)
        faces = MeasuredFace.collect(head, wrist, world, rc, keep, rotation, site, gap)
        return cls(head.step, exposure(head, runtime.dt_s), site.copy(), world[keep], local[keep],
                   pigment[keep], ids, rc[keep], faces)

    def match(self, earlier, mask):
        """Confirm individual points moving with the measured grasp over a distinct baseline."""
        if earlier.step >= self.step or earlier.time_s >= self.time_s:
            return
        d, i = cKDTree(earlier.local).query(self.local)
        common = (self.material_ids[:, :, None] == earlier.material_ids[i, None, :])
        common &= self.material_ids[:, :, None] >= 0
        same = (common.any(axis=(1, 2)) & (d < .0008)
                & (np.linalg.norm(self.colors - earlier.colors[i], axis=1) < .06)
                & (np.linalg.norm(self.world - earlier.world[i], axis=1) > .008))
        # Count distinct observed samples from one earlier exposure. Two views
        # at one timestamp and repeated stationary observations cannot vote twice.
        if len(np.unique(i[same])) >= 3:
            mask[tuple(self.rc[same].T)] = True


class GraspMapEvidence:
    """Raw measurements used solely to mask the present camera exposure."""

    def __init__(self):
        self._background = deque(maxlen=8)
        self._reference = None
        self._views = {}
        self._direct_returns = {}
        self._transfer = deque(maxlen=12)
        self._extra_faces = deque(maxlen=12)
        self._sample_pose = None
        self._sample_key = None
        self._flight_patch = None
        self.held = HeldHistory()
        self._material = None

    def reset(self):
        self._background.clear()
        self._reference = None
        self._views.clear()
        self._direct_returns.clear()
        self._transfer.clear()
        self._extra_faces.clear()
        self._sample_pose = self._sample_key = None
        self._flight_patch = None
        self.held = HeldHistory()
        self._material = None

    def remember_background(self, head, wrist):
        """Retain synchronized pregrasp camera exposures taken while the hand was empty."""
        if self._reference is not None or not _synchronized(head, wrist):
            return
        if self._background and next(iter(self._background[-1].values())).step >= head.step:
            return
        self._background.append({f.name: association_view(f) for f in (head, wrist)})

    def begin_grasp(self, head, wrist, registered: RegisteredGraspPose):
        """Capture an independently registered, physically secured and lifted material surface."""
        if not _pose_for_pair(registered, head, wrist):
            return False
        if not registered.surface.n or len(registered.colors) != registered.surface.n:
            return False
        self._reference = registered
        self._direct_returns.clear()
        self._views = {f.name: _Observation.from_frame(f) for f in (head, wrist)}
        return True

    def can_compare(self, head, wrist):
        """The acquisition exposure is the reference, never its own corroboration."""
        return (self._reference is not None and head.step > self._reference.step
                and _synchronized(head, wrist))

    def remember_transfer(self, runtime, head, wrist):
        """Keep sparse samples from existing observations while the secured load moves."""
        if self._material is not runtime.grip_material:
            self._transfer.clear()
            self._material = runtime.grip_material
        if not self._transfer or self._sample_key != self.held.key:
            self._extra_faces.clear()
            self._sample_pose = None
            self._sample_key = self.held.key
        if not self._background or not runtime.secured_grip:
            return
        if self._transfer and self._transfer[-1].step >= head.step:
            return
        current = _MovingReturns.measure(runtime, head, wrist)
        if current is None:
            return
        self._sample_pose = current.step, current.site
        if not self._transfer or np.linalg.norm(current.site - self._transfer[-1].site) >= .002:
            self._transfer.append(current)
            while self._extra_faces and self._extra_faces[0].step < self._transfer[0].step:
                self._extra_faces.popleft()

    def sample_transfer(self, runtime):
        """Sample a moving, secured load between regular tracker updates.

        A narrow face may only resolve for a fraction of the normal travel
        needed for confirmation. Sample at half that distance, retaining only
        sparse planes. Neither this capture nor its timing refreshes a track.
        """
        if self._sample_pose is None or self._sample_key is None:
            return
        if (self.held.key != self._sample_key or self._material is not runtime.grip_material
                or not runtime.secured_grip or runtime.opening_active or runtime.motion.gripper_command != "close"
                or runtime.release_machine.state != "HELD"):
            self._extra_faces.clear()
            self._sample_pose = None
            return
        # Independent registration must be refreshed by the next normal observation.
        if runtime.registered_grasp is not None:
            return
        rb = runtime.h.rb
        step, previous = self._sample_pose
        if rb.steps <= step:
            return
        _, site = rb.eef_pose()
        if not np.isfinite(site).all() or np.linalg.norm(site - previous) < NORMAL_BASELINE_M / 2:
            return
        self._sample_pose = rb.steps, site.copy()
        q = rb.q()
        head, wrist = (runtime.h.capture(name) for name in runtime.camera_pair)
        if head is None or wrist is None or not matches_capture((head, wrist), q, rb.steps, runtime.dt_s):
            return
        if self.held._key(runtime, head) != self._sample_key:
            self._extra_faces.clear()
            self._sample_pose = None
            return
        sample = _MovingReturns.measure(runtime, head, wrist)
        if sample is not None:
            faces = tuple(f for f in sample.faces if len(f.rc) <= 4096 and f.undersampled())
            if faces and sum(len(f.rc) for f in faces) <= 4096:
                self._extra_faces.append(FaceExposure(sample.step, sample.time_s, faces))

    def remember_patch(self, runtime, first, second, rotations, sites, local_old, local_now):
        self._flight_patch = CarriedPatch.from_track(
            runtime, first, second, rotations, sites, local_old, local_now)

    def transfer_mask(self, runtime, head, wrist):
        mask = self._grasp_transfer_mask(runtime, head, wrist)
        border = self.held.mask(runtime, head, wrist, self._background)
        if border is not None:
            mask = border if mask is None else mask | border
        if self._flight_patch is not None:
            extra = self._flight_patch.mask(runtime, head, wrist)
            if extra is not None:
                mask = extra if mask is None else mask | extra
        return mask

    def _grasp_transfer_mask(self, runtime, head, wrist):
        """A previously hidden side needs positive free rays and earlier co-moving RGB-D returns."""
        if not self._transfer or self._material is not runtime.grip_material:
            return None
        current = _MovingReturns.measure(runtime, head, wrist)
        if current is None:
            return None
        mask = np.zeros_like(head.robot_mask)
        for earlier in self._transfer:
            current.match(earlier, mask)
        if current.faces:
            history = self._transfer
            if (self._extra_faces and self._sample_key == self.held._key(runtime, head)
                    and matches_capture((head, wrist), runtime.h.rb.q(), runtime.h.rb.steps, runtime.dt_s)):
                history = (*history, *self._extra_faces)
            match_faces(current, history, mask)
        if not mask.any():
            return None
        world, rc = head.backproject(mask)
        changed = np.zeros(len(world), bool)
        rgb = head.rgb[tuple(rc.T)].astype(float)
        for views in self._background:
            prior = views.get(head.name)
            if prior is None or prior.step >= runtime.close_step:
                continue
            x, y, _ = _pixels(prior, world)
            changed |= _contradicts_depth(prior, world) & (abs(prior.rgb[y, x].astype(float) - rgb).max(1) > 22)
        mask[tuple(rc[~changed].T)] = False
        return mask if mask.any() else None

    def surface_mask(self, frame, other, current: RegisteredGraspPose, native_world, *, opening=False):
        """Return precise raw pixels corroborated by material, native measurements and prior free rays."""
        mask = np.zeros(frame.depth.shape, bool)
        previous = self._reference
        if (opening or previous is None or current is None or native_world is None or not len(native_world)
                or not self._background or not _pose_for_pair(current, frame, other)
                or frame.name not in self._views or frame.step <= previous.step or previous.colors is not current.colors
                or current.surface.n != previous.surface.n):
            return mask
        reference = self._views[frame.name]
        if not reference.points.n:
            return mask

        points, rc = frame.backproject(_stable_pixels(frame))
        close = cKDTree(native_world).query(points, distance_upper_bound=.003)[0] < .003
        points, rc = points[close], rc[close]
        if not len(points):
            return mask

        # Static occupancy needs a positive counterexample at these world coordinates.
        # A formerly occluded point, or a similar-colored surface already there, is ambiguous.
        changed = np.zeros(len(points), bool)
        rgb = frame.rgb[tuple(rc.T)].astype(float)
        for pair in self._background:
            if frame.name not in pair:
                continue
            background = pair[frame.name]
            if background.step >= previous.step:
                continue
            x, y, _ = _pixels(background, points)
            changed |= (_contradicts_depth(background, points)
                        & (abs(background.rgb[y, x].astype(float) - rgb).max(1) > 22))
        changed &= ~_contradicts_depth(raw_frame(other), points)
        points, rc, rgb = points[changed], rc[changed], rgb[changed]
        if not len(points):
            return mask

        to_origin = previous.world_from_material @ inv_T(current.world_from_material)
        past = transform_points(to_origin, points)
        distance, nearest = reference.points.query(past)
        seen = _pixels(reference.frame, past)[2] & (distance < .003)
        rows = np.flatnonzero(seen)
        if not len(rows):
            return mask
        source_pixels = reference.rc[nearest[rows]]
        colors = _chroma(rgb[rows] / 255.)
        earlier = _chroma(reference.frame.rgb[tuple(source_pixels.T)] / 255.)
        same = ((np.linalg.norm(colors - earlier, axis=1) < .085)
                & reference.foreground_color(source_pixels))
        rows, colors, earlier = rows[same], colors[same], earlier[same]
        if len(rows):
            owned = _matching_material(points[rows], colors, earlier, reference.points.data[nearest[rows]],
                                       previous, current)
            mask[tuple(rc[rows[owned]].T)] = True
        return mask

    def calibrated_mask(self, frame, other, current, native_world, fitted_world):
        """Use independent identification and a single preceding verified camera exposure."""
        frame, other = association_view(frame), association_view(other)
        direct = self._calibrated_direct_mask(frame, other, current, native_world, fitted_world)
        history = self._direct_returns.setdefault(frame.name, deque(maxlen=2))
        if (self._reference is None or not _pose_for_pair(current, frame, other)
                or current.colors is not self._reference.colors or not current.surface.n):
            history.clear()
            return direct
        if history and frame.step < history[-1].step:
            return direct
        previous = next((h for h in reversed(history) if h.step < frame.step), None)
        # Store raw direct evidence before filling this exposure. A matched return
        # cannot nominate another one or repeatedly ratchet toward a nearby wall.
        if not history or history[-1].step < frame.step:
            history.append(_VerifiedReturns.from_mask(frame, direct, current))
        if previous is not None:
            previous.confirm_again(frame, other, current, direct)
        return direct

    def _calibrated_direct_mask(self, frame, other, current, native_world, fitted_world):
        """Identify connected material in center-ray imagery of the current grasp."""
        seeds = self.surface_mask(frame, other, current, native_world)
        previous = self._reference
        if (previous is None or not _pose_for_pair(current, frame, other) or not self._background
                or current.step <= previous.step or previous.colors is not current.colors
                or frame.name not in self._views or not self._views[frame.name].points.n or not len(fitted_world)):
            return seeds
        points, rc = frame.backproject(~frame.robot_mask)
        colors = frame.rgb[tuple(rc.T)].astype(float)
        pigments = _chroma(colors / 255.)
        distances, indices = current.surface.query(points, k=3, distance_upper_bound=.004)
        indices = np.minimum(indices, current.surface.n - 1)
        supported = ((distances < .004)
                     & (np.linalg.norm(current.colors[indices] - pigments[:, None], axis=2) < .085)).any(1)
        points, rc, colors, pigments = (array[supported] for array in (points, rc, colors, pigments))
        changed = np.zeros(len(points), bool)
        for pair in self._background:
            if frame.name not in pair:
                continue
            old = pair[frame.name]
            x, y, _ = _pixels(old, points)
            changed |= _contradicts_depth(old, points) & (abs(old.rgb[y, x].astype(float) - colors).max(1) > 22)
        changed &= ~_contradicts_depth(raw_frame(other), points)
        points, rc, colors, pigments = (array[changed] for array in (points, rc, colors, pigments))
        eligible = seeds.copy()
        eligible[tuple(rc.T)] = True

        # A seed needs a second raw exposure at the corresponding material point.
        on_shell = cKDTree(fitted_world).query(points, distance_upper_bound=.002)[0] < .002
        on_shell &= current.surface.query(points, distance_upper_bound=.0015)[0] < .0015
        points, rc, colors, pigments = (array[on_shell] for array in (points, rc, colors, pigments))
        if len(points):
            reference = self._views[frame.name]
            past = transform_points(previous.world_from_material @ inv_T(current.world_from_material), points)
            distance, idx = reference.points.query(past)
            earlier = reference.frame.rgb[tuple(reference.rc[idx].T)].astype(float)
            earlier_pigments = _chroma(earlier / 255.)
            same = ((distance < .002) & _pixels(reference.frame, past)[2]
                    & (abs(colors - earlier).max(1) < 22)
                    & (np.linalg.norm(pigments - earlier_pigments, axis=1) < .06))
            rows = np.flatnonzero(same)
            if len(rows):
                verified = _matching_material(points[rows], pigments[rows], earlier_pigments[rows],
                                              reference.points.data[idx[rows]], previous, current)
                seeds[tuple(rc[rows[verified]].T)] = True
        if not seeds.any():
            return seeds
        # A separate, parallel face can have identical pigment and remain within
        # the registration radius. Reject measured offsets from a locally resolved plane.
        candidates, rc = frame.backproject(eligible)
        _, ix = current.surface.query(candidates, k=min(16, current.surface.n))
        if current.surface.n >= 3:
            patch = current.surface.data[ix]
            center = patch.mean(axis=1)
            centered = patch - center[:, None]
            variance, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / patch.shape[1])
            normal_offset = abs(np.einsum("ni,ni->n", candidates-center, axes[:, :, 0]))
            offset = ((variance[:, 0] < .00008**2) & (variance[:, 1] > .00025**2)
                      & (normal_offset > .00050))
            seeds[tuple(rc[offset].T)] = False
            eligible[tuple(rc[offset].T)] = False
        return _connected_returns(frame, seeds, eligible) if seeds.any() else seeds


def _connected_returns(frame, seeds, eligible):
    """Connect raw pixels across smooth inverse-depth secants of the same color."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    y, x = np.nonzero(eligible)
    roi = np.s_[max(0, y.min()-2):y.max()+3, max(0, x.min()-2):x.max()+3]
    possible = eligible[roi]
    depth = frame.depth[roi]
    colors = frame.rgb[roi].astype(float)
    ids = np.arange(possible.size).reshape(possible.shape)
    edges = []
    for vertical in (False, True):
        on, z, rgb, index = ((possible.T, depth.T, colors.transpose(1, 0, 2), ids.T) if vertical else
                             (possible, depth, colors, ids))
        if on.shape[1] < 4:
            continue
        # Inverse range is affine on a pinhole image of a plane. Both endpoints
        # must fit their bracketing samples to avoid crossing a measured depth edge.
        deviation = abs(np.diff(1 / np.maximum(z, .003), n=2, axis=1)) * z[:, 1:-1]**2
        solid = (on[:, 1:-2] & on[:, 2:-1]
                 & (deviation[:, :-1] < .00030) & (deviation[:, 1:] < .00030)
                 & (abs(rgb[:, 1:-2] - rgb[:, 2:-1]).max(2) <= 22))
        edges.append((index[:, 1:-2][solid], index[:, 2:-1][solid]))
    if not edges:
        return seeds
    rows, cols = (np.concatenate(side) for side in zip(*edges))
    graph = coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(ids.size, ids.size)).tocsr()
    _, groups = connected_components(graph, directed=False)
    groups = groups.reshape(ids.shape)
    mask = seeds.copy()
    mask[roi] |= possible & np.isin(groups, np.unique(groups[seeds[roi]]))
    return mask
