"""Transfer a visibly released load from the moving gripper to its own scene track."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from reham.world.scene import voxel_down
from reham.perception.evidence import independent_pair, matches_capture, raw_frame
from reham.perception.frames import exposure
from .visual_payload import _pixels
from reham.world.tracker import _chroma, _contradicts_depth


@dataclass
class ReleaseMeasurement:
    points: np.ndarray
    colors: np.ndarray
    masks: tuple
    translation: np.ndarray
    fitted: np.ndarray
    pad_clearance: float
    step: int
    time_s: float
    cameras: tuple[str, str]


class OpeningLoad:
    def __init__(self, local, palettes, opening, rotation, site, step, source_ids, carrier):
        self.local = voxel_down(local, 0.002)
        self.palettes = palettes
        self.opening = opening
        self.previous = None
        self.last_step = -1
        self.start_step = step
        self.source_ids = frozenset(source_ids)
        self.rotation, self.site = rotation.copy(), site.copy()
        self.carrier = carrier
        self.carrier_start = None if carrier is None else carrier.measured_transform.copy()
        self.sparse_views = ()
        self.opening_views = ()

    @classmethod
    def capture(
        cls, local, rotation, site, opening, frames, source_colors=None, source_ids=(), carrier=None
    ):
        world = site + local @ rotation.T
        samples = []
        for frame in frames:
            x, y, seen = _pixels(frame, world)
            samples.append(
                _chroma(frame.rgb[y[seen], x[seen]].astype(float) / 255.0) if seen.sum() >= 12 else None
            )
        visible = [colors for colors in samples if colors is not None]
        # When the closed jaws covered one camera, the other still gives a
        # positively observed material appearance. Both current views must pass
        # the independent shape, occlusion and ray checks after opening.
        palettes = None
        if source_colors is not None and len(source_colors) >= 12:
            # At the open site the closed jaws can put the destination surface
            # within one depth tolerance of the load. Its color is not part of
            # the independently observed source material acquired at grasp time.
            source_palette = cKDTree(np.unique(np.round(source_colors, 2), axis=0))
            palettes = [source_palette] * len(frames)
        elif visible:
            pooled = np.concatenate(visible)
            palettes = [
                cKDTree(np.unique(np.round(pooled if c is None else c, 2), axis=0)) for c in samples
            ]
        probe = cls(local, palettes, opening, rotation, site, frames[0].step, source_ids, carrier)
        probe.dt_s = getattr(frames[0], "dt_s", None)
        probe.cameras = tuple(f.name for f in frames) if len(frames) == 2 and independent_pair(*frames) else ()
        if probe.cameras and palettes:
            probe.opening_views = tuple(raw_frame(frame) for frame in frames)
        if 0 < len(probe.local) < 24:
            probe.sparse_views = tuple(frames)
        return probe

    def matches_capture(self, frames, q, step, dt_s):
        """Use the calibrated pair and verify both acquisition times."""
        return (len(frames) == 2 and tuple(f.name for f in frames) == self.cameras
                and step > self.start_step and matches_capture(frames, q, step, dt_s)
                and (not self.opening_views or matches_capture(
                    self.opening_views, self.opening_views[0].q, self.start_step, dt_s)))

    def _complete_sparse_prior(self, palettes):
        """Recover additional actual pre-open returns within 3 mm of measured grip material."""
        old = self.site + self.local @ self.rotation.T
        tree = cKDTree(old)
        confirmed = [self.local]
        for frame, palette in zip(self.sparse_views, palettes):
            x, y, seen = _pixels(frame, old)
            pixels = np.zeros(frame.depth.shape, np.uint8)
            pixels[y[seen], x[seen]] = 1
            neighborhood = cv2.dilate(pixels, np.ones((5, 5), np.uint8)).astype(bool)
            cloud, rc = frame.backproject(neighborhood & ~frame.robot_mask)
            if len(cloud):
                color = _chroma(frame.rgb[tuple(rc.T)] / 255.0)
                keep = (tree.query(cloud)[0] <= 0.003) & (palette.query(color)[0] < 0.048)
                confirmed.append((cloud[keep] - self.site) @ self.rotation)
        dense = voxel_down(np.vstack(confirmed), 0.002)
        if len(dense) >= 24:
            self.local, self.sparse_views = dense, ()

    def _fresh(self, anchor, step):
        dt = getattr(anchor._frame, "dt_s", None) or getattr(anchor, "dt_s", None) or self.dt_s
        return dt is not None and dt > 0 and 0 <= (step - anchor._frame.step) * dt <= .2 + 1e-9

    def search_pose(self, step):
        """The last release site, transported only by an independently measured, fresh carrier."""
        a = self.carrier
        if (
            a is None
            or a.state == "UNTRACKED"
            or a._frame is None
            or not self._fresh(a, step)
        ):
            return self.rotation, self.site
        delta = a.measured_transform @ np.linalg.inv(self.carrier_start)
        return delta[:3, :3] @ self.rotation, delta[:3, :3] @ self.site + delta[:3, 3]

    def remeasured_source(self, tracks, step):
        """An explicit new source measurement may supply missing appearance after occlusion."""
        for ident in sorted(self.source_ids):
            a = tracks.get(ident)
            if (
                a is None
                or a is self.carrier
                or a.state == "UNTRACKED"
                or a._capture is None
                or a._capture.step <= self.start_step
                or a._frame is None
                or a.mask is None
                or not self._fresh(a, step)
            ):
                continue
            xyz, rc = a._frame.backproject(a.mask & ~a._frame.robot_mask)
            if len(xyz) >= 24:
                colors = _chroma(a._frame.rgb[tuple(rc.T)] / 255.0)
                return cKDTree(np.unique(np.round(colors, 2), axis=0)), xyz
        return None

    def _component(self, frame, palette, expected, expected_tree):
        # Look for each independently observed connected component close to the
        # measured pre-open shape. Never seed this from a container or its motion.
        lo, hi = expected.min(0) - 0.03, expected.max(0) + 0.03
        corners = np.array(np.meshgrid(*zip(lo, hi), indexing="ij")).reshape(3, -1).T
        uv, z = frame.project(corners)
        if np.any(z <= 0.02) or not np.isfinite(uv).all():
            return None
        h, w = frame.depth.shape
        x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, [w, h])
        if x1 <= x0 or y1 <= y0:
            return None
        region = np.zeros((h, w), bool)
        region[y0:y1, x0:x1] = True
        points, rc = frame.backproject(region & ~frame.robot_mask)
        if len(points) < 24:
            return None
        rgb = frame.rgb[tuple(rc.T)].astype(float) / 255.0
        near = np.all((points > lo) & (points < hi), axis=1)
        matching = near & (palette.query(_chroma(rgb))[0] < 0.048)
        mask = np.zeros((h, w), np.uint8)
        mask[tuple(rc[matching].T)] = 1
        count, labels = cv2.connectedComponents(mask)
        ids = labels[tuple(rc.T)]
        choices = []
        for index in range(1, count):
            take = ids == index
            if take.sum() < 24:
                continue
            xyz = points[take]
            if np.quantile(expected_tree.query(xyz)[0], 0.85) > 0.025:
                continue
            # A face on the far side of an occluder cannot nominate the load.
            if np.any(np.ptp(xyz, axis=0) > np.ptp(expected, axis=0) + 0.013):
                continue
            choices.append((xyz, rgb[take], labels == index))
        return choices[0] if len(choices) == 1 else None

    def measure_descent(self, frames, rotation, site, opening, *, reference_pose, tip_z):
        """Seed a second fit from newly occupied material below the observed opening.

        Each camera must independently observe the source and nominate a
        matching top height inside the transported footprint. The support
        contributes a search pose only. The original two-view registration,
        pad, settling and obstacle installation checks still apply.
        """
        if (not self.opening_views or not self.palettes or len(self.local) < 24 or tip_z is None
                or len(frames) != 2 or not independent_pair(*frames, self.dt_s)
                or tuple(f.name for f in frames) != self.cameras or frames[0].step <= self.start_step
                or not np.isfinite([opening, tip_z]).all() or opening < self.opening + .012
                or reference_pose is None):
            return None
        if self.carrier is not None and (self.carrier.state == "UNTRACKED" or self.carrier._frame is None
                or not self._fresh(self.carrier, frames[0].step)):
            return None
        ref_R, ref_p = reference_pose
        original = self.site + self.local @ self.rotation.T
        expected = ref_p + self.local @ ref_R.T
        in_hand = site + self.local @ rotation.T
        lo, hi = expected.min(0), expected.max(0)
        heights = []
        empty = np.zeros(len(self.local), bool)
        for old, current, palette in zip(self.opening_views, frames, self.palettes):
            if exposure(old, self.dt_s) >= exposure(current, self.dt_s):
                return None
            x, y, seen = _pixels(old, original)
            rgb = old.rgb[y[seen], x[seen]] / 255.
            source = palette.query(_chroma(rgb))[0] < .048
            if np.unique((x[seen] + old.depth.shape[1] * y[seen])[source]).size < 12:
                return None
            if _pixels(current, expected)[2].any() or _pixels(current, in_hand)[2].any():
                return None
            empty |= _contradicts_depth(current, expected)
            # Subsample only to nominate a height. Full resolution is used
            # below for every correspondence and all occupancy updates.
            xyz, rc = current.backproject(~current.robot_mask, stride=3)
            inside = (((xyz[:, :2] >= lo[:2] - .004) & (xyz[:, :2] <= hi[:2] + .004)).all(1)
                      & (xyz[:, 2] < hi[2] - .033))
            rgb = current.rgb[tuple(rc[inside].T)] / 255.
            z = xyz[inside, 2][palette.query(_chroma(rgb))[0] < .048]
            if len(z) < 12 or np.ptp(z) > hi[2] - lo[2] + .013:
                return None
            heights.append(z.max())
        if np.ptp(heights) > .004 or empty.mean() < .85:
            return None
        offset = np.array([0., 0., np.mean(heights) - hi[2]])
        obs = self.measure(frames, rotation, site, opening, reference_pose=(ref_R, ref_p + offset), tip_z=tip_z)
        if obs is None or abs(obs.translation[2]) > .004:
            return None
        # A similar item already below the load cannot establish a descent.
        # Transport the measured fit back into the original support frame.
        before = self.site + (obs.fitted - ref_p) @ ref_R @ self.rotation.T
        vacant = [_contradicts_depth(f, before) for f in self.opening_views]
        if min(v.mean() for v in vacant) < .20 or (vacant[0] | vacant[1]).mean() < .50:
            return None
        obs.translation += offset
        return obs

    def measure(self, frames, rotation, site, opening, *, reference_pose=None, source=None, tip_z=None):
        if (
            self.opening <= 0.002
            or len(frames) != 2
            or not independent_pair(*frames, self.dt_s)
            or tuple(frame.name for frame in frames) != self.cameras
            or not np.isfinite([self.opening, opening]).all()
            or frames[0].step <= self.start_step
            or opening < self.opening + 0.012
        ):
            return None
        palettes = self.palettes
        if palettes is None:
            if source is None:
                return None
            palettes = [source[0], source[0]]
        if self.sparse_views:
            self._complete_sparse_prior(palettes)
        if len(self.local) < 24:
            return None
        ref_R, ref_p = (rotation, site) if reference_pose is None else reference_pose
        expected = ref_p + self.local @ ref_R.T
        reference = cKDTree(expected)
        views = [
            self._component(frame, palette, expected, reference)
            for frame, palette in zip(frames, palettes)
        ]
        if any(v is None for v in views):
            return None
        # Both registered views must see the same surface in 3-D, not just a
        # similar-colored component at another depth. Require a spatial patch.
        head, wrist = [voxel_down(v[0], 0.002) for v in views]
        overlap = head[cKDTree(wrist).query(head)[0] < 0.004]
        if (
            len(overlap) < 12
            or np.linalg.svd(overlap - overlap.mean(0), compute_uv=False)[1] / len(overlap) ** 0.5
            < 0.002
        ):
            return None
        points = np.vstack([v[0] for v in views])
        observed = voxel_down(points, 0.002)
        tree = cKDTree(observed)
        if source is not None and np.quantile(tree.query(source[1])[0], 0.85) > 0.006:
            return None
        shift = 0.5 * (observed.min(0) + observed.max(0) - expected.min(0) - expected.max(0))
        for _ in range(6):
            q = expected + shift
            _, i = tree.query(q)
            shift += np.median(observed[i] - q, axis=0)
        if any(np.mean(_contradicts_depth(frames[1 - i], v[0])) > 0.01 for i, v in enumerate(views)):
            return None
        def corroborated(offset):
            # Newly visible faces must remain inside the old material envelope;
            # the complete old shape must still agree with both cameras' rays.
            in_old = (observed - ref_p - offset) @ ref_R
            excess = np.maximum(self.local.min(0) - in_old, in_old - self.local.max(0))
            placed = expected + offset
            return (np.linalg.norm(offset) <= 0.033 and np.max(excess) <= 0.004
                    and np.quantile(tree.query(placed)[0], 0.85) <= 0.006
                    and all(np.mean(_contradicts_depth(f, placed)) <= 0.025 for f in frames))

        if not corroborated(shift):
            # With a partially visible face, coordinate medians can stop short
            # of the measured material. Refine translation on inlier matches and
            # apply the same full-shape and bidirectional evidence checks.
            for _ in range(12):
                distances, indices = tree.query(expected + shift)
                support = distances <= 0.006
                if support.mean() < 0.85:
                    return None
                refined = np.mean(observed[indices[support]] - expected[support], axis=0)
                delta = np.linalg.norm(refined - shift)
                shift = refined
                if delta < 0.00005:
                    break
            if not corroborated(shift):
                return None
        fitted = expected + shift
        # Verify the entire old envelope and both clouds against the actual
        # aperture, or positive separation past the complete finger-tip extent.
        local = (np.vstack((fitted, observed)) - site) @ rotation
        clear = opening * 0.5 - np.max(np.abs(local[:, 0]))
        if tip_z is not None:
            clear = max(clear, np.min(local[:, 2]) - tip_z)
        if clear < 0.008:
            return None
        return ReleaseMeasurement(
            points,
            np.vstack([v[1] for v in views]),
            tuple(v[2] for v in views),
            shift,
            fitted,
            float(clear),
            frames[0].step,
            exposure(frames[0], self.dt_s),
            self.cameras,
        )

    def confirm(self, observation):
        old = self.previous
        self.previous = observation
        if observation is None or old is None:
            return None
        dt = observation.time_s - old.time_s
        if observation.step <= old.step or old.cameras != observation.cameras or not 0 < dt <= .25 + 1e-9:
            return None
        # A falling/sliding load requires further observation. Compare observed
        # world clouds, independently of the gripper or destination velocity.
        centers = [(p.points.min(0) + p.points.max(0)) * 0.5 for p in (old, observation)]
        delta = centers[1] - centers[0]
        if abs(delta[2]) > 0.003 or np.linalg.norm(delta) > 0.15 * dt + 0.002:
            return None
        return delta / dt

    def install(self, runtime, observation, frame, velocity):
        if (frame.name not in observation.cameras or frame.step != observation.step
                or abs(exposure(frame, self.dt_s) - observation.time_s) > 1e-7):
            return False
        ident = f"__released_{frame.step}"
        anchor = runtime.tracker.bind(
            ident, None, [frame], table_z=runtime.h.table_z, observation_mask=observation.masks[observation.cameras.index(frame.name)]
        )
        if anchor.state == "UNTRACKED":
            runtime.tracks.pop(ident, None)
            return False
        # Preserve previously guarded faces at their measured registration, as
        # well as the newly observed surfaces. Registration owns future updates.
        xyz = voxel_down(np.vstack((observation.fitted, observation.points)), 0.002)
        nearest = cKDTree(observation.points).query(xyz)[1]
        anchor._reference_surface = xyz
        anchor._geometry = np.c_[xyz, 0.024 * _chroma(observation.colors[nearest])]
        anchor.points = xyz
        anchor.live_points = voxel_down(observation.points, 0.002)
        anchor.ever_moved = True
        anchor.independent_release = True
        anchor.release_step = int(frame.step)
        if self.carrier is not None:
            anchor.support_id = self.carrier.anchor_id
        runtime.last_observed_release = (anchor.release_step, ident, getattr(anchor, "support_id", None))
        anchor.linear_velocity = velocity
        runtime.clear_grasp_material()
        runtime.h.log(
            "dyna_observed_release",
            anchor=ident,
            measured_opening_m=runtime.h.rb.finger_opening(),
            pad_clearance_m=observation.pad_clearance,
            visible_pixels={name: int(mask.sum()) for name, mask in zip(observation.cameras, observation.masks)},
            samples=len(xyz),
        )
        return True
