"""Verify newly exposed returns against two earlier observations of a moving load."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from reham.perception.evidence import association_view, calibrated_pair, center_sampled, raw_frame
from reham.perception.frames import Frame, exposure
from reham.world.tracker import _chroma, _contradicts_depth
from .motion import observed_surface


def _border(shape, xyz, rc, seed):
    """Only immediate raster neighbours within one 8 mm 3-D link qualify."""
    index = np.full(shape, -1, int)
    index[tuple(rc[seed].T)] = np.flatnonzero(seed)
    cells = rc[:, None] + np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    valid = ((cells >= 0) & (cells < shape)).all(2)
    neighbors = index[tuple(np.where(valid[:, :, None], cells, 0).transpose(2, 0, 1))]
    linked = np.linalg.norm(xyz[neighbors] - xyz[:, None], axis=2) <= .008
    return ~seed & (valid & (neighbors >= 0) & linked).any(axis=1)


def _match_surface(frame, target, rgb, native=None, current_rays=None):
    """At a slanted silhouette nearest-pixel distance alone cannot separate parallel walls."""
    uv, z = frame.project(target)
    height, width = frame.depth.shape
    good = ((z > .03) & (uv[:, 0] >= 4) & (uv[:, 0] < width-4)
            & (uv[:, 1] >= 4) & (uv[:, 1] < height-4))
    if not good.any():
        return good
    mask = np.zeros_like(frame.robot_mask)
    mask[tuple(uv[good, ::-1].astype(int).T)] = True
    world, rc = frame.backproject(ndimage.maximum_filter(mask, 11) & ~frame.robot_mask)
    if not len(world):
        return np.zeros_like(good)
    distance, nearest = cKDTree(world).query(target)
    if native is not None:
        direct = native.query(world, distance_upper_bound=.003)[0] < .003
        if direct.sum() < 3:
            return np.zeros_like(good)
        good &= (direct | _border(frame.depth.shape, world, rc, direct))[nearest]
    color = frame.rgb[tuple(rc[nearest].T)].astype(float)
    good &= ((distance < .004) & (abs(color-rgb).max(1) < 22)
             & (np.linalg.norm(_chroma(color/255.) - _chroma(rgb/255.), axis=1) < .06))
    ix = np.flatnonzero(good)
    if not len(ix):
        return good
    # Fit local height over the two principal tangent directions. A full
    # quadratic represents gentle curvature without assuming a particular solid.
    index = np.full(frame.depth.shape, -1, int)
    index[tuple(rc.T)] = np.arange(len(world))
    cells = rc[nearest[ix], None] + np.mgrid[-3:4, -3:4].reshape(2, -1).T
    inside = ((cells >= 0) & (cells < [height, width])).all(2)
    indices = index[tuple(np.where(inside[:, :, None], cells, 0).transpose(2, 0, 1))]
    center = world[nearest[ix]]
    patch = world[indices] - center[:, None]
    valid = inside & (indices >= 0) & (np.linalg.norm(patch, axis=2) < .012)
    patch[~valid] = 0.
    count = valid.sum(axis=1)
    variance, axes = np.linalg.eigh((patch.transpose(0, 2, 1) @ patch) / count[:, None, None])
    n, u, v = (patch @ axes).transpose(2, 0, 1)
    design = np.stack((valid, u, v, u*u, u*v, v*v), axis=2)
    fit = (np.linalg.pinv(design) @ n[:, :, None])[:, :, 0]
    residual = (design @ fit[:, :, None])[:, :, 0] - n
    error = np.sqrt((residual**2).sum(1) / count)
    n, u, v = ((target[ix] - center)[:, None] @ axes)[:, 0].T
    offset = n - (fit * np.stack((u*0+1, u, v, u*u, u*v, v*v), axis=1)).sum(1)
    # Bound error along the actual optical depth ray. At grazing incidence
    # even a small normal offset can hide a distinct foreground surface.
    du = fit[:, 1] + 2*fit[:, 3]*u + fit[:, 4]*v
    dv = fit[:, 2] + fit[:, 4]*u + 2*fit[:, 5]*v
    normal = (axes @ np.stack((u*0+1, -du, -dv), axis=1)[:, :, None])[:, :, 0]
    ray = (target[ix] - frame.T_wc[:3, 3]) / z[ix, None]
    slope = abs((normal*ray).sum(1))
    if current_rays is not None:
        # At a silhouette the two cameras can see the same face at very
        # different angles. A nearby wall must fail in either ray direction.
        slope = np.minimum(slope, abs((normal*current_rays[ix]).sum(1)))
    good[ix] = ((count >= 12) & (variance[:, 1] > .0005**2) & (np.linalg.matrix_rank(design) == 6)
                & (error < .00008) & (slope > .05) & (abs(offset) < .0005*slope))
    return good


@dataclass
class CarriedPatch:
    """A point track accepted during flight can nominate one adjacent row of new pixels."""

    views: tuple
    rotations: np.ndarray
    sites: np.ndarray
    surface: cKDTree
    load: int
    close_step: int
    opening: float

    @classmethod
    def from_track(cls, runtime, first, second, rotations, sites, local_old, local_now):
        h = runtime.h
        if (runtime.release_machine.state != "HELD" or h.checker.attached is None or h.held is None
                or runtime.close_step is None or not runtime.close_step < first.step < second.step
                or first.name != second.name or first.name != runtime.camera_pair[0]
                or exposure(first, runtime.dt_s) >= exposure(second, runtime.dt_s)
                or np.linalg.norm(sites[1]-sites[0]) < .008 or len(local_now) < 12):
            return None
        # Confirm contact with the native *measured* model before incorporating
        # this extension into its collision geometry.
        native = cKDTree(observed_surface(h.checker.attached))
        if min(np.count_nonzero(native.query(x)[0] < .004) for x in (local_old, local_now)) < 12:
            return None
        if np.quantile(np.linalg.norm(local_old-local_now, axis=1), .90) > .002:
            return None
        opening = h.held_width
        if not (opening > .002 and all(abs(h.rb.measured_opening(f.q)-opening) <= .0015
                                       for f in (first, second))):
            return None
        return cls((association_view(first), association_view(second)), rotations.copy(), sites.copy(), cKDTree(local_now),
                   h.held, runtime.close_step, opening)

    def mask(self, runtime, head, wrist):
        h = runtime.h
        if (runtime.release_machine.state != "HELD" or runtime.motion.gripper_command != "close"
                or h.held != self.load or runtime.close_step != self.close_step
                or h.checker.attached is None or h.rb.steps != head.step
                or head.step <= self.views[1].step or not calibrated_pair(runtime, head, wrist)
                or not 0 < exposure(head, runtime.dt_s) - exposure(self.views[1], runtime.dt_s) <= .4
                or not abs(h.rb.measured_opening(head.q)-self.opening) <= .0015):
            return None
        R, p = h.rb.eef_pose()
        head, wrist = association_view(head), association_view(wrist)
        projected = self.surface.data @ R.T + p
        uv, z = head.project(projected)
        height, width = head.depth.shape
        inside = (z > .03) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        roi = np.zeros_like(head.robot_mask)
        roi[tuple(uv[inside, ::-1].astype(int).T)] = True
        xyz, rc = head.backproject(ndimage.maximum_filter(roi, 9) & ~head.robot_mask)
        local = (xyz-p) @ R
        distance = self.surface.query(local)[0]
        # No iterative dilation. Each proposed return must directly touch a
        # measured seed on this raster and also stay within the 8 mm depth link.
        adjacent = _border(roi.shape, xyz, rc, distance < .003)
        adjacent &= _contradicts_depth(self.views[0], xyz) & ~_contradicts_depth(raw_frame(wrist), xyz)
        rgb = head.rgb[tuple(rc.T)].astype(float)
        for frame, rotation, site in zip(self.views, self.rotations, self.sites):
            if not adjacent.any():
                return None
            points = local[adjacent] @ rotation.T + site
            adjacent[adjacent] &= _match_surface(frame, points, rgb[adjacent])
        if np.count_nonzero(adjacent) < 3:
            return None
        mask = np.zeros_like(roi)
        mask[tuple(rc[adjacent].T)] = True
        return mask


@dataclass
class _HeldView:
    """A small calibrated crop from an existing tracking exposure."""
    frame: Frame
    rotation: np.ndarray
    site: np.ndarray
    model: cKDTree
    time: float


class HeldHistory:
    """Two independent, earlier views can corroborate a sparse boundary at a later map update."""

    def __init__(self):
        self.views = deque(maxlen=6)
        self.key = None

    @staticmethod
    def _key(runtime, head):
        state, h = runtime.release_machine, runtime.h
        if (state.state != "HELD" or state.last_committed != "close"
                or state.last_committed_step is None or state.last_committed_step >= head.step
                or h.held is None or h.checker.attached is None or h.checker.attached.oid != h.held
                or runtime.motion.gripper_command != "close"
                or head.name != runtime.camera_pair[0] or h.rb.steps != head.step):
            return None
        gap = h.rb.measured_opening(head.q)
        if not (gap > .002 and abs(gap-h.held_width) <= .0015):
            return None
        return h.held, state.last_committed_step, h.held_width

    def remember(self, runtime, head):
        key = self._key(runtime, head)
        if self.key != key:
            self.views.clear()
            self.key = key
        if key is None or (self.views and self.views[-1].frame.step >= head.step):
            return
        h = runtime.h
        model = h.checker.attached.model_site
        if model is None or len(model) < 12:
            return
        rotation, site = h.rb.eef_pose()
        if self.views and np.linalg.norm(site-self.views[-1].site) < .008:
            return
        world = model @ rotation.T + site
        uv, z = head.project(world)
        uv = uv[(z > .03) & np.isfinite(uv).all(axis=1)]
        if not len(uv):
            return
        x, y = np.maximum(0, np.floor(uv.min(0)).astype(int) - 12)
        end_x, end_y = np.minimum(head.depth.shape[::-1], np.ceil(uv.max(0)).astype(int) + 13)
        if x >= end_x or y >= end_y:
            return
        roi = np.s_[y:end_y, x:end_x]
        K = head.K.copy()
        K[:2, 2] -= [x, y]
        cropped = raw_frame(head)
        # Cropping translates the principal point without resampling. Verify
        # the native shape before replacing the calibrated sensor extent.
        cropped.meta["metric_center"] = center_sampled(head)
        cropped.meta.pop("native_shape", None)
        if "edge_mask" in cropped.meta:
            cropped.meta["edge_mask"] = cropped.meta["edge_mask"][roi].copy()
        cropped = replace(cropped, K=K, depth=head.depth[roi].copy(), rgb=head.rgb[roi].copy(),
                          robot_mask=head.robot_mask[roi].copy())
        self.views.append(_HeldView(association_view(cropped), rotation.copy(), site.copy(), cKDTree(world),
                                    exposure(head, runtime.dt_s)))

    def mask(self, runtime, head, wrist, prior_views):
        if (len(self.views) < 2 or self.key != self._key(runtime, head)
                or not calibrated_pair(runtime, head, wrist)):
            return None
        h = runtime.h
        rotation, site = h.rb.eef_pose()
        now = exposure(head, runtime.dt_s)
        # Limit accumulation of unobserved slip. Only the four most recent
        # moving views within four observation intervals can vote.
        policy = getattr(h, "policy", None)
        window = 4 * getattr(policy, "quiet_interval_s", .4)
        older = [v for v in self.views if v.frame.step < head.step and 0 < now-v.time <= window
                 and np.linalg.norm(v.site-site) > .008][-4:]
        if len(older) < 2:
            return None
        head, wrist = association_view(head), association_view(wrist)
        # Start from the direct measured model, never a hull, past mask or guard extension.
        from .payload import held_surface_mask
        model = h.checker.attached.model_site
        if model is None or len(model) < 12:
            return None
        seed = held_surface_mask(head, model @ rotation.T + site)
        if seed.sum() < 12:
            return None
        xyz, rc = head.backproject(ndimage.binary_dilation(seed) & ~head.robot_mask)
        select = _border(head.depth.shape, xyz, rc, seed[tuple(rc.T)])
        xyz, rc = xyz[select], rc[select]
        if len(xyz) < 3:
            return None
        free = np.zeros(len(xyz), bool)
        for view in prior_views:
            if head.name in view and view[head.name].step < self.key[1]:
                free |= _contradicts_depth(view[head.name], xyz)
        select = free & ~_contradicts_depth(raw_frame(wrist), xyz)
        xyz, rc = xyz[select], rc[select]
        if len(xyz) < 3:
            return None
        local = (xyz-site) @ rotation
        rgb = head.rgb[tuple(rc.T)].astype(float)
        local_rays = ((xyz-head.T_wc[:3, 3]) / head.depth[tuple(rc.T)][:, None]) @ rotation
        hits = []
        confirmed = np.zeros(len(xyz), bool)
        for old in reversed(older):
            target = local @ old.rotation.T + old.site
            moved = np.linalg.norm(target-xyz, axis=1) > .008
            accepted = _match_surface(old.frame, target, rgb, old.model, local_rays @ old.rotation.T) & moved
            if accepted.sum() < 3:
                continue
            for previous, points, valid in hits:
                if previous.time == old.time:
                    continue
                both = valid & accepted & (np.linalg.norm(points-target, axis=1) > .008)
                if both.sum() >= 3:
                    confirmed |= both
            hits.append((old, target, accepted))
        if not confirmed.any():
            return None
        mask = np.zeros_like(seed)
        mask[tuple(rc[confirmed].T)] = True
        return mask
