"""Time-indexed swept-body certificates and phase-locked TRACE handoffs."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from reham.agent.budget import remaining_wall_s
from reham.agent.policy import fingerprint
from reham.world.dynamics import requires_prediction
from reham.geometry import inv_T, rot_err, transform_points
from reham.world.scene import NearField
from traceplan.support import support_distance
from .motion import LOAD_POINT_RADIUS, attached_exclusion, guarded_points
from .contact_window import ContactWindow
from .contact import open_latch
from .finger import check_sweep, encoder_slides
from .handoff import valid_until as _valid_until
from .targets import measured_entry, standoff_intervals
from .trace import JOINT_SLACK, SearchBudget
from .trace_body import load_snapshot


class _Retry(RuntimeError):
    def __init__(self, reason, /, **detail):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


def _points(entity):
    cloud = getattr(entity, "collision_points", None)
    return entity.points if cloud is None else cloud


def _forecast_key(a, launch, companions):
    """Freeze the evidence used by _Surface, including arrays mutated in place."""
    points = _points(a)
    velocity = np.asarray(a.linear_velocity, float)
    angular = np.asarray(a.angular_velocity, float)
    key = (a.anchor_id, a.state, getattr(a, "revision", None), bool(getattr(a, "independent_release", False)),
           velocity.tobytes(), angular.tobytes())
    if not companions and not np.any(angular):
        # With no contact exemptions, the rigid surface at launch and its
        # constant world velocity determine its entire translational sweep.
        # Exact equality only. A noisy update gets a fresh certificate.
        predicted = points + (launch - a.current_time) * velocity
        return key + (predicted.shape, predicted.tobytes())
    # Shared target samples and support-deck exemptions also depend on
    # exposure synchrony and on the directly visible part of each surface.
    live = getattr(a, "live_points", None)
    return key + (float(a.current_time), a.measured_transform.tobytes(), a.center.tobytes(),
                  points.shape, points.tobytes(), None if live is None else live.tobytes())


class _LaunchEvidence:
    """A timed path is valid only for the material and forecast it actually checked."""

    def __init__(self, rt, target, launch, end):
        self.entities = tuple(rt.entities)
        self.anchor = rt.tracks.get(target)
        self.aliases = dict(getattr(rt, "aliases", {})) if target is not None else {}
        self.unseen = bool(getattr(rt, "has_unseen", False))
        self.now = rt.now
        self.load = load_snapshot(rt.h, rt)
        self.bodies = {}
        sources = self.entities + ((self.anchor,) if self.anchor is not None else ())
        companions = target is not None and len({id(a) for a in sources}) > 1
        for a in sources:
            if (a.state == "UNTRACKED" or not len(_points(a)) or not np.isfinite(a.current_time)
                    or a.current_time < 0. or a.current_time > self.now + 1.e-8):
                raise _Retry("anchor_tracking_lost", anchor=a.anchor_id, require_reobserve=True)
            if end > _valid_until(a) + 1.e-9:
                raise _Retry("expired_prediction", anchor=a.anchor_id, require_reobserve=True)
            self.bodies[id(a)] = (a, a.current_time, _forecast_key(a, launch, companions))

    def covers(self, current):
        if self.load != current.load:
            raise _Retry("payload_changed", require_reobserve=True)
        if self.anchor is not current.anchor:
            raise _Retry("anchor_tracking_lost", require_reobserve=True)
        for identity, (a, exposure, old) in self.bodies.items():
            row = current.bodies.get(identity)
            if row is None or row[1] < exposure - 1.e-9 or row[2][0] != old[0]:
                # A disappeared or replaced source cannot silently retire an
                # obstacle, even if another track now uses its textual name.
                raise _Retry("anchor_tracking_lost", anchor=a.anchor_id, require_reobserve=True)
        if {id(a) for a in self.entities} != {id(a) for a in current.entities}:
            return False
        if self.aliases != current.aliases:
            return False
        if self.unseen != current.unseen or (current.unseen and self.now != current.now):
            return False
        return all(row[2] == current.bodies[key][2] for key, row in self.bodies.items())


class _Surface:
    """KD tree in observation coordinates, reused under the predicted rigid motion."""

    def __init__(self, entity, aliases=None):
        self.entity = entity
        self.material = (aliases or {}).get(entity.anchor_id, entity.anchor_id)
        self._observe()

    def _observe(self):
        entity = self.entity
        self._sample_id = object()
        self._exposure = entity.current_time
        self._pair = None
        points = _points(entity)
        # Keep immutable snapshots. A tracker may update its arrays in place,
        # which would otherwise also corrupt the partition of a borrowed tree.
        self.tree = cKDTree(points, copy_data=True)
        observed = getattr(entity, "live_points", None)
        self.observation = observed
        # An explicit empty view retains its collision geometry but provides
        # no visible samples for a paired contact or a support exemption.
        if observed is None:
            observed = entity.points
        self.observed_tree = self.tree if observed is points else cKDTree(observed, copy_data=True)
        self.lo, self.hi = points.min(0), points.max(0)
        self._pose = entity.measured_transform.copy()
        self.inv_pose = inv_T(self._pose)
        self._center = entity.center.copy()
        self._radius = np.linalg.norm(points - entity.center, axis=1).max()

    @property
    def surface_speed(self):
        a = self.entity
        return np.linalg.norm(a.linear_velocity) + self._radius * np.linalg.norm(a.angular_velocity)

    def _verify_samples(self):
        a = self.entity
        live = getattr(a, "live_points", None)
        observed = a.points if live is None else live
        points = _points(a)
        if (a.current_time != self._exposure or live is not self.observation
                or not np.array_equal(self._center, a.center)
                or not np.array_equal(self._pose, a.measured_transform)
                or not np.array_equal(self.tree.data, points)
                or ((points is not observed or self.tree is not self.observed_tree)
                    and not np.array_equal(self.observed_tree.data, observed))):
            self._observe()

    def alias_of(self, other):
        """A material association can qualify samples for an additional check."""
        return (other is not None and self.entity.anchor_id != other.entity.anchor_id
                and self.material == other.material
                and not getattr(self.entity, "independent_release", False)
                and not getattr(other.entity, "independent_release", False))

    def _paired_samples(self, other):
        """Cache only nearest-neighbor indices for one verified pair of exposures."""
        self._verify_samples()
        other._verify_samples()
        if self._pair is not None and self._pair[0] is other._sample_id:
            return self._pair[1:]
        source = self.tree.data
        distance, index = other.observed_tree.query(source, distance_upper_bound=0.003)
        matched = np.isfinite(distance)
        if self.tree is not self.observed_tree:
            matched &= np.isfinite(self.observed_tree.query(source, distance_upper_bound=0.003)[0])
        if other.tree is not other.observed_tree:
            # The other view must also be covered by the actual collision
            # surface that received the contact allowance.
            matched &= np.isfinite(other.tree.query(source, distance_upper_bound=0.003)[0])
        i = np.flatnonzero(matched)
        self._pair = other._sample_id, i, index[i]
        return self._pair[1:]

    def _shared_material(self, other, t):
        a, b = self.entity, other.entity
        if (getattr(a, "independent_release", False) or getattr(b, "independent_release", False)
                or abs(a.current_time - b.current_time) > 1.0e-7):
            return None
        i, j = self._paired_samples(other)
        if not len(i):
            return None
        x, y = self.tree.data[i], other.observed_tree.data[j]
        v1 = a.linear_velocity + np.cross(a.angular_velocity, x - a.center)
        v2 = b.linear_velocity + np.cross(b.angular_velocity, y - b.center)
        same_velocity = np.linalg.norm(v1 - v2, axis=1) <= 0.010
        P = transform_points(a.transform_at(t) @ self.inv_pose, x)
        Q = transform_points(b.transform_at(t) @ other.inv_pose, y)
        shared = same_velocity & (np.linalg.norm(P - Q, axis=1) <= 0.003)
        if not shared.any():
            return None
        mask = np.zeros(self.tree.n, bool)
        mask[i[shared]] = True
        return mask

    def _recheck_unshared(self, other, t, x, indices, eligible, dist, nearest):
        """Requery every eligible sphere against all remaining material, including hidden walls."""
        shared = self._shared_material(other, t)
        if shared is None:
            return None
        redo = np.flatnonzero(eligible & shared[nearest])
        if len(redo):
            others = np.flatnonzero(~shared)
            if len(others):
                d, j = cKDTree(self.tree.data[others]).query(x[indices[redo]])
                dist[redo], nearest[redo] = d, others[j]
            else:
                dist[redo] = np.inf
        return shared

    def _contact(self, name, target_surface):
        """A recycled name or an independently released body is not the contact surface."""
        if (self.entity.anchor_id == name
                and (getattr(self.entity, "independent_release", False)
                     or (target_surface is not None and target_surface.entity is not self.entity))):
            return None
        return name

    @staticmethod
    def _margins(groups, palm=.008):
        return np.take([.010, palm, .005, .005], groups)

    def finger_padding(self, half_dt):
        a = self.entity
        radius = np.linalg.norm(np.maximum(abs(self.lo-a.center), abs(self.hi-a.center)))
        return half_dt * (np.linalg.norm(a.linear_velocity) + np.linalg.norm(a.angular_velocity)*radius)

    def _support_deck_samples(self, other):
        """Identify horizontal support-deck samples directly beneath a co-moving target object."""
        a, b = self.entity, other.entity
        if abs(a.current_time - b.current_time) > 0.25:
            return None
        source = self.tree.data
        target_pts = other.observed_tree.data
        if len(source) < 24 or not self.observed_tree.n or not len(target_pts):
            return None
        va = a.linear_velocity + np.cross(a.angular_velocity, b.center - a.center)
        if np.linalg.norm(va - b.linear_velocity) > 0.015:
            return None
        b_lo, b_hi = target_pts.min(0), target_pts.max(0)
        if b_hi[2] - source[:, 2].min() < 0.010:
            return None
        cand = (source[:, 2] <= b_lo[2] + 0.0045) & (b_hi[2] - source[:, 2] >= 0.010)
        if np.count_nonzero(cand) < 16:
            return None
        under = (
            cand
            & (source[:, 0] >= b_lo[0] - 0.035)
            & (source[:, 0] <= b_hi[0] + 0.035)
            & (source[:, 1] >= b_lo[1] - 0.035)
            & (source[:, 1] <= b_hi[1] + 0.035)
        )
        return cand if np.count_nonzero(under) >= 8 else None

    def swept_hit(self, points, radii, groups, times, target, target_surface, sample, curvature, depth=0, *, extra=0.):
        """Certify simultaneous distances, refining only intervals inside the motion bound."""
        if depth == 0:
            self._verify_samples()
        target = self._contact(target, target_surface)
        transforms = np.stack([self.entity.transform_at(t) @ self.inv_pose for t in times])
        local = np.einsum("tni,tij->tnj", points - transforms[:, None, :3, 3], transforms[:, :3, :3])
        palm = .003 if self.entity.anchor_id == target and extra == 0. else .008
        needs = radii + extra + self._margins(groups, palm) + NearField.SAMPLING
        dt = np.diff(times)
        # Bound the speed of each sphere by its secant speed plus half the
        # maximum FK acceleration times dt. The other term bounds material speed.
        travel = (np.linalg.norm(np.diff(points, axis=0), axis=2)
                  + (.5 * curvature * dt ** 2 + self.surface_speed * dt)[:, None])
        half = .5 * travel
        padding = np.maximum(np.vstack((half[0], half)), np.vstack((half, half[-1])))
        broad = needs + padding
        near = np.all((local >= self.lo - broad[:, :, None]) & (local <= self.hi + broad[:, :, None]), axis=2)
        if self.entity.anchor_id == target:
            near[:, groups == 2] = False
        tick, sphere = np.nonzero(near)
        if not len(tick):
            return None
        distances = self.tree.query(local[tick, sphere])[0]
        for i in np.unique(tick[distances < needs[sphere]]):
            if hit := self.check(points[i], radii, groups, times[i], target, extra, target_surface):
                return hit
        critical = np.zeros(len(times), bool)
        for i in np.unique(tick[distances < broad[tick, sphere]]):
            # Apply the same target/finger exemptions to the inflated query.
            possible = self.check(points[i], radii, groups, times[i], target, extra,
                                  target_surface, sweep_pad=padding[i])
            if possible:
                if depth >= 8:
                    return dict(possible, reason="unresolved_swept_clearance",
                                sweep_allowance_m=float(padding[i].max()))
                critical[i] = True
        intervals = np.flatnonzero(critical[:-1] | critical[1:])
        if len(intervals):
            mids = (times[intervals] + times[intervals + 1]) / 2
            midpoints = sample(mids)
            for i, t, mid in zip(intervals, mids, midpoints):
                # Prefer an actual measured-distance witness to a residual bound.
                if hit := self.check(mid, radii, groups, t, target, extra, target_surface):
                    return hit
            for i, t, mid in zip(intervals, mids, midpoints):
                hit = self.swept_hit(np.stack((points[i], mid, points[i + 1])), radii, groups,
                                     np.array([times[i], t, times[i + 1]]), target, target_surface,
                                     sample, curvature, depth + 1, extra=extra)
                if hit:
                    return hit
        return None

    def check(self, pts, radii, groups, t, contact_target, extra, target_surface=None, *,
              sweep_pad=0., covered_load=None, preview=None):
        self._verify_samples()
        a = self.entity
        contact_target = self._contact(contact_target, target_surface)
        T = a.transform_at(t) @ self.inv_pose
        x = (pts - T[:3, 3]) @ T[:3, :3]
        needs = radii + extra + sweep_pad
        # Use the same observed-surface sampling allowance as the native exact checker;
        # on the active contact target itself (extra == 0), match native contact palm clearance (3 mm + sampling).
        palm_margin = 0.003 if (a.anchor_id == contact_target and extra == 0.0) else 0.008
        needs = needs + self._margins(groups, palm_margin) + NearField.SAMPLING
        near = np.all((x >= self.lo - needs[:, None]) & (x <= self.hi + needs[:, None]), axis=1)
        if preview is not None:
            preview.record(self, x, T, pts, radii, groups, t, contact_target, needs)
        if a.anchor_id == contact_target:
            near &= groups != 2
        indices = np.flatnonzero(near)
        if not len(indices):
            return None
        dist, nearest = self.tree.query(x[indices])
        eff_needs = needs[indices].copy()
        if self.alias_of(covered_load):
            load = (groups[indices] == 3) & (dist < eff_needs)
            if load.any():
                self._recheck_unshared(covered_load, t, x, indices, load, dist, nearest)
        if (target_surface is not None and target_surface is not self
                and target_surface.entity.anchor_id == contact_target
                and not getattr(a, "independent_release", False)
                and not getattr(target_surface.entity, "independent_release", False)):
            eligible = groups[indices] == 2
            if extra == 0. and self.alias_of(target_surface):
                # A duplicate palm observation must independently satisfy the
                # same 3 mm + sampling margin, with ordinary clearance elsewhere.
                eligible |= (groups[indices] == 1) & (dist >= eff_needs - (.008 - .003))
            eligible &= dist < eff_needs
            shared = None
            if eligible.any():
                shared = self._recheck_unshared(target_surface, t, x, indices, eligible, dist, nearest)
            fingers = (groups[indices] == 2) & (dist < eff_needs)
            if fingers.any():
                deck_cand = self._support_deck_samples(target_surface)
                if deck_cand is not None:
                    non_deck_mask = ~deck_cand if shared is None else (~deck_cand & ~shared)
                    non_deck_idx = np.flatnonzero(non_deck_mask)
                    wall_tree = cKDTree(self.tree.data[non_deck_idx]) if len(non_deck_idx) else None
                    for k in np.flatnonzero(fingers & deck_cand[nearest]):
                        q = self.tree.data[nearest[k]]
                        xk = x[indices[k]]
                        if xk[2] - q[2] < 0.65 * max(1.0e-6, dist[k]):
                            continue
                        nbr = self.tree.query_ball_point(q, 0.018)
                        if len(nbr) < 8:
                            continue
                        pts_n = self.tree.data[nbr]
                        if np.quantile(pts_n[:, 2], 0.90) - np.quantile(pts_n[:, 2], 0.10) > 0.006:
                            continue
                        _, _, vt = np.linalg.svd(pts_n - pts_n.mean(0), full_matrices=False)
                        if abs(vt[-1, 2]) < 0.88:
                            continue
                        if wall_tree is not None:
                            d_wall, j_wall = wall_tree.query(xk)
                            if d_wall < eff_needs[k]:
                                dist[k], nearest[k] = d_wall, non_deck_idx[j_wall]
                                continue
                        # Apply 1.2 mm finger-sphere margin above observed horizontal support deck below target.
                        eff_needs[k] = (radii + sweep_pad)[indices[k]] + extra + 0.0012
        residual = dist - eff_needs
        worst = int(np.argmin(residual))
        if residual[worst] < 0:
            i = indices[worst]
            observed = self.tree.data[nearest[worst]]
            return {
                "group": ("arm", "palm", "finger", "payload")[groups[i]],
                "anchor": a.anchor_id,
                "clearance": float(dist[worst] - radii[i]),
                "need": float(eff_needs[worst] - radii[i]),
                "time_s": float(t),
                "witness_m": pts[i].tolist(),
                "obstacle_observed_m": observed.tolist(),
                "obstacle_predicted_m": transform_points(T, observed).tolist(),
                "cloud_bounds_m": [self.lo.tolist(), self.hi.tolist()],
                "cloud_time_s": a.current_time,
                "linear_velocity_m_s": a.linear_velocity.tolist(),
                "angular_velocity_rad_s": a.angular_velocity.tolist(),
            }
        return None


def _box_gap(surface, pts, radii, t):
    """Lower bound after the widest body margin in check and swept_hit.

    In observation coordinates any axis separating a sphere from the cloud
    box proves separation. Include all spheres, even exempt target fingers.
    """
    if pts.dtype != np.float64 or radii.dtype != np.float64 or not len(pts):
        return -np.inf
    T = surface.entity.transform_at(t) @ surface.inv_pose
    delta = pts - T[:3, 3]
    local = delta @ T[:3, :3]
    lo, hi = surface.lo, surface.hi
    outside = np.maximum(lo[2] - local[:, 2], local[:, 2] - hi[2])
    for k in (0, 1):
        np.maximum(outside, lo[k] - local[:, k], out=outside)
        np.maximum(outside, local[:, k] - hi[k], out=outside)
    # Round toward the narrow phase. The original projection uses both
    # matmul and einsum, which can differ slightly at an AABB face.
    scale = (1. + np.abs(delta).max() * np.abs(T[:3, :3]).max()
             + np.abs(lo).max() + np.abs(hi).max() + np.abs(radii).max())
    lower = (outside - radii).min() - .010 - NearField.SAMPLING
    return lower - 128 * np.finfo(float).eps * scale if np.isfinite(scale) else -np.inf


def _execution_grid(timed, dt_s):
    """TimedExecutor issues one final hold after the interpolation intervals."""
    if len(timed.t) <= 1:
        return timed
    return SimpleNamespace(
        t=np.r_[timed.t, timed.t[-1] + dt_s],
        q=np.concatenate((timed.q, timed.q[-1:])),
        p=np.concatenate((timed.p, timed.p[-1:])),
        tube=np.r_[timed.tube, timed.tube[-1]])


def _near_goal(positions, goal):
    return np.linalg.norm(np.asarray(positions) - goal, axis=-1) <= .030


def _terminal_samples(timed):
    # Use physical time, including the final hold. Allow round-off at 150 ms.
    remaining = timed.t[-1] - np.asarray(timed.t)
    return (remaining <= .150 + 1.e-12) & _near_goal(timed.p, timed.p[-1])


def certify_dynamic_timed(
    checker, timed, launch, entities, finger, *, target=None, target_anchor=None,
    collision_points=guarded_points, aliases=None
):
    """Check every measured-body collision sphere and payload point on the certified grid.

    The caller supplies a static-certified TRACE response. Each sample and every
    intervening interval uses the obstacle pose at its own physical time.
    """
    times = np.asarray(timed.t, float)
    if (not np.isfinite(launch) or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0.) or times[0] < 0):
        return dict(group="invalid_time_grid", phase="transit")
    last = float(launch) + float(times[-1])
    entities = tuple(entities)
    for a in (*entities, *((target_anchor,) if target_anchor is not None else ())):
        if a.state == "UNTRACKED" or not len(_points(a)):
            return dict(group="untracked_dynamic", anchor=a.anchor_id, phase="transit")
        if last > _valid_until(a) + 1e-9:
            return dict(group="expired_prediction", anchor=a.anchor_id, phase="transit")
    surfaces = [_Surface(a, aliases) for a in entities]
    if not surfaces:
        return None
    terminal = _terminal_samples(timed)
    target_surface = next((s for s in surfaces if s.entity.anchor_id == target
                           and (target_anchor is None or s.entity is target_anchor)), None)
    if (
        target_surface is None
        and target_anchor is not None
        and target_anchor.state != "UNTRACKED"
        and len(_points(target_anchor))
    ):
        target_surface = _Surface(target_anchor, aliases)
    # Check intervals as well as grid points. Include the interval across
    # each FK batch boundary, with the same load and tracking tube as TRACE.
    previous = None
    reach = getattr(getattr(checker, "rm", None), "sweep_reach", None)
    if reach is None:
        model = getattr(checker, "rm", None)
        reach = (np.linalg.norm(model.local_p, axis=1).sum() +
                 max(np.linalg.norm(p, axis=1).max(initial=0.) for p in model.points.local)
                 if model is not None and hasattr(model, "local_p") else 0.)
    for start in range(0, len(timed.t), 12):
        Q = timed.q[start : start + 12]
        bodies, payload = collision_points(checker, Q, finger)
        groups, radii = checker.pg, checker.pr
        if payload is not None:
            bodies = np.concatenate([bodies, payload], axis=1)
            groups = np.r_[groups, np.full(payload.shape[1], 3, dtype=int)]
            radii = np.r_[radii, np.full(payload.shape[1], LOAD_POINT_RADIUS)]
        for i, pts in enumerate(bodies, start):
            t = launch + timed.t[i]
            end = terminal[i]
            gaps = [_box_gap(s, pts, radii, t) for s in surfaces]
            for surf, gap in zip(surfaces, gaps):
                if gap > timed.tube[i]:
                    continue
                if hit := surf.check(
                    pts, radii, groups, t, target if end else None, float(timed.tube[i]), target_surface
                ):
                    return dict(hit, path_index=i, phase="transit")
            if previous is not None:
                t0, prior_pts, prior_end, prior_gaps = previous
                dq = timed.q[i] - timed.q[i-1]
                radius = reach
                if payload is not None:
                    radius += np.linalg.norm(payload[i-start] - timed.p[i], axis=1).max(initial=0.)
                curvature = radius * (np.abs(dq).sum() / (t-t0))**2

                def sample(ts):
                    qs = timed.q[i-1] + ((ts-t0)/(t-t0))[:,None] * dq
                    robot, load = collision_points(checker, qs, finger)
                    return robot if load is None else np.concatenate((robot, load), axis=1)

                dt = t - t0
                tube = float(max(timed.tube[i-1], timed.tube[i]))
                # Bound swept_hit's padding for *every* sphere. Only skip if
                # both endpoints prove its inflated query has no candidates.
                delta = pts - prior_pts
                travel = np.sqrt(np.einsum("ij,ij->i", delta, delta).max(initial=0.))
                travel += .5 * curvature * dt ** 2
                rows = None
                for surf, before, after in zip(surfaces, prior_gaps, gaps):
                    envelope = tube + .5 * (travel + surf.surface_speed * dt)
                    if before > envelope and after > envelope:
                        continue
                    if rows is None:
                        rows = np.stack((prior_pts, pts))
                    if hit := surf.swept_hit(rows, radii, groups, np.array([t0, t]),
                                            target if end and prior_end else None,
                                            target_surface, sample, curvature,
                                            extra=tube):
                        return dict(hit, path_index=i, phase="transit", interval_start=i-1)
            previous = t, pts, end, gaps
    return None


def handoff_error(robot, R, p):
    actual_R, actual_p = robot.eef_pose()
    ep = float(np.linalg.norm(p - actual_p))
    er = float(np.linalg.norm(rot_err(R, actual_R)))
    speed = float(np.max(np.abs(robot.joint_vel()[:7])))
    return {
        "position_error_m": ep,
        "rotation_error_rad": er,
        "joint_speed_rad_s": speed,
        "handoff_ok": ep <= 0.010 and er <= 0.05 and speed <= 0.05,
    }


class _ContactCoverage:
    """Retain the checked body samples near each moving material during a paid preview."""

    _PAD = .04

    def __init__(self, arrival):
        self.arrival = arrival
        self.rows = {}
        self.withdrawal = None

    def record(self, surface, local, transform, pts, radii, groups, t, target, needs):
        # This extra box affects only storage. A later surface outside it
        # requires a new full preview, never a larger clearance tolerance.
        a = surface.entity
        if id(a) not in self.rows:
            self.rows[id(a)] = (a, surface.lo, surface.hi, [])
        _, lo, hi, rows = self.rows[id(a)]
        gap = np.maximum(lo[0] - local[:, 0], local[:, 0] - hi[0])
        for j in (1, 2):
            np.maximum(gap, lo[j] - local[:, j], out=gap)
            np.maximum(gap, local[:, j] - hi[j], out=gap)
        gap -= needs
        keep = np.flatnonzero(gap <= self._PAD + 1.e-9)
        rows.append((t - self.arrival, target, inv_T(transform), pts[keep], radii[keep], groups[keep],
                     gap.min(initial=np.inf)))

    @staticmethod
    def _withdrawal_proven(scheduler, timed, launch, finger):
        """A sufficient separation test for the unexempted, constant-aperture tail."""
        rt, ck = scheduler.rt, scheduler.h.checker
        reach = getattr(getattr(ck, "rm", None), "sweep_reach", None)
        times = launch + np.asarray(timed.t, float)
        dt = np.diff(times)
        if (reach is None or not np.isfinite(reach) or reach <= 0. or not len(dt)
                or not np.all(np.isfinite(times)) or timed.t[0] < 0. or np.any(dt <= 0.)
                or np.any(np.asarray(timed.tube) != 0.)):
            return False
        reach = float(reach)
        # Recompute the full guarded geometry: registered surfaces and
        # visually carried material can change independently of attachment.
        body, load = rt.guarded_world_points(ck, timed.q, finger)
        groups, radii = ck.pg, ck.pr
        if load is not None:
            body = np.concatenate((body, load), axis=1)
            groups = np.r_[groups, np.full(load.shape[1], 3, dtype=int)]
            radii = np.r_[radii, np.full(load.shape[1], LOAD_POINT_RADIUS)]
            reach += np.linalg.norm(load - timed.p[:, None], axis=2).max(initial=0.)
        needs = radii + _Surface._margins(groups) + NearField.SAMPLING
        delta = np.diff(body, axis=0)
        travel = np.sqrt(np.einsum("tni,tni->tn", delta, delta).max(axis=1, initial=0.))
        # Same bound as certify_dynamic_timed. Maximize reach over the
        # entire tail and travel over all spheres, so no sphere gets a
        # smaller envelope than in the per-interval swept test.
        dq = np.abs(np.diff(timed.q, axis=0)).sum(axis=1)
        travel += .5 * reach * dq**2
        if not (np.isfinite(travel).all() and np.isfinite(needs).all()):
            return False
        for a in rt.entities:
            if (a.state == "UNTRACKED" or not len(_points(a)) or not np.isfinite(a.current_time)
                    or a.current_time > rt.now + 1.e-8 or times[-1] > _valid_until(a) + 1.e-9):
                return False
            surface = scheduler._surface(a)
            surface._verify_samples()
            half = .5 * (travel + surface.surface_speed * dt)
            pad = np.maximum(np.r_[0., half], np.r_[half, 0.])
            # Round toward a full check at the boundary. Both endpoints of
            # each interval must clear its entire inflated query.
            required = needs[None, :] + pad[:, None] + 1.e-9
            T = np.stack([a.transform_at(t) for t in times]) @ surface.inv_pose
            if not (np.isfinite(T).all() and np.isfinite(required).all()):
                return False
            local = (body - T[:, None, :3, 3]) @ T[:, :3, :3]
            lo, hi = surface.lo, surface.hi
            gap = np.maximum(lo[0] - local[:, :, 0], local[:, :, 0] - hi[0])
            for j in (1, 2):
                np.maximum(gap, lo[j] - local[:, :, j], out=gap)
                np.maximum(gap, local[:, :, j] - hi[j], out=gap)
            near = gap <= required
            if near.any() and np.any(surface.tree.query(local[near])[0] <= required[near]):
                return False
        return True

    def covers(self, scheduler):
        """Test the measured surfaces on the paid trajectory at the actual handoff time."""
        rt = scheduler.rt
        target_surface = scheduler._surface(rt.frame)
        for a, lo, hi, rows in self.rows.values():
            if (a.state == "UNTRACKED" or not len(_points(a)) or a.current_time > rt.now + 1.e-8
                    or rt.now + rows[-1][0] > _valid_until(a) + 1.e-9):
                return False
            surface = scheduler._surface(a)
            surface._verify_samples()
            center, half = (surface.hi + surface.lo) / 2., (surface.hi - surface.lo) / 2.
            # Bound the complete new collision surface in the original
            # observation frame before using the clipped sphere list.
            change = np.stack([row[2] @ a.transform_at(rt.now + row[0]) for row in rows]) @ surface.inv_pose
            c = change[:, :3, :3] @ center + change[:, :3, 3]
            r = np.abs(change[:, :3, :3]) @ half
            expansion = np.maximum((lo - c + r).max(axis=1), (c + r - hi).max(axis=1))
            if not np.all(expansion <= self._PAD):
                return False
            for row, extra in zip(rows, expansion):
                elapsed, target, _, pts, radii, groups, gap = row
                if gap > max(0., extra) + 1.e-9:
                    continue
                if surface.check(pts, radii, groups, rt.now + elapsed, target, 0.,
                                 target_surface if target is not None else None):
                    return False
        if self.withdrawal is not None:
            timed, offset, finger = self.withdrawal
            launch = rt.now + offset
            if not self._withdrawal_proven(scheduler, timed, launch, finger):
                return certify_dynamic_timed(scheduler.h.checker, timed, launch, rt.entities, finger,
                                             collision_points=rt.guarded_world_points) is None
        return True


class InterceptScheduler:
    def __init__(self, runtime):
        self.rt = runtime
        self.h = runtime.h
        self._surfaces = {}
        self._plan_delay_s = .5 * getattr(getattr(self.h, "rb", None), "realtime_factor", 0.)
        self._settle_s = 0.15
        self._cert_s = 0.10
        self._staging_map_step = -1
        self._measured_target = (None, None)
        self._preview_branch = self._phase_approval = None
        self._recording = self._contact_coverage = None

    @property
    def dt_s(self):
        dt = float(getattr(getattr(self.h, "rb", None), "dt_s", getattr(self.rt, "dt_s", .05)))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("invalid control period")
        return dt

    def _compensate(self, seconds, phase, search=None):
        account = getattr(self.h.rb, "compensate", None)
        if account is None:
            return 0
        with search.execution(self.h.rb) if search is not None else nullcontext():
            return account(seconds, phase)

    def _surface(self, a):
        points = _points(a)
        previous = self._surfaces.get(a.anchor_id)
        aliases = getattr(self.rt, "aliases", {})
        if (previous is None or previous[0] is not points or previous[1] != a.current_time
                or previous[2].entity is not a
                or previous[2].observation is not getattr(a, "live_points", None)
                or previous[2].material != aliases.get(a.anchor_id, a.anchor_id)):
            previous = self._surfaces[a.anchor_id] = points, a.current_time, _Surface(a, aliases)
        return previous[2]

    def _tick_surfaces(self, contact_target):
        surfaces = [self._surface(a) for a in self.rt.entities if len(_points(a))]
        anchor = self.rt.tracks.get(contact_target)
        target = (self._surface(anchor) if anchor is not None
                  and anchor.state != "UNTRACKED" and len(_points(anchor)) else None)
        return surfaces, target

    def check_tick(self, q, q_next, grip, *, target=None):
        """Check one command on a shared nine-point grid and refine near the clearance limit."""
        rb, ck = self.h.rb, self.h.checker
        surfaces, target_surface = self._tick_surfaces(target)
        if hit := self._check_body_sweep(q, q_next, target, surfaces, target_surface):
            return hit
        if not surfaces and not self.rt.has_unseen:
            return None
        # An interval of admissible slide positions is not a pair of symmetric
        # endpoint trajectories. A delayed jaw can move independently of the
        # other, even when the arm is holding still. Keep the same measured
        # surfaces and exemptions for this volume as for the arm and payload.
        if hasattr(rb, "finger_bounds") and np.any(ck.pg == 2):
            def check_volume(volume, half_dt):
                fraction, centers, radii, _ = volume
                t = self.rt.now + fraction * self.dt_s
                hit = self._finger_volume(centers, radii, t, half_dt, target, surfaces, target_surface)
                if hit:
                    return dict(hit, phase="finger_sweep", fraction=fraction)

            return check_sweep(ck.rm, rb, q, q_next, grip, self.dt_s, check_volume)
        return None

    def check_body_sweep(self, q, q_next, *, target):
        """Servo ticks already check the full slide interval against static and moving geometry."""
        surfaces, target_surface = self._tick_surfaces(target)
        return self._check_body_sweep(q, q_next, target, surfaces, target_surface)

    def _check_body_sweep(self, q, q_next, target, surfaces, target_surface):
        rb, ck = self.h.rb, self.h.checker
        if hit := self._expired(self.rt.now + self.dt_s, target):
            return hit
        if not surfaces and not self.rt.has_unseen:
            return None
        alpha = np.linspace(0., 1., 9)
        times = self.rt.now + self.dt_s * alpha
        Q = q[:7] + alpha[:, None] * (q_next[:7] - q[:7])
        finger = encoder_slides(q)
        if self.rt.has_unseen:
            if hit := self.rt.unseen_hit(ck, Q, finger, times[0], times[-1]):
                return dict(hit, group="untracked_dynamic")
        if surfaces:
            points, payload = self.rt.guarded_world_points(ck, Q, finger)
            groups, radii = ck.pg, ck.pr
            if payload is not None:
                points = np.concatenate((points, payload), axis=1)
                groups = np.r_[groups, np.full(payload.shape[1], 3, dtype=int)]
                radii = np.r_[radii, np.full(payload.shape[1], LOAD_POINT_RADIUS)]

            def sample(t):
                f = (t - times[0]) / self.dt_s
                qs = q[:7] + f[:, None] * (q_next[:7] - q[:7])
                body, load = self.rt.guarded_world_points(ck, qs, finger)
                return body if load is None else np.concatenate((body, load), axis=1)

            angular = np.abs(q_next[:7] - q[:7]).sum() / self.dt_s
            reach = getattr(getattr(ck, "rm", None), "sweep_reach", 0.)
            if payload is not None:
                reach += np.linalg.norm(payload[0] - rb.eef_pose()[1], axis=1).max()
            for surface in surfaces:
                hit = surface.swept_hit(points, radii, groups, times, target, target_surface,
                                        sample, reach * angular ** 2)
                if hit:
                    return hit

        return None

    def _expired(self, t, target=None):
        from .grip import guarded_load_contact
        rt = self.rt
        bodies = tuple(rt.entities)
        anchor = getattr(rt, "tracks", {}).get(target)
        # The contact's own secured material is already swept by guarded_world_points.
        # Do not discard an independently tracked obstacle, even one with the same id.
        if anchor is not None and not guarded_load_contact(rt, anchor, t):
            bodies += (anchor,)
        for a in bodies:
            if a.state == "UNTRACKED" or not len(_points(a)):
                return dict(group="untracked_dynamic", anchor=a.anchor_id, time_s=float(t))
            if t > _valid_until(a) + 1.e-9:
                return dict(group="expired_prediction", anchor=a.anchor_id, time_s=float(t))

    def check_dynamic_q(self, q_arm, finger, t, *, contact_target=None):
        if hit := self._expired(t, contact_target):
            return hit
        ck = self.h.checker
        if getattr(self.rt, "has_unseen", False):
            if hit := self.rt.unseen_hit(ck, np.atleast_2d(q_arm), finger, t, t):
                return {"group": "untracked_dynamic", "time_s": float(t), "unseen": hit}
        surfaces, target_surface = self._tick_surfaces(contact_target)
        if not surfaces:
            return None
        body, payload = self.rt.guarded_world_points(ck, np.atleast_2d(q_arm), finger)
        pts, groups, radii = body[0], ck.pg, ck.pr
        if payload is not None:
            pts = np.r_[pts, payload[0]]
            groups = np.r_[groups, np.full(len(payload[0]), 3, dtype=int)]
            radii = np.r_[radii, np.full(len(payload[0]), LOAD_POINT_RADIUS)]
        for surface in surfaces:
            if hit := surface.check(pts, radii, groups, t, contact_target, 0.0, target_surface,
                                    preview=self._recording):
                return hit
        return None

    def check_finger_volume(self, points, radii, t, half_dt, target):
        """Apply the existing finger/target material rules to the complete slide volume."""
        rt = self.rt
        surfaces = [self._surface(a) for a in rt.entities if len(_points(a))]
        target_surface = (self._surface(target) if target is not None and target.state != "UNTRACKED"
                          and len(_points(target)) else None)
        return self._finger_volume(points, radii, t, half_dt, target.anchor_id if target else None,
                                   surfaces, target_surface)

    def _finger_volume(self, points, radii, t, half_dt, target, surfaces, target_surface):
        rt = self.rt
        if rt.has_unseen:
            lost = rt.unseen_hit(self.h.checker, None, None, t-half_dt, t+half_dt,
                                 swept_fingers=(points,radii))
            if lost:
                return dict(group="untracked_dynamic",unseen=lost,time_s=t)
        groups = np.full(len(points),2)
        for surface in surfaces:
            hit = surface.check(points, radii, groups, t, target, surface.finger_padding(half_dt), target_surface)
            if hit:
                return hit
        return None

    def _grasp_overlap(self, a, T0, R, p, opening):
        """Check an optional standoff against the observed material in the native pad band."""
        geom = self.h.gripper_geom
        local = (transform_points(T0 @ inv_T(a.measured_transform), _points(a)) - p) @ R
        inside = (np.abs(local[:, 1]) <= geom["pad_y"] + NearField.SAMPLING) & (
            np.abs(local[:, 0]) <= opening + NearField.SAMPLING
        )
        if np.sum(inside) < 8:
            return None
        material = np.array([np.min(local[inside, 2]), np.max(local[inside, 2])])
        pad = np.asarray(geom["pad_z"])
        if material[0] > pad[1] + NearField.SAMPLING or material[1] < pad[0] - NearField.SAMPLING:
            return {
                "reason": "disjoint_grasp_material",
                "phase": "interaction",
                "material_z_site_m": material.tolist(),
                "pad_z_site_m": pad.tolist(),
            }
        return None

    def _static_witness(self, q, finger, group):
        ck = self.h.checker
        W, payload = guarded_points(ck, np.atleast_2d(q), finger)
        plane = group.startswith("plane_")
        body = group.removeprefix("plane_")
        if body == "payload":
            points, radii = payload[0], np.full(payload.shape[1], LOAD_POINT_RADIUS)
        else:
            take = ck.pg == ("arm", "palm", "finger").index(body)
            points, radii = W[0, take], ck.pr[take]
        exclude = attached_exclusion(ck.attached)
        distances = (
            support_distance(points, ck.scene.table_z, getattr(ck.scene, "table_xy", None))
            if plane else ck.point_clearance(points, exclude, unknown=False)
        )
        index = int(np.argmin(distances - radii))
        point = points[index]
        detail = {
            "witness_m": point.tolist(),
            "body_radius_m": float(radii[index]),
            "static_source": "table_plane",
        }
        if plane:
            return detail
        ct, ut, centers, res, _ = ck.near._structs(exclude, None, ck.free_near, False)
        sources = []
        if ct is not None:
            d, j = ct.query(point)
            sources.append((d - ck.near.SAMPLING, "measured", ct.data[j]))
        if ut is not None:
            _, j = ut.query(point, k=min(6, len(centers)))
            cubes = centers[np.atleast_1d(j)]
            faces = np.clip(point, cubes - 0.5 * res, cubes + 0.5 * res)
            d = np.linalg.norm(faces - point, axis=1)
            j = np.argmin(d)
            sources.append((d[j], "inferred", faces[j]))
        if sources:
            _, kind, obstacle = min(sources, key=lambda row: row[0])
            voxel = ck.scene.index(obstacle)
            oid = int(ck.scene.label[tuple(voxel)]) if ck.scene.inside(voxel[None])[0] else None
            detail.update(static_source=kind, obstacle_observed_m=obstacle.tolist(), voxel_label=oid)
        native_target = self.h.objects.get(2)
        detail["transient_target_2_distance_m"] = (
            float(np.linalg.norm(native_target.points - point, axis=1).min())
            if native_target is not None and len(native_target.points)
            else None
        )
        return detail

    def _resolved_entry(self, motion, segment, t, aim_transform=None):
        """Resolve each successor at one physical time without changing the selected material."""
        from .material import material_transform
        if segment is None:
            return None
        rt = self.rt
        resolved = []
        for c in segment["candidates"]:
            ident = c.get("anchor_id")
            if ident is not None:
                anchor = rt.tracks.get(ident)
                if (anchor is None or anchor.state == "UNTRACKED" or ident not in rt.reference
                        or ident in getattr(rt, "grasped", ())):
                    c = dict(c, xyz_m=None)
                else:
                    ref, point = rt.reference[ident]
                    transform = material_transform(rt, anchor, ref, t, aim_transform if anchor is rt.frame else None)
                    xyz = transform_points(transform, np.asarray(point) + c["offset_xyz_m"])
                    c = dict(c, xyz_m=xyz.tolist())
                    if c.get("quaternion_wxyz") is not None:
                        R = transform[:3, :3] @ motion.bridge.site_rotation(c["quaternion_wxyz"])
                        c["quaternion_wxyz"] = motion.bridge.pose_wxyz(R, xyz)[-4:]
            resolved.append(c)
        return dict(segment, candidates=resolved)

    def next_entry(self, motion, segment, R, p, handoff_gate):
        """Filter at arrival. A moving branch still needs a paid contact certificate."""
        rt = self.rt
        resolved = self._resolved_entry(motion, segment, rt.now)
        entry = measured_entry(motion, resolved, R, p)
        entry["handoff_gate"] = handoff_gate
        if segment is None:
            return entry
        accepted, pending = [], []
        a = rt.frame
        approval = self._phase_approval
        if approval is not None and (a is None or approval.state != self._phase_state()):
            approval = None
        for c, row in zip(segment["candidates"], entry["candidates"]):
            ident = c.get("anchor_id")
            target = rt.tracks.get(ident) if ident is not None else None
            moving = requires_prediction(a) or requires_prediction(target)
            needs_preview = c["profile"] == "contact" and moving
            if needs_preview:
                row["preview_status"] = "not_previewed"
            if not row["envelope_ok"]:
                continue
            if handoff_gate is not None and not handoff_gate["handoff_ok"]:
                row["reason"] = "handoff_reobserve"
                continue
            if needs_preview:
                # An absolute world pose or a new binding terminates this
                # contact frame. Neither can inherit its target permissions.
                if (a is None or a.state == "UNTRACKED" or rt.tracks.get(a.anchor_id) is not a
                        or (ident is not None and target is not a)
                        or (c["skill"] == "move_to_pose" and ident is None)):
                    row["reason"] = "contact_not_previewed"
                    continue
                row["preview_status"] = "pending_contact"
                if approval is not None:
                    sequence = [dict(segment, candidates=[c]), *rt.following[1:]]
                    key = self._branch_key(row["index"], sequence)
                    if key in approval.rejected:
                        # Replaying an already rejected branch could consume
                        # the crossing that was paid for the next candidate.
                        row.update(preview_status="preview_failed", reason="interaction_window")
                        continue
                    if key == approval.branch:
                        row["preview_status"] = "previewed_ok"
                pending.append(row["index"])
                continue
            accepted.append(row["index"])
        entry.update(status="executable" if accepted else "infeasible", eligible_candidate_indices=accepted)
        if pending:
            entry.update(status="pending_contact", pending_contact_indices=pending, contact_anchor=a.anchor_id)
        return entry

    def _contact_path_status(self, q, R, p, arrival, *args):
        self._preview_actions = 0
        self._recording = _ContactCoverage(arrival)
        self._contact_coverage = None
        try:
            hit = self._contact_path(q, R, p, arrival, *args)
            if hit is None and self._preview_actions:
                self._contact_coverage = self._recording
        finally:
            self._recording = None
        return hit, ("preview_failed" if hit is not None else
                     "previewed_ok" if self._preview_actions else "not_previewed")

    def _guarded_exit(self, ticks, k, points, exit_step, configurations, arrival, *, following_load=None):
        """Permit a rolling horizon only inside an already checked, continuous withdrawal."""
        rt = self.rt
        rb = getattr(self.h, "rb", None)
        if (exit_step is None or exit_step >= k-1 or ticks[k][2]
                or ticks[k][0] not in ("move_relative", "move_to_pose", "approach")
                or any(first for _, _, first, _ in ticks[k+1:])
                or np.linalg.norm(points[k-1] - points[k-2]) <= 1.e-9):
            return False
        if (getattr(rt, "tracker", None) is None or getattr(rt, "last_head", None) is None
                or not callable(getattr(rt, "fresh_for_tick", None))
                or not callable(getattr(rt, "observation_due", None)) or rt.observation_due(before_next=True)):
            return False
        if not all(callable(getattr(rt, name, None)) and getattr(rb, name, None) == getattr(rt, name)
                   for name in ("step_pre", "step_post")):
            return False
        # Measure departure on the fitted branch in the moving obstacle frame.
        # A stationary hand or an inward motion may not use a partial preview.
        model = self.h.motion._contact_model
        radii = model.points.radius[model.points.group == 2]
        surface = self._surface(rt.frame)
        gaps, load_gaps, heights = [], [], []
        if following_load is not None and (following_load.support is not rt.frame
                                           or following_load.on_support is None):
            return False
        for j in (k-2, k-1):
            world = model.points_world(configurations[j], groups=(2,))[0]
            carrier = rt.frame.transform_at(arrival + j*self.dt_s)
            T = carrier @ surface.inv_pose
            local = (world - T[:3, 3]) @ T[:3, :3]
            gaps.append(float(np.min(surface.tree.query(local)[0] - radii)))
            if following_load is not None:
                material = transform_points(inv_T(carrier), world)
                load_gaps.append(float(np.min(following_load.released_tree.query(material)[0] - radii)))
                heights.append(float(np.min(material[:, 2] - radii)))
        # While the hand is still straddling the released load, both fitted
        # poses must meet ordinary finger clearance. Require measured departure
        # from the carrier and from the load in the carrier's own coordinates.
        if following_load is not None and (min(load_gaps) < .005 + NearField.SAMPLING
                                           or load_gaps[1] <= load_gaps[0] + 1.e-9
                                           or heights[1] <= heights[0] + 1.e-9):
            return False
        return gaps[1] > gaps[0] + 1.e-9

    def _contact_path(self, q_end, R0, p0, arrival, following, finger, target, standoff_m=0.0):
        """Warm-start one continuous ControllerModel branch at the actual TRACE end."""
        h, rt = self.h, self.rt
        a = rt.frame
        self._preview_actions = 0
        if a is None or a.anchor_id != target or rt.tracks.get(target) is not a:
            return dict(phase="interaction", step=0, reason="anchor_tracking_lost", anchor=target)
        bodies = (a, *rt.entities)
        carrier = getattr(getattr(rt, "opening_load", None), "carrier", None)
        if carrier is not None:
            bodies += (carrier,)
        for body in bodies:
            if body.state == "UNTRACKED":
                return dict(phase="interaction", step=0, reason="dynamic_collision",
                            group="untracked_dynamic", anchor=body.anchor_id, time_s=arrival)
        limiting = min(bodies, key=_valid_until)
        end = _valid_until(limiting)
        if not np.isfinite(arrival) or arrival > end + 1.e-9:
            return dict(phase="interaction", step=0, reason="dynamic_collision",
                        group="expired_prediction", anchor=limiting.anchor_id, time_s=arrival)
        T0 = a.transform_at(arrival)
        inverse = inv_T(T0)
        R_prev, p_prev = R0, p0
        rotations, points = [R0], [p0]
        apertures = [finger]
        ticks = [(None, None, False, False)]
        for segment in following:
            c = segment["candidates"][0]
            if c["profile"] != "contact":
                break
            skill = c["skill"]
            if c.get("anchor_id") not in (None, a.anchor_id):
                break
            R_next, p_next = R_prev, p_prev
            if skill in ("move_relative", "approach"):
                p_next = p_prev + np.asarray(c["xyz_m"])
            elif skill == "move_to_pose":
                ident = c.get("anchor_id")
                if ident is None:  # absolute world target terminates the contact frame
                    break
                ref, raw = rt.reference[ident]
                p_next = transform_points(T0 @ inv_T(ref), np.asarray(raw) + c["offset_xyz_m"])
            if c.get("quaternion_wxyz") is not None:
                R_next = h.motion.bridge.site_rotation(c["quaternion_wxyz"])
                # A named orientation refers to the request image just like its
                # position. An unnamed orientation is specified at segment entry.
                reference = (rt.reference[a.anchor_id][0] if c.get("anchor_id") is not None
                             else a.measured_transform)
                R_next = (T0 @ inv_T(reference))[:3, :3] @ R_next
            dr = rot_err(R_next, R_prev)
            finger_start = finger_end = apertures[-1]
            seconds = max(np.linalg.norm(p_next - p_prev) / 0.025, np.linalg.norm(dr) / 0.3, self.dt_s * 2)
            if skill == "set_gripper":
                if c.get("gripper") == "open":
                    finger_end = 0.04
                else:
                    if standoff_m > 0:
                        if hit := self._grasp_overlap(a, T0, R_prev, p_prev, finger_start):
                            return hit
                    finger_end = getattr(h.rm, "closed_finger", 0.)
                seconds = .60 if c.get("gripper") == "close" else .40
            elif skill == "wait":
                seconds = self.dt_s * c["max_steps"]
            n = max(1, int(np.ceil(seconds / self.dt_s - 1e-12)))
            for k in range(1, n + 1):
                u = k / n
                # Advection depends on when the *fitted* hand clears the rim.
                # Defer the transform until that time is known on this branch.
                points.append(p_prev + u * (p_next - p_prev))
                rotations.append(Rotation.from_rotvec(u * dr).as_matrix() @ R_prev)
                apertures.append(finger_start + u * (finger_end - finger_start))
                ticks.append((skill, c.get("gripper"), k == 1, k == n))
            R_prev, p_prev = R_next, p_next
        if len(points) == 1:
            return None
        rotations, points = np.array(rotations), np.array(points)
        lim = h.rm.limits[:7]
        # Stay on exactly one connected branch. DLS is warm-started at every
        # actual controller tick. No independent endpoint IK or synthetic seed.
        Q = np.empty((len(points), 7))
        Q[0] = q_end
        window = ContactWindow(self, a)
        apertures = np.asarray(apertures)
        full_q = h.rm.full_q(Q[:1], apertures[:1])
        fitted_R, fitted_p = h.rm.site_pose(full_q)
        configurations, sites_R, sites_p = [full_q[0]], [fitted_R[0]], [fitted_p[0]]
        load_events = []
        # Touch permission can end before transport does. Stopping the
        # lateral motion too early leaves a raised load moving into a jaw.
        rim_step, exit_step, inc = None, None, np.eye(4)
        if window.latch and window.latch["grip"] == "open":
            departed, hit = window.withdrawal(full_q[0], fitted_p[0], arrival)
            if hit:
                return dict(hit, phase="interaction", step=0, reason="dynamic_collision")
            if departed:
                rim_step = 0
                if not window.rim.follow_load:
                    exit_step = 0
        for k, (skill, grip, first, last) in enumerate(ticks[1:], start=1):
            t = arrival + k*self.dt_s
            if t > end + 1.e-9:
                # The measured controller refreshes and guards each command.
                # Only a nonempty, still-valid prefix can authorize entry.
                tracking = exit_step is None and rim_step is not None
                if not self._guarded_exit(ticks, k, points, rim_step if tracking else exit_step,
                                          configurations, arrival, following_load=window if tracking else None):
                    return dict(phase="interaction", step=k, reason="dynamic_collision",
                                group="expired_prediction", anchor=limiting.anchor_id, time_s=t)
                if hasattr(h, "log"):
                    h.log("interaction_preview_horizon", anchor=limiting.anchor_id, valid_until_s=end,
                          preview_until_s=t-self.dt_s, preview_ticks=k-1, requested_ticks=len(ticks)-1,
                          contact_end_tick=rim_step, frame_exit_tick=exit_step)
                break
            if exit_step is None:
                inc = a.transform_at(t) @ inverse
            points[k] = transform_points(inc, points[k])
            rotations[k] = inc[:3,:3] @ rotations[k]
            q = Q[k - 1 : k]
            for _ in range(3):
                q = h.cm._dls(q, rotations[k : k + 1], points[k : k + 1], Q[k - 1 : k], lim[:, 0], lim[:, 1])
            Q[k] = q[0]
            full = h.rm.full_q(q, apertures[k])
            R, p = h.rm.site_pose(full)
            configurations.append(full[0])
            sites_R.append(R[0])
            sites_p.append(p[0])
            if skill == "set_gripper":
                if first and grip == "open":
                    load_events.append((k-1, "opening"))
                    window.opening(sites_R[-2], sites_p[-2], Q[k-1], apertures[k-1], t-self.dt_s)
                if last and grip == "close":
                    window.closing(R[0], p[0], t)
                    load_events.append((k, "closing"))
                if last and grip == "open":
                    if not len(a.points):
                        return {"phase":"interaction", "step":k, "reason":"anchor_tracking_lost"}
                    window.latch = open_latch(a, window.on_support if window.support is a else None)
            if exit_step is None and window.latch:
                opening = window.latch["grip"] == "open"
                if opening or skill not in ("wait", "set_gripper"):
                    departed, hit = window.withdrawal(full[0], p[0], t)
                    if hit:
                        return dict(hit, phase="interaction", step=k, reason="dynamic_collision")
                    if departed:
                        if not opening:
                            break
                        if rim_step is None:
                            rim_step = k
                        if not window.rim.follow_load:
                            exit_step = k
        n = len(configurations)
        self._preview_actions = n - 1
        Q, rotations, points, apertures = Q[:n], rotations[:n], points[:n], apertures[:n]
        full_q, fitted_R, fitted_p = map(np.asarray, (configurations, sites_R, sites_p))
        ep = np.linalg.norm(points - fitted_p, axis=1)
        er = np.linalg.norm(rot_err(rotations, fitted_R), axis=1)
        margin = np.minimum(Q - lim[:, 0], lim[:, 1] - Q)
        bad = np.flatnonzero(
            (ep > 0.010)
            | (er > 0.05)
            | (margin.min(1) < JOINT_SLACK)
            | (np.max(np.abs(np.diff(Q, axis=0, prepend=q_end[None])), axis=1) > 0.12)
        )
        if len(bad):
            k = int(bad[0])
            return {
                "phase": "interaction",
                "step": k,
                "reason": "continuous_ik",
                "position_error_m": float(ep[k]),
                "rotation_error_rad": float(er[k]),
                "joint_margin_rad": float(margin[k].min()),
            }
        # Each static group still sees all measured nontarget surfaces; a moving target
        # is removed from this map and checked separately with point-level exemptions.
        thresholds = {
            "arm": 0.005,
            "palm": 0.003,
            "finger": 0.005,
            "payload": 0.0,
            "plane_arm": 0.008,
            "plane_palm": 0.005,
            "plane_finger": 0.004,
            "plane_payload": 0.0,
        }
        for i in range(0, len(Q), 8):
            clear = h.checker.clearance(Q[i : i + 8], finger=apertures[i : i + 8], unknown=False)
            for group, threshold in thresholds.items():
                if group not in clear:
                    continue
                margins = clear[group]
                k = int(np.argmin(margins))
                if margins[k] < threshold:
                    return {
                        "phase": "interaction",
                        "step": i + k,
                        "reason": "static_collision",
                        "group": group,
                        "clearance": float(clear[group][k]),
                        "need": threshold,
                        **self._static_witness(Q[i + k], apertures[i + k], group),
                    }
        window = ContactWindow(self, a)
        for k, q in enumerate(Q):
            t = arrival + k*self.dt_s
            obstacle_time = t
            for index, event in load_events:
                if index != k:
                    continue
                if event == "opening":
                    window.opening(fitted_R[k], fitted_p[k], q, apertures[k], t)
                else:
                    window.closing(fitted_R[k], fitted_p[k], t)
            if hit := window.check(fitted_R[k], fitted_p[k], q, apertures[k], t, obstacle_time):
                return dict(hit, phase="interaction", step=k)
            if h.motion._self_collision(full_q[k]):
                return {"phase": "interaction", "step": k, "reason": "robot_self_collision"}
            if hit := self.check_dynamic_q(
                q,
                apertures[k],
                obstacle_time,
                contact_target=target if rim_step is None or k < rim_step else None,
            ):
                return dict(hit, phase="interaction", step=k, reason="dynamic_collision")
        if rim_step is not None and rim_step < n-1:
            return self._withdrawal_sweep(Q[rim_step:], fitted_p[rim_step:], apertures[rim_step:],
                                          arrival, rim_step)
        return None

    def _withdrawal_sweep(self, q, p, apertures, arrival, start):
        """Certify withdrawal with ordinary margins, including any remaining carrier motion."""
        rt, ck = self.rt, self.h.checker
        # A later grip change needs a new contact window and fresh slide bounds.
        changed = np.flatnonzero(apertures != apertures[0])
        if len(changed):
            return dict(phase="interaction", step=start + int(changed[0]), reason="new_grip_after_release")
        times = np.arange(len(q)) * self.dt_s
        launch = arrival + start*self.dt_s
        timed = SimpleNamespace(t=times, q=q, p=p, tube=np.zeros(len(q)))
        if self._recording is not None:
            self._recording.withdrawal = (timed, launch - arrival, apertures[0])
        hit = certify_dynamic_timed(ck, timed, launch, rt.entities, apertures[0],
                                    collision_points=rt.guarded_world_points)
        if hit:
            return dict(hit, phase="interaction", step=start+hit.get("path_index", 0), reason="dynamic_collision")
        if getattr(rt, "has_unseen", False):
            lost = rt.unseen_hit(ck, q, apertures[0], launch, launch+times[-1], sample_times=launch+times)
            if lost:
                return dict(phase="interaction", step=start, reason="dynamic_collision",
                            group="untracked_dynamic", unseen=lost)

    def _host_expired(self):
        return remaining_wall_s(self.h, clock=monotonic) == 0.

    def _safe_wait(self, n, finger, contact_target=None, *, search=None):
        if n <= 0:
            return
        rb = self.h.rb
        gate = getattr(self.rt, "gate", None) or rb.step_gate
        for _ in range(n):
            if self._host_expired():
                raise _Retry("timeout")
            # The scheduler can run independently of DynaMotion (e.g. CE-3).
            # Use its explicit contact target and current measurements.
            def pre(q_next):
                if getattr(rb, "step_pre", None) is not None:
                    if issue := self.rt.fresh_for_tick():
                        return issue
                hit = self.check_tick(rb.q(), q_next, rb.grip_cmd, target=contact_target)
                return ("dynamic_obstacle_clearance", hit) if hit else None

            def post():
                q = rb.q()
                aperture = encoder_slides(q)
                hit = self.check_dynamic_q(q, aperture, self.rt.now, contact_target=contact_target)
                return ("dynamic_obstacle_clearance", hit) if hit else None

            # Account for each physical hold just like a trajectory tick.
            # No refund for a refused command, preview, map refresh or IK.
            with search.execution(rb) if search is not None else nullcontext():
                tick = gate.hold_one("safe_wait", pre=pre, post=post)
            if not tick.ok:
                detail = dict(tick.detail)
                if "reason" in detail:
                    detail["obstacle_reason"] = detail.pop("reason")
                if tick.reason in ("no_feasible_brake", "timeout", "step_budget"):
                    raise _Retry(tick.reason, **detail)
                raise _Retry("dynamic_wait_blocked", guard_reason=tick.reason, **detail)

    def observe_plateau(self, anchor, signal):
        """Wait at most the original quiet interval, with no target contact permission."""
        rt, h, rb = self.rt, self.h, self.h.rb
        start, due = rt.now, signal.confirmation_due_s
        ident = anchor.anchor_id
        ticks = max(0, int(np.ceil((due - start) / self.dt_s - 1.e-9)))
        maximum = getattr(rb, "max_steps", None)
        if maximum is not None and rb.steps + ticks >= maximum - getattr(rb, "terminal_observation_steps", 0):
            return dict(ok=False, reason="step_budget", require_reobserve=True)
        h.log("target_confirmation", anchor=ident, wait_until_s=due, **signal.snapshot())

        def lost():
            return (rt.frame is not anchor or rt.tracks.get(ident) is not anchor or anchor.state == "UNTRACKED"
                    or rt.signals.get(ident) is not signal or signal.state == "lost")

        for _ in range(ticks):
            if lost() or signal.confirmation_due_s != due:
                break
            if self._host_expired():
                return dict(ok=False, reason="timeout", require_reobserve=True)
            try:
                self._safe_wait(1, h._finger())
            except _Retry as stop:
                return dict(ok=False, reason=stop.reason, detail=stop.detail, require_reobserve=True)
        # A reactivated material retains its own forecast and requires timed TRACE.
        # Waiting alone cannot mark it stationary or retire its collision surface.
        if not lost():
            rt.sync(force=True)
        if lost() or not np.isfinite(anchor.current_time) or abs(anchor.current_time - rt.now) > 1.e-8:
            return dict(ok=False, reason="anchor_tracking_lost", require_reobserve=True)
        if rt.orientation_lost():
            return dict(ok=False, reason="yaw_unobservable_reobserve", require_reobserve=True)
        h.log("target_confirmation_end", anchor=ident, waited_s=rt.now - start, **signal.snapshot())
        return None

    def _launch_certificate(self, timed, finger, target, search=None):
        """Choose a launch tick, check the path at that absolute time, and charge actual compute."""
        rt, rb = self.rt, self.h.rb
        timed = _execution_grid(timed, self.dt_s)
        if hit := self._expired(rt.now + float(timed.t[-1]), target):
            raise _Retry(hit["group"], **hit)
        if not rt.entities and not getattr(rt, "has_unseen", False):
            return rt.now
        for attempt in range(3):
            factor = getattr(rb, "realtime_factor", 0.)
            budget = max(self.dt_s, self._cert_s * 1.4) * factor
            ticks = np.ceil(budget / self.dt_s)
            if attempt:
                # On new evidence, recheck at the earliest expected launch,
                # including the clock's fractional residue. A fast recheck
                # need not advance another tick just to obtain a certificate.
                ticks = np.floor((self._cert_s * factor + getattr(rb, "_fraction", 0.)) / self.dt_s + 1.e-10)
            launch = rt.now + ticks * self.dt_s
            first_step = rb.steps
            start = monotonic()
            end = launch + float(timed.t[-1])
            evidence = _LaunchEvidence(rt, target, launch, end)
            finger = encoder_slides(rb.q())
            if evidence.unseen:
                if hit := rt.unseen_hit(self.h.checker, timed.q, finger, launch, launch + timed.t[-1],
                                       sample_times=launch + np.asarray(timed.t)):
                    self._cert_s = monotonic() - start
                    self._compensate(self._cert_s, "certificate", search)
                    raise _Retry(
                        "target_passed_window"
                        if hit.get("reason") == "target_passed_window"
                        else "anchor_tracking_lost",
                        unseen=hit,
                    )
            hit = certify_dynamic_timed(
                self.h.checker,
                timed,
                launch,
                evidence.entities,
                finger,
                target=target,
                target_anchor=evidence.anchor,
                aliases=evidence.aliases,
                collision_points=getattr(rt, "guarded_world_points", guarded_points),
            )
            self._cert_s = monotonic() - start
            self._compensate(self._cert_s, "certificate", search)
            if hit is not None:
                raise _Retry("dynamic_path_blocked", **hit)
            if rb.steps != first_step and not evidence.covers(_LaunchEvidence(rt, target, launch, end)):
                # Do not wait for a forecast that already changed while the
                # certificate was being computed, even after a missed slot.
                continue
            if rt.now > launch + 1.0e-7:
                # This pass missed its own launch deadline. Recheck the entire grid.
                continue
            self._safe_wait(round((launch - rt.now) / self.dt_s), finger, target, search=search)
            if hasattr(rt, "fresh_for_tick"):
                if refusal := rt.fresh_for_tick():
                    raise _Retry(refusal[0], require_reobserve=True, detail=refusal[1])
            if not evidence.covers(_LaunchEvidence(rt, target, launch, end)):
                continue
            if rt.last_jump and rt.last_jump["step"] > first_step:
                continue
            return rt.now
        raise _Retry("certificate_deadline")

    @staticmethod
    def _branch_key(index, sequence):
        # A corrective transit can contain one candidate with a nonzero wire
        # number. Keep that number and every command in the checked branch.
        return index, fingerprint([(s.get("id"), s.get("object"), s.get("checkpoint"), s["candidates"])
                                   for s in sequence])

    def _contact_evidence(self, *, measured_gate=False):
        """Immutable material evidence, including arrays the tracker can update in place."""
        rt, h = self.rt, self.h
        aliases = dict(getattr(rt, "aliases", {}))
        target = rt.frame.anchor_id
        root = aliases.get(target, target)
        unseen = bool(getattr(rt, "has_unseen", False))
        bodies = {}
        for a in rt.entities:
            # The measured phase gate explicitly reobserves its moving
            # material. Other forecasts cannot be replaced by that pose.
            independent = getattr(a, "independent_release", False)
            if measured_gate and (a is rt.frame or (aliases.get(a.anchor_id, a.anchor_id) == root
                    and not independent and not getattr(rt.frame, "independent_release", False))):
                bodies[id(a)] = (a.anchor_id, a.state, getattr(a, "revision", None), independent)
            else:
                bodies[id(a)] = (_valid_until(a), _forecast_key(a, rt.now, True))
        return (h.scene.version, load_snapshot(h, rt), bodies, aliases, frozenset(rt.lost),
                rt.now if unseen else None)

    def _phase_state(self):
        rt, rb = self.rt, self.h.rb
        a = rt.frame
        ref = rt.reference.get(a.anchor_id, ())
        return (rb.steps, id(a), _forecast_key(a, rt.now, True), _valid_until(a),
                tuple(np.asarray(x).tobytes() for x in ref), self._contact_evidence(),
                rb.q().tobytes(), tuple(x.tobytes() for x in rb.eef_pose()))

    def confirm_contact_evidence(self, evidence, *, search=None):
        """Account for the final exposure check, including any new guarded wait."""
        rt = self.rt
        start = monotonic()
        valid = (self._contact_coverage is not None and evidence == self._contact_evidence(measured_gate=True)
                 and not self._expired(rt.now, rt.frame.anchor_id) and self._contact_coverage.covers(self))
        prior, observing = getattr(rt, "awaiting_handoff", False), rt.clock_observing
        rt.awaiting_handoff = True
        try:
            self._compensate(monotonic() - start, "contact_evidence", search)
        finally:
            rt.awaiting_handoff, rt.clock_observing = prior, observing
        return valid and not self._host_expired()

    def _preview(self, q, R, p, arrival, following, finger, target, standoff_m=0.0, search=None):
        started = monotonic()
        hit = None
        self._preview_branch = None
        if following:
            segment = following[0]
            indices = segment.get("_candidate_indices", range(len(segment["candidates"])))
            rejected = []
            for index, candidate in zip(indices, segment["candidates"]):
                sequence = [dict(segment, candidates=[candidate]), *following[1:]]
                hit, status = self._contact_path_status(q, R, p, arrival, sequence, finger, target, standoff_m)
                if hit is None:
                    if status == "previewed_ok":
                        self._preview_branch = SimpleNamespace(branch=self._branch_key(index, sequence),
                            rejected=rejected, standoff=standoff_m, domain=self._contact_evidence(measured_gate=True))
                    break
                rejected.append(self._branch_key(index, sequence))
        self._compensate(monotonic() - started, "interaction_certificate", search)
        return hit

    def check_contact_alternative(self, segment, following):
        """Charge one selected branch and its remaining chain before allowing contact."""
        rt, h, rb = self.rt, self.h, self.h.rb
        anchor = rt.frame
        sequence = [segment, *following]
        approval, self._phase_approval = self._phase_approval, None
        index = segment["_candidate_indices"][0]
        budget_ticks = 0
        for _ in range(3):
            if self._host_expired():
                return dict(ok=False, reason="timeout", require_reobserve=True, actions=0)
            if (rt.frame is not anchor or anchor.state == "UNTRACKED"
                    or rt.tracks.get(anchor.anchor_id) is not anchor):
                return dict(ok=False, reason="anchor_tracking_lost", require_reobserve=True, actions=0)
            if rt.orientation_lost():
                return dict(ok=False, reason="yaw_unobservable_reobserve", require_reobserve=True, actions=0)
            # Only a completed, measured phase handoff can transfer its paid
            # preview. Ordinary preflight predictions never enter this path.
            if (approval is not None and rt.handoff is not None and rt.handoff[1] == rb.steps
                    and approval.standoff == getattr(rt.handoff, "standoff_m", None)
                    and approval.branch == self._branch_key(index, sequence)
                    and approval.state == self._phase_state()):
                h.log("dyna_contact_handoff_certificate", anchor=anchor.anchor_id, segment=segment.get("id"),
                      candidate=index, step=rb.steps)
                return None
            q = rb.q()[:7].copy()
            R, p = rb.eef_pose()
            finger = h._finger()
            step = rb.steps
            launch = (step + budget_ticks) * self.dt_s
            evidence = self._contact_evidence()
            # All alternatives share the measured standoff of their preceding
            # transit, including a short retreat that made room for the fingers.
            standoff = 0.
            if rt.standoff is not None and rt.standoff[0] == anchor.anchor_id:
                executed = getattr(h.tm, "last_executed", None)
                standoff = getattr(rt.standoff, "standoff_m", None)
                if standoff is None:
                    standoff = (executed[1].standoff or 0.) if executed else 0.
            started = monotonic()
            hit, status = self._contact_path_status(q, R, p, launch, sequence, finger, anchor.anchor_id, standoff)
            self._compensate(monotonic() - started, "contact_certificate")
            if self._host_expired():
                return dict(ok=False, reason="timeout", require_reobserve=True, actions=0)
            if hit is not None:
                return dict(ok=False, reason="interaction_window", window_detail=hit, actions=0)
            if status != "previewed_ok":
                return dict(ok=False, reason="contact_not_previewed", actions=0)
            cost = rb.steps - step
            if cost > budget_ticks:
                budget_ticks = cost
                continue
            for _ in range(budget_ticks - cost):
                if self._host_expired():
                    return dict(ok=False, reason="timeout", require_reobserve=True, actions=0)
                target = None if getattr(rt, "awaiting_handoff", False) else anchor.anchor_id
                if wait_hit := self.check_dynamic_q(rb.q(), finger, rt.now + self.dt_s, contact_target=target):
                    return dict(ok=False, reason="dynamic_wait_blocked", window_detail=wait_hit, actions=0)
                self._compensate(self.dt_s / rb.realtime_factor, "contact_certificate")
            if self._host_expired():
                return dict(ok=False, reason="timeout", require_reobserve=True, actions=0)
            if (rt.frame is not anchor or rt.tracks.get(anchor.anchor_id) is not anchor
                    or anchor.state == "UNTRACKED" or rt.orientation_lost()):
                continue
            # Moving occluders, a changed map or a shifted load require fresh IK
            # and geometry. Use the same seed tolerance as a native TRACE launch.
            if (evidence != self._contact_evidence() or abs(rt.now - launch) > 1.e-8
                    or abs(h._finger() - finger) > .001
                    or np.max(np.abs(rb.q()[:7] - q)) > h.tm.cfg["q_tol"]):
                continue
            h.log("dyna_contact_alternative_certificate", anchor=anchor.anchor_id, segment=segment.get("id"),
                  candidate=segment["_candidate_indices"][0], step=rb.steps, launch=launch,
                  certified_from_q=q.tolist(), measured_start_q=rb.q()[:7].tolist())
            return None
        reason = ("anchor_tracking_lost" if rt.frame is not anchor or anchor.state == "UNTRACKED"
                  else "yaw_unobservable_reobserve" if rt.orientation_lost() else "certificate_deadline")
        return dict(ok=False, reason=reason, require_reobserve=True, actions=0)

    def _outside_outbound(self, p, velocity):
        """A straight outbound target outside the arm's maximum geometric extension."""
        rm = self.h.rm
        shoulder = rm.arm_body_of_joint[0]
        _, positions = rm.fk(self.h.rb.q()[None])
        d = p - positions[0, shoulder]
        radius = np.linalg.norm(rm.site_p)
        link = rm.site_body
        while link != shoulder:
            radius += np.linalg.norm(rm.local_p[link])
            link = rm.parent[link]
            if link < 0:
                return False
        return np.linalg.norm(d) > radius and d @ velocity > 0

    def _alternate_phase(self, a, attempted):
        """Select a different, interior material pose from sensor history or forward twist."""
        rt = self.rt
        R, p = rt.target_pose(rt.now)
        inv_now = inv_T(a.transform_at(rt.now))
        measured = a.measured_poses
        if not measured:
            return None
        history = np.array([transform_points(T @ inv_now, p) for T in measured])
        center = (np.quantile(history, 0.1, axis=0) + np.quantile(history, 0.9, axis=0)) / 2
        velocity = a.linear_velocity + np.cross(a.angular_velocity, p - a.center)
        # Geometric evidence of an actual return along the observed route. A
        # historical point behind a one-way carrier is never a new future phase.
        n = len(history)
        recurring = False
        if n >= 3:
            axis = np.linalg.svd(history - history.mean(0), full_matrices=False)[2][0]
            projection = history @ axis
            recurring = (
                np.max(np.maximum.accumulate(projection) - projection) > 0.03
                and np.max(projection - np.minimum.accumulate(projection)) > 0.03
            )
        choices = []
        for i in np.linspace(0, n - 1, min(n, 32), dtype=int):
            if recurring or (history[i] - p) @ velocity > 0:
                choices.append(("observed", measured[i]))
        choices.extend(("predicted", a.transform_at(rt.now + dt)) for dt in (0.35, 0.7, 1.2, 1.8, 2.5))
        ranked = []
        for source, T in choices:
            inc = T @ inv_now
            pc = transform_points(inc, p)
            Rc = inc[:3, :3] @ R
            if any(np.linalg.norm(pc - old) < 0.035 for old in attempted):
                continue
            if np.any(pc < self.h.scene.lo) or np.any(pc > self.h.scene.hi):
                continue
            # Prefer the interior of the actual corridor, using measured samples
            # ahead of unsupported extrapolations in otherwise similar positions.
            rank = np.linalg.norm(pc - center) + (0.02 if source == "predicted" else 0)
            ranked.append((rank, source, Rc, pc, T))
        ranked.sort(key=lambda item: item[0])
        q = self.h.rb.q()[:7]
        limits = self.h.rm.limits[:7]
        seen = []
        for _, source, Rc, pc, T in ranked:
            if any(np.linalg.norm(pc - prev) < 0.025 for prev in seen):
                continue
            seen.append(pc)
            solutions = self.h.rm.solve_ik(Rc, pc, q, n_random=0, finger=self.h._finger())
            if len(solutions):
                slack = np.minimum(solutions - limits[:, 0], limits[:, 1] - solutions).min(axis=1).max()
                if slack >= JOINT_SLACK:
                    self.h.log(
                        "dyna_alternate_staging",
                        anchor=a.anchor_id,
                        position_m=pc,
                        source=source,
                        observed_recurrence=recurring,
                        joint_margin_rad=slack,
                    )
                    return Rc, pc, T
            if len(seen) >= 6:
                break
        return None

    @staticmethod
    def _next_standoff(hit, previous, target):
        """Re-submit the same nominal target inside its original 0–30 mm approach interval."""
        if hit.get("anchor") == target or hit.get("group") not in (
            "finger",
            "payload",
            "plane_finger",
            "plane_payload",
        ):
            return None
        if hit.get("window_reason", hit.get("reason")) not in ("static_collision", "dynamic_collision"):
            return None
        return next(
            (slide for slide in (0.005, 0.010, 0.015, 0.020, 0.025, 0.030) if slide > previous + 0.0005), None
        )

    def _phase_gate(self, actual, following, finger, *, search=None):
        """Hold the certified world pose until the moving contact passes its entry test."""
        rt = self.rt
        prior = getattr(rt, "awaiting_handoff", False)
        observing = getattr(rt, "clock_observing", False)
        rt.awaiting_handoff = True
        self._preview_branch = self._phase_approval = None
        try:
            result = self._wait_for_phase(actual, following, finger, search=search)
            if result[0] and self._preview_branch is not None:
                # The measured gate has rechecked the holding pose, aperture,
                # payload, target exposure and phase *after* charging the chain.
                self._phase_approval = self._preview_branch
                self._phase_approval.state = self._phase_state()
            return result
        finally:
            rt.awaiting_handoff = prior
            rt.clock_observing = observing

    def _wait_for_phase(self, actual, following, finger, *, search=None):
        rt, h = self.rt, self.h
        a = rt.frame
        start = rt.now
        checked_phase = None
        refreshed_at = -np.inf
        quiet_since = None
        moving_window = bool(following)
        # A future crossing can outrun an otherwise sufficient forecast.
        # Allow one new exposure at entry, never an extension of the old one.
        refresh = None
        retried = False
        # Observe phase directly, also across a reversal or temporary loss of velocity.
        # A visible free-space staging position can be maintained through a full cycle.
        omega = np.linalg.norm(a.angular_velocity)
        speed = np.linalg.norm(a.linear_velocity)
        width = np.linalg.norm(h.scene.hi - h.scene.lo)
        cycle = 2 * np.pi / omega if omega > 0.10 else 2 * width / max(0.025, speed)
        horizon = start + max(2.0, cycle + 1.0)
        tick = 0
        gate = {}
        while rt.now <= horizon:
            if self._host_expired():
                return False, "timeout", dict(gate, wait_s=rt.now - start)
            if refresh is not None:
                crossing, last_exposure, refusal = refresh
                if rt.now > crossing + .25:
                    return False, "interaction_window", refusal
            if getattr(rt, "orientation_lost", lambda: False)():
                return False, "yaw_unobservable_reobserve", {"anchor": a.anchor_id}
            if rt.frame is not a or a.state == "UNTRACKED":
                return False, "anchor_tracking_lost", {"wait_s": rt.now - start}
            # Observation and preview can each consume guarded ticks. Pair a
            # measured posture with its own pose, never an earlier hold pose.
            hold_R, hold_p = h.rb.eef_pose()
            hold_q = h.rb.q()
            if len(hold_q) > 8:
                finger = float((hold_q[7] - hold_q[8]) / 2.)
            inc = a.transform_at(rt.now) @ inv_T(actual["aim_transform"])
            R = inc[:3, :3] @ actual["R"]
            p = transform_points(inc, actual["p"])
            gate = handoff_error(h.rb, R, p)
            if checked_phase is not None and (
                rt.now > checked_phase.time_s + 0.25
                or (rt.last_jump and rt.last_jump["step"] > checked_phase.step)
                or np.max(np.abs(hold_q[:7] - checked_phase.q[:7])) > h.tm.cfg["q_tol"]
                or np.linalg.norm(hold_p - checked_phase.p) > .010
                or np.linalg.norm(rot_err(checked_phase.R, hold_R)) > .05
                or abs(finger - checked_phase.finger) > .001
                or load_snapshot(h, rt) != checked_phase.load
            ):
                checked_phase = None
            # Certify the upcoming crossing while waiting at the safe staging pose.
            # The handoff still uses the live, observed 6D pose after this compute.
            if moving_window and checked_phase is None:
                nxt = a.transform_at(rt.now + 0.1) @ inv_T(actual["aim_transform"])
                velocity = (transform_points(nxt, actual["p"]) - p) / 0.1
                eta_lin = float((hold_p - p) @ velocity / max(velocity @ velocity, 1.0e-10))
                eta_candidates = []
                if np.linalg.norm(a.angular_velocity) > 0.08:
                    r_vec = rot_err(hold_R, R)
                    eta_rot = float((r_vec @ a.angular_velocity) / max(a.angular_velocity @ a.angular_velocity, 1.0e-10))
                    if 0.0 <= eta_rot <= 0.90:
                        eta_candidates.append(eta_rot)
                if 0.0 <= eta_lin <= 1.5:
                    eta_candidates.append(eta_lin)
                eta_candidates.append(0.0)
                phase = None
                for eta_try in eta_candidates:
                    p_try = rt.now + eta_try
                    pred = a.transform_at(p_try) @ inv_T(actual["aim_transform"])
                    if (
                        np.linalg.norm(transform_points(pred, actual["p"]) - hold_p) <= 0.010
                        and np.linalg.norm(rot_err(pred[:3, :3] @ actual["R"], hold_R)) <= 0.05
                    ):
                        phase = p_try
                        break
                if (phase is not None and
                        (refresh is None or rt.now >= crossing - self.dt_s or gate["handoff_ok"])):
                    if refresh is not None:
                        refresh = None
                        # Waiting and sensing can each change the measured branch.
                        # Go back to the top before any fresh IK or handoff.
                        if a.current_time < rt.now - 1.e-8:
                            rt.sync(force=True)
                        if a.current_time <= last_exposure or a.current_time < rt.now - 1.e-8:
                            return False, "interaction_window", refusal
                        continue
                    last_map = max(self._staging_map_step, h.motion.frames[0].step)
                    if h.rb.steps - last_map >= 4 and abs(phase - refreshed_at) > 1.5:
                        started = monotonic()
                        rt.refresh_staging_map()
                        self._staging_map_step = h.rb.steps
                        refreshed_at = phase
                        self._compensate(monotonic() - started, "staging_perception", search)
                        if h.rb.steps != self._staging_map_step:
                            continue
                    preview_start, exposure = rt.now, a.current_time
                    # Capture the domain before the preview can advance the clock.
                    sample = SimpleNamespace(time_s=phase, step=h.rb.steps, q=hold_q.copy(), p=hold_p.copy(),
                                             R=hold_R.copy(), finger=finger, load=load_snapshot(h, rt))
                    rejected = self._preview(
                        sample.q[:7],
                        hold_R,
                        hold_p,
                        phase,
                        following,
                        finger,
                        a.anchor_id,
                        actual["standoff"],
                        search,
                    )
                    if rejected is None:
                        checked_phase = sample
                    elif (not retried and rejected.get("group") == "expired_prediction"
                          and rejected.get("anchor") == a.anchor_id and phase > preview_start + self.dt_s
                          and rt.now <= phase + .25):
                        retried = True
                        refresh = (phase, exposure, rejected)
                        h.log("interaction_preview_refresh", anchor=a.anchor_id, preview_s=preview_start,
                              exposure_s=exposure, phase_s=phase, witness=rejected)
                    else:
                        return False, "interaction_window", rejected
                    continue
            if gate["handoff_ok"] and (
                not moving_window or (checked_phase is not None and abs(rt.now - checked_phase.time_s) <= 0.25)
            ):
                # When the passing target is still approaching, use the closest sampled
                # phase inside the admissible gate instead of entering at its upstream edge.
                nxt = a.transform_at(rt.now + self.dt_s) @ inv_T(actual["aim_transform"])
                next_p = transform_points(nxt, actual["p"])
                next_R = nxt[:3, :3] @ actual["R"]
                next_ep = float(np.linalg.norm(next_p - hold_p))
                next_er = float(np.linalg.norm(rot_err(next_R, hold_R)))
                improving = (
                    next_ep <= 0.010
                    and next_er <= 0.05
                    and (
                        next_ep + 0.0002 < gate["position_error_m"]
                        or next_er + 0.003 < gate["rotation_error_rad"]
                    )
                )
                if improving:
                    try:
                        self._safe_wait(1, finger, a.anchor_id, search=search)
                    except _Retry as exc:
                        return False, exc.reason, exc.detail
                    continue
                if a.current_time < rt.now - 1.0e-8:
                    rt.sync(force=True)
                    if a.current_time < rt.now - 1.0e-8:
                        return (
                            False,
                            "anchor_tracking_lost",
                            {"anchor": a.anchor_id, "measured_s": a.current_time},
                        )
                    continue
                if self._preview_branch is not None:
                    step = h.rb.steps
                    if not self.confirm_contact_evidence(self._preview_branch.domain, search=search):
                        self._preview_branch = None
                    if h.rb.steps != step:
                        # Even one compensated tick invalidates the measured
                        # gate. Get the next exposure before handing over.
                        continue
                gate.update(
                    nominal_pose_m=transform_points(inc, actual["nominal"]).tolist(),
                    standoff_m=actual["standoff"],
                    standoff_target_m=p.tolist(),
                    standoff_rotation=R.tolist(),
                    standoff_time_s=rt.now,
                    anchor_id=a.anchor_id,
                    phase_wait_s=rt.now - start,
                )
                if self._host_expired():
                    return False, "timeout", dict(gate, wait_s=rt.now - start)
                return True, "arrived", gate
            if tick == 0:
                h.log("dyna_phase_wait", anchor=a.anchor_id, **gate)
            tick += 1
            quiet = np.linalg.norm(a.linear_velocity) < 0.005 and np.linalg.norm(a.angular_velocity) < 0.02
            quiet_since = (rt.now if quiet_since is None else quiet_since) if quiet else None
            if quiet_since is not None and rt.now - quiet_since >= 1.0 and not gate["handoff_ok"]:
                return False, "phase_stopped", gate
            if np.linalg.norm(a.angular_velocity) < 0.02 and self._outside_outbound(p, a.linear_velocity):
                return False, "target_passed_window", gate
            try:
                # A failed preview cannot authorize even incidental target contact.
                self._safe_wait(1, finger, None if refresh is not None else a.anchor_id, search=search)
            except _Retry as exc:
                return False, exc.reason, exc.detail
        return False, "intercept_window_unavailable", dict(gate, wait_s=rt.now - start)

    def _same_target(self):
        return (self.rt.frame is self._flight_anchor and self.rt.tracks.get(self._target) is self._flight_anchor
                and self._flight_anchor.anchor_id == self._target)

    def _contact_tick(self, k, settle, next_q):
        """A flight tick can use only the contact authorized for its entire interval."""
        terminal = self._flight_terminal
        elapsed = self.h.rb.steps - self._launch_step
        if settle:
            if elapsed < len(terminal) - 1 or not terminal[-1]:
                return False
        elif (k != elapsed or k < 0 or k + 1 >= len(terminal)
              or not (terminal[k] and terminal[k + 1])):
            return False
        # Fresh tracking and actuator feedback can move the actual command
        # outside the certified goal region, even on a nominal hold.
        current = self.h.rb.eef_pose()[1]
        predicted = self.h.rm.site_pose(np.atleast_2d(next_q)[:, :7])[1][0]
        return _near_goal(current, self._flight_goal) and _near_goal(predicted, self._flight_goal)

    @property
    def measured_target(self):
        """Recheck the observed endpoint after the command and tracker update."""
        step, target = self._measured_target
        if target is not None and (step != self.h.rb.steps or not self._same_target()
                                   or not _near_goal(self.h.rb.eef_pose()[1], self._flight_goal)):
            return step, None
        return step, target

    def _watch(self, measured, next_q, k, settle):
        rt = self.rt
        self._measured_target = (None, None)
        if hasattr(rt, "fresh_for_tick"):
            if refusal := rt.fresh_for_tick():
                return dict(reason=refusal[0], detail=refusal[1])
        if self._target is not None and not self._same_target():
            return {"reason": "anchor_tracking_lost", "anchor": self._target}
        if rt.frame is not None and rt.now + self.dt_s > _valid_until(rt.frame) + 1e-9:
            return {"reason": "expired_prediction", "anchor": rt.frame.anchor_id}
        if rt.frame is not None and getattr(rt, "orientation_lost", lambda: False)():
            return {"reason": "yaw_unobservable_reobserve", "anchor": rt.frame.anchor_id}
        if rt.frame is not None:
            jump = getattr(rt, "last_jump_by_id", {}).get(rt.frame.anchor_id, rt.last_jump)
            if rt.frame.state == "UNTRACKED":
                return {"reason": "anchor_tracking_lost", "anchor": rt.frame.anchor_id}
            if jump and jump["step"] > self._launch_step and jump["ident"] == rt.frame.anchor_id:
                return {
                    "reason": "anchor_jump",
                    "observation_step": jump["step"],
                    **{k: v for k, v in jump.items() if k != "step"},
                }
        if self._flight_payload != load_snapshot(self.h, rt):
            return {"reason": "payload_changed"}
        # A fresh observation or actual feedback can differ from the timed
        # launch path. Check the whole proposed interval, including settling.
        target = self._target if self._target is not None and self._contact_tick(k, settle, next_q) else None
        hit = self.check_tick(measured, next_q, self._flight_grip, target=target)
        if hit:
            return dict(hit, reason="dynamic_guard")
        self._measured_target = (self.h.rb.steps + 1, target)
        return None

    def transit(self, native_transit, goals, name, anchor_ids=None, following=None, *, next_segment=None):
        self._phase_approval = None
        try:
            search = SearchBudget(self.h.tm.budget_ms)
            bound = self.rt.frame
            result = self._transit(native_transit, goals, name, following, next_segment, search=search)
            if self._payload_stop(result) and not (next_segment or {}).get("_local_standoff_recert"):
                renewed = self._renew_payload(goals, bound, result[2]["detail"], search)
                if renewed is not None:
                    # Preserve the chosen wire target. A relative displacement was resolved
                    # at segment entry and must not be added to the stopped pose again.
                    result = self._transit(native_transit, [renewed], name, following, next_segment, search=search)
                    result[2]["payload_replanned"] = True
            a = self.rt.frame
            if a is None and (next_segment is None or not any(c.get("anchor_id") for c in next_segment["candidates"])):
                return result
            ok, reason, detail = result
            if ok and (next_segment is not None or "arrival_state" in detail):
                motion = self.h.motion
                R, p = self.h.rb.eef_pose()
                handoff_gate = None
                if "handoff_ok" in detail:
                    handoff_gate = {key: detail[key] for key in ("handoff_ok", "position_error_m",
                                      "rotation_error_rad", "joint_speed_rad_s") if key in detail}
                if next_segment is not None:
                    detail["next_entry"] = self.next_entry(motion, next_segment, R, p, handoff_gate)
                detail["realized_pose_wxyz"] = motion.bridge.pose_wxyz(R, p)
                if "nominal_pose_m" in detail and "standoff_rotation" in detail:
                    nominal = np.asarray(detail["nominal_pose_m"])
                    goal_R = np.asarray(detail["standoff_rotation"])
                    detail.update(target_xyz_m=nominal.tolist(),
                                  requested_pose_wxyz=motion.bridge.pose_wxyz(goal_R, nominal),
                                  position_error_m=float(np.linalg.norm(nominal-p)),
                                  orientation_error_rad=float(np.linalg.norm(rot_err(goal_R, R))))
            return result
        except _Retry as stop:
            return False, stop.reason, stop.detail

    @staticmethod
    def _payload_stop(result):
        if not isinstance(result, tuple) or len(result) != 3 or result[0] or result[1] != "dynamic_stop":
            return False
        failure = result[2].get("detail")
        return (isinstance(failure, dict) and failure.get("reason") == "payload_changed"
                and not any(d.get(flag) for d in (result[2], failure)
                            for flag in ("unsafe_to_wait", "require_reobserve"))
                and failure.get("brake_state") == "stopped" and not failure.get("latched_terminal"))

    def _renew_payload(self, goals, bound, failure, search):
        """Allow one fresh plan after a measured stop and an in-hand geometry update."""
        h, rt = self.h, self.rt
        launch = getattr(h.tm, "last_carry", None)
        if (launch is None or h.rb.steps <= launch.step or failure.get("last_step") != h.rb.steps
                or failure.get("first_step") != launch.step + 1):
            return None
        winner = next((g for g in goals if g[0] == launch.candidate), None)
        if winner is None:
            return None

        def still_held():
            rb, motion = h.rb, h.motion
            release = motion.release_machine
            return (monotonic() < search.deadline_s
                    and not getattr(rb, "latched_terminal", False)
                    and getattr(getattr(rb, "step_ledger", None), "pending", None) is None
                    and getattr(rb, "brake_state", None) == "stopped"
                    and np.max(np.abs(rb.joint_vel()[:7])) < .05
                    and h.objects.get(h.held) is launch.material and h.checker.attached is not None
                    and h.checker.attached.oid == h.held and release.state == "HELD"
                    and release.last_committed == motion.gripper_command == "close"
                    and release.last_committed_step == launch.committed_step
                    and rt.frame is bound and (bound is None or bound.state != "UNTRACKED"))

        if not still_held() or load_snapshot(h, rt) == launch.geometry:
            return None
        rt.sync(force=True)
        if not still_held() or rt.now + self.dt_s > _valid_until(bound) + 1.e-9:
            return None
        rt.handoff = rt.standoff = None
        h.motion._standoff_relay = h.motion._last_handoff = None
        h.log("payload_replan", start_step=launch.step, stopped_step=h.rb.steps, candidate=launch.candidate,
              remaining_solver_ms=round((search.deadline_s - monotonic()) * 1000., 2))
        return winner

    def _prediction_window(self, bound):
        """A newer exposure of the same body can support a new timed check.

        TRACE's static result has not been launched. Its original observation
        does not extend merely because time passed or the object was renamed.
        """
        rt = self.rt
        def sources():
            bodies = {a.anchor_id:a for a in getattr(rt, "entities", ())}
            if bound is not None:
                bodies[bound.anchor_id] = bound
            return bodies
        original = {key:(a, a.current_time, _valid_until(a)) for key,a in sources().items()}
        def until():
            current = sources()
            end = np.inf
            if bound is not None and rt.frame is not bound:
                return -np.inf
            for key,(a, seen, expiry) in original.items():
                if current.get(key) is not a or a.current_time < seen:
                    return -np.inf
                if a.current_time <= seen + 1.e-9:
                    end = min(end, expiry)
            for a in current.values():
                if a.state == "UNTRACKED" or not np.isfinite(a.current_time) or a.current_time > rt.now + 1.e-8:
                    return -np.inf
                end = min(end, _valid_until(a))
            return end
        return until

    def _monitor_static(self, bound):
        """Ordinary TRACE keeps its requested pose until measurements invalidate it."""
        rt = self.rt

        def issue():
            if hasattr(rt, "fresh_for_tick"):
                if refusal := rt.fresh_for_tick():
                    return dict(reason=refusal[0], detail=refusal[1])
            if bound is not None:
                if rt.frame is not bound or bound.state == "UNTRACKED":
                    return dict(reason="anchor_tracking_lost", anchor=bound.anchor_id)
                if rt.now + self.dt_s > _valid_until(bound) + 1.e-9:
                    return dict(reason="expired_prediction", anchor=bound.anchor_id)
            if (requires_prediction(bound) or rt.entities or getattr(rt, "has_unseen", False)):
                return dict(reason="motion_evidence_changed")

        @contextmanager
        def certificate(req, resp, snap, grip, finger):
            if hit := issue():
                raise _Retry(hit["reason"], require_reobserve=True)
            ex = self.h.ex
            previous = getattr(ex, "dynamic_flight_guard", None)
            payload = load_snapshot(self.h, rt)
            def watch(*args):
                nonlocal payload
                if refusal := issue():
                    return refusal
                measured = load_snapshot(self.h, rt)
                if payload != measured:
                    # Always compare to the fixed plan, never to the previous
                    # measurement's envelope. Small changes cannot accumulate.
                    if not payload.covers_static(measured, req.bodies):
                        return {"reason": "payload_changed"}
                    payload = measured
                return previous(*args) if previous else None
            ex.dynamic_flight_guard = watch
            try:
                yield
            finally:
                ex.dynamic_flight_guard = previous
        def refresh():
            if hit := issue():
                raise _Retry(hit["reason"], require_reobserve=True)
        return certificate, refresh

    def _transit(self, native_transit, goals, name, following, next_segment=None, *, search):
        rt, h = self.rt, self.h
        def run_native(planned, resolved):
            if resolved is None:
                return native_transit(planned, name)
            return native_transit(planned, name, next_segment=resolved)
        bound = rt.frame
        if bound is not None and bound.state == "UNTRACKED":
            raise _Retry("anchor_tracking_lost", anchor=bound.anchor_id, require_reobserve=True)
        if (not requires_prediction(bound) and not getattr(rt, "entities", ())
                and not getattr(rt, "has_unseen", False)):
            successor = next_segment
            if successor is not None and any(c.get("anchor_id") for c in successor["candidates"]):
                successor = self._resolved_entry(h.motion, successor, rt.now)
            # A name alone supplies no evidence of motion. Keep the original
            # ranking, targets and TRACE budget, with an explicit intrusion guard.
            certificate, refresh = self._monitor_static(bound)
            with h.tm.flight(certificate=certificate, refresh=refresh, search=search,
                             valid_until_s=_valid_until(bound), clock_s=lambda: rt.now):
                try:
                    result = run_native(goals, successor)
                except _Retry as stop:
                    if stop.reason != "motion_evidence_changed":
                        raise
                else:
                    if (not isinstance(result, tuple) or result[1] != "dynamic_stop"
                            or result[2].get("detail", {}).get("reason") != "motion_evidence_changed"):
                        return result
            # Re-plan from the measured stop under the original deadline.
            if hasattr(rt, "sync"):
                rt.sync(force=True)
            if bound is not None and (rt.frame is not bound or bound.state == "UNTRACKED"):
                raise _Retry("anchor_tracking_lost", anchor=bound.anchor_id, require_reobserve=True)
        # A moving obstacle requires a timed certificate but cannot turn a
        # stationary selected target into an intercept or discard its alternatives.
        a = bound if requires_prediction(bound) else None

        def require_target():
            # Planning, certificate checks and candidate search can all advance
            # the sensors. Only the material bound for this request may be used.
            if bound is not None and (rt.frame is not bound or bound.state == "UNTRACKED"):
                raise _Retry(rt.missing_anchor_reason(bound.anchor_id), anchor=bound.anchor_id, require_reobserve=True)
            if a is None and requires_prediction(bound):
                raise _Retry("motion_evidence_changed", require_reobserve=True)

        following = rt.following if following is None else following
        predict = (
            a is not None
            and (np.linalg.norm(a.linear_velocity) > 0 or np.linalg.norm(a.angular_velocity) > 0)
        )
        _, pos = h.rb.eef_pose()
        duration = max(0.2, np.linalg.norm(goals[0][2] - pos) / (0.14 if h.held else 0.22))
        interruptions = 0
        alternate = None
        phases = []
        phase_index = 0
        tried = set()
        eligible = set()
        fixed_standoff = None
        last = {}
        # Timing refinement and flight interruptions have separate budgets. Both stay
        # inside this motion call and use the original validated contract.
        local = bool(next_segment and next_segment.get("_local_standoff_recert"))
        # Intercept phases share one upper bound. A failed phase cannot buy
        # another full search by calling the native transit again.
        for iteration in range(1 if local else 29):
            require_target()
            if iteration >= 8 + len(tried):
                break
            if monotonic() >= search.deadline_s:
                return False, "certificate_deadline", {"require_reobserve": True}
            start = rt.now
            earliest = start + duration + self._settle_s
            aimed = earliest + self._plan_delay_s
            if a is not None:
                horizon = _valid_until(a)
                if earliest > horizon + 1.e-9:
                    return False, "expired_prediction", {"anchor": a.anchor_id, "require_reobserve": True}
                # Use the last admissible phase for the proposal only. The
                # actual arrival is checked again using fresh observations.
                aimed = min(aimed, horizon)
            planned = goals
            aim_transform = np.eye(4)
            if a is not None:
                aim_time = aimed if predict else start
                Rg, pg = rt.target_pose(aim_time)
                aim_transform = a.transform_at(aim_time)
                if alternate is not None:
                    Rg, pg, aim_transform = alternate
                planned = [(goals[0][0], Rg, pg)]
            resolved = (self._resolved_entry(h.motion, next_segment, aimed, aim_transform)
                        if next_segment is not None else None)
            def legal_standoff(R, p, s, phase_segment):
                if phase_segment is None:
                    return True
                for candidate in phase_segment["candidates"]:
                    interval = standoff_intervals(h.motion, candidate, R, p)
                    if interval and interval[0] - 1.e-9 <= s <= interval[1] + 1.e-9:
                        return True
                return False

            tm = h.tm
            actual = {}

            def next_candidate(hit, previous):
                nonlocal alternate, fixed_standoff, phase_index
                require_target()
                if a is None or not predict:
                    return False
                if not phases:
                    phases.append((Rg, pg, aim_transform))
                tried.add((phase_index, round((fixed_standoff or 0.0) * 1000)))
                tried.add((phase_index, round(previous * 1000)))
                if self._next_standoff(hit, previous, a.anchor_id) is not None:
                    eligible.add(phase_index)
                if len(phases) < 3:
                    started = monotonic()
                    proposal = self._alternate_phase(a, [phase[1] for phase in phases])
                    self._compensate(monotonic() - started, "staging_search", search)
                    require_target()
                    if proposal is not None:
                        phases.append(proposal)
                options = [
                    (level + i, i, 5 * level)
                    for i in range(len(phases))
                    for level in range(7 if i in eligible else 1)
                    if (i, 5 * level) not in tried and legal_standoff(
                        phases[i][0], phases[i][1], .005 * level,
                        self._resolved_entry(h.motion, next_segment, aimed, phases[i][2])
                        if next_segment is not None else None)
                ]
                if not options:
                    return False
                _, phase_index, mm = min(options)
                alternate = phases[phase_index]
                fixed_standoff = mm / 1000.0
                h.log(
                    "dyna_standoff_retry",
                    anchor=a.anchor_id,
                    nominal_m=alternate[1],
                    phase_index=phase_index,
                    previous_m=previous,
                    selected_m=fixed_standoff,
                    witness=hit,
                )
                return True

            @contextmanager
            def checked(req, resp, snap, grip, finger):
                nonlocal duration
                require_target()
                timed = resp.timed
                duration = float(timed.t[-1])
                launch = rt.now
                # Physical advance already includes charged perception and
                # planning. Never count the wall cost of applying holds again.
                self._plan_delay_s = max(0., launch - start)
                arrive = launch + duration + self._settle_s
                if a is not None and arrive > _valid_until(a) + 1.e-9:
                    raise _Retry("expired_prediction", anchor=a.anchor_id, require_reobserve=True)
                preposition = alternate is not None
                if predict and alternate is None:
                    R, p = rt.target_pose(arrive)
                    ep = float(np.linalg.norm(p - pg))
                    er = float(np.linalg.norm(rot_err(R, Rg)))
                    # For an early plan, the certified goal is ahead. Wait only the
                    # measured difference with a live guard, then check at launch.
                    if aimed > arrive and (ep > 0.007 or er > 0.035):
                        self._safe_wait(round((aimed - arrive) / self.dt_s), finger, search=search)
                        require_target()
                        launch = rt.now
                        arrive = launch + duration + self._settle_s
                        if arrive > _valid_until(a) + 1.e-9:
                            raise _Retry("expired_prediction", anchor=a.anchor_id, require_reobserve=True)
                        R, p = rt.target_pose(arrive)
                        ep, er = float(np.linalg.norm(p - pg)), float(np.linalg.norm(rot_err(R, Rg)))
                    preposition = ep > 0.007 or er > 0.035
                    if preposition:
                        h.log(
                            "dyna_preposition",
                            request_id=req.request_id,
                            planned_phase_s=aimed,
                            arrival=arrive,
                            position_error_m=ep,
                            rotation_error_rad=er,
                        )
                target = a.anchor_id if a is not None else None
                if a is not None and getattr(rt, "orientation_lost", lambda: False)():
                    raise _Retry("yaw_unobservable_reobserve", anchor=target)
                if a is not None and requires_prediction(a) and following and not preposition:
                    if hit := self._preview(
                        timed.q[-1],
                        timed.R[-1],
                        timed.p[-1],
                        arrive,
                        following,
                        finger,
                        target,
                        resp.standoff or 0.0,
                        search,
                    ):
                        raise _Retry(
                            "interaction_window",
                            **{k: v for k, v in hit.items() if k != "reason"},
                            window_reason=hit.get("reason"),
                            actual_standoff_m=float(resp.standoff or 0.0),
                        )
                    require_target()
                launch = self._launch_certificate(timed, finger, target, search)
                arrive = launch + duration + self._settle_s
                require_target()
                if a is not None and arrive > _valid_until(a) + 1e-9:
                    raise _Retry("expired_prediction", anchor=target, require_reobserve=True)
                if predict:
                    R, p = rt.target_pose(arrive)
                    preposition |= np.linalg.norm(p - pg) > 0.007 or np.linalg.norm(rot_err(R, Rg)) > 0.035
                if np.max(np.abs(h.rb.q()[:7] - np.asarray(req.start_q)[:7])) > tm.cfg["q_tol"]:
                    raise _Retry("launch_posture_changed")
                self._flight_grip, self._flight_payload = grip, load_snapshot(h, rt)
                self._target, self._launch_step = target, h.rb.steps
                self._flight_anchor, self._flight_goal = a, timed.p[-1].copy()
                self._flight_terminal = _terminal_samples(_execution_grid(timed, self.dt_s))
                actual.update(
                    nominal=pg if a is not None else timed.p[-1],
                    R=timed.R[-1],
                    p=timed.p[-1],
                    standoff=float(resp.standoff or 0.0),
                    arrive=arrive,
                    timed=duration,
                    launch=launch,
                    aim_transform=aim_transform,
                    finger=finger,
                    preposition=preposition,
                )
                h.log(
                    "dyna_transit_certificate",
                    request_id=req.request_id,
                    launch=launch,
                    arrive=arrive,
                    samples=len(timed.t),
                    entities=[ent.anchor_id for ent in rt.entities],
                    cert4d=True,
                )
                prior_guard = getattr(h.ex, "dynamic_flight_guard", None)
                h.ex.dynamic_flight_guard = self._watch
                try:
                    yield
                finally:
                    h.ex.dynamic_flight_guard = prior_guard
                    self._measured_target = (None, None)

            def prepare(ends):
                # Keep the nominal goal and signed approach. The certificate
                # remains authoritative for the actual terminal pose.
                if fixed_standoff is None:
                    return ends
                valid = [end for end in ends if legal_standoff(end.R, end.p, fixed_standoff, resolved)]
                for end in valid:
                    end.standoff = fixed_standoff
                return valid

            def revision():
                frame = rt.frame
                return None if frame is None else (id(frame), frame.anchor_id, getattr(frame, "revision", None))

            prediction_until = self._prediction_window(bound)
            with tm.flight(prepare=prepare, certificate=checked, clock_s=lambda: rt.now,
                           revision=revision, search=search, refresh=require_target, prediction_until=prediction_until):
                try:
                    ok, reason, detail = run_native(planned, resolved)
                except _Retry as e:
                    if local:
                        return False, e.reason, e.detail
                    last = e.detail
                    h.log("dyna_intercept_retry", reason=e.reason, iteration=iteration, detail=last)
                    if e.reason == "interaction_window":
                        if next_candidate(last, last.get("actual_standoff_m", 0.0)):
                            continue
                        return False, e.reason, {"window_detail": last}
                    if e.reason in (
                        "dynamic_path_blocked",
                        "launch_posture_changed",
                        "certificate_deadline",
                    ):
                        # Change relative phase before submitting an independent TRACE request.
                        require_target()
                        delay = max(4, round(0.35 / self.dt_s))
                        try:
                            self._safe_wait(delay, h._finger(), search=search)
                        except _Retry as stop:
                            return False, stop.reason, stop.detail
                        continue
                    return False, e.reason, last
            if not ok:
                failure = detail.get("detail", {})
                typed = failure.get("reason") if isinstance(failure, dict) else None
                if (
                    reason == "dynamic_stop"
                    and typed in ("anchor_jump", "dynamic_guard")
                    and interruptions < 2
                ):
                    interruptions += 1
                    rt.sync(force=True)
                    h.log("dyna_flight_replan", reason=typed, attempt=interruptions, detail=failure)
                    predict = a is not None
                    continue
                if reason == "no_path" and predict:
                    require_target()
                    # If even the predicted staging endpoint has no safe IK, remain
                    # in the verified current configuration and remeasure the phase.
                    if (
                        self._outside_outbound(a.center, a.linear_velocity)
                        and np.linalg.norm(a.angular_velocity) < 0.02
                    ):
                        return False, "target_passed_window", detail
                    if alternate is not None and next_candidate({}, fixed_standoff or 0.0):
                        continue
                    alternate = fixed_standoff = None
                    try:
                        self._safe_wait(10, h._finger(), search=search)
                    except _Retry as stop:
                        return False, stop.reason, stop.detail
                    rt.sync(force=True)
                    continue
                return False, typed or reason, detail
            if not actual or a is None:
                return ok, reason, detail
            self._settle_s = max(self.dt_s, rt.now - actual["launch"] - duration)
            rt.sync(force=True)
            require_target()
            if getattr(rt, "orientation_lost", lambda: False)():
                return False, "yaw_unobservable_reobserve", {"anchor": a.anchor_id}
            # The controller reports its local search rank to the caller.
            # Public evidence must use the wire index carried by the flight.
            selected = getattr(h.rb, "step_candidate_index", None)
            public = {} if selected is None else {"candidate": selected}
            if actual["preposition"]:
                ok, reason, gate = self._phase_gate(actual, following, actual["finger"], search=search)
                if ok or reason in ("interaction_window", "phase_stopped", "anchor_tracking_lost"):
                    require_target()
                if not ok:
                    h.log("dyna_handoff", handoff_ok=False, reason=reason, detail=gate, **public)
                    if reason == "interaction_window" and next_candidate(gate, actual["standoff"]):
                        last = {"window_detail": gate}
                        continue
                    if reason == "phase_stopped" and interruptions < 2:
                        interruptions += 1
                        predict = False
                        alternate = fixed_standoff = None
                        duration = 0.25
                        continue
                    return False, reason, {**detail, "handoff_ok": False, "window_detail": gate}
                h.log("dyna_handoff", **{**gate, **public})
                return True, reason, {**detail, **gate}
            inc = a.transform_at(rt.now) @ inv_T(actual["aim_transform"])
            R = inc[:3, :3] @ actual["R"]
            p = transform_points(inc, actual["p"])
            gate = handoff_error(h.rb, R, p)
            detail.update(
                **gate,
                nominal_pose_m=transform_points(inc, actual["nominal"]).tolist(),
                standoff_m=actual["standoff"],
                standoff_target_m=p.tolist(),
                standoff_rotation=R.tolist(),
                standoff_time_s=rt.now,
                anchor_id=a.anchor_id,
            )
            h.log("dyna_handoff", **{**detail, **public})
            if gate["handoff_ok"]:
                return ok, reason, detail
            if not following or not any(
                c["profile"] == "contact" and c.get("anchor_id") in (None, a.anchor_id)
                and (c["skill"] != "move_to_pose" or c.get("anchor_id") == a.anchor_id)
                for c in following[0]["candidates"]
            ):
                # This trajectory finished. Its measured 6D handoff is still
                # pending if a later contract approaches this material.
                return ok, "trajectory_complete_handoff_pending", dict(detail, handoff_pending=True)
            if interruptions >= 2:
                return False, "handoff_reobserve", detail
            interruptions += 1
            duration = 0.25
        return False, "intercept_window_unavailable", last
