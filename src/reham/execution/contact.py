"""Transport contact goals on a visually measured material frame."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from reham.world.dynamics import requires_prediction
from reham.geometry import inv_T, rot_err, rotvec_to_mat, transform_points
from reham.world.scene import NearField
from reham.world.tracker import pose_time


class ContactLost(RuntimeError):
    pass


def supporting_track(target, entities, *, require_history=False):
    """Find a separately observed moving support below the target before fingers affect it."""
    if target is None or not requires_prediction(target) or target.state == "UNTRACKED":
        return None
    target_points = target.points
    if len(target_points) < 20:
        return None
    tree = cKDTree(target_points)
    floor = np.quantile(target_points[:, 2], .04)
    lo, hi = np.quantile(target_points[:, :2], [.05, .95], axis=0)
    center = .5 * (lo + hi)
    span = np.maximum(hi - lo, .01)
    matches = []
    for a in entities:
        if (a.anchor_id == target.anchor_id or a.state == "UNTRACKED" or not requires_prediction(a)
                or abs(a.current_time - target.current_time) > .201):
            continue
        pts = a.live_points
        if len(pts) < 24:
            continue
        near = (np.all(np.abs(pts[:, :2] - center) < np.maximum(.07, 2.5*span), axis=1)
                & (pts[:, 2] >= floor-.012) & (pts[:, 2] <= floor+.005))
        slab = pts[near]
        slab = slab[tree.query(slab)[0] > .010]
        if len(slab) < 24:
            continue
        lower, upper = np.quantile(slab[:, :2], [.05, .95], axis=0)
        if not (np.all(upper-lower > 1.2*span) and np.all(lower < center) and np.all(center < upper)):
            continue
        # Compare the displacement of the *same material point* in the two
        # observed pose histories. Rotation about different centers is allowed.
        common = sorted(a._poses.keys() & target._poses.keys())
        recent = [k for k in common if pose_time(target, k) >= target.current_time-.85]
        if len(recent) < 3 or pose_time(target, recent[-1])-pose_time(target, recent[0]) < .4-1e-8:
            continue
        point = np.r_[target.center, 1.]
        latest = recent[-1]
        path = []
        for body in (target, a):
            ref = inv_T(body._poses[latest]) @ point
            path.append(np.array([(body._poses[k] @ ref)[:3] for k in recent]))
        residual = np.linalg.norm(path[0]-path[1], axis=1)
        if np.linalg.norm(path[0][0]-path[0][-1]) < .006 or np.max(residual) > .009:
            continue
        matches.append((float(np.median(residual)), -len(slab), a))
    if matches:
        return min(matches, key=lambda row: row[:2])[2]
    if require_history:
        # A closing controller can follow a provisional support. A completion
        # decision may discount motion only after observing joint travel.
        return None
    # Fallback when single-frame live_points is partially occluded by the hovering hand/target
    # or right after anchor binding/turnaround: use the full tracked rigid surface + co-velocity.
    for a in entities:
        if (a.anchor_id == target.anchor_id or a.state == "UNTRACKED" or not requires_prediction(a)
                or abs(a.current_time - target.current_time) > .25):
            continue
        pts = getattr(a, "points", ())
        if len(pts) < 24:
            continue
        near = (np.all(np.abs(pts[:, :2] - center) < np.maximum(.07, 2.5*span), axis=1)
                & (pts[:, 2] >= floor-.014) & (pts[:, 2] <= floor+.006))
        slab = pts[near]
        slab = slab[tree.query(slab)[0] > .008]
        if len(slab) < 24:
            continue
        lower, upper = np.quantile(slab[:, :2], [.05, .95], axis=0)
        if not (np.all(upper-lower > 1.15*span) and np.all(lower < center + .005) and np.all(center - .005 < upper)):
            continue
        va = a.linear_velocity + np.cross(a.angular_velocity, target.center - a.center)
        v_err = float(np.linalg.norm(va - target.linear_velocity))
        if v_err <= .016:
            matches.append((v_err, -len(slab), a))
    return min(matches, key=lambda row: row[:2])[2] if matches else None


def close_latch(anchor, carrier, site, now, hand_driven=False):
    pose = carrier.measured_transform if hand_driven else carrier.transform_at(now)
    return dict(id=anchor.anchor_id, grip="close", time=now, site=np.asarray(site).copy(),
                normal=pose[:3, 2].copy(),
                center=transform_points(pose @ inv_T(carrier.measured_transform), carrier.center),
                v=np.zeros(3) if hand_driven else carrier.linear_velocity.copy(),
                omega=np.zeros(3) if hand_driven else carrier.angular_velocity.copy())


def lift_clear(latch, site, now):
    dt = now - latch["time"]
    rotation = rotvec_to_mat(latch["omega"] * dt)
    center = latch["center"] + latch["v"] * dt
    expected = center + rotation @ (latch["site"] - latch["center"])
    return (site - expected) @ (rotation @ latch["normal"]) > .015


def open_latch(anchor, released_local=None):
    if anchor.state == "UNTRACKED" or not len(anchor.points):
        raise ContactLost("anchor_tracking_lost")
    visible = transform_points(inv_T(anchor.transform_at(anchor.current_time)), anchor.points)
    cloud = np.concatenate((anchor.reference_points, visible))
    if not np.isfinite(cloud).all():
        raise ContactLost("anchor_tracking_lost")
    latch = dict(id=anchor.anchor_id, source=anchor, grip="open", lo=cloud.min(0), hi=cloud.max(0))
    if released_local is not None and len(released_local):
        # A released object can project above its carrier. Preserve a separate
        # envelope for transporting the retreat direction only. It cannot
        # enlarge the region in which the fingers may touch the carrier.
        load = np.asarray(released_local)
        if load.ndim != 2 or load.shape[1] != 3 or not np.isfinite(load).all():
            raise ContactLost("invalid_release_geometry")
        latch["release_bounds"] = load.min(0), load.max(0)
    return latch


def straddles_release(latch, pose, points, radii):
    """Keep ascending in the carrier frame until both jaws are safely clear."""
    bounds = latch.get("release_bounds")
    if bounds is None:
        return False
    lo, hi = bounds
    local = transform_points(inv_T(pose), points)
    pad = np.asarray(radii)[:, None] + .005 + NearField.SAMPLING
    # Opposite jaws can each clear a different side yet straddle the load.
    # Exit when the whole hand clears a common side, or rises above the top.
    return not (np.any(np.min(local - pad, axis=0) >= hi) or
                np.any(np.max((local + pad)[:, :2], axis=0) <= lo[:2]))


def outside_rim(latch, anchor_pose, world_spheres, radii):
    """Per-sphere end of legal rim contact, before applying ordinary clearance."""
    pts = transform_points(inv_T(anchor_pose), world_spheres)
    radii = np.asarray(radii)[:, None]
    clear = np.any((pts[:, :2] - radii > latch["hi"][:2] + .005) |
                   (pts[:, :2] + radii < latch["lo"][:2] - .005), axis=1)
    clear |= pts[:, 2] - radii[:, 0] > latch["hi"][2] + .005
    return clear


class RimExit:
    """The same measured and previewed transition from contact to free withdrawal."""

    def __init__(self, latch, anchor):
        self.latch, self.anchor = latch, anchor
        self.cleared = latch.get("cleared")
        self.follow_load = False

    @property
    def contact_ended(self):
        return self.cleared is not None and bool(self.cleared.all())

    def check(self, scheduler, points, radii, t, *, half_dt=0., commit=False, native_radii=None):
        from .handoff import valid_until
        a = self.anchor
        if (self.latch["id"] != a.anchor_id or self.latch.get("source") is not a
                or scheduler.rt.tracks.get(a.anchor_id) is not a
                or getattr(a, "independent_release", False)
                or a.state == "UNTRACKED" or not len(a.points)):
            return False, dict(group="untracked_dynamic", anchor=a.anchor_id, time_s=t)
        if not np.isfinite(t + half_dt) or half_dt < 0. or t + half_dt > valid_until(a) + 1.e-9:
            return False, dict(group="expired_prediction", anchor=a.anchor_id, time_s=t)
        if (not len(points) or points.shape != (len(radii), 3) or not np.isfinite(points).all()
                or not np.isfinite(radii).all() or np.any(radii < 0.)):
            return False, dict(group="invalid_finger_geometry", anchor=a.anchor_id)
        pose = a.transform_at(t)
        boundary = radii
        if native_radii is not None:
            # Sweep padding enlarges collision volumes. It must *shrink* the
            # legal contact region instead of postponing the transition. Any
            # ambiguous bin is refined by check_sweep before final refusal.
            if not len(native_radii) or len(radii) % len(native_radii) or commit:
                return False, dict(group="invalid_finger_geometry", anchor=a.anchor_id)
            boundary = (2.*native_radii - radii.reshape(-1, len(native_radii))).ravel()
            center = transform_points(pose @ inv_T(a.measured_transform), a.center)
            angular = np.linalg.norm(a.angular_velocity) * np.linalg.norm(points-center, axis=1)
            boundary -= half_dt * (np.linalg.norm(a.linear_velocity) + angular)
        clear = outside_rim(self.latch, pose, points, boundary)
        # A jaw that cleared earlier cannot acquire contact again while the
        # other jaw is still inside. Sweep bins repeat the native sphere order.
        ordinary = clear
        if self.cleared is not None:
            if len(clear) % len(self.cleared) or (commit and len(clear) != len(self.cleared)):
                return False, dict(group="invalid_finger_geometry", anchor=a.anchor_id)
            ordinary = (clear.reshape(-1, len(self.cleared)) | self.cleared).ravel()
        if ordinary.any():
            surface = scheduler._surface(a)
            hit = surface.check(points[ordinary], radii[ordinary], np.full(ordinary.sum(), 2),
                                t, None, surface.finger_padding(half_dt))
            if hit:
                return False, dict(hit, transition="rim_exit")
        if commit:
            self.cleared = self.latch["cleared"] = ordinary
            self.follow_load = self.contact_ended and straddles_release(self.latch, pose, points, radii)
        return bool(ordinary.all()), None


class SupportMotion:
    """A continuous material pose through the short grasp occlusion."""

    def __init__(self, carrier, target, site, now):
        from reham.world.tracker import _twist
        self.pose = carrier.transform_at(now).copy()
        self.site_local = transform_points(inv_T(self.pose), site)
        self.time, self.seen, self.accepted = now, carrier.current_time, now
        # Both sources described the same material point before the hand closed.
        # Using the same site removes velocity differences caused by rotation.
        twists = []
        for a in (carrier, target):
            history = [(pose_time(a, step), T) for step, T in a._poses.items() if now-1.05 <= pose_time(a, step) <= now]
            if len(history) >= 3:
                material = transform_points(inv_T(a.transform_at(now)), site)
                twists.append(_twist(history, material))
        self.v, self.w = (np.median(twists, axis=0) if twists
                          else (carrier.linear_velocity.copy(), carrier.angular_velocity.copy()))

    def pose_at(self, seconds):
        from reham.world.tracker import _left_increment
        pivot = transform_points(self.pose, self.site_local)
        return _left_increment(pivot, self.v, self.w, seconds) @ self.pose

    def advance(self, carrier, now):
        from reham.world.tracker import _twist
        if now < self.time-1e-8:
            raise ContactLost("anchor_tracking_lost")
        self.pose = self.pose_at(now-self.time)
        self.time = now
        if carrier.current_time > self.seen+1e-8:
            elapsed = carrier.current_time - self.seen
            self.seen = carrier.current_time
            history = [(pose_time(carrier, step), T) for step, T in carrier._poses.items()
                       if self.seen-1.05 <= pose_time(carrier, step) <= self.seen+1e-8]
            if len(history) >= 3:
                v, w = _twist(history, self.site_local)
                self.v += .25 * (v-self.v)
                self.w += .25 * (w-self.w)
            observed = carrier.transform_at(now)
            pivot = transform_points(self.pose, self.site_local)
            error = transform_points(observed, self.site_local)-pivot
            angular = rot_err(observed[:3, :3], self.pose[:3, :3])
            # A newly exposed side may pull the fitted carrier mesh by a few
            # centimetres. Accept corroborated fits gradually, in material space.
            if np.linalg.norm(error) <= .012 and np.linalg.norm(angular) <= np.deg2rad(4):
                gain = min(.20, elapsed * .006 / max(np.linalg.norm(error), 1.e-9))
                R = rotvec_to_mat(gain * angular) @ self.pose[:3,:3]
                self.pose[:3,:3] = R
                self.pose[:3,3] = pivot + gain*error - R @ self.site_local
                self.accepted = now
        if now-self.accepted > 1.05:
            raise ContactLost("anchor_tracking_lost")
        return self.pose.copy()


class MovingFrameSegment:
    """One native segment. All pose errors refer to the actual current carrier pose."""
    def __init__(self, motion):
        self.motion = motion
        self.runtime = motion.runtime
        self.frame = self.runtime.frame
        latch = getattr(motion, "_dyna_release", None)
        self.rim = (RimExit(latch, self.frame) if self.frame is not None and latch
                    and latch["grip"] == "open" else None)
        self.previous = None
        self.future = np.eye(4)
        self.world_moving = False
        self.fast_grip = True

    def _tick_frame(self):
        if self.frame is None:
            return np.eye(4), np.eye(4)
        runtime = self.runtime
        if (getattr(runtime, "hand_driven_id", None) == self.frame.anchor_id
                or self.frame.anchor_id in getattr(runtime, "passive_supports", ())):
            # An initially stationary grasped part can only provide hand-induced
            # movement here. Keep the material latch until the measured lift.
            return np.eye(4), np.eye(4)
        target = runtime.frame
        if getattr(runtime, "orientation_lost", lambda: False)():
            raise ContactLost("yaw_unobservable_reobserve")
        if target is None or target.anchor_id != self.frame.anchor_id:
            raise ContactLost("anchor_tracking_lost")
        self.frame = target
        carrier = self.motion.contact_carrier()
        if getattr(self.motion, "_carrier_binding", None) and carrier is None:
            raise ContactLost("anchor_tracking_lost")
        anchor = carrier if carrier is not None else target
        if anchor.state == "UNTRACKED":
            raise ContactLost("anchor_tracking_lost")
        now = runtime.now
        cm = self.motion.h.cm
        # Use the tracking loop's velocity lead. For joint PD the equivalent
        # Cartesian gains of the contact detector need not match the drive.
        tau = getattr(cm, "tau_lead", None)
        if tau is None:
            tau = cm.kd / cm.kp if hasattr(cm, "kp") else 0.
        lead = float(tau) + .5 * cm.dt  # midpoint of the held-command interval
        from .handoff import valid_until
        if now + lead > valid_until(anchor) + 1.e-9:
            raise ContactLost("expired_prediction")
        support_motion = getattr(self.motion, "_support_motion", None)
        if carrier is not None and support_motion is not None:
            current = support_motion.advance(carrier, now)
            future = support_motion.pose_at(lead) @ inv_T(current)
        else:
            current = anchor.transform_at(now)
            future = anchor.transform_at(now + lead) @ inv_T(current)
        delta = np.eye(4) if self.previous is None else current @ inv_T(self.previous)
        self.previous = current
        return delta, future

    def advance(self, Rg, pg, direction, p_set):
        if self.rim is not None and self.previous is None and self.frame is not None:
            # The opening command can itself have freed the entire hand.
            # Do not add one last tick of carrier lead before checking it.
            self.after_tick("wait")
        delta, self.future = self._tick_frame()
        self.world_moving = not (np.allclose(delta, np.eye(4), atol=1e-9, rtol=0) and
                                 np.allclose(self.future, np.eye(4), atol=1e-9, rtol=0))
        if self.world_moving:
            Rg = delta[:3, :3] @ Rg
            pg, p_set = transform_points(delta, [pg, p_set])
            direction = delta[:3, :3] @ direction
        self.nominal_goal = Rg.copy(), pg.copy()
        return Rg, pg, direction, p_set

    def compose(self, command, R, p):
        if not self.world_moving:
            return command
        # Apply the local step first, then carry its endpoint into the led frame.
        desired_p = transform_points(self.future, p + command[:3])
        desired_R = self.future[:3, :3] @ rotvec_to_mat(command[3:]) @ R
        return np.r_[desired_p - p, rot_err(desired_R, R)]

    def local_setpoint(self, world):
        """Remove the already applied feedforward before carrying local force compliance."""
        return transform_points(inv_T(self.future), world) if self.world_moving else world

    def check(self, q, finger, t):
        anchor = self.frame
        if self.rim is not None:
            rm = self.motion._contact_model
            full = rm.full_q(np.asarray(q[:7])[None], finger)
            departed, hit = self.rim.check(self.runtime.scheduler, rm.points_world(full, groups=(2,))[0],
                                            rm.points.radius[rm.points.group == 2], t)
            if hit:
                return hit
            if departed:
                anchor = None
        return self.runtime.check_dynamic_q(q, finger, t,
                                            contact_target=anchor.anchor_id if anchor is not None else None)

    def check_command(self, q_now, q_next, grip, dt, checker):
        runtime = self.runtime
        if hasattr(runtime, "fresh_for_tick"):
            if issue := runtime.fresh_for_tick():
                return issue
        if self.frame is not None and self.frame is not runtime.frame:
            return "anchor_tracking_lost", dict(anchor=self.frame.anchor_id)
        now = runtime.now
        from .finger import check_sweep, encoder_slides, static_fingers
        finger = encoder_slides(q_now)
        if self.rim is not None:
            rm = self.motion._contact_model
            native_radii = rm.points.radius[rm.points.group == 2]
            _, hit = self.rim.check(runtime.scheduler, rm.points_world(q_now, groups=(2,))[0],
                                    native_radii, now, commit=True)
            if hit:
                return "dynamic_obstacle_clearance", hit
        # Check this exact endpoint before the slide preview. MaterialRuntime
        # also checks the continuous arm and load sweep at the command gate.
        hit = self.check(q_next, finger, now+dt)
        if hit:
            return "dynamic_obstacle_clearance", hit
        if not (self.rim or getattr(runtime,"entities",()) or getattr(runtime,"has_unseen",False)):
            return None
        target = self.frame
        moving_target = (target is not None and requires_prediction(target)
                         and target.anchor_id != getattr(runtime,"hand_driven_id",None)
                         and target.anchor_id not in getattr(runtime,"passive_supports",{}))
        def check_volume(volume, half_dt):
            fraction, points, radii, plane_radii = volume
            active = target
            if self.rim is not None:
                departed, hit = self.rim.check(runtime.scheduler, points, radii, now+fraction*dt,
                                               half_dt=half_dt, native_radii=native_radii)
                if hit:
                    return "dynamic_obstacle_clearance", dict(hit, phase="finger_sweep", fraction=fraction)
                if departed:
                    active = None
            if self.rim or self.world_moving or moving_target:
                hit = static_fingers(checker,points,radii,plane_radii,active,now)
                if hit:
                    return "obstacle_clearance", dict(hit,phase="finger_sweep",fraction=fraction)
            hit = runtime.scheduler.check_finger_volume(points,radii,now+fraction*dt,half_dt,active)
            if hit:
                return "dynamic_obstacle_clearance",dict(hit,phase="finger_sweep",fraction=fraction)
            return None

        # The rim latch is indexed by contact-model spheres. Independently
        # sampling the transit mesh can change their order and count even
        # when the nominal finger spacing is identical.
        model = self.motion._contact_model if self.rim is not None else self.motion.h.rm
        return check_sweep(model, self.motion.rb, q_now, q_next, grip, dt, check_volume)

    def after_tick(self, skill):
        anchor, motion = self.frame, self.motion
        latch = getattr(motion, "_dyna_release", None)
        if anchor is None or latch is None or latch["id"] != anchor.anchor_id:
            return
        if latch["grip"] == "close":
            if skill in ("wait", "set_gripper"):
                return
            # Lift relative to the extrapolated support plane as observed at
            # closure. A block already following the fingers is no longer a
            # reliable measurement of the conveyor's vertical displacement.
            if not lift_clear(latch, motion.rb.eef_pose()[1], self.runtime.now):
                return
            self.runtime.release_grasp_anchor(anchor.anchor_id)
        else:
            if anchor.state == "UNTRACKED":
                raise ContactLost("anchor_tracking_lost")
            rm = motion._contact_model
            points = rm.points_world(motion.rb.q(), groups=(2,))[0]
            radii = rm.points.radius[rm.points.group == 2]
            if self.rim is None or self.rim.latch is not latch:
                raise ContactLost("anchor_tracking_lost")
            clear, hit = self.rim.check(self.runtime.scheduler, points, radii, self.runtime.now, commit=True)
            if hit:
                raise ContactLost("unsafe_rim_exit")
            if not clear or self.rim.follow_load:
                return
            self.runtime.frame = None
            if getattr(self.runtime, "near_clock_anchor", None) == anchor.anchor_id:
                self.runtime.near_clock_anchor = None
        motion.h.log("dyna_frame_unbound", anchor=anchor.anchor_id, gripper=latch["grip"],
                     step=motion.rb.steps)
        self.frame = None
        motion._dyna_release = None
        motion._carrier_binding = None
        motion._support_motion = None


class MovingFrameContactMixin:
    def stationary_contact(self, candidate, rotation, position, name):
        return super()._contact(candidate, rotation, position, name)

    def clock_wait_tick(self, R_goal, p_goal):
        """One guarded grip-preserving clock tick at a material pose, including a stationary world hold."""
        ident = self.runtime.frame.anchor_id if self.runtime.frame is not None else None
        held = getattr(self, "_clock_hold", None)
        if held is None or held[0] != self.rb.steps or held[1] != ident:
            ctx = MovingFrameSegment(self)
            goal = np.asarray(R_goal).copy(), np.asarray(p_goal).copy()
        else:
            ctx, goal = held[2], held[2].nominal_goal
        self._moving_frame_segment = ctx
        step_before = self.rb.steps
        try:
            result = super()._contact({"skill":"wait", "max_steps":1, "_step_phase":"clock_wait"}, *goal, None)
            if (not result[0] and self.rb.steps == step_before
                    and result[1] in ("joint_limit", "kinematic_reach_limit")):
                R_cur, p_cur = self.rb.eef_pose()
                p_esc = p_cur + np.array([0., 0., .04])
                r_cands = [R_cur]
                if result[1] == "joint_limit":
                    r_cands = [
                        rotvec_to_mat(np.array([0., 0., .22])) @ R_cur,
                        rotvec_to_mat(np.array([0., 0., -.22])) @ R_cur,
                        R_cur,
                    ]
                for R_esc in r_cands:
                    escape_ctx = MovingFrameSegment(self)
                    escape_ctx.frame = None
                    self._moving_frame_segment = escape_ctx
                    escaped = super()._contact({"skill":"move_to_pose", "_step_phase":"escape"},
                                                R_esc, p_esc, None, step_cap=1)
                    if self.rb.steps == step_before + 1:
                        self._clock_hold = None
                        if not escaped[0]:
                            return escaped
                        if hasattr(self.h, "log"):
                            self.h.log("dyna_clock_escape", original=result[1], step=self.rb.steps)
                        return True, "clock_escape_lift", {}
            self._clock_hold = (self.rb.steps, ident, ctx) if result[0] else None
            return result
        except ContactLost as exc:
            self._clock_hold = None
            return False, str(exc), {"unsafe_to_wait": True, "require_reobserve": str(exc)=="yaw_unobservable_reobserve"}
        finally:
            self._moving_frame_segment = None

    def contact_carrier(self):
        pair = getattr(self, "_carrier_binding", None)
        rt = self.runtime
        if pair is None or rt.frame is None or pair[0] != rt.frame.anchor_id:
            return None
        anchor = rt.tracks.get(pair[1])
        return anchor if anchor is not None and anchor.state != "UNTRACKED" else None

    def _retreat_goal(self):
        motion = getattr(self, "_support_motion", None)
        held = getattr(self, "_standoff_on_support", None)
        if motion is not None and held is not None:
            carrier = self.contact_carrier()
            if carrier is None:
                return None
            pose = motion.advance(carrier, self.runtime.now)
            R, p = held
            return pose[:3,:3] @ R, transform_points(pose, p)
        standoff = getattr(self.runtime, "standoff_world", None)
        return standoff() if standoff is not None else None

    def _retreat(self, original, name):
        """Return above the material standoff or lift clear of the dynamic contact zone."""
        ok, reason, detail = original
        for attempt in range(3):
            goal = self._retreat_goal()
            if goal is None:
                break
            R, p = self.rb.eef_pose()
            Rg, pg = goal
            dp = pg - p
            if np.linalg.norm(dp) <= .010 and np.linalg.norm(rot_err(Rg, R)) <= .05:
                return ok, reason, dict(detail, retreat="at_certified_standoff")
            if dp[2] < -.005 or np.linalg.norm(dp[:2]) > .085:
                break
            # First retract vertically. Once above the rim a short stroke
            # can remove residual lateral/rotational error within the standoff.
            lift = dp[2] > .010
            target = p + np.array([0., 0., min(.08, dp[2])]) if lift else pg
            if np.linalg.norm(target-p) > .085 or np.linalg.norm(rot_err(Rg, R)) > .5:
                break
            self._moving_frame_segment = MovingFrameSegment(self)
            trial = super()._contact({"skill":"move_to_pose", "_step_phase":"retreat"}, R if lift else Rg, target, name)
            self.h.log("dyna_contact_retreat", original=reason, attempt=attempt+1,
                       step=self.rb.steps, ok=trial[0], reason=trial[1])
            if not trial[0]:
                break
        goal = self._retreat_goal()
        if goal is not None:
            R, p = self.rb.eef_pose()
            if np.linalg.norm(goal[1]-p) <= .010 and np.linalg.norm(rot_err(goal[0], R)) <= .05:
                return ok, reason, dict(detail, retreat="at_certified_standoff")
        clear_fn = getattr(self.runtime, "is_safe_to_wait_world", None)
        if clear_fn is not None:
            if clear_fn():
                self.runtime.near_clock_anchor = None
                return ok, reason, dict(detail, retreat="clear_of_dynamic_zone")
            for attempt in range(2):
                R, p = self.rb.eef_pose()
                target = p + np.array([0., 0., .055])
                self._moving_frame_segment = None
                trial = super()._contact({"skill":"move_to_pose", "_step_phase":"retreat"}, R, target, name)
                self.h.log("dyna_zone_retreat", original=reason, attempt=attempt+1,
                           step=self.rb.steps, ok=trial[0], reason=trial[1])
                if clear_fn():
                    self.runtime.near_clock_anchor = None
                    return ok, reason, dict(detail, retreat="cleared_dynamic_zone")
                if not trial[0]:
                    break
        return ok, reason, dict(detail, unsafe_to_wait=True, retreat="unavailable")

    def _contact(self, candidate, Rg, pg, name):
        self._clock_hold = None
        runtime = self.runtime
        # Binding a support or taking an opening probe also consumes evidence.
        # run_servo repeats the age check for each proposal, not the exposure.
        if hasattr(runtime, "fresh_for_tick") and (issue := runtime.fresh_for_tick()):
            return False, issue[0], issue[1]
        previous = getattr(self, "_dyna_release", None)
        if previous and (runtime.frame is None or runtime.frame.anchor_id != previous["id"]):
            self._dyna_release = None
        anchor = runtime.frame
        pair = getattr(self, "_carrier_binding", None)
        if pair and (anchor is None or pair[0] != anchor.anchor_id or candidate.get("gripper") == "open"):
            self._carrier_binding = None
            self._support_motion = None
        if candidate.get("gripper") == "close":
            carrier = supporting_track(anchor, getattr(runtime, "entities", ()))
            self._carrier_binding = (anchor.anchor_id, carrier.anchor_id) if carrier else None
            self._support_motion = (SupportMotion(carrier, anchor, self.rb.eef_pose()[1], runtime.now)
                                    if carrier is not None else None)
            self._standoff_on_support = None
            if carrier is not None:
                standoff = getattr(runtime, "standoff_world", None)
                goal = standoff() if standoff is not None else None
                if goal is not None:
                    inverse = inv_T(self._support_motion.pose)
                    self._standoff_on_support = inverse[:3,:3] @ goal[0], transform_points(inverse, goal[1])
                self.h.log("dyna_support_latch", target=anchor.anchor_id, support=carrier.anchor_id,
                           time_s=runtime.now)
        ctx = self._moving_frame_segment = MovingFrameSegment(self)
        attached = getattr(getattr(self.h, "checker", None), "attached", None)
        if attached is None:
            attached = getattr(getattr(runtime, "release_machine", None), "measured_load", None)
        probe_created = False
        if (candidate.get("gripper") == "open" and attached is not None
                and getattr(runtime, "opening_load", None) is None):
            from .release import OpeningLoad
            local = attached.model_site if attached.model_site is not None else attached.pts_site
            if runtime.payload_local is not None:
                local = np.vstack((local, runtime.payload_local))
            frames = [self.rb.capture(camera) for camera in runtime.camera_pair]
            known_colors = getattr(getattr(runtime, "grip_material", None), "colors", None)
            if known_colors is None or len(known_colors) < 12:
                known_colors = runtime.grip_source_colors
            measured_grip = max(self.rb.finger_opening(), getattr(self.h, "held_width", None) or 0.)
            carrier = anchor if requires_prediction(anchor) else None
            runtime.opening_load = OpeningLoad.capture(
                local, *self.rb.eef_pose(), measured_grip, frames, source_colors=known_colors,
                source_ids=runtime.carried_ids, carrier=carrier)
            probe_created = True
            # Keep the original jaw/material contact patch across model batches.
            # Forward kinematics uses both signed encoder positions.
            runtime.opening_load.initial_finger_points = runtime.h.checker.rm.points_world(
                self.rb.q(), groups=(2,))[0].copy()
            runtime.opening_load.initial_palm_points = runtime.h.checker.rm.points_world(
                self.rb.q(), groups=(1,))[0].copy()
        # A successful optical confirmation can retire the probe during
        # the opening itself. Keep its measured opening pose for withdrawal.
        probe = getattr(runtime, "opening_load", None)
        try:
            result = super()._contact(candidate, Rg, pg, name)
            moving_hazard = requires_prediction(ctx.frame) or bool(getattr(runtime, "entities", ()))
            if (not result[0] and moving_hazard
                    and result[1] in ("dynamic_obstacle_clearance", "obstacle_clearance", "segment_stall",
                                      "joint_limit", "kinematic_reach_limit")):
                try:
                    return self._retreat(result, name)
                except ContactLost:
                    return False, result[1], dict(result[2], unsafe_to_wait=True, retreat="anchor_tracking_lost")
            if result[0] and ctx.frame is not None and candidate["skill"] == "set_gripper":
                anchor = ctx.frame
                grip = candidate["gripper"]
                # A closing command with an empty gap has not acquired a load.
                if grip == "close" and not self.holds_object():
                    return result
                hand_driven = getattr(runtime, "hand_driven_id", None) == anchor.anchor_id
                if grip == "close":
                    carrier = self.contact_carrier() or anchor
                    latch = close_latch(anchor, carrier, self.rb.eef_pose()[1], runtime.now, hand_driven)
                else:
                    local = None
                    if probe is not None and probe.carrier is anchor:
                        world = probe.site + probe.local @ probe.rotation.T
                        local = transform_points(inv_T(probe.carrier_start), world)
                    latch = open_latch(anchor, local)
                self._dyna_release = latch
            return result
        except ContactLost as exc:
            return False, str(exc), {"unsafe_to_wait": bool(ctx.frame and requires_prediction(ctx.frame)),
                                    "require_reobserve": str(exc)=="yaw_unobservable_reobserve"}
        finally:
            if probe_created and not runtime.opening_active:
                # A refusal before acknowledgement cannot start an opening.
                runtime.opening_load = None
            self._moving_frame_segment = None
