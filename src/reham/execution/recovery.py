"""Shared recovery decisions. Native proposals do not issue actuator commands."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from reham.geometry import rotvec_to_mat
from .self_guard import SelfGuardMotion, _unit, switch_log
from . import limit_pin, limit_escape
from .limit_escape import SOFT_LIMIT_RAD
from .limit_pin import margins
from traceplan.support import support_distance, support_witness
from .motion import Checker, collision_surface


@dataclass(frozen=True)
class ReliefEnvelope:
    """Shared obstacle margins, with timing and self bands calibrated to each drive."""
    settle_steps: int = 15                # G2 settle rollout (settle_drift: k15 == k90 within 0.2 mm)
    settle_samples: tuple = (5, 15)       # rollout steps judged by G2
    self_band_m: float = 0.014            # self gate: 4 mm guard + 10 mm (pins sit at 23.4-30.5 mm)
    self_tol_m: float = 0.0003            # 12 mm-sample noise 0.2-0.4 mm
    self_cap_m: float = 0.030             # DroidSelfCollisionCheck.distance cap
    payload_self_need_m: float = 0.005    # O5: held payload points vs the 12 mm samples of links 0-5 (= payload guard)
    scene_needs_m: tuple = (("arm", 0.005), ("palm", 0.003), ("finger", 0.005), ("payload", 0.005),
                            ("plane_arm", 0.008), ("plane_palm", 0.005), ("plane_finger", 0.005),
                            ("plane_payload", 0.005))   # contact thresholds and the LADDER finger/payload guard (O2:
                                          # also judged with unknown space counted as occupied)
    scene_tol_m: float = 0.0005           # _contact_obstacle's 0.5 mm


@dataclass(frozen=True)
class ReliefIntent:
    R: np.ndarray
    p: np.ndarray
    posture: np.ndarray
    grip: float
    bias: np.ndarray | None = None
    moving: bool = True


@dataclass(frozen=True)
class ReliefProposal:
    reason: str
    command: object | None = None
    predicted: np.ndarray | None = None
    improvement_rad: float = 0.
    bias: np.ndarray | None = None

    @property
    def feasible(self):
        return self.command is not None


def check_relief(state, limits, joint, command, nominal, predicted, bias=None):
    """Check the actual post-saturation response against the *same* unmodified intent."""
    before = margins(state, limits)
    coast = margins(nominal, limits)
    after = margins(predicted, limits)
    if not np.isfinite((before, coast, after)).all():
        return ReliefProposal("invalid_joint_prediction")
    improvement = float(after[joint] - coast[joint])
    if improvement <= 1.e-6:
        return ReliefProposal("no_margin_gain")
    worsening = (after < SOFT_LIMIT_RAD) & (after < np.minimum(before, coast) - 1.e-5)
    if worsening.any():
        return ReliefProposal("other_joint_limit")
    return ReliefProposal("ok", command, np.array(predicted, float), improvement, bias)


def coast_baseline(predicted, coast, previous):
    """Allow a correction only when it improves on uncommanded drift by over 0.1 mm.

    Preserve the measured baseline for a newly seen body. Every body must still
    satisfy its absolute entry bound in _contact_obstacle.
    """
    return {
        body: (min(previous[body], coast[body], key=lambda row: row[0])
               if body in previous and body in coast and sample[0] > coast[body][0] + .0001
               else previous.get(body, sample))
        for body, sample in predicted.items()
    }


class SegmentClearance:
    """One rolling contact baseline, measured again after each applied command."""
    def __init__(self, motion):
        self.motion = motion
        self.begin(motion.rb.q())
        self._rebuild()
        self.initial = self.previous

    def begin(self, measured):
        self.q_before = np.array(measured[:7], copy=True)
        self.finger = float((measured[7] - measured[8]) / 2.)

    def _rebuild(self):
        motion = self.motion
        self.checker = motion._contact_checker()
        self.material = getattr(getattr(motion, "release_machine", None), "measured_load", None)
        self.owner = held = motion.h.held
        self.exclude = () if held is None else (held,)
        self.previous = self._sample(self.q_before)

    def _sample(self, q, finger=None):
        return self.motion._contact_clearances(self.checker, self.exclude, q,
                                               self.finger if finger is None else finger)

    def brake_candidate(self, q, limits, base, reference, brake, predict, coast, joint_preview, p, bias=()):
        """Keep the Cartesian intent, changing only the braking posture if that is certified."""
        motion = self.motion
        posture = motion._brake_posture(q[:7], limits, base, brake, predict, coast)
        if np.array_equal(posture, reference):
            return None
        forecast = motion._contact_predictor(q, posture, *bias)
        zero = forecast(np.zeros(6))
        zero_gap = margins(zero, limits)
        scale, trial, gap, blocked, pinned = joint_preview(forecast, zero, zero_gap)
        if blocked.any() or gap.min() <= 0.:
            return None
        hit, _, baseline = self.check(p, trial, zero)
        if hit:
            return None
        return posture, forecast, zero, zero_gap, scale, trial, gap, pinned, baseline

    def project(self, detail, command, fraction, reversing, emergency, brake, predict,
                coast, limits, prev_gap, zero_gap, p):
        """Only project a reversing or emergency move. Recheck the exact result against this view."""
        if fraction <= 0 or not (reversing or (emergency and brake.any())):
            return None
        alternative = self.motion._recovery_step(command, detail["body"], predict, coast, self.finger,
                                                  self.checker, self.exclude, limits, prev_gap, zero_gap,
                                                  self.initial, self.previous, p)
        if alternative is None:
            return None
        delta, predicted = alternative
        hit, _, baseline = self.check(p, predicted, coast)
        return delta, predicted, hit, baseline

    def check(self, at, q_pred, q_zero, q_measured=None, baseline=None):
        motion = self.motion
        if (motion.h.held != self.owner or
                getattr(getattr(motion, "release_machine", None), "measured_load", None) is not self.material):
            # An acknowledged release can be verified between proposal and measurement.
            self._rebuild()
            baseline = None
        for attempt in range(2):
            if baseline is None or q_measured is None:
                predicted = self._sample(q_pred)
                baseline = self.previous
                # A positive entry clearance always uses the same absolute floor.
                # Only a body already at or inside a surface needs a coast comparison.
                if any(self.initial.get(body, (1.,))[0] <= 0 for body in predicted):
                    baseline = coast_baseline(predicted, self._sample(q_zero), self.previous)
            if q_measured is None:
                observed = predicted
            else:
                now = motion.rb.q()
                observed = self._sample(q_measured, float((now[7] - now[8]) / 2.))
            detail = motion._contact_obstacle(self.checker, self.exclude, observed,
                                              self.initial, baseline, at)
            if not detail or attempt or (motion.frames and motion.frames[0].step == motion.rb.steps):
                if q_measured is not None and not detail:
                    self.previous = observed
                return detail, observed, baseline
            # The first view can be stale. A fresh obstruction must never
            # acquire a weaker entry clearance by triggering a refresh.
            motion._refresh()
            self._rebuild()
            self.initial = {body: max(self.initial[body], row, key=lambda r: r[0])
                            for body, row in self.previous.items() if body in self.initial}
            baseline = None


class RecoveryMotion(SelfGuardMotion):
    def _contact_brake(self, q, limits, posture, brake, predict, zero, intent, level):
        """Choose a native posture only after predicting its ability to unload the bottleneck."""
        if level is None:
            return self._brake_posture(q[:7], limits, posture, brake, predict, zero, moving=intent.moving), None
        joint = int(np.argmin(np.where(brake, np.minimum(margins(q, limits), margins(zero, limits)), np.inf)))
        candidate = self.propose_limit_relief(q, intent, joint, level)
        return (candidate.command.posture if candidate.feasible else posture), joint

    def _check_posture_relief(self, q, command, target, reference, predicted, joint, clearance):
        """Recheck improvement for the *final* Cartesian command after any shortening or brake adjustment."""
        nominal = self._contact_predictor(q, reference)(command)
        trial = check_relief(q, self.h.rm.limits, joint, target, nominal, predicted)
        detail = {"joint": joint+1}
        if not trial.feasible:
            return "joint_limit", dict(detail, relief=trial.reason)
        if self._contact_guard() is None:
            return "joint_limit", dict(detail, relief="missing_self_clearance")
        checker = clearance.checker if clearance is not None else self._contact_checker()
        exclude = clearance.exclude if clearance is not None else (() if self.h.held is None else (self.h.held,))
        if checker is None or not hasattr(checker, "clearance"):
            return "joint_limit", dict(detail, relief="missing_scene_clearance")
        limits = self.pin_calibration
        settle = self._pin_settle(q, target.R, target.p, target.posture, None, limits)
        coast = self._pin_settle(q, target.R, target.p, reference, None, limits)

        def refuse(group, horizon, value, need, baseline, *, refused_by=None):
            detail.update(relief=refused_by or group, horizon=horizon, clearance=limit_pin.m5(value),
                          threshold=limit_pin.m5(need), baseline=limit_pin.m5(baseline))
            if group in ("self", "payload_self"):
                return "robot_self_collision"
            return "joint_limit" if group in ("joint", "invalid_rollout") else "obstacle_clearance"

        reason, _ = self._relief_gates(checker, exclude, q[None, 7:9], q, predicted, nominal,
                                       settle, coast, limits, refuse)
        return (reason, detail) if reason else None

    def _braking_margin(self, gap, target):
        return limit_escape.brake_target(gap, target, self.limit_calibration)

    def _brake_posture(self, q, limits, base, brake, predict, q_zero, moving=False):
        """Use redundant posture freedom to arrest inward drift and unload near-limit moving joints."""
        lo, hi = limits.T
        side = np.where(q - lo <= hi - q, 1., -1.)
        gap = np.minimum(q - lo, hi - q)
        step = np.where(brake, np.where(side > 0, hi - .15, lo + .15), base)
        gain = predict.posture_gain
        coast = q_zero + gain @ (step - base)
        inward = np.minimum(side * self.rb.joint_vel()[:7], 0.)
        # Constant-acceleration stopping distance, with the existing 1 mrad hard guard as reserve.
        dt = self.h.cm.dt
        acceleration = inward ** 2 / (2 * np.maximum(gap - .001, 1e-6))
        target = np.maximum(np.minimum(gap, SOFT_LIMIT_RAD), gap + dt * inward + .5 * dt ** 2 * acceleration)
        if moving and gap.min() >= SOFT_LIMIT_RAD and (gap < .022).any():
            target = np.maximum(target, np.where(gap < .022, np.minimum(gap + .002, .022), SOFT_LIMIT_RAD))
        target = self._braking_margin(gap, target)
        need = np.where(brake, target - np.minimum(coast - lo, hi - coast), 0.)
        j = int(np.argmax(need))
        if need[j] <= 0:
            return step
        # The seven-axis arm has one redundant direction. Project onto the most constrained
        # inward margin with minimum Euclidean posture change, saturating each reference at its box.
        g = side[j] * gain[j]
        g = np.where(brake, 0., g)
        delta = np.zeros_like(step)
        for _ in range(len(step)):
            free = ((g > 0) & (step + delta < hi - .15)) | ((g < 0) & (step + delta > lo + .15))
            grad = np.where(free, g, 0.)
            norm2 = grad @ grad
            left = need[j] - g @ delta
            if left <= 1e-9 or norm2 <= 1e-20:
                break
            delta = np.clip(delta + left / norm2 * grad, lo + .15 - step, hi - .15 - step)
        # A correction for one joint must preserve the available coast margin of other joints.
        change = gain @ delta
        room = np.where(change < 0, coast - lo, hi - coast) - np.minimum(gap, SOFT_LIMIT_RAD)
        ratio = np.divide(np.maximum(room, 0.), np.abs(change), out=np.ones(7), where=np.abs(change) > 1e-12)
        ratio[j] = 1.
        return step + min(1., ratio.min()) * delta

    def _recovery_step(self, displacement, body, predict, q_zero, finger, checker, exclude,
                       limits, prev_gap, zero_gap, initial, previous, at):
        """Project a blocked recovery command along the local clearance gradient within both rate limits."""
        scale = np.array([.005] * 3 + [.025] * 3)

        def bound(x):
            return np.r_[x[:3] / max(1., np.linalg.norm(x[:3])), x[3:] / max(1., np.linalg.norm(x[3:]))]

        def sample(x):
            q = predict(scale * x)
            return q, self._contact_clearances(checker, exclude, q, finger)

        target = displacement / scale
        nominal = bound(target)
        coast = self._contact_clearances(checker, exclude, q_zero, finger)
        gradient = np.array([(sample(nominal + d)[1][body][0] - sample(nominal - d)[1][body][0]) / .06
                             for d in .03 * np.eye(6)])
        direction = gradient / max(np.linalg.norm(gradient), 1e-12)
        fallback = None
        for length in (.125, .25, .5, .75, 1., 1.5, 2.):
            x = bound(nominal + length * direction)
            if x @ target <= 0:
                continue
            q, sensed = sample(x)
            gap = np.minimum(q - limits[:, 0], limits[:, 1] - q)
            if gap.min() <= 0. or limit_escape.preview_blocked(gap, prev_gap, zero_gap).any():
                continue
            reference = coast_baseline(sensed, coast, previous)
            if self._contact_obstacle(checker, exclude, sensed, initial, reference, at):
                continue
            if sensed[body][0] >= min(coast[body][0] + .00035, sensed[body][2]):
                return scale * x, q
            if fallback is None:
                fallback = scale * x, q
        return fallback


    def _contact_clearances(self, checker, exclude, q, finger):
        rm, scene = self._contact_model, self.h.scene
        full = rm.full_q(q, finger)
        W = rm.points_world(full, groups=(0, 1))[0]
        groups = rm.points.group[rm.points.group < 2]
        distances = Checker.point_clearance(checker, W, exclude, unknown=False)
        # Outside the map the transit ESDF returns its workspace boundary. Contact only checks
        # observed obstacles, including geometry within reach across the edge of the grid.
        outside = ~scene.inside(scene.index(W))
        if outside.any():
            distances[outside] = checker.near.distance(W[outside], exclude, free_near=checker.free_near, unknown=False)
        rows = {}
        for group, name in enumerate(("arm", "palm")):
            idx = np.flatnonzero(groups == group)
            k = idx[distances[idx].argmin()]
            rows[name] = (distances[k], W[k], (.005, .003)[group])
            if scene.table_z is not None:
                clearance = support_distance(W[idx], scene.table_z, getattr(scene, "table_xy", None))
                j = int(clearance.argmin())
                rows["plane_" + name] = (clearance[j], W[idx[j]], (.008, .005)[group])
        if checker.attached is not None:
            R, site = rm.site_pose(full)
            load = site[0] + collision_surface(checker.attached) @ R[0].T
            # This exact query also includes observed surfaces outside the ESDF grid.
            kw = self.release_machine.self_surfaces(checker.attached)
            d = checker.near.distance(load, exclude, unknown=False, **kw)
            k = int(d.argmin())
            rows["payload"] = (d[k], load[k], .003)
            if scene.table_z is not None:
                clearance = support_distance(load, scene.table_z, getattr(scene, "table_xy", None))
                k = int(clearance.argmin())
                rows["plane_payload"] = (clearance[k], load[k], .003)
        pairs = self.release_machine.pad_contacts
        if pairs is not None and self.gripper_command == "open":
            fingers = rm.points_world(full, groups=(2,))[0]
            radii = rm.points.radius[rm.points.group == 2]
            rows["finger"] = pairs.clearance(scene, fingers, radii)
        return rows

    def _contact_obstacle(self, checker, exclude, measured, initial, previous, p):
        for body, (clearance, point, threshold) in measured.items():
            if clearance >= threshold:
                continue
            # A body first observed after this segment began has no recovery credit.
            entry = initial.get(body, (threshold, point, threshold))
            start = entry[0]
            last, last_point, _ = previous.get(body, entry)
            boundary = None
            if start > 0:
                if clearance >= max(1.e-6, min(start, threshold) - .0005):
                    continue
            else:
                if not body.startswith("plane_") and clearance <= 0.:
                    boundary = checker.near.free_boundary(point, exclude, checker.free_near)
                if boundary is not None:
                    # Within a solid the unsigned clearance is flat. Compare exact
                    # distances to the nearest known-free face, including subvoxel motion.
                    prior = checker.near.free_boundary(last_point, exclude, checker.free_near)
                    if prior is not None and boundary[0] < prior[0] - 1.e-9:
                        continue
                elif clearance >= max(start, last) - 1.e-5:
                    continue
            if body.startswith("plane_"):
                table = self.h.scene
                xy = getattr(table, "table_xy", None)
                witness = (support_witness(point, table.table_z, xy) if xy is not None else
                           np.r_[point[:2], table.table_z])
            elif boundary is not None:
                witness = point if boundary[1] is None else boundary[1]
            else:
                # Use the same filtered surface and cube trees as the distance check.
                kw = self.release_machine.self_surfaces(checker.attached) if body == "payload" else {}
                cloud, cubes, centers, res, _ = checker.near._structs(exclude, None, checker.free_near, False, **kw)
                choices = []
                if cloud is not None:
                    d, i = cloud.query(point)
                    choices.append((d - checker.near.SAMPLING, cloud.data[i]))
                if cubes is not None:
                    _, idx = cubes.query(point, k=min(6, len(centers)))
                    c = centers[np.atleast_1d(idx)]
                    closest = np.clip(point, c - res / 2, c + res / 2)
                    ds = np.linalg.norm(closest - point, axis=1)
                    i = ds.argmin()
                    choices.append((ds[i], closest[i]))
                witness = min(choices, key=lambda choice: choice[0])[1] if choices else point
            sep = point - witness
            if boundary is not None:
                sep = -sep  # point toward the verified free face
            sep_norm = float(np.linalg.norm(sep))
            escape = sep / sep_norm if sep_norm > 1e-9 else np.zeros(3)
            return {"body": body, "clearance_m": round(float(clearance), 4),
                    "body_point_xyz_m": np.round(point, 4).tolist(),
                    "obstacle_xyz_m": np.round(witness, 4).tolist(), "actual_xyz_m": np.round(p, 4).tolist(),
                    "escape_unit_xyz": np.round(escape, 3).tolist()}

    def _limit_direction(self, q, j):
        """P1 (spec B6, M1R finding 5): for a joint_limit stop of arm joint j at configuration q, the limit it is at
        (the nearer one at q[j]) and the hand motion that drives it further in. Row j of the damped pseudo-inverse
        J^T (J J^T + lam^2 I)^-1 of the grip-site Jacobian (world frame, linear rows first; harness's robot model, joint
        encoders only) is joint j's rate per unit hand twist; signed toward the limit, each 3-block is normalised."""
        rm = self.h.rm
        if not hasattr(rm, "jacobian"):
            return {}
        q = np.asarray(q, dtype=float)
        lo, hi = rm.limits[j]
        upper = hi - q[j] < q[j] - lo
        J = rm.jacobian(q[None])[0]
        lam = self.direction_damping
        row = (1.0 if upper else -1.0) * (J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6)))[j]
        return {"limit": "upper" if upper else "lower",
                "hand_motion_toward_limit": {"translation_dir": _unit(row[:3]), "rotation_axis": _unit(row[3:])}}

    # ------------------------------------------------- v9 F9 limit_pin_escape (PLAN rev 2 step 3)
    def _f9_log(self, name, **fields):
        switch_log(self.h, name, **fields)

    def _f9_segment_log(self, pin, result, exc):
        """v9_f9_segment (PLAN R7): joint, outcome, reason ("raised:<reason or type>" when _contact_run raised),
        max_bias_rad, biased_steps, episodes."""
        reason = ("raised:" + str(getattr(exc, "reason", None) or type(exc).__name__)) if exc is not None \
            else str(result[1])
        switch_log(self.h, "v9_f9_segment", decision="info", reason=reason, **pin.segment_fields())

    def _pin_detail(self, q, j):
        """F9: v8's post-step joint_limit stop fields of joint j at q (joint, q, margin_rad; P1's limit direction when
        on), exactly as the v8 stop builds them."""
        q = np.asarray(q, float)[:7]
        limits = self.h.rm.limits[:7]
        detail = {"joint": j + 1, "q": round(float(q[j]), 4),
                  "margin_rad": round(float(min(q[j] - limits[j, 0], limits[j, 1] - q[j])), 4)}
        detail.update(self._limit_direction(q, j))
        return detail

    def _pin_jacobian(self, q):
        """F9 (O3, O4): the grip-site Jacobian (6, 7) at q (robot model)."""
        return self.h.rm.jacobian(np.asarray(q, float)[None])[0]

    def _pin_joint_rate(self, J, q_full, j, s, command):
        """F9 intent v_j (F9_DESIGN 1.3): the commanded inward rate of joint j (rad/step) for the step command, row j of
        J^T (J J^T + lam^2 I)^-1 with the controller model's lam (P1's _limit_direction row)."""
        if J is None:
            J = self.h.cm.coupling(q_full)[1]
        return limit_pin.joint_rate(J, self.h.cm.lam, j, s, command)

    def _pin_clearances(self, checker, exclude, Q, finger, unknown):
        """F9 G1/G2 scene values of configurations Q: checker.clearance(..., exact=True, unknown=unknown), group ->
        (len(Q),): observed geometry only (unknown False, F9_DESIGN Q14) or unknown space counted (O2)."""
        if checker is None:
            return {}
        return checker.clearance(np.asarray(Q, float), exclude, finger=finger, exact=True, unknown=unknown)

    def _pin_self_distance(self, q7, q_full):
        """Native self distance of an arm configuration with the measured fingers."""
        P = self.pin_calibration
        return float(self.self_guard.distance(np.r_[q7[:7], q_full[7:9]], cap=P.self_cap_m).d)

    def _pin_payload_self(self, checker, Q, q_full):
        """Distance to non-gripper arm links, including any unresolved payload geometry."""
        att = getattr(checker, "attached", None)
        if att is None:
            return None
        surface = collision_surface(att)
        if not len(surface):
            return None
        rm, sg = self.h.rm, self.self_guard
        Qf = np.column_stack((np.asarray(Q, float)[:, :7], np.broadcast_to(q_full[7:9], (len(Q), 2))))
        R, Pp = rm.fk(Qf)
        Rs, ps = rm.site_pose(Qf, R, Pp)
        links = [b for b in rm.arm_chain[:-2] if b in sg.samples]
        if not links:
            return np.full(len(Qf), np.nan)
        out = []
        for i in range(len(Qf)):
            pay = ps[i] + surface @ Rs[i].T
            pts = np.concatenate([Pp[i, b] + sg.samples[b] @ R[i, b].T for b in links])
            out.append(float(cKDTree(pts).query(pay, k=1)[0].min()))
        return np.asarray(out)

    def _pin_hand_shift(self, q_a, q_b):
        """F9 (v9_f9_bias.hand_shift_settle_m): grip-site distance between two arm configurations; None without a
        site model."""
        rm = self.h.rm
        if not hasattr(rm, "site_pose") or not hasattr(rm, "full_q"):
            return None
        _, pa = rm.site_pose(rm.full_q(np.asarray(q_a, float)[None, :7], 0.04))
        _, pb = rm.site_pose(rm.full_q(np.asarray(q_b, float)[None, :7], 0.04))
        return float(np.linalg.norm(pa[0] - pb[0]))

    def _pin_gates(self, pin, checker, exclude, finger, q_full, q_pred, q_pred0, command, R, p, posture, bias, bias0,
                   b):
        """F9 G1 + G2 (F9_DESIGN 2.5; PLAN O2, O5) on a biased step: the now / one-step / settle (with and without F9's
        bias) values of every observed scene group and plane row, the self
        band, the payload / finger / palm groups with unknown space counted (O2: refused below need and below the
        unbiased command's value - scene_tol_m) and the held payload against links 0-5 (O5). Returns (refused_by or
        None, the numbers of v9_f9_bias)."""
        P = pin.P
        q_full = np.asarray(q_full, float)
        Rc, pc = rotvec_to_mat(command[3:]) @ R, p + command[:3]
        S_b = self._pin_settle(q_full, Rc, pc, posture, bias, P)
        S_0 = self._pin_settle(q_full, Rc, pc, posture, bias0, P)
        return self._relief_gates(checker, exclude, finger, q_full, q_pred, q_pred0, S_b, S_0, P,
                                  lambda *args, **kw: pin.refuse(*args, bias=b, **kw))

    def _relief_gates(self, checker, exclude, finger, q_full, q_pred, q_pred0, S_b, S_0, P, refuse):
        """Compare a native candidate and its unmodified counterpart over the same physical horizons."""
        if checker is None or not hasattr(checker, "clearance"):
            return refuse("missing_scene_clearance", "one_step", None, None, None), {}
        ns = len(S_b)
        if not ns or ns != len(S_0) or ns != len(P.settle_samples):
            return refuse("invalid_rollout", "settle", None, None, None), {}
        Q = np.vstack([q_full[:7], q_pred, *S_b, *S_0, q_pred0])
        if not np.isfinite(Q).all():
            return refuse("invalid_rollout", "settle", None, None, None), {}
        reference = np.minimum(margins(S_0, self.h.rm.limits), margins(q_full, self.h.rm.limits))
        settle_margin = margins(S_b, self.h.rm.limits)
        below = (settle_margin < .001) & (settle_margin < reference - 1.e-5)
        if np.any(below):
            k, j = np.argwhere(below)[0]
            return refuse("joint", "settle", settle_margin[k,j], .001, reference[k,j]), {}

        def split(c):
            c = np.asarray(c, float)
            return float(c[0]), float(c[1]), c[2:2 + ns], c[2 + ns:2 + 2 * ns], float(c[-1])

        required = {"arm", "palm", "finger"}
        if getattr(checker, "attached", None) is not None:
            required.add("payload")
        if getattr(getattr(checker, "scene", None), "table_z", None) is not None:
            required.update({"plane_" + group for group in required})

        def complete(rows):
            # Empty observed space can have +infinity clearance, but a
            # missing group or invalid sample cannot authorize recovery.
            return (required.issubset(rows)
                    and all(np.shape(v) == (len(Q),) and np.all(np.asarray(v) > -np.inf)
                            for v in rows.values()))

        C = self._pin_clearances(checker, exclude, Q, finger, False)
        D = np.array([self._pin_self_distance(q, q_full) for q in Q])
        if not np.isfinite(D).all() or not complete(C):
            return refuse("invalid_rollout", "one_step", None, None, None), {}
        num = {"clear_now_m": {}, "clear_one_step_m": {}, "clear_settle_m": {}, "clear_settle_nobias_m": {}}
        for g, c in C.items():
            now, one, sb, s0, _ = split(c)
            num["clear_now_m"][g], num["clear_one_step_m"][g] = limit_pin.m5(now), limit_pin.m5(one)
            num["clear_settle_m"][g], num["clear_settle_nobias_m"][g] = limit_pin.m5(sb.min()), limit_pin.m5(s0.min())
        d_now, d_one, d_sb, d_s0, _ = split(D)
        num.update(self_now_m=limit_pin.m5(d_now), self_one_step_m=limit_pin.m5(d_one),
                   self_settle_m=limit_pin.m5(d_sb.min()),
                   hand_shift_settle_m=limit_pin.m5(self._pin_hand_shift(S_b[-1], S_0[-1])) if ns else None)
        for g, need in tuple(P.scene_needs_m) + (("self", P.self_band_m),):
            c = D if g == "self" else C.get(g)
            if c is None:
                continue
            tol = P.self_tol_m if g == "self" else P.scene_tol_m
            now, one, sb, s0, _ = split(c)
            # Even a wait or gripper hold can move the arm during posture recovery.
            if one < need and one < now - tol:
                return refuse(g, "one_step", one, need, now), num
            ref = min(now, float(s0.min()))
            if sb.min() < need and sb.min() < ref - tol:                                 # G2 (load vanishes)
                return refuse(g, "settle", float(sb.min()), need, ref), num
        needs = dict(P.scene_needs_m)
        U = self._pin_clearances(checker, exclude, Q, finger, True)                     # O2: unknown counted
        if not complete(U):
            return refuse("invalid_rollout", "settle", None, None, None), num
        for g in ("payload", "finger", "palm"):
            c = U.get(g)
            if c is None:
                continue
            now, one, sb, s0, one0 = split(c)
            if one < needs[g] and one < one0 - P.scene_tol_m:
                return refuse(g, "one_step", one, needs[g], one0, refused_by="unknown_" + g), num
            if sb.min() < needs[g] and sb.min() < float(s0.min()) - P.scene_tol_m:
                return refuse(g, "settle", float(sb.min()), needs[g], float(s0.min()),
                                  refused_by="unknown_" + g), num
        PS = self._pin_payload_self(checker, Q, q_full)                                 # O5: payload vs links 0-5
        if PS is not None:
            if not np.isfinite(PS).all():
                return refuse("invalid_rollout", "settle", None, None, None), num
            now, one, sb, s0, _ = split(PS)
            need = P.payload_self_need_m
            if one < need and one < now - P.self_tol_m:
                return refuse("payload_self", "one_step", one, need, now, refused_by="payload_self"), num
            ref = min(now, float(s0.min()))
            if sb.min() < need and sb.min() < ref - P.self_tol_m:
                return refuse("payload_self", "settle", float(sb.min()), need, ref, refused_by="payload_self"), num
        return None, num
