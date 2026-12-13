"""Feedback servo and shared contact/hold decisions. One proposal per observation."""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from typing import Callable

import numpy as np

from reham.geometry import rot_err, rotvec_to_mat
from .recovery import RecoveryMotion, SegmentClearance, ReliefIntent, check_relief
from .transit import TransitPolicy
from .held import HeldObjectPolicy
from .review import ReviewMotion
from .observation import BoxChecker
from .self_guard import switch_safe, switch_log, _round
from .payload import release_command
from . import self_escape, limit_pin, limit_escape
from .close_gate import CloseMotionGate, gate_scope
from .contact_leash import ContactApproach
from .limit_escape import SOFT_LIMIT_RAD
from .steps import ArmReview


# The original DSL step hints do not bound actuator convergence. Bound
# oscillatory feedback in physical time even without an episode step cap.
GRIPPER_TIMEOUT_S = 6.


@dataclass(frozen=True)
class ServoStep:
    command: object
    predicted: np.ndarray
    post: Callable
    pre: Callable | None = None
    restore: np.ndarray | None = None
    review: Callable | None = None


def run_servo(motion, gate, candidate, name, propose, *, step_cap=None):
    rb = motion.rb
    skill, start = candidate["skill"], rb.steps
    phase = candidate.get("_step_phase", "gripper" if skill == "set_gripper" else "contact")
    if getattr(motion, "_review_retract", False):
        phase = "retreat"
    entry = rb.eef_pose()
    fresh_for_tick = getattr(getattr(motion, "runtime", None), "fresh_for_tick", None)
    while True:
        n = rb.steps - start
        if skill == "wait" and n >= candidate["max_steps"]:
            return True, "wait_elapsed", {}
        if step_cap is not None and n >= step_cap:
            return True, "step_cap", {}
        if getattr(rb, "latched_terminal", False):
            return False, rb.brake_state, {"latched_terminal": True}
        # Refresh before composing a command. An observation can reverse a track
        # in place, so even an unchanged frame identity at the gate is insufficient.
        if fresh_for_tick is not None and (issue := fresh_for_tick()):
            return False, issue[0], issue[1]
        try:
            proposal = propose(n)
        except np.linalg.LinAlgError:
            # A singular local model cannot authorize a Cartesian command.
            return False, "kinematic_reach_limit", {"prediction": "singular"}
        if not isinstance(proposal, ServoStep):
            return proposal
        if skill == "set_gripper" and n * motion.h.cm.dt >= GRIPPER_TIMEOUT_S - 1.e-9:
            # Convergence on the final observation was evaluated above. A
            # timeout must not produce another command or simulate release.
            return False, "segment_stall", {"gripper_check": "convergence_timeout",
                                            "duration_s": n * motion.h.cm.dt,
                                            "measured_gap_m": rb.finger_opening()}

        frame = getattr(motion, "_moving_frame_segment", None)
        def pre(predicted):
            issue = proposal.pre(predicted) if proposal.pre is not None else None
            if issue is None and frame is not None:
                issue = frame.check_command(rb.q(), predicted, proposal.command.grip, motion.h.cm.dt,
                                            motion._contact_checker())
            if issue is None and proposal.review is not None:
                return proposal.review(phase, predicted, True)
            return issue

        def on_ack():
            motion._accept_gripper(candidate["gripper"], name, entry)
            if candidate["gripper"] == "open":
                motion._unresolved_slide = None

        def post():
            result = proposal.post()
            if result is not None and len(result) == 3:
                return result[1], result[2]
            if result is None and frame is not None:
                measured = rb.q()
                from .finger import encoder_slides
                finger = encoder_slides(measured)
                hit = frame.check(measured[:7], finger, frame.runtime.now)
                if hit:
                    return "dynamic_obstacle_clearance", hit
                frame.after_tick(skill)
            if result is None and proposal.review is not None:
                return proposal.review(phase, rb.q(), False)
            return result

        prior = rb.posture
        try:
            tick = gate.commit_one(proposal.command, phase, q_pred=proposal.predicted, pre=pre, post=post,
                                   wait_session=start if skill == "wait" and phase == "contact" else None,
                                   on_ack=on_ack if n == 0 and skill == "set_gripper" else None)
        finally:
            if proposal.restore is not None and (rb.steps != start + n or rb.posture is not prior):
                gate.restore_posture(proposal.restore)
        if not tick.ok:
            return False, tick.reason, tick.detail


def arrival(ep, er, constrained, e_along, e_lat, chord_len, singular, er_perp, er_par):
    free = ep <= .002 and er <= .04
    singular_free = singular and ep <= .002 and er_perp <= .04 and er_par <= .65
    supported = (constrained and abs(e_along) <= .002 and e_lat <= min(.020, .35 * chord_len)
                 and (er <= .08 or (singular and er_perp <= .08 and er_par <= .75)))
    return free, singular_free, supported


def preview_joints(predict, q_zero, zero_gap, prev_gap, limits, scale, displacement, moving, ep, er):
    """Protect a joint about to enter the soft margin. Account for uncommanded drift."""
    q_pred = predict(scale * displacement)
    pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
    nearing = (prev_gap >= SOFT_LIMIT_RAD) & (pred_gap < .008)
    pinned_joint = None
    if nearing.any():
        dq = q_pred - q_zero
        bound = np.where(dq < 0, limits[:, 0] + SOFT_LIMIT_RAD, limits[:, 1] - SOFT_LIMIT_RAD)
        ratio = np.divide(bound - q_zero, dq, out=np.zeros(7), where=np.abs(dq) > 1e-12)
        scale *= np.clip(ratio[nearing].min(), 0., 1.)
        q_pred = predict(scale * displacement)
        pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
        if moving and scale * (ep + .05 * er) < .0002:
            pinned_joint = int(np.flatnonzero(nearing)[np.argmin(ratio[nearing])])
    blocked = limit_escape.preview_blocked(pred_gap, prev_gap, zero_gap)
    return scale, q_pred, pred_gap, blocked, pinned_joint


def joint_stops(gap, prev_gap, zero_gap, moving):
    if moving:
        return (gap <= .001) | ((gap < SOFT_LIMIT_RAD) & (gap < prev_gap - 1e-5))
    return (gap < 0.) | ((gap < SOFT_LIMIT_RAD) & (gap < np.minimum(prev_gap, zero_gap) - 1e-5))


class ContactProgress:
    """One arrival, gripper confirmation and stall policy for a measured segment."""
    def __init__(self, motion, skill, grip, entry_p, *, history):
        self.motion, self.skill, self.grip, self.entry_p = motion, skill, grip, entry_p
        self.errors = deque(maxlen=history)
        self.open_errors = deque(maxlen=history)
        self.stable = self.still = 0
        self.interaction = {}
        self.start_gap = motion.rb.finger_opening() if skill == "set_gripper" else None
        self.was_open = motion.gripper_command == "open"
        self.pad_entry = getattr(motion, "_unresolved_slide", None)
        self.force = motion.rb.wrench()[0]
        self.force_origin = self.force.copy()
        self.band_steps = self.contact_steps = 0
        self.moving = skill not in ("wait", "set_gripper")
        self.frame = getattr(motion, "_moving_frame_segment", None)
        self.last_stop, motion._obstacle_stop = motion._obstacle_stop, None
        self.clearance = None

    def begin(self, entry_R, R_goal, p_goal):
        chord = p_goal - self.entry_p
        self.length = float(np.linalg.norm(chord))
        reverse = False
        if self.moving or self.frame is not None:
            self.clearance = SegmentClearance(self.motion)
            if self.last_stop is not None and self.last_stop[0] == self.motion.rb.steps:
                delta = self.remaining(entry_R, self.entry_p, R_goal, p_goal)
                reverse = delta @ self.last_stop[1] < 0
        return self.length, chord / max(self.length, 1.e-12), reverse

    @staticmethod
    def remaining(R, p, R_goal, p_goal):
        return np.r_[(p_goal - p) / .005, rot_err(R_goal, R) / .1]

    def sense(self, q, kin, *, leash=None, pin=None, contact_threshold=2):
        """Joint torques used for relief are not evidence of external contact."""
        rb = self.motion.rb
        if pin is not None:
            pin.begin_step()
            if pin.rebase:
                self.force_origin = pin.rebased_force0(self.force_origin, q, limit_pin.measured_target(rb))
        delta = self.force - self.force_origin
        magnitude = float(np.linalg.norm(delta))
        if pin is None or not pin.armed():
            if leash is not None:
                self.contact_steps = leash.sense(q, rb.joint_vel(), kin.J, delta)
                self.band_steps = (self.band_steps + 1 if self.length >= .010
                                   and 1.5 <= leash.f_corr <= 18. else 0)
                leash.band(self.band_steps >= 2)
            else:
                self.contact_steps = (self.contact_steps + 1 if self.moving and self.length >= .010
                                      and 1.5 <= magnitude <= 18. else 0)
        # A free approach can report a persistent wrist load (gravity or a
        # newly sampled force zero). Only lost progress proves it is constrained.
        constrained = self.contact_steps >= (2 if leash is None else contact_threshold)
        return delta, magnitude, constrained

    def stop(self, reason, detail):
        # A post-step guard must preserve this step's thin-hold evidence.
        if self.motion.h.held is None:
            self.motion._thin_run_read(self.motion.rb.finger_opening())
        return False, reason, detail

    def feedback(self, q_pred, q_zero, q_measured, baseline, R_goal, p_goal):
        rb = self.motion.rb
        if self.clearance is not None:
            R, p = rb.eef_pose()
            hit, _, _ = self.clearance.check(p, q_pred, q_zero, q_measured, baseline)
            if hit:
                self.motion._obstacle_stop = rb.steps, self.remaining(R, p, R_goal, p_goal)
                return self.stop("obstacle_clearance", hit)
        force = rb.wrench()[0]
        jump = float(np.linalg.norm(force - self.force))
        if jump > 25.:
            return self.stop("wrist_force_jump", {"delta_force_N": jump})
        self.force = force
        if reason := self.motion._gap_event(rb.finger_opening()):
            return False, reason, {}

    def stalled(self, error):
        self.errors.append(float(error))
        return len(self.errors) == self.errors.maxlen and self.errors[0] - min(self.errors) < .0008

    def observe(self, n, R, p, pg, dp, direction, chord_len, ep, er, constrained, singular,
                er_perp, er_par, coupling_sv, jac_sv, df, *, frame=None, close_gate=None, failed=False):
        motion = self.motion
        e_along = float(dp @ direction)
        e_lat = float(np.linalg.norm(dp - e_along * direction))
        free, relaxed, supported = arrival(ep, er, constrained, e_along, e_lat, chord_len,
                                           singular, er_perp, er_par)
        self.stable = self.stable + 1 if free or relaxed or supported else 0
        if self.skill == "wait":
            return None
        info = dict(position_error_m=float(ep), orientation_error_rad=float(er))
        if self.skill == "set_gripper":
            return self.gripper(n, R, p, pg, info, frame, close_gate, failed)
        if constrained:
            self.interaction = dict(constrained=True, force_change_world_N=df.tolist(), interaction_xyz_m=p.tolist())
            motion._last_constrained_evidence = dict(self.interaction, step=motion.rb.steps)
        if self.stable >= 2:
            if supported and not (free or relaxed):
                info["lateral_deflection_m"] = round(e_lat, 4)
            if er > (.08 if constrained else .04):
                info["singularity_relaxed_rad"] = round(er_par, 4)
            return True, "arrived", {**info, **self.interaction}
        err = (max(0., e_along) + .25 * e_lat if constrained else ep) + .05 * (er_perp if singular else er)
        if self.stalled(err):
            reason = "segment_stall"
            if coupling_sv < .02 or jac_sv < .015:
                reason = "kinematic_reach_limit"
                info.update(jacobian_sigma_min=round(jac_sv, 5), coupling_min_sv=round(coupling_sv, 5))
            return False, reason, dict(info, entry_xyz_m=self.entry_p.tolist(), target_xyz_m=pg.tolist(),
                actual_xyz_m=p.tolist(), progress_along_target_m=float((p - self.entry_p) @ direction),
                force_change_world_N=df.tolist())
        return None

    @staticmethod
    def _grip_converged(response, closing, n, gap, gaps):
        close_steps, open_steps, open_m, tolerance = response
        if n < (close_steps if closing else open_steps):
            return False
        if not closing and gap >= open_m:
            return True
        if len(gaps) < 4:
            return False
        recent = list(gaps)[-4:]
        return np.ptp(recent) <= tolerance if closing else np.all(np.abs(np.diff(recent)) <= tolerance)

    def gripper(self, n, R, p, pg, info, frame, close_gate, failed):
        motion = self.motion
        rb, gaps = motion.rb, motion.gaps
        if failed:
            return False, "segment_stall", info
        rest = getattr(motion, "compliant_grip_rest", None)
        if rest is not None:
            self.still = self.still + 1 if np.abs(rb.joint_vel()[:7]).max() < rest[0] else 0
        if close_gate is not None and not close_gate.moved:
            return None
        closing = self.grip > 0
        gap = rb.finger_opening()
        if closing and close_gate is None and hasattr(motion, "_slide_positions"):
            # The two slide encoders are independent. One pad can be blocked
            # while the other makes the summed aperture look like a grasp.
            full = 2 * getattr(motion.h, "gripper_geom", {}).get("pad_inner_open", np.inf)
            tolerance = motion.gap_tolerance_m
            if n == 0 and self.pad_entry is None and np.isfinite(full) and (
                    self.was_open or self.start_gap >= full - tolerance):
                self.pad_entry = self.start_gap, motion._slide_positions()
            if self.pad_entry is not None:
                entry_gap, sides = self.pad_entry
                moved = np.asarray(sides) - motion._slide_positions()
                if entry_gap - gap < tolerance or np.min(moved) < .5 * tolerance:
                    if n:
                        motion._unresolved_slide = self.pad_entry
                    if n >= 12:
                        kind = "no_finger_motion" if moved.max() < .5*tolerance else "one_pad_blocked"
                        return False, "segment_stall", dict(info, close_check=kind,
                                                             slide_motion_m=moved.tolist())
                    return None
                motion._unresolved_slide = None
        if n > 0 and not closing and (not self.was_open or motion.release_machine.pending):
            # The motor can take several ticks to unload a grasp before the
            # jaws move. A quiet encoder during this latency is not an open hand.
            measured = getattr(rb, "measured_opening", None)
            width = measured(rb.q(), conservative=True) if measured is not None else gap
            available = 2 * getattr(motion.h, "gripper_geom", {}).get("pad_inner_open", .04)
            need = min(available - .002, max(.068, self.start_gap + .012))
            if width < need:
                self.open_errors.append(need - width)
                if (len(self.open_errors) == self.open_errors.maxlen
                        and self.open_errors[0] - min(self.open_errors) < .0008):
                    return False, "segment_stall", dict(info, open_check="insufficient_opening",
                                                         measured_gap_m=width, required_gap_m=need)
                return None
            self.open_errors.clear()
        # A wide aperture can still be moving. While a load is pending, finish
        # opening at rest so the fresh views can witness both pad gaps before
        # the next motion. Seating alone never confirms separation.
        pending = not closing and motion.release_machine.pending
        response = getattr(motion, "settled_response", None)
        if (not pending and frame is not None and frame.fast_grip and response is not None and self.stable >= 1
                and close_gate is None and self._grip_converged(response, closing, n, gap, gaps)):
            if closing and gap > .002:
                motion.gap_floor = gap
            return True, "stable_gap", {"fast_grip": True}
        if n < (12 if closing else 8):
            return None
        seated = len(gaps) == 5 and np.ptp(gaps) <= motion.gap_tolerance_m
        ep, er = info["position_error_m"], info["orientation_error_rad"]
        compliant = rest is not None and self.still >= 2 and ep <= rest[1] and er <= rest[2]
        if seated and (self.stable >= 2 or compliant):
            if close_gate is not None:
                blocked, event = close_gate.exit_blocked(n, gap, p)
                if event is not None:
                    motion._f0_log(event, close_gate, n, gap, close_gate.target(), at="stable_gap")
                if blocked:
                    return None
                motion._f0_failed_gap = None
                if close_gate.retreating:
                    motion.close_pose = (R, p)
                    motion._f0_log("released", close_gate, n, gap, pg)
            if closing and min(gaps) > .002:
                motion.gap_floor = min(gaps)
            return True, "stable_gap", {}
        if seated and not self.stable:
            if self.stalled(ep + .05 * er):
                return False, "segment_stall", info
        else:
            self.errors.clear()
        return None


class ContactKinematics:
    """Measure task-space authority and produce one bounded Cartesian intent."""
    def __init__(self, motion, q, dr, moving, reversing):
        self.J = None
        self.singular = False
        self.coupling_sv = self.jac_sv = 1.
        self.perp = self.parallel = float(np.linalg.norm(dr))
        if not moving or not hasattr(motion.h.cm, "coupling"):
            return
        A, J = motion.h.cm.coupling(q)
        motion._coupling_cache = (q.copy(), (A, J))
        self.A, self.J = A, J
        _, values, vt = np.linalg.svd(np.eye(3) - A[:3, 3:] @ A[3:, :3])
        self.coupling_sv = float(values[-1])
        self.jac_sv = float(np.linalg.svd(J, compute_uv=False)[-1])
        pos_sv = float(np.linalg.svd(J[:3], compute_uv=False)[-1])
        if not reversing and self.coupling_sv < .05 and pos_sv > .05:
            self.axis = vt[-1]
            self.rotation = A[3:, :3] @ self.axis
            norm = float(np.linalg.norm(self.rotation))
            if norm > 1.e-6:
                self.singular = True
                self.gain = float(self.axis @ (A[:3, 3:] @ self.rotation))
                unit = self.rotation / norm
                self.parallel = abs(float(dr @ unit))
                self.perp = float(np.linalg.norm(dr - (dr @ unit) * unit))

    def step(self, R, p, pg, p_set, direction, dp, dr, prev_gap, clearance, force,
             contact_steps, frame, *, leash=None, lateral_cap=.004, retreat_lead=None):
        ep, er = np.linalg.norm(dp), np.linalg.norm(dr)
        rot_cap = .025 if prev_gap.min() < .04 else .1
        if clearance is not None:
            # Advance an equilibrium point, bounding lateral load when the material resists.
            rem = pg - p_set
            lead = p_set + min(1., .005 / max(np.linalg.norm(rem), 1.e-10)) * rem - p
            along = (lead @ direction) * direction
            cross = lead - along
            lead = along + cross * min(1., lateral_cap / max(np.linalg.norm(cross), 1.e-10))
            cap = (leash.contact_leash(lead, direction) if leash is not None
                   else min(.009, .005 + .001 * (contact_steps - 1)))
            if min(clearance["arm"][0], clearance["palm"][0]) < .012 or prev_gap.min() < .030:
                cap = min(.005, cap)
            delta_p = lead * min(1., cap / max(np.linalg.norm(lead), 1.e-10))
            p_set = p + delta_p
            rot_lim = .04 if force >= 3. else rot_cap
            rot_scale = min(1., .005 / max(ep, 1.e-10), rot_lim / max(er, 1.e-10))
            displacement, fraction = np.r_[delta_p, rot_scale * dr], 1.
        else:
            lead = .005 if leash is None else leash.free_lead(p, pg, dp, ep, direction)
            if retreat_lead is not None:
                lead = retreat_lead
            fraction = min(1., lead / max(ep, 1.e-10), rot_cap / max(er, 1.e-10))
            displacement, p_set = np.r_[dp, dr], p.copy()
        if self.singular and self.gain > .2:
            motion = fraction * displacement
            opposing = float(self.axis @ (self.A[:3, 3:] @ motion[3:]))
            if ep <= .003 or (self.axis @ motion[:3]) * opposing < 0.:
                alpha = np.clip(1. - self.coupling_sv / .05, 0., 1.)
                motion[3:] -= alpha * (opposing / self.gain) * self.rotation
                displacement, fraction = motion, 1.
        if frame is not None and frame.world_moving:
            displacement = frame.compose(fraction * displacement, R, p)
            fraction = 1.
        return displacement, fraction, p_set

@dataclass(frozen=True)
class ContactDrive:
    """Calibrated drive capabilities. Optional hardware evidence may only refine a checked motion."""
    gate: object
    posture_level: float | None = None
    joint_kp: float | None = None
    approach: object | None = None
    stiffness: Callable | None = None
    observer: Callable | None = None
    tip_curve: Callable | None = None
    close: object | None = None

    def measured_joint_offset(self, robot):
        """Offset in radians of the actual post-saturation target from the encoders.

        Without a calibrated proportional gain this is not a load measurement.
        In particular an OSC posture reference cannot supply this evidence.
        """
        if self.joint_kp is None or not np.isfinite(self.joint_kp) or self.joint_kp <= 0.:
            return None
        applied = limit_pin.measured_target(robot)
        if applied is None:
            return None
        observed = np.asarray(robot.q(), float)[:7]
        return applied - observed if observed.shape == (7,) and np.isfinite(observed).all() else None


def _close_check(gate):
    """P1 close_check (spec B4) of a gated close whose F0 gate retreated, in the spec's order: the exit the gate allowed,
    else the cause of its fail (the segment then ended in segment_stall), else unresolved (a guard or another exit ended
    the close before the gate resolved it). An exit and a fail coexist only for an 'empty' close that started within
    dg_move of 2 mm and failed 'unmoved'; the gap is then <= 2 mm, which closed_to_thin_range states."""
    if gate.exit_kind in ("object_stop", "empty"):
        return {"object_stop": "object_stop_confirmed", "empty": "closed_to_thin_range"}[gate.exit_kind]
    return {"unmoved": "fingers_unmoved_unverified", "pinned": "no_object_stop",
            "no_rise": "probe_blocked"}.get(gate.fail_cause, "unresolved")


class ContactServo:
    """Advance the measured goal and submit at most one fully composed candidate per tick."""

    def _f0_log(self, event, gate, n, gap, pg, **extra):
        self.h.log("v9_f0_" + event, n=n, gap_mm=round(1e3 * gap, 2), entry_gap_mm=round(1e3 * gate.entry_gap, 2),
                   target_xyz_m=np.asarray(pg, float).tolist(), **gate.describe(), **extra)

    def _prepare_contact(self, drive, candidate, progress, entry_R, limits):
        """Start closure, compliant approach and pin tracking from one measured state."""
        rb, skill = self.rb, progress.skill
        if skill == "set_gripper" and candidate["gripper"] == "close" and drive.tip_curve is not None:
            tip = drive.tip_curve(self.h.rm)
            gap = progress.start_gap
            scope = gate_scope(self.gripper_command, gap, tip, getattr(self, "_f0_failed_gap", None), drive.close)
            if scope is not None:
                self._f0_gate = CloseMotionGate(gap, progress.entry_p, entry_R[:,2], tip, drive.close, scope)
                if scope != "open_command":
                    switch_log(self.h, "v9_f0_gate", scope=scope, entry_gap_mm=round(1e3 * gap, 2))
        offset = drive.measured_joint_offset(rb)
        if offset is not None:
            self._f9_pin = limit_pin.ContactPin(self.pin_calibration, limits, skill, progress.moving,
                                                 self._f9_log, self._pin_detail,
                                                 jac_fn=self._pin_jacobian, kp=drive.joint_kp, offset0=offset)
        self._f2_segment = None
        if progress.moving and drive.stiffness is not None and hasattr(self.h.cm, "coupling"):
            # A loaded hand sags under gravity. Its progress shortfall cannot prove external contact.
            if (self.h.held is not None or self.release_machine.measured_load is not None or
                    self.gripper_command == "close" and rb.finger_opening() > .002):
                switch_log(self.h, "v9_f2_off_holding", skill=skill, gap_mm=round(1.e3*rb.finger_opening(), 2),
                           attached=self.h.held is not None)
            else:
                observer = drive.observer(self.h.cm) if drive.observer is not None else None
                self._f2_segment = ContactApproach(self.h.cm, progress.entry_p, progress.length,
                                                    drive.approach, drive.stiffness, observer)
        return self._f0_gate, self._f2_segment, self._f9_pin

    @release_command
    def _contact(self, candidate, Rg, pg, name, *, step_cap=None):
        """Retain unresolved close and relief evidence even if a guard ends the segment."""
        self._f0_gate = None
        # v9 R7 (PLAN 1.5): every contact run (internal callers included) gets its chassis segment record, also
        # when _contact_run raises (EpisodeStopped, StageFailure pass through unchanged)
        self._f9_pin = None
        seg = (str(candidate.get("skill")), int(self.rb.steps))
        try:
            result = self._contact_run(candidate, Rg, pg, name, step_cap=step_cap)
        except BaseException as exc:
            # v9 R7 (PLAN 1.7, step 5.2 (k)): through switch_safe, so not even a failing record helper can replace
            # the EpisodeStopped / StageFailure that propagates here
            switch_safe(self.h, self._chassis_segment_log, seg, None, exc)
            raise
        pin = getattr(self, "_f9_pin", None)
        if pin is not None and pin.engaged:
            # v9 F9 (PLAN 1.5 R7, F9_DESIGN 2.7): the pin fields on every return of a segment where F9 engaged
            ok, why, detail = result
            result = ok, why, dict(detail, **pin.fields())
        switch_safe(self.h, self._chassis_segment_log, seg, result, None)   # v9 R7: never replaces the result
        gate, self._f0_gate = self._f0_gate, None
        if gate is not None and gate.retreating and gate.exit_kind is None and not gate.failed:
            gap = self.rb.finger_opening()
            self._f0_failed_gap = gap
            self.h.log("v9_f0_cut", reason=result[1], gap_mm=round(1e3 * gap, 2),
                       entry_gap_mm=round(1e3 * gate.entry_gap, 2), **gate.describe())
        if gate is not None and gate.retreating:
            # P1 close_check (spec B4, M1R finding 4): what the gated close established; feedback only, the control
            # flow and the reason are F0's (a fail is still segment_stall).
            ok, why, detail = result
            result = ok, why, dict(detail, close_check=_close_check(gate),
                                   hand_backed_off_mm=_round(1e3 * gate.measured_rise(self.rb.eef_pose()[1]), 1))
        return result

    def _contact_run(self, candidate, Rg, pg, name, *, step_cap=None):
        rb, skill = self.rb, candidate["skill"]
        f0_event = None
        intended = candidate["gripper"] if skill == "set_gripper" else self.gripper_command
        grip = 1.0 if intended == "close" else -1.0
        start = rb.steps
        entry_R, entry_p = rb.eef_pose()
        progress = ContactProgress(self, skill, grip, entry_p, history=self.stall_history)
        chord_len, direction, reversing = progress.begin(entry_R, Rg, pg)
        p_set = entry_p.copy()
        limits = self.h.rm.limits[:7]
        moving, frame = progress.moving, progress.frame
        world_moving = moving
        clearance = progress.clearance
        emergency_braking = False
        nearing_pinned = 0
        drive = self._contact_drive()
        close_gate, f2, pin = self._prepare_contact(drive, candidate, progress, entry_R, limits)
        f7 = self._f7_guard(skill)
        admission = drive.gate
        admission.motion = self

        nominal_fraction = displacement = ep = er = prev_gap = q_before = q_full = None

        def joint_preview(predict, q_zero, zero_gap):
            return preview_joints(predict, q_zero, zero_gap, prev_gap, limits, nominal_fraction,
                                  displacement, world_moving, ep, er)

        def joint_stop(j, pred_gap):
            detail = {
                "joint": j + 1,
                "q": round(float(q_before[j]), 4),
                "margin_rad": round(float(prev_gap[j]), 4),
                "predicted_margin_rad": round(float(pred_gap[j]), 4),
            }
            detail.update(self._limit_direction(q_full, j))
            return False, "joint_limit", detail

        # A measured collision vetoes a hold before the first command.
        f7_ratchet_logged = False
        if f7 is not None:
            if kind := f7.start(rb.q(), self._f7_finger_target(candidate, self.gripper_command)):
                return False, "robot_self_collision", self._f7_feedback(f7, rb.q(), self_escape.self_stop_name(kind))
        elif why := self._self_collision():
            return False, why, {}

        def propose(n):
            nonlocal Rg, direction, world_moving, pg, p_set, f0_event, clearance
            nonlocal emergency_braking, nearing_pinned, f7_ratchet_logged, nominal_fraction
            nonlocal displacement, ep, er, prev_gap, q_before, q_full
            R, p = rb.eef_pose()
            if frame is not None:
                Rg, pg, direction, p_set = frame.advance(Rg, pg, direction, p_set)
            if close_gate is not None:
                gap_now = rb.finger_opening()
                f0_events = close_gate.update(rb.steps - start, gap_now, p)
                if close_gate.retreating:
                    pg = close_gate.target()
                for f0_event in f0_events:
                    self._f0_log(f0_event, close_gate, rb.steps - start, gap_now, pg)
                f0_event = "fail" if "fail" in f0_events else None
                if f0_event == "fail":
                    self._f0_failed_gap = gap_now
            dp, dr = pg - p, rot_err(Rg, R)
            if frame is not None:
                world_moving = moving or frame.world_moving or np.any(np.abs(dp) > 1e-9) or np.any(np.abs(dr) > 1e-9)
            ep, er = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            q_full = rb.q()
            if clearance is not None:
                clearance.begin(q_full)
            kinematics = ContactKinematics(self, q_full, dr, moving, reversing)
            J_cur = kinematics.J
            df, f_ext, constrained = progress.sense(q_full, kinematics, leash=f2, pin=pin,
                                                       contact_threshold=drive.approach.constrained_steps)
            result = progress.observe(n, R, p, pg, dp, direction, chord_len, ep, er, constrained,
                                      kinematics.singular, kinematics.perp, kinematics.parallel,
                                      kinematics.coupling_sv, kinematics.jac_sv, df, frame=frame, close_gate=close_gate, failed=f0_event == "fail")
            if result is not None:
                if moving and not result[0]:
                    self._obstacle_stop = rb.steps, progress.remaining(R, p, Rg, pg)
                return result
            if close_gate is not None and close_gate.retreating:
                # The fingertip probe translates the hand even on a nominally
                # stationary close. It must pass ordinary arm and palm checks.
                world_moving = True
                if clearance is None:
                    clearance = progress.clearance = SegmentClearance(self)
                pg = close_gate.target()
                dp = pg - p
                ep = float(np.linalg.norm(dp))
            q_before = q_full[:7]
            prev_gap = np.minimum(q_before - limits[:, 0], limits[:, 1] - q_before)
            posture_base = np.clip(rb.posture, limits[:, 0] + 0.15, limits[:, 1] - 0.15)
            posture_home = posture_base
            relief = f7_home = None
            relief_applied = 0.0
            if moving and f7 is not None and f7.P.relief_rad > 0.0:
                relief = f7.relief(q_full, J_cur if J_cur is not None else self.h.cm.coupling(q_full)[1],
                                   self.h.cm.lam)
                if relief is not None:
                    posture_base = relief
                    emergency_home = emergency_braking
                elif f7.relief_skip == "ratchet" and not f7_ratchet_logged:
                    f7_ratchet_logged = True
                    switch_safe(self.h, self._f7_ratchet_log, f7, q_full)
            posture_joint = None
            posture_step = posture_base
            predict = self._contact_predictor(q_full, posture_base)
            q_zero = predict(np.zeros(6))
            # The baseline excludes brake, posture relief and actuator bias.
            f7_coast = q_zero if (relief is None) else None
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            brake = (prev_gap < 0.04) | (zero_gap < 0.015)
            if pin is not None and pin.active():
                flag, brake = pin.l6(brake, prev_gap, zero_gap)
                emergency_braking |= flag
            if brake.any():
                emergency_braking |= limit_escape.emergency(prev_gap, zero_gap)
                base_predict, base_zero = predict, q_zero
                intent = ReliefIntent(R, p, posture_base, grip, moving=world_moving)
                posture_step, posture_joint = self._contact_brake(
                    q_full, limits, posture_base, brake, predict, q_zero, intent, drive.posture_level)
                predict = self._contact_predictor(q_full, posture_step)
                q_zero = predict(np.zeros(6))
                zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            contact_law = constrained if f2 is None else f2.touch
            retreat = close_gate is not None and close_gate.retreating
            displacement, fraction, p_set = kinematics.step(
                R, p, pg, p_set, direction, dp, dr, prev_gap, clearance.previous if contact_law else None,
                f_ext, progress.contact_steps, frame, leash=f2,
                lateral_cap=drive.approach.lateral_cap_m,
                retreat_lead=drive.close.retreat_lead_m if retreat else None)
            nominal_fraction = fraction
            fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
            q_bias = limit_escape.escape_bias(q_before, limits, prev_gap, pred_gap, self.limit_calibration)
            if q_bias is not None:
                if clearance is None:
                    clearance = progress.clearance = SegmentClearance(self)
                nominal_gap = pred_gap
                predict = self._contact_predictor(q_full, posture_step, q_bias)
                q_zero = predict(np.zeros(6))
                zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
                fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
                if hasattr(self.h, "log"):
                    self.h.log("v9_f5_escape_bias", skill=skill, joints=(np.flatnonzero(q_bias) + 1).tolist(),
                               bias_rad=q_bias.round(4).tolist(), margin_rad=prev_gap.round(5).tolist(),
                               nominal_predicted_margin_rad=nominal_gap.round(5).tolist(),
                               predicted_margin_rad=pred_gap.round(5).tolist())
            if relief is not None:
                gate = self._f7_relief_gate(
                    f7, q_full, limits, prev_gap, posture_home, q_bias, moving, displacement, joint_preview, clearance.checker,
                    clearance.exclude, (relief, posture_step, predict, q_zero, zero_gap, brake, fraction, q_pred, pred_gap,
                              blocked, pinned))
                emergency_braking = emergency_home or gate["home"]["emergency"]  # v8's flag, from v8's coast
                (posture_base, posture_step, predict, q_zero, zero_gap, brake, fraction, q_pred, pred_gap, blocked,
                 pinned) = gate["state"]
                relief_applied = gate["applied"]
                f7_coast = gate["home"]["base_zero"]
                if relief_applied > 0.0:
                    f7_home = gate["home"]["q_zero"]
                if gate["base"] is not None:
                    base_predict, base_zero = gate["base"]
                switch_log(self.h, "v9_f7_relieved", **gate["log"])
            f9_home = None
            f9_predict0 = None
            # Escalated bias requires a fresh joint, self and obstacle preview.
            if pin is not None and pin.active() and moving:
                j9 = pin.j
                v_j = self._pin_joint_rate(J_cur, q_full, j9, pin.s, fraction * displacement)
                act, b9 = pin.next_bias(v_j)
                if act == "decline":
                    return pin.deferred("declined", v_j=v_j)
                if act == "release":
                    pin.release(b9, prev_gap[j9])
                else:
                    step = fraction * displacement
                    intent = ReliefIntent(rotvec_to_mat(step[3:]) @ R, p + step[:3],
                                          posture_step, grip, q_bias)
                    relief_candidate = self.propose_limit_relief(q_full, intent, j9, b9)
                    total = relief_candidate.bias
                    saved = (predict, q_zero, zero_gap, fraction, q_pred, pred_gap, blocked, pinned)
                    predict = self._contact_predictor(q_full, posture_step, total)
                    q_zero = predict(np.zeros(6))
                    zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
                    fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
                    # Joint clipping can change the hand step after the original
                    # proposal. Compare the two drives at the final hand target.
                    nominal = saved[0](fraction * displacement)
                    if relief_candidate.feasible:
                        relief_candidate = check_relief(q_full, limits, j9, relief_candidate.command,
                                                        nominal, q_pred, total)
                    numbers = {}
                    if not relief_candidate.feasible:
                        refused = pin.refuse(relief_candidate.reason, "one_step", None, None, None, bias=b9)
                    elif blocked.any():
                        refused = pin.refuse("joint_preview", "one_step", None, None, None, bias=b9)
                    else:
                        finger9 = float((q_full[7] - q_full[8]) / 2.)
                        refused, numbers = self._pin_gates(pin, clearance.checker, clearance.exclude, finger9, q_full, q_pred, nominal,
                                                           fraction * displacement, R, p, posture_step, total, q_bias,
                                                           b9)
                    if refused is not None and pin.armed():
                        return pin.deferred("refused", refused_by=refused, v_j=v_j)
                    if refused is not None:  # hold: drop the bias, v8's command this step
                        (predict, q_zero, zero_gap, fraction, q_pred, pred_gap, blocked, pinned) = saved
                        pin.release("gate:" + refused, prev_gap[j9])
                    else:
                        pin.stage(b9, dict(numbers, nominal_pred_margin_rad=float(limit_pin.margins(nominal, limits)[j9]),
                                           pred_margin_rad=float(pred_gap[j9])))
                        f9_home = f7_home if f7_home is not None else self._f7_compose(
                            q_full, limits, prev_gap, posture_home, q_bias, moving)["q_zero"]
                        f9_predict0 = saved[0]
                        q_bias = total
            escape_args, escape_kw = ((), {}) if q_bias is None else ((q_bias,), {"q_bias": q_bias})
            if world_moving and blocked.any():
                j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                return joint_stop(j, pred_gap)
            command = fraction * displacement
            if clearance is not None:
                q_home = f9_home if f9_home is not None else f7_home
                detail, _, baseline = clearance.check(p, q_pred, q_zero if q_home is None else q_home)
                if detail and pin is not None and pin.biased:
                    refused = pin.refuse("obstacle_preview", "one_step", detail.get("clearance_m"), None, None,
                                         refused_by="obstacle")
                    if pin.armed():
                        return pin.deferred("refused", refused_by=refused)
                    self._obstacle_stop = rb.steps, progress.remaining(R, p, Rg, pg)
                    return False, "obstacle_clearance", dict(detail, **pin.fields())
                # A rejected relief is retried only in prediction, before publication.
                if detail and f7_home is not None:
                    home = gate["home"]
                    posture_base, posture_step, predict, q_zero, zero_gap, brake = (
                        posture_home, home["step"], home["predict"], home["q_zero"], home["zero_gap"], home["brake"])
                    base_predict, base_zero = home["base_predict"], home["base_zero"]
                    fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
                    relief_applied, f7_home = 0.0, None
                    switch_log(self.h, "v9_f7_relieved", **dict(gate["log"], decision="info", relief_scale=0.0,
                                                                dropped_by="obstacle"))
                    if blocked.any():
                        j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                        return joint_stop(j, pred_gap)
                    command = fraction * displacement
                    detail, _, baseline = clearance.check(p, q_pred, q_zero)
                if detail and brake.any():
                    alternative = clearance.brake_candidate(q_full, limits, posture_base, posture_step, brake,
                                                             base_predict, base_zero, joint_preview, p, escape_args)
                    if alternative is not None:
                        (posture_step, predict, q_zero, zero_gap, fraction, q_pred, pred_gap,
                         pinned, baseline) = alternative
                        command, detail = fraction * displacement, None
                if detail:
                    alternative = clearance.project(detail, command, fraction, reversing, emergency_braking, brake,
                                                    predict, q_zero, limits, prev_gap, zero_gap, p)
                    if alternative is not None:
                        command, q_pred, detail, baseline = alternative
                        pinned = None
                if detail:
                    self._obstacle_stop = rb.steps, progress.remaining(R, p, Rg, pg)
                    return False, "obstacle_clearance", detail
                f7_nearing = nearing_pinned
                nearing_pinned = nearing_pinned + 1 if pinned is not None else 0
                if nearing_pinned >= 4:
                    return joint_stop(pinned, pred_gap)
            if f7 is not None:
                coast = q_zero if f7_home is None else f7_home
                f9_biased = bool(pin is not None and pin.biased)
                verdict = f7.preview(q_full, q_pred, f7_coast, relief_rad=relief_applied)
                # Try less posture braking before reducing the Cartesian increment.
                f7_judged = None
                if (verdict in self_escape.F7_STOPS and not f9_biased and f7_home is None
                        and not np.array_equal(posture_step, posture_base)
                        and np.array_equal(command, fraction * displacement)):
                    f7_judged = f7.keep()
                    info = dict(trigger=verdict, d_full=f7.d_pred, d_plain=f7.d_plain, gaps_before=prev_gap,
                                gaps_full=pred_gap, brake_joints=brake)
                    alpha, tried = self._f7_brake_search(
                        f7, q_full, f7_coast, relief_applied,
                        lambda a: self._f7_brake_alpha(q_full, posture_base, posture_step, a, escape_args,
                                                       joint_preview, limits))
                    hand = None
                    if alpha is not None or (clearance is not None and tried[0.0][1] == "enter_zone"):
                        a = 0.0 if alpha is None else alpha
                        (posture_a, predict_a, q_zero_a, zero_gap_a, fraction_a, q_pred_a, pred_gap_a, blocked_a,
                         pinned_a) = tried[a][0]
                        f7.adopt(q_full, q_pred_a, f7_coast, relief_rad=relief_applied)
                        d_alpha_full = f7.d_pred
                        command_a = fraction_a * displacement
                        if alpha is None:
                            hand = f7.scale(lambda s: predict_a(s * command_a))
                            if hand >= f7.P.min_scale:
                                command_a = hand * command_a
                                q_pred_a = predict_a(command_a)
                                pred_gap_a = np.minimum(q_pred_a - limits[:, 0], limits[:, 1] - q_pred_a)
                                blocked_a = limit_escape.preview_blocked(pred_gap_a, prev_gap, zero_gap_a)
                        if alpha is not None or hand >= f7.P.min_scale:
                            (posture_step, predict, q_zero, zero_gap, fraction, q_pred, pred_gap, blocked,
                             pinned, command) = (posture_a, predict_a, q_zero_a, zero_gap_a, fraction_a, q_pred_a,
                                                 pred_gap_a, blocked_a, pinned_a, command_a)
                            f7_stop = None
                            if blocked.any() and world_moving:
                                j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                                f7_stop = joint_stop(j, pred_gap)
                            elif clearance is not None:
                                detail, _, baseline = clearance.check(p, q_pred, q_zero)
                                if detail:
                                    self._obstacle_stop = rb.steps, progress.remaining(R, p, Rg, pg)
                                    f7_stop = False, "obstacle_clearance", detail
                                else:
                                    nearing_pinned = f7_nearing + 1 if pinned is not None else 0
                                    if nearing_pinned >= 4:
                                        f7_stop = joint_stop(pinned, pred_gap)
                            f7.brake_scaled(a, hand_scale=hand, d_alpha_full=d_alpha_full, gaps_sent=pred_gap,
                                            joint_blocked=f7_stop is not None and f7_stop[1] == "joint_limit",
                                            obstacle_stop=f7_stop is not None and f7_stop[1] == "obstacle_clearance",
                                            **info)
                            if f7_stop is not None:
                                return f7_stop
                            verdict = "brake_scaled"
                    if verdict != "brake_scaled":
                        f7.put(f7_judged)
                        f7.last.update(brake_search=True, **({} if hand is None else {"scale": hand}))
                if clearance is not None and verdict == "enter_zone" and not f9_biased and f7_judged is None:
                    scale = f7.scale(lambda s: predict(s * command))
                    if scale >= f7.P.min_scale:
                        command = scale * command
                        q_pred = predict(command)
                        pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
                        blocked = limit_escape.preview_blocked(pred_gap, prev_gap, zero_gap)
                        if blocked.any():
                            f7.scaled(scale, joint_blocked=True)
                            j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                            return joint_stop(j, pred_gap)
                        detail, _, baseline = clearance.check(p, q_pred, coast)
                        f7.scaled(scale, obstacle_stop=bool(detail))
                        if detail:
                            self._obstacle_stop = rb.steps, progress.remaining(R, p, Rg, pg)
                            return False, "obstacle_clearance", detail
                        verdict = "scaled"
                if verdict in self_escape.F7_STOPS:
                    stop = f7.stop(verdict, f9_biased=f9_biased)
                    if f9_biased:
                        pin.refuse("f7_preview", "one_step", f7.d_pred, None, None, refused_by="f7")
                    return False, "robot_self_collision", self._f7_feedback(f7, q_full, stop, d_pred=f7.d_pred)
            if clearance is not None:
                if contact_law:
                    p_set = p + command[:3]
                    if frame is not None:
                        p_set = frame.local_setpoint(p_set)
                if f2 is not None:
                    f2.commanded(p, command[:3], contact_law)
            def postcheck():
                if pin is not None and pin.biased:
                    pin.sent(prev_gap[pin.j], q_pred0=f9_predict0(command)
                             if f9_predict0 is not None else None)
                applied = limit_pin.measured_target(rb)
                if f2 is not None:
                    f2.after_step(q_before, q_pred, applied, getattr(rb, "last_tau_load", None))
                if f7 is not None:
                    if f7.resid is not None:
                        f7.resid.update(rb.q()[:7], q_pred, holding=self.h.held is not None or (
                            self.gripper_command == "close" and rb.finger_opening() > .002))
                    if kind := f7.measured(rb.q()):
                        return progress.stop("robot_self_collision",
                                                self._f7_feedback(f7, rb.q(), self_escape.self_stop_name(kind)))
                elif why := self._self_collision():
                    return progress.stop(why, {})
                q_after = rb.q()[:7]
                gap = np.minimum(q_after - limits[:, 0], limits[:, 1] - q_after)
                blocked = joint_stops(gap, prev_gap, zero_gap, world_moving)
                if (freed := blocked & limit_escape.released(prev_gap, gap, self.limit_calibration)).any():
                    blocked = blocked & ~freed  # F5: a joint at its limit that this step moved away from it may go on
                    if hasattr(self.h, "log"):
                        self.h.log("v9_f5_release", skill=skill, joints=(np.flatnonzero(freed) + 1).tolist(),
                                   margin_rad=gap[freed].round(6).tolist(),
                                   previous_margin_rad=prev_gap[freed].round(6).tolist(), stopped=bool(blocked.any()))
                if pin is not None:
                    blocked, pin_stop = pin.post_step(q_after, gap, prev_gap, blocked, applied,
                                                      onset=lambda: rb.wrench()[0] - progress.force)
                    if pin_stop is not None:
                        return progress.stop("joint_limit", pin_stop)
                if blocked.any():
                    j = int(np.argmin(np.where(blocked, gap, np.inf)))
                    detail = {
                        "joint": j + 1,
                        "q": round(float(q_after[j]), 4),
                        "margin_rad": round(float(gap[j]), 4),
                    }
                    detail.update(self._limit_direction(q_after, j))
                    detail.update(pin.fields() if pin is not None else {})
                    return progress.stop("joint_limit", detail)
                q_home = f9_home if f9_home is not None else f7_home
                return progress.feedback(q_pred, q_zero if q_home is None else q_home, q_after,
                                         baseline if clearance is not None else None, Rg, pg)

            cmd = admission.pose(rotvec_to_mat(command[3:]) @ R, p + command[:3],
                                 posture_step, grip, escape_kw.get("q_bias"))
            restore = posture_home if brake.any() or posture_base is not posture_home else None
            precheck = None
            if posture_joint is not None and not np.array_equal(posture_step, posture_home):
                def precheck(predicted):
                    return self._check_posture_relief(q_full, command, cmd, posture_home, predicted,
                                                       posture_joint, clearance)
            def review(phase, state, predicted):
                # An active escape can only cover the exact preview judged by
                # F7. A new joint needs its own successful F9 check.
                if predicted and not np.allclose(state, q_pred, rtol=0., atol=1.e-10):
                    return "stale_step_prediction", {"phase": phase, "source": "contact"}
                if skill == "wait" or phase not in ("contact", "gripper", "retreat", "escape"):
                    return None
                joints = ()
                if pin is not None and limit_pin.measured_target(rb) is not None:
                    if predicted and pin.biased and pin.j is not None and pin.gate:
                        j = pin.j
                        if pred_gap[j] >= max(0., prev_gap[j] - pin.P.noise_rad):
                            joints = (j,)
                    elif not predicted and pin.waived_joint is not None:
                        joints = (pin.waived_joint,)
                if joints or f7 is not None:
                    return ArmReview.checked(rb, phase, state, predicted=predicted,
                                             joints=joints, active_self=f7 is not None)

            return ServoStep(cmd, q_pred, postcheck, pre=precheck, restore=restore, review=review)

        return run_servo(self, admission, candidate, name, propose, step_cap=step_cap)


F7_FEEDBACK_KEYS = ("self_stop", "self_pair", "self_clearance_m", "self_predicted_clearance_m",
                    "hand_escape_translation_dir", "hand_escape_rotation_axis", "hand_escape_valid_mm",
                    "hand_escape_gain_mm", "hand_escape_valid_rad", "hand_escape_rot_gain_mm", "hand_escape_mm_per_cm",
                    "hand_escape_mm_per_0p1_rad", "self_escalated_reason", "self_escalated_candidates")


class ServoPolicy(TransitPolicy, HeldObjectPolicy, ReviewMotion, RecoveryMotion, ContactServo):
    """Shared policy over a calibrated robot, actuator, sensors and collision metric."""

    def __init__(self, harness, bridge):
        self.h, self.rb, self.bridge = harness, harness.rb, bridge
        self._init_grasp()
        harness.motion = self
        self._contact_drive().gate.motion = self
        harness.checker = harness.planner.ck = BoxChecker(harness.rm, harness.scene, harness.objects)
        harness.tm.configure_geometry()
        # Contact needs denser arm, palm and finger samples than the transit certificate.
        self._contact_model = copy(harness.rm)
        self._contact_model.points = harness.rm._collision_points(.008, .008, .004)
        harness._drop_check = self._transit_grip

    def segment_evidence(self, result):
        if result["reason"] == "robot_self_collision":
            switch_log(self.h, "v9_f7_feedback", decision="info", candidate=result.get("candidate"),
                       **{k: result[k] for k in F7_FEEDBACK_KEYS if k in result})
        if (thin := self._thin_check()) is not None:
            result["thin_check"] = thin
