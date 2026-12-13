"""One self-clearance policy over calibrated native body-pair witnesses."""
from dataclasses import dataclass

import numpy as np

from .steps import self_clearance_issue
from .trace_arm import SelfMargins
from . import self_escape, limit_escape


@dataclass(frozen=True)
class SelfCollisionEscapeParams(SelfMargins):
    """Actuator-specific self-distance thresholds and the common recovery bounds."""
    band_m: float = 0.004
    zone_m: float = 0.0055              # protected zone = band + 1.5 mm (preview error + one coast step)
    eps_m: float = 1e-4                 # "decreasing / better than coasting" tolerance
    min_scale: float = 0.25             # scale-or-stop: a step scaled below 25 % is stopped
    scale_iters: int = 5                # bisection on the step fraction (1/32)
    dir_eps_m: float = 2e-5             # directional value g . (q_pred - q_plain): logged only since D27
    dir_pair_window_m: float = 0.001    # ... on every refined pair within 1 mm of the fine minimum
    relief_rad: float = 0.0             # no validated extra null-space travel on either native drive
    relief_cap_m: float = 0.001         # relief-induced arm-sample motion per step
    relief_patience: int = 8            # ReliefRatchet: relieved steps without fine progress before relief stops
    relief_scene_tol_m: float = 0.0005  # relief gate scene clause (= _contact_obstacle's tolerance)
    relief_joint_band_rad: float = 0.015  # relief gate joint clause (= the zero-gap brake trigger)
    resid_alpha: float = 0.3            # EMA weight of the holding-hand wrist residual
    resid_joints: tuple = (5, 6, 7)     # joints (1-based) whose load compensation is clipped
    sweep_n: int = 5                    # finger openings checked from the current to the reachable target


# v9 chassis switches (F7/F8/F9; PLAN 1.7): the one logging path of every switch event. ReHAMHarness.log builds
# {"t", "step": rb.steps, "event"} and then applies the fields, so a field with one of these names would replace them.
SWITCH_LOG_RESERVED = ("t", "step", "event")


def _switch_log_error(h, name, error: str) -> None:
    """Record a switch-log problem in h.switch_log_errors (created on first use) and log it once as
    v9_switch_log_error through a bare, guarded h.log. Never raises."""
    try:
        errors = getattr(h, "switch_log_errors", None)
        if errors is None:
            errors = []
            h.switch_log_errors = errors
        errors.append({"name": str(name), "error": str(error)})
    except Exception:
        pass
    try:
        h.log("v9_switch_log_error", name=str(name), error=str(error))
    except Exception:
        pass


def switch_log(h, name: str, **fields) -> None:
    """h.log(name, **fields) for a v9 switch event, inside try/except Exception: it never raises, so no switch log can
    replace an EpisodeStopped or a StageFailure on an exception path. A reserved key (t, step, event) is renamed to
    `<key>_kw` and recorded; an exception is recorded (h.switch_log_errors, v9_switch_log_error). No-op when h has no
    log."""
    log = getattr(h, "log", None)
    if not callable(log):
        return
    bad = [k for k in SWITCH_LOG_RESERVED if k in fields]
    for k in bad:
        new = f"{k}_kw"
        while new in fields:
            new += "_"
        fields[new] = fields.pop(k)
    if bad:
        _switch_log_error(h, name, "reserved key renamed: " + ", ".join(bad))
    try:
        log(name, **fields)
    except Exception as exc:
        _switch_log_error(h, name, f"{type(exc).__name__}: {exc}")


def switch_safe(h, fn, *args, fallback=None, **kwargs):
    """Run a switch helper (`_log_f8`, `_f7_transit_log`, the R7 segment log, ...) the way
    switch_log runs h.log: its value, or `fallback` when it raises an Exception (recorded in h.switch_log_errors and
    logged as v9_switch_log_error). BaseExceptions such as EpisodeStopped pass through."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        _switch_log_error(h, getattr(fn, "__name__", repr(fn)), f"{type(exc).__name__}: {exc}")
        return fallback


def _m5(x):
    """Event distance in m rounded to 1e-5 (PLAN 1.7), None stays None."""
    return None if x is None else round(float(x), 5) + 0.0


def _f7_rows(rows):
    """v9 F7 relief-gate log: the arm, palm and plane (min of plane_arm / plane_palm) clearances of one
    _contact_clearances result, m rounded to 1e-5 (None where the scene has no such row)."""
    planes = [rows[k][0] for k in ("plane_arm", "plane_palm") if k in rows]
    return {"arm": _m5(rows["arm"][0]) if "arm" in rows else None,
            "palm": _m5(rows["palm"][0]) if "palm" in rows else None,
            "plane": _m5(min(planes)) if planes else None}


def _round(x, decimals):
    """round(float) without a negative zero (P1 feedback numbers)."""
    return round(float(x), decimals) + 0.0


def _unit(v):
    """P1 (spec B6): unit vector rounded to direction_decimals, or None for a (near) zero vector."""
    norm = float(np.linalg.norm(v))
    if norm < 1e-9:
        return None
    return [_round(x, 2) for x in np.asarray(v, float) / norm]


class SelfGuardMotion:
    def _self_collision(self, q_full=None):
        """Use the same passive margin for intercept, stationary and transit checks."""
        state = self.rb.q() if q_full is None else q_full
        if hit := self_clearance_issue(self._contact_guard(), self.self_calibration, state):
            return hit[0]

    def _chassis_segment_log(self, seg, result=None, exc=None):
        """v9 R7 (PLAN 1.5): the chassis switches' record of one contact run, on the normal path (result) and when
        _contact_run raised (exc). Never raises (switch_safe); a no-op when the switches are off (seg is None).
        F9: v9_f9_segment when the segment's ContactPin engaged; F7: v9_f7_segment."""
        if seg is None:
            return
        pin = getattr(self, "_f9_pin", None)
        if pin is not None and pin.engaged:
            switch_safe(self.h, self._f9_segment_log, pin, result, exc)
        switch_safe(self.h, self._f7_segment_log, seg, result, exc)

    def _f7_segment_log(self, seg, result, exc):
        """v9_f7_segment (PLAN step 1 events): skill, the run's step range seg_first_step .. seg_last_step (empty when
        it took no action; G3/G9's contact steps), actions, ok and reason ("raised:<reason or type>" when it raised)."""
        skill, start = seg
        steps = int(self.rb.steps)
        if exc is not None:
            ok, reason = False, "raised:" + str(getattr(exc, "reason", None) or type(exc).__name__)
        else:
            ok, reason = bool(result[0]), str(result[1])
        switch_log(self.h, "v9_f7_segment", decision="info", skill=skill, seg_first_step=start + 1,
                   seg_last_step=steps, actions=steps - start, ok=ok, reason=reason)

    def _f7_log(self, name, **fields):
        switch_log(self.h, name, **fields)

    def _f7_guard(self, skill):
        """v9 F7 (S2/S3): the segment's SegmentGuard with a fresh ReliefRatchet (R8) and the motion's WristResidual
        (R10, reset here when the grip state, i.e. the held label or the finger command, changed)."""
        sg = self._contact_guard()
        if sg is None:
            return None
        P = self.self_calibration
        resid = getattr(self, "_f7_resid", None)
        if resid is None and P.resid_joints:
            resid = self._f7_resid = self_escape.WristResidual(P)
        if resid is not None:
            resid.on_segment((self.h.held, self.gripper_command))
        return self_escape.SegmentGuard(sg, self.h.rm, P, skill, log=self._f7_log, resid=resid,
                                        ratchet=self_escape.ReliefRatchet(P))

    def _f7_finger_target(self, candidate, grip_before):
        """v9 F7 (R9): the reachable commanded opening (f_eff) of a set_gripper that changes the finger command, the
        end of its segment-start sweep; None (no sweep) for moving skills, wait and an unchanged command. The target is
        the measured opening when the fingers cannot move toward it: a close while the hand holds (h.held), or fingers
        stalled while already commanded toward it (moved < 0.1 mm in the last step). Encoders and robot model only."""
        if candidate.get("skill") != "set_gripper":
            return None
        cmd = candidate.get("gripper", self.gripper_command)
        if cmd not in ("open", "close") or cmd == grip_before:
            return None
        rb = self.rb
        target = self._sweep_endpoint(cmd)
        f_now = float(rb.q()[7])
        if cmd == "close" and self.h.held is not None:
            return np.asarray(rb.q())[7:9].copy()
        if grip_before in ("open", "close"):
            before = self._sweep_endpoint(grip_before)
            toward = (before - f_now) * (target - f_now) > 0.0 and abs(before - f_now) > 1e-4
            if toward and abs(float(rb.joint_vel()[7])) * self.h.cm.dt < 1e-4:
                return np.asarray(rb.q())[7:9].copy()
        return target

    def _f7_compose(self, q_full, limits, prev_gap, base, q_bias, moving):
        """v9 F7 (R8): the step's predictor on posture base `base`, composed exactly as the contact step composes it:
        coast and zero-gap brake mask (L5-L6), _brake_posture (L7), F5's bias (L11). `emergency` is v8's segment-flag
        term on this coast; base_predict / base_zero are the pre-brake ones (the legacy brake retry)."""
        q_before = q_full[:7]
        predict = self._contact_predictor(q_full, base)
        q_zero = predict(np.zeros(6))
        zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        brake = (prev_gap < 0.04) | (zero_gap < 0.015)
        out = {"step": base, "brake": brake, "emergency": False, "base_predict": predict, "base_zero": q_zero}
        if brake.any():
            out["emergency"] = limit_escape.emergency(prev_gap, zero_gap)
            out["step"] = self._brake_posture(q_before, limits, base, brake, predict, q_zero, moving=moving)
            predict = self._contact_predictor(q_full, out["step"])
            q_zero = predict(np.zeros(6))
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        if q_bias is not None:
            predict = self._contact_predictor(q_full, out["step"], q_bias)
            q_zero = predict(np.zeros(6))
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        out.update(predict=predict, q_zero=q_zero, zero_gap=zero_gap)
        return out

    def _f7_brake_alpha(self, q_full, posture_base, posture_step, alpha, escape_args, joint_preview, limits):
        """v9 F7 (DECISIONS D32.2): the step with v8's brake posture delta scaled by alpha, posture(alpha) =
        posture_base + alpha (posture_step - posture_base), the step's own bias composed as usual (escape_args: F5's
        q_bias, the one the sent step carries), and v8's joint_preview (fraction, nearing, blocked, pinned) on it: the
        step that would be sent at alpha with the full hand command. Returns (posture, predict, q_zero, zero_gap,
        fraction, q_pred, pred_gap, blocked, pinned)."""
        posture = posture_base + alpha * (posture_step - posture_base)
        predict = self._contact_predictor(q_full, posture, *escape_args)
        q_zero = predict(np.zeros(6))
        zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
        return (posture, predict, q_zero, zero_gap, *joint_preview(predict, q_zero, zero_gap))

    @staticmethod
    def _f7_brake_search(f7, q_full, f7_coast, relief_rad, compose):
        """v9 F7 (DECISIONS D32.2): the largest alpha (self_escape.brake_alpha: alpha 0 first, bisection to 1/16) for
        which F7 allows the full hand command of compose(alpha) (_f7_brake_alpha), judged silently (SegmentGuard.judge)
        against the plain coast. Returns (alpha or None, {alpha: (step tuple, verdict)} of every alpha judged)."""
        tried = {}

        def allowed(alpha):
            st = compose(alpha)
            verdict = f7.judge(q_full, st[5], f7_coast, relief_rad=relief_rad)
            tried[alpha] = (st, verdict)
            return verdict in self_escape.F7_ALLOWS

        return self_escape.brake_alpha(allowed), tried

    def _f7_relief_gate(self, f7, q_full, limits, prev_gap, posture_home, q_bias, moving, displacement,
                        joint_preview, checker, exclude, relieved):
        """v9 F7 relief gate (PLAN 1.5 L11a/L12a, R8) on a step that carries the null-space relief. `relieved` is the
        step composed on the relief posture: (relief, posture_step, predict, q_zero, zero_gap, brake, fraction, q_pred,
        pred_gap, blocked, pinned). It is compared with the unrelieved prediction q_pred_nr of the same hand command
        (posture_home with v8's brake composition, the same q_bias and fraction):
        1. cap: the relief-induced motion of the arm samples (links 2-7) is at most relief_cap_m; a larger relief is
           scaled linearly, posture_home + s (relief - posture_home), with one rebuild;
        2. scene: dropped if a _contact_clearances row of the relieved prediction is below min(its threshold, the
           unrelieved row) - relief_scene_tol_m;
        3. joint: dropped if it lowers by more than 1e-4 rad the margin of a joint (predicted step or coast) that is
           then inside the relief_joint_band_rad zero-gap brake band;
        4. self (part-B addition, NOTES deviation): dropped if F7's own preview would refuse the relieved step.
        Returns {"state": the step tuple to continue with (posture_base first; posture_home itself when dropped),
        "applied": relief rad sent (0 when dropped), "home": the unrelieved composition (its q_zero is q_zero_home,
        v8's coast; its base_zero is F7's plain coast, D27.1),
        "base": (base_predict, base_zero) of the posture continued with when it was rebuilt (cap or drop; the legacy
        brake retry's pre-brake predictor), else None, "log": the v9_f7_relieved fields}."""
        P = f7.P
        f_eff = float(q_full[7])
        home = self._f7_compose(q_full, limits, prev_gap, posture_home, q_bias, moving)
        relief = relieved[0]
        state, base = relieved, None
        fraction = state[6]
        q_pred_nr = home["predict"](fraction * displacement)

        def motion(q_r, q_nr):
            return self_escape.arm_sample_motion(f7.sg, self_escape.full_q(q_r, f_eff), self_escape.full_q(q_nr, f_eff))

        moved = motion(state[7], q_pred_nr)
        cap_scale = 1.0
        if moved > P.relief_cap_m:
            cap_scale = P.relief_cap_m / moved
            post = posture_home + cap_scale * (relief - posture_home)
            comp = self._f7_compose(q_full, limits, prev_gap, post, q_bias, moving)
            state = (post, comp["step"], comp["predict"], comp["q_zero"], comp["zero_gap"], comp["brake"],
                     *joint_preview(comp["predict"], comp["q_zero"], comp["zero_gap"]))
            base = comp["base_predict"], comp["base_zero"]
            if state[6] != fraction:
                fraction = state[6]
                q_pred_nr = home["predict"](fraction * displacement)
            moved = motion(state[7], q_pred_nr)
        finger = float(np.clip((q_full[7] - q_full[8]) / 2.0, -0.005, 0.04))
        rows_r = self._contact_clearances(checker, exclude, state[7], finger)
        rows_nr = self._contact_clearances(checker, exclude, q_pred_nr, finger)
        scene = any(row[0] < min(row[2], rows_nr[g][0]) - P.relief_scene_tol_m
                    for g, row in rows_r.items() if g in rows_nr)
        band = P.relief_joint_band_rad
        gap_r, zg_r = state[8], state[4]
        gap_nr = np.minimum(q_pred_nr - limits[:, 0], limits[:, 1] - q_pred_nr)
        joint = bool((((gap_r < band) & (gap_r < gap_nr - 1e-4))
                      | ((zg_r < band) & (zg_r < home["zero_gap"] - 1e-4))).any())
        dropped = "scene" if scene else ("joint" if joint else None)
        if dropped is None and f7.judge(q_full, state[7], home["base_zero"],
                                        cap_scale * float(P.relief_rad)) in self_escape.F7_STOPS:
            # NOTES step 1 part B, deviation: the relief never turns a step into an F7 refusal; the unrelieved step
            # is judged instead (judged against the plain coast, home["base_zero"], DECISIONS D27.1)
            dropped = "self"
        if dropped is None:
            applied = cap_scale * float(P.relief_rad)
        else:
            applied = 0.0
            state = (posture_home, home["step"], home["predict"], home["q_zero"], home["zero_gap"], home["brake"],
                     *joint_preview(home["predict"], home["q_zero"], home["zero_gap"]))
            base = home["base_predict"], home["base_zero"]
        info = f7.relief_info or {}
        log = dict(
            decision="relieved" if dropped is None else "info",
            seg_step=f7.actions,
            skill=f7.skill,
            kind="null_space",
            relief_rad=round(float(P.relief_rad), 6),
            relief_scale=round(cap_scale if dropped is None else 0.0, 6),
            cap_scale=round(cap_scale, 6),
            dropped_by=dropped,
            arm_motion=_m5(moved),
            null_norm=None if info.get("null_norm") is None else round(float(info["null_norm"]), 6),
            f_now=_m5(info.get("f_now")),
            fine_best=_m5(info.get("fine_best")),
            expected_gain=_m5(info.get("expected_gain")),
            pair=info.get("pair"),
            clear_relieved=_f7_rows(rows_r),
            clear_unrelieved=_f7_rows(rows_nr),
            v8_would_stop=bool(f7.d12_at(q_full).d < P.band_m),
        )
        return {"state": state, "applied": applied, "home": home, "base": base, "log": log}

    def _f7_ratchet_log(self, f7, q_full):
        """v9_f7_relieved (info, dropped_by "ratchet"), once per segment: the ReliefRatchet ended the relief."""
        P = f7.P
        c = f7.clearance_at(q_full)
        switch_log(self.h, "v9_f7_relieved", decision="info", seg_step=f7.actions, skill=f7.skill, kind="null_space",
                   relief_rad=round(float(P.relief_rad), 6), relief_scale=0.0, cap_scale=None, dropped_by="ratchet",
                   arm_motion=None, null_norm=None, f_now=_m5(c.fine.d), fine_best=_m5(f7.ratchet.best),
                   expected_gain=None, pair=f7.sg.pair_name(c.fine.pair), clear_relieved=None, clear_unrelieved=None,
                   v8_would_stop=bool(c.d12.d < P.band_m))

    def _f7_feedback(self, f7, q9, self_stop, d_pred=None):
        """v9 F7 agent feedback of a robot_self_collision result (PLAN step 1 'Agent feedback', F7_DESIGN 2.6, as
        amended by DECISIONS D26; the reason stays robot_self_collision, no prompt change). Flat fields, so P1's
        stop_details keeps them: self_stop, self_pair (fine witness pair), self_clearance_m (d12 now),
        self_predicted_clearance_m (d12 of the refused step; preview stops only) and the grip-site escape measured by
        self_escape.escape_line_search (D26): hand_escape_translation_dir / hand_escape_rotation_axis (world frame of
        xyz_m, P1's _unit; null when no candidate stays non-decreasing in fine clearance for 5 mm / 0.04 rad),
        hand_escape_valid_mm / hand_escape_valid_rad (their valid length), hand_escape_gain_mm /
        hand_escape_rot_gain_mm (the measured fine gain at that length), hand_escape_mm_per_cm /
        hand_escape_mm_per_0p1_rad (the measured gain, only when the valid length is the full 10 mm / 0.1 rad).
        Inputs: joint encoders (q9 = rb.q()), the harness's robot model and its own command preview."""
        q9 = np.asarray(q9, dtype=float).reshape(-1)
        c = f7.clearance_at(q9)
        wit = c.fine if c.fine.pair is not None else c.d12
        twist = self_escape.escape_twist(self.h.rm, q9, self_escape.witness_gradient(self.h.rm, q9, wit),
                                         self.h.cm.lam)
        out = {"self_stop": self_stop, "self_pair": f7.sg.pair_name(wit.pair), "self_clearance_m": _round(c.d12.d, 5)}
        if d_pred is not None:
            out["self_predicted_clearance_m"] = _round(d_pred, 5)
        # D26: the reported direction / axis are measured by a line search on the robot model (fine metric), never
        # only predicted; null when no candidate stays non-decreasing for 5 mm / 0.04 rad. The per-cm / per-0.1-rad
        # gains are the measured gains, reported only when the valid length is the full 10 mm / 0.1 rad.
        P = f7.P
        ls = self_escape.escape_line_search(
            self.h.rm, lambda q: f7.sg.fine_distance(q, slack=P.fine_slack_m, spacing=P.fine_spacing_m,
                                                     cap=self_escape.FINE_CAP).d, q9, twist, self.h.cm.lam,
            fine_of_fk=lambda R0, P0: f7.sg.fine_distance_fk(R0, P0, slack=P.fine_slack_m, spacing=P.fine_spacing_m,
                                                             cap=self_escape.FINE_CAP).d)   # D34: one FK per state
        t_ok, r_ok = ls["translation_dir"] is not None, ls["rotation_axis"] is not None
        full_t = t_ok and ls["valid_m"] >= self_escape.ESCAPE_STEPS * self_escape.ESCAPE_STEP_M - 1e-12
        full_r = r_ok and ls["valid_rad"] >= self_escape.ESCAPE_ROT_STEPS * self_escape.ESCAPE_ROT_STEP_RAD - 1e-12
        out.update(hand_escape_translation_dir=_unit(ls["translation_dir"]) if t_ok else None,
                   hand_escape_rotation_axis=_unit(ls["rotation_axis"]) if r_ok else None,
                   hand_escape_valid_mm=_round(1e3 * ls["valid_m"], 3) if t_ok else None,
                   hand_escape_gain_mm=_round(1e3 * ls["gain_m"], 3) if t_ok else None,
                   hand_escape_valid_rad=_round(ls["valid_rad"], 3) if r_ok else None,
                   hand_escape_rot_gain_mm=_round(1e3 * ls["rot_gain_m"], 3) if r_ok else None,
                   hand_escape_mm_per_cm=_round(1e3 * ls["gain_m"], 2) if full_t else None,
                   hand_escape_mm_per_0p1_rad=_round(1e3 * ls["rot_gain_m"], 2) if full_r else None)
        return out
