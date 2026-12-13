"""One certified trajectory follower, settling and checked brake for native drives."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .motion import path_distance
from .steps import HARD_LIMIT_MARGIN, ArmReview

BRAKE_ACCEL = 4.0


@dataclass
class ExecResult:
    status: str                 # done | contact | tracking | dropped | stopped
    steps: int = 0
    info: dict = field(default_factory=dict)
    measured_q: np.ndarray | None = field(default=None, repr=False)  # encoder poses up to the trigger, internal only


class TimedExecutor:
    def __init__(self, robot, rm, log=None):
        self.robot = robot
        self.on_trajectory = None
        self.rm = rm
        self.log = log or (lambda *a, **k: None)

    def run_timed(self, timed, cm, grip=None, finger=0.04, guard=None, detector=None, drop_check=None, settle=True,
                  max_extra=40, settle_tol=0.015, window=1):
        """Compile and check the terminal sample, every intervening interval and any settling tick."""
        from scipy.spatial.transform import Rotation

        rb = self.robot
        if self.on_trajectory is not None:
            self.on_trajectory(rb, timed)
        gate = self._gate(cm)
        t, P, Q, tube = timed.t, timed.p, timed.q, timed.tube
        last = len(t) - 1
        F0 = None if getattr(rb, "sensorless", False) else rb.wrench()[0]
        first = rb.steps + 1
        info = {"first_step": first, "ratio_max": 0.0, "err_max": 0.0}
        flight_guard = getattr(self, "dynamic_flight_guard", None)
        grip = getattr(rb, "grip_cmd", -1.) if grip is None else grip
        measured = [np.array(rb.q(), copy=True)]

        def finish(status):
            info.update(last_step=rb.steps, duration=float(t[-1]),
                        final_err=round(float(np.linalg.norm(rb.eef_pose()[1] - P[-1])), 4))
            return ExecResult(status, rb.steps - first + 1, info, np.asarray(measured))

        def tick(phase, k, k1, command):
            def checked(q, predicted):
                # Only the StepGuard that just accepted this exact sample can
                # authorize its individual F9 departure joints. Brakes never inherit it.
                if getattr(guard, "pin", None) is not None:
                    joints = guard.f9_preview_waived if predicted else guard.f9_waived
                    if joints:
                        return ArmReview.checked(rb, phase, q, predicted=predicted, joints=joints)

            settling = phase == "settle"
            path = P[-1:] if settling else P[max(k1 - window, 0):k1 + window + 1]
            def pre(predicted):
                if flight_guard is not None:
                    hit = flight_guard(rb.q(), predicted, k, settling)
                    if hit is not None:
                        return "dynamic_stop", hit
                if predicted_path is not None:
                    if hit := self._review_rollout(guard, k, predicted_path, velocity):
                        return "guard_stop", hit
                if guard is not None:
                    sweep = getattr(guard, "preview_fingers", None)
                    if sweep is not None:
                        if hit := sweep(rb.q(), predicted, grip, k, path=predicted_path):
                            return "guard_stop", hit
                    preview = getattr(guard, "preview", None)
                    if preview is not None:
                        hit = preview(np.r_[predicted, rb.q()[7:]], k)
                    elif getattr(guard, "index_aware", False) or not hasattr(cm, "command_trace"):
                        # A measurement-only detector must never consume a fictitious reading.
                        hit = None
                    else:
                        hit = guard.check(predicted)
                    if hit is not None:
                        return "guard_stop", hit
                    if preview is not None:
                        return checked(predicted, True)

            def post():
                measured.append(np.array(rb.q(), copy=True))
                err = path_distance(rb.eef_pose()[1], path)
                info["ratio_max"] = max(info["ratio_max"], err / tube[k1])
                info["err_max"] = max(info["err_max"], err)
                info["tracking_err"] = round(err, 4)
                if err > tube[k1]:
                    if detector is not None:
                        detector(rb, None if F0 is None else rb.wrench()[0], F0, rb.steps - first + 1)
                    return "tube_exit", {"tracking_err": err}
                if guard is not None:
                    hit = guard.check(rb.q(), k) if getattr(guard, "index_aware", False) else guard.check(rb.q())
                    if hit is not None:
                        return "guard_stop", hit
                if detector is not None:
                    F = None if F0 is None else rb.wrench()[0]
                    if detector(rb, F, F0, rb.steps - first + 1):
                        return "contact", {"force": [] if F is None else (F - F0).tolist()}
                if drop_check is not None:
                    try:
                        if drop_check(rb):
                            return "dropped", {}
                    except self.stage_failure as exc:
                        return exc.reason, exc.info
                return checked(measured[-1], False)

            predicted_path, velocity = self._trajectory_preview(cm, command)
            result = gate.commit_one(command, phase, q_pred=None if predicted_path is None else predicted_path[-1],
                                     pre=pre, post=post)
            if result.ok:
                return None
            info.update(step=k1, tube=round(float(tube[k1]), 4))
            info.update(result.detail)
            info["stop_q"] = measured[-1].tolist()
            if result.reason != "dropped" and not getattr(rb, "latched_terminal", False):
                brake = self._stop(cm, guard)
                info.update(brake)
                if brake["brake_state"] == "no_feasible_brake":
                    return finish("no_feasible_brake")
            return finish(result.reason)

        if last:
            dt = t[1] - t[0]
            rot = Rotation.from_matrix(timed.R)
            rel = (rot[1:] * rot[:-1].inv()).as_rotvec()
            Rm = Rotation.from_rotvec(.5 * rel) * rot[:-1]
            Pm = .5 * (P[1:] + P[:-1])
            V = np.c_[np.diff(P, axis=0), rel] / dt
            Qp = np.r_[Q[:1], Q, Q[-1:]]
            accel = np.diff(Qp, n=2, axis=0) / dt**2
            for k in range(last):
                qdd = .5 * (accel[k] + accel[k + 1])
                command = self._waypoint(gate, cm, grip, Q[k], Q[k + 1], dt, qdd, Rm[k].as_matrix(), Pm[k], V[k])
                failed = tick("trajectory", k, k+1, command)
                if failed is not None:
                    return failed
            failed = tick("trajectory", last, last, self._goal(gate, timed.R[-1], P[-1], Q[-1], grip))
            if failed is not None:
                return failed
        if settle:
            stable = 0
            # Check the measured result after the final allowed correction as well.
            for extra in range(max_extra + 1):
                e = np.linalg.norm(rb.eef_pose()[1] - P[-1])
                slow = np.abs(rb.joint_vel()[:7]).max() < .05
                stable = stable + 1 if e < settle_tol and slow else 0
                if (e < .004 and slow) or stable >= 3:
                    break
                if extra == max_extra:
                    info["settled"] = False
                    return finish("settle_timeout")
                failed = tick("settle", last, last, self._goal(gate, timed.R[-1], P[-1], Q[-1], grip))
                if failed is not None:
                    return failed
            info["settled"] = True
        return finish("done")

    @staticmethod
    def _joint_gaps(Q, limits):
        return np.minimum(Q - limits[:, 0], limits[:, 1] - Q)

    @staticmethod
    def _stop_reserve(q, v, limits):
        low = q - limits[:, 0] - np.minimum(v, 0.)**2 / (2 * BRAKE_ACCEL)
        high = limits[:, 1] - q - np.maximum(v, 0.)**2 / (2 * BRAKE_ACCEL)
        return np.minimum(low, high)

    def _review_rollout(self, guard, k, path, velocity):
        """Review all native substeps, even when one joint starts pinned.

        Each departure waiver requires the guard's exact position, measured
        drive and self-distance proof for that sample. Previewing intermediate
        samples never consumes a grace tick or changes measured pin state.
        """
        if not np.isfinite(path).all() or not np.isfinite(velocity).all():
            return {"group": "joint_limit", "reason": "invalid_rollout"}
        limits = self.rm.limits[:7]
        gap = self._joint_gaps(path, limits)
        reserve = self._stop_reserve(path[-1], velocity[-1], limits)
        floor = np.full(7, HARD_LIMIT_MARGIN)
        for i in np.flatnonzero((gap < HARD_LIMIT_MARGIN).any(axis=1)):
            blocked = gap[i] < HARD_LIMIT_MARGIN
            if getattr(guard, "pin", None) is not None:
                hit = guard.preview(np.r_[path[i], self.robot.q()[7:]], k)
                if hit is not None:
                    return hit
                approved = list(guard.f9_preview_waived)
                if i == len(path) - 1:
                    floor[approved] = guard.f9_floor[approved]
                blocked[approved] = False
            if blocked.any():
                return {"group": "joint_limit", "min_gap_rad": float(gap[i, blocked].min())}
        if (reserve < floor).any():
            return {"group": "joint_limit", "reason": "braking_distance"}

    def _stop(self, cm=None, guard=None):
        """Check deceleration, stopping distance and scene clearance before every brake tick."""
        rb = self.robot
        cm = cm if cm is not None else self._controller()
        gate = self._gate(cm)
        limits = self.rm.limits[:7]
        reference = guard.brake_reference(rb.q()) if hasattr(guard, "brake_reference") else None

        def scene_hit(q):
            if guard is None:
                return None
            return guard.check(q) if reference is None else guard.check(q, brake_reference=reference)

        def stopped(state):
            rb.brake_state = state
            if state == "no_feasible_brake":
                rb.latched_terminal = True
            report = {"brake_state": state, "latched_terminal": getattr(rb, "latched_terminal", False),
                      "brake_ticks": rb.steps - brake_start}
            if len(getattr(reference, "extra", ())):
                report["brake_added_spheres"] = len(reference.extra)
                if np.isfinite(reference.minimum_margin_m):
                    report["brake_min_trial_margin_m"] = reference.minimum_margin_m
            return report

        brake_start = rb.steps
        while True:
            q, v = rb.q(), rb.joint_vel()[:7]
            if getattr(rb, "latched_terminal", False) or self._joint_gaps(q[:7], limits).min() < HARD_LIMIT_MARGIN:
                return stopped("no_feasible_brake")
            speed = np.abs(v).max()
            if speed < .05 and self._stop_reserve(q[:7], v, limits).min() >= HARD_LIMIT_MARGIN:
                gate.mark_stopped()
                return stopped("stopped")
            for cmd, Q, V in self._brakes(gate, cm, q, v, limits):
                # Admit a transient loss of margin when inward speed is being arrested.
                # Explicitly test all 2 ms states and the remaining stopping distance.
                gaps = self._joint_gaps(Q, limits)
                if not np.isfinite(Q).all() or gaps.min() < HARD_LIMIT_MARGIN:
                    continue
                if self._stop_reserve(Q[-1], V[-1], limits).min() < HARD_LIMIT_MARGIN:
                    continue
                side = np.sign(q[:7] - limits.mean(axis=1))
                inward = np.maximum(V * side, 0.)
                if np.any(np.diff(inward[:, inward[0] >= .05], axis=0) > 1e-6):
                    continue
                if np.abs(V[-1]).max() >= speed - 1e-6:
                    continue
                if any(scene_hit(qp) is not None for qp in Q[1:]):
                    continue
                sweep = getattr(guard, "preview_fingers", None)
                if sweep is not None and sweep(q, Q[-1], getattr(cmd, "grip", None), path=Q,
                                               brake_reference=reference):
                    continue
                def postcheck():
                    measured = rb.q()
                    if self._joint_gaps(measured[:7], limits).min() < HARD_LIMIT_MARGIN:
                        return "joint_limit", {"group": "joint_limit"}
                    velocity = rb.joint_vel()[:7]
                    reserve = self._stop_reserve(measured[:7], velocity, limits).min()
                    if reserve < HARD_LIMIT_MARGIN:
                        return "brake_stopping_distance", {"remaining_margin_rad": float(reserve)}
                    hit = scene_hit(measured)
                    if hit is not None:
                        return "guard_stop", hit
                    if np.abs(velocity).max() >= speed - 1e-6:
                        return "brake_not_decelerating", {}

                rb.brake_state = "braking"
                done = gate.commit_one(cmd, "brake", q_pred=Q[-1], post=postcheck)
                if done.executed:
                    if not done.ok:
                        return stopped("no_feasible_brake")
                    break
            else:
                return stopped("no_feasible_brake")
