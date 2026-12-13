"""One transport boundary for absolute OSC and compensated joint targets.

Guard evaluation precedes this boundary. A driver may return the next observation
synchronously or block until its host acknowledges the last published action.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from time import perf_counter_ns
from typing import Callable
from enum import Enum

import numpy as np


@dataclass
class StepReceipt:
    step: int
    queue: int | None
    segment: str | None
    candidate: int | None
    phase: str
    command: tuple[float, ...]
    executed: bool | None = None
    acknowledged: bool = False
    interrupted: bool = False
    predicted: tuple[float, ...] | None = None
    post_status: str | None = None
    episode: str | int | None = None
    posture: tuple[float, ...] | None = None
    measured: tuple[float, ...] | None = None
    # A clock tick can use a guarded escape when the nominal hold is refused.
    # Keep the physical purpose independent of the executed command phase.
    clock_reason: str | None = None

    @property
    def confirmed(self):
        """The command ran and was observed. A measured stop can still change the scene."""
        return (self.executed is True and self.acknowledged and not self.interrupted
                and self.post_status not in (None, "pending", "interrupted", "unguarded"))


@dataclass
class StepLedger:
    """Per-episode issue and acknowledgement journal. At most one action in flight."""
    receipts: list[StepReceipt] = field(default_factory=list)
    pending: StepReceipt | None = None
    _owner: object = field(default=None, init=False, repr=False, compare=False)
    _latency_ns: list[tuple[int, int, int]] = field(default_factory=list, init=False, repr=False, compare=False)

    def gate_timing_ms(self):
        """Wall time for completed admissions. Never feeds the policy or its physical clock."""
        if not self._latency_ns:
            return {"samples": 0}
        pre, send, post = np.asarray(self._latency_ns, dtype=float).T / 1.e6
        def percentiles(values):
            middle, tail = np.percentile(values, (50, 95))
            return {"p50": round(float(middle), 4), "p95": round(float(tail), 4)}
        return dict(samples=len(pre), admission=percentiles(pre), transport=percentiles(send),
                    postcheck=percentiles(post), checks=percentiles(pre + post),
                    total=percentiles(pre + send + post))

    def bind(self, gate):
        """Give the session's single-step gate exclusive access to this transport."""
        if gate is None or gate.robot.step_ledger is not self:
            raise ValueError("gate and transport must share a ledger")
        if self._owner is not None and self._owner is not gate:
            raise RuntimeError("the transport already has a step owner")
        self._owner = gate

    def check_owner(self, robot):
        admission = getattr(robot, "_active_admission", None)
        if self._owner is not None and (admission is None or admission.get("gate") is not self._owner
                                       or self._owner.robot is not robot):
            raise RuntimeError("a live session requires step admission before transport")

    def issue(self, robot, command, phase: str, transport: Callable):
        self.check_owner(robot)
        if self.pending is not None:
            raise RuntimeError("previous action still lacks an execution acknowledgement")
        values = tuple(map(float, command))
        if not values or not all(map(math.isfinite, values)):
            raise ValueError("non-finite or empty actuator command")
        receipt = StepReceipt(robot.steps + 1, getattr(robot, "step_queue", None),
                              getattr(robot, "step_segment_id", None),
                              getattr(robot, "step_candidate_index", None), phase, values,
                              clock_reason=getattr(robot, "_clock_reason", None))
        admission = getattr(robot, "_active_admission", None)
        if admission is not None:
            if admission.get("receipt") is not None or admission["before"] != robot.steps:
                raise RuntimeError("actuator admission already consumed")
            if values != admission["wire"]:
                raise RuntimeError("actuator command differs from the checked command")
            if phase != admission["phase"]:
                raise RuntimeError("actuator phase differs from the checked phase")
            receipt.predicted = tuple(map(float, admission["q_pred"]))
            receipt.posture = admission["posture"]
            receipt.post_status = "pending"
            admission["receipt"] = receipt
        receipt.episode = getattr(robot, "episode_id", None)
        self.pending = receipt
        self.receipts.append(receipt)
        try:
            response = transport()
        except BaseException:
            # The host can terminate between its physical step and the next policy turn.
            # Do not retry the command or infer a measurement from it.
            receipt.interrupted = True
            receipt.post_status = "interrupted"
            raise
        receipt.executed = receipt.acknowledged = True
        robot.steps = receipt.step
        self.pending = None
        return response

    def reconcile_terminal(self, physical_steps: int) -> None:
        """Called by the host after joining the worker. No synthetic observation."""
        if self.pending is None:
            return
        if physical_steps not in (self.pending.step - 1, self.pending.step):
            raise RuntimeError("host step count does not match the outstanding command")
        self.pending.executed = physical_steps == self.pending.step
        self.pending = None

    def save(self, path):
        """Save only policy-issued commands, after terminal reconciliation by the step owner."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as stream:
            for row in self.receipts:
                stream.write(json.dumps(asdict(row), allow_nan=False) + "\n")

    def summary(self, *, terminal=None):
        rows = self.receipts if terminal is None else [
            r for r in self.receipts if (r.phase == "terminal_settle") == terminal]
        return dict(issued=len(rows),
                    executed=sum(r.executed is True for r in rows),
                    acknowledged=sum(r.acknowledged for r in rows),
                    unresolved=sum(r.executed is None for r in rows))

    def checked_terminal_steps(self):
        """Completed endpoint checks survive an asynchronous stop mid-settle."""
        return sum(r.phase == "terminal_settle" and r.acknowledged and r.executed is True
                   and r.post_status == "ok" for r in self.receipts)


def acknowledged_steps(robot, start_step):
    """Return the complete measured suffix for this segment, or no evidence."""
    ledger = getattr(robot, "step_ledger", None)
    count = robot.steps - start_step
    if count <= 0 or ledger is None or ledger.pending is not None or len(ledger.receipts) < count:
        return ()
    rows = ledger.receipts[-count:]
    identity = (getattr(robot, "episode_id", None), getattr(robot, "step_queue", None),
                getattr(robot, "step_segment_id", None))
    if any(r.step != i or (r.episode, r.queue, r.segment) != identity or not r.confirmed
           for i, r in enumerate(rows, start_step + 1)):
        return ()
    return rows


def issue_step(robot, action, transport, phase=None):
    journal = getattr(robot, "step_ledger", None)
    if journal is None:
        robot.step_ledger = journal = StepLedger()
    return journal.issue(robot, action, phase or getattr(robot, "step_phase", None) or "hold", transport)


class StepPolicy(str, Enum):
    trajectory = "trajectory"
    settle = "settle"
    brake = "brake"
    contact = "contact"
    gripper = "gripper"
    retreat = "retreat"
    clock_wait = "clock_wait"
    safe_wait = "safe_wait"
    escape = "escape"
    terminal_settle = "terminal_settle"
    review_hold = "review_hold"


@dataclass(frozen=True)
class TickResult:
    executed: bool
    ok: bool
    reason: str
    detail: dict


HARD_LIMIT_MARGIN = .001


@dataclass(frozen=True)
class ArmReview:
    """Evidence from this tick's successful F9/F7 check. No waiver crosses samples."""
    robot: object = field(repr=False)
    step: int
    phase: str
    predicted: bool
    q: tuple[float, ...]
    joints: tuple[int, ...] = ()
    active_self: bool = False

    @classmethod
    def checked(cls, robot, phase, q, *, predicted, joints=(), active_self=False):
        return cls(robot, robot.steps, phase, predicted, tuple(q), tuple(joints), active_self)

    def matches(self, robot, phase, q, predicted):
        servo = phase in ("contact", "gripper", "retreat", "escape")
        return (self.robot is robot and self.step == robot.steps and self.phase == phase
                and self.predicted == predicted and self.q == tuple(q)
                and (servo or (phase in ("trajectory", "settle") and not self.active_self))
                and all(isinstance(j, (int, np.integer)) and 0 <= j < 7 for j in self.joints))


def self_clearance_issue(guard, calibration, full_q, *, active_self=False):
    """Compare a native body-pair metric to its calibrated passive or F7 floor."""
    distance = float(guard.distance(full_q, cap=.02).d)
    # An active F7 recovery has already checked approach, fine clearance
    # and residual motion. It cannot relax a signed penetration threshold.
    floor = min(calibration.band_m, calibration.floor_m) if active_self else calibration.band_m
    if not np.isfinite(distance) or distance < floor:
        return "robot_self_collision", {"distance_m": distance if np.isfinite(distance) else None,
                                         "floor_m": floor}


class StepCommitGate:
    """One policy admission and postcheck for every controlled physical tick.

    A native drive supplies compile, predict and transport. A preview may be
    reused only for the same normalized command and state. The transport
    verifies its wire values against the approved tuple before env.step.
    """
    def __init__(self, robot):
        self.robot = robot
        self.cm = self.motion = None
        self.budget = None
        self._stopped_pose = None
        self._next_wait = None
        self.wait_baseline = None

    def _state(self):
        return np.array(self.robot.q(), copy=True) if hasattr(self.robot, "q") else None

    def _compile(self, cmd):
        return cmd

    def restore_posture(self, posture):
        """Restore the null-space reference without issuing a physical step."""
        self.robot.posture = posture

    def _preview(self, cmd, q_pred):
        return self._predict(cmd) if q_pred is None else q_pred

    def _arm_check(self, phase, state, *, predicted, review=None):
        q = np.asarray(state, float)
        if q.ndim != 1 or len(q) < 7 or not np.isfinite(q).all():
            return "invalid_joint_prediction" if predicted else "invalid_joint_measurement", {}
        if review is not None and not review.matches(self.robot, phase, q, predicted):
            return "stale_step_prediction", {"phase": phase, "predicted": predicted}
        model = getattr(self.robot, "model", None)
        if model is None and self.motion is not None:
            model = self.motion.h.rm
        if model is not None:
            lo, hi = model.limits[:7].T
            gap = np.minimum(q[:7] - lo, hi - q[:7])
            blocked = gap < HARD_LIMIT_MARGIN
            if review is not None and review.joints:
                drive = getattr(self.motion, "_contact_drive", None)
                if drive is not None and drive().measured_joint_offset(self.robot) is not None:
                    blocked[list(review.joints)] = False
            if blocked.any():
                j = int(np.argmin(np.where(blocked, gap, np.inf)))
                return "joint_limit", {"joint": j + 1, "margin_rad": float(gap[j])}
        get_guard = getattr(self.motion, "_contact_guard", None)
        guard = get_guard() if get_guard is not None else getattr(self.motion, "self_guard", None)
        if guard is None:
            return
        full = np.r_[q, self.robot.q()[7:]] if predicted else q
        calibration = getattr(self.motion, "self_calibration", None)
        if calibration is not None and callable(getattr(guard, "distance", None)):
            hit = self_clearance_issue(guard, calibration, full, active_self=review is not None and review.active_self)
            if hit is not None:
                return hit[0], dict(hit[1], phase=phase, predicted=predicted)
        elif why := self.motion._self_collision(full):
            return why, {"phase": phase, "predicted": predicted}

    def _wait_checks(self, predicted):
        if self.motion is not None and hasattr(self.motion, "wait_checks"):
            return self.motion.wait_checks(predicted)
        return None, None

    def _result(self, executed, issue=None):
        result = TickResult(executed, False, *issue) if issue else TickResult(executed, True, "ok", {})
        self.last_result = result
        if not result.ok:
            self.robot.last_step_refusal = dict(step=self.robot.steps, executed=executed,
                                                reason=result.reason, detail=result.detail)
        return result

    def commit_one(self, cmd, phase, *, q_pred=None, pre=None, post=None, wait_session=None, on_ack=None):
        entered = perf_counter_ns()
        rb = self.robot
        phase = StepPolicy(phase).value
        ledger = getattr(rb, "step_ledger", None)
        if getattr(ledger, "pending", None) is not None:
            raise RuntimeError("previous action still lacks an execution acknowledgement")
        owner = getattr(ledger, "_owner", None)
        if owner is not None and owner is not self:
            raise RuntimeError("only the session's step owner can issue a command")
        if getattr(rb, "latched_terminal", False):
            return self._result(False, (rb.brake_state, {"latched_terminal": True}))
        # Braking and required terminal observations remain guarded even
        # after the policy runs out of time. No new policy motion may start.
        budget = self.budget if phase not in ("brake", "terminal_settle") else None
        if budget is not None and budget.wall_left_s == 0.:
            return self._result(False, ("timeout", {}))
        maximum = getattr(rb, "max_steps", None)
        reserved = 0 if phase == "terminal_settle" else getattr(rb, "terminal_observation_steps", 0)
        if maximum is not None and rb.steps >= maximum - reserved:
            return self._result(False, ("step_budget", {}))
        if getattr(rb, "_active_admission", None) is not None or getattr(rb, "_step_ticket", None) is not None:
            raise RuntimeError("another step is already admitted")
        before = rb.steps
        state = self._state()
        if state is None or state.ndim != 1 or len(state) < 7 or not np.isfinite(state).all():
            return self._result(False, ("invalid_joint_measurement", {}))
        velocity = (np.array(rb.joint_vel(), copy=True)
                    if hasattr(rb, "joint_vel") else None)
        cmd = self._compile(cmd)
        # OSC's null-space target travels outside its pose vector but is still
        # part of the admitted action. Retain the exact native posture as evidence.
        posture = tuple(map(float, cmd.posture)) if hasattr(cmd, "posture") else None
        if posture is not None and (len(posture) != 7 or not all(map(math.isfinite, posture))):
            return self._result(False, ("invalid_actuator_command", {}))
        wire = tuple(map(float, self._wire(cmd)))
        if not wire or not all(map(math.isfinite, wire)):
            return self._result(False, ("invalid_actuator_command", {}))
        predicted = np.asarray(self._preview(cmd, q_pred), float)
        if predicted.ndim != 1 or len(predicted) < 7 or not np.isfinite(predicted).all():
            return self._result(False, ("invalid_joint_prediction", {}))
        predicted = predicted[:7].copy()
        checked_prediction = predicted.copy()
        holding = phase in ("safe_wait", "clock_wait", "terminal_settle", "review_hold") or wait_session is not None
        if self._next_wait != (phase, wait_session, before):
            self.wait_baseline = None
        measured_checks = None
        issue = pre(predicted) if pre is not None else None
        if issue is None or isinstance(issue, ArmReview):
            issue = self._arm_check(phase, predicted, predicted=True, review=issue)
        dynamic = getattr(rb, "step_pre", None)
        if issue is None and dynamic is not None:
            issue = dynamic(phase, cmd, predicted)
        if issue is None and holding:
            issue, measured_checks = self._wait_checks(predicted)
        if issue is not None:
            return self._result(False, issue)
        # Perception and continuous sweep checks may consume the last
        # milliseconds. Recheck immediately before admitting the command.
        if budget is not None and budget.wall_left_s == 0.:
            return self._result(False, ("timeout", {}))
        if (rb.steps != before or wire != tuple(map(float, self._wire(cmd)))
                or (posture is not None and posture != tuple(map(float, cmd.posture)))
                or not np.array_equal(predicted, checked_prediction)
                or (velocity is not None and not np.array_equal(velocity, rb.joint_vel()))
                or not np.array_equal(state, rb.q())):
            return self._result(False, ("stale_step_prediction", {}))
        ticket = {"gate": self, "cmd": cmd, "phase": phase, "q_pred": predicted, "wire": wire,
                  "before": before, "posture": posture}
        rb._active_admission = rb._step_ticket = ticket
        sending = perf_counter_ns()
        returned = None
        try:
            self._send(cmd, phase)
            returned = perf_counter_ns()
            if owner is not None and (ticket.get("receipt") is None or rb.step_ledger is not ledger):
                raise RuntimeError("admitted command missing its transport receipt")
            if rb.steps != before + 1:
                raise RuntimeError("an admitted command must advance exactly one step")
            measured = self._state()
            valid = measured is not None and measured.shape == state.shape and np.isfinite(measured).all()
            if ticket.get("receipt") is not None and valid:
                ticket["receipt"].measured = tuple(map(float, measured))
            # Executed actions are observations even when their measured guard fails.
            # Update payload occupancy before updating the material tracker.
            if on_ack is not None:
                on_ack()
            elif phase == "gripper" and cmd.grip < 0:
                opening = getattr(self.motion, "_on_committed_open", None)
                if opening is not None:
                    opening()
            if not valid:
                # Account for the acknowledged command, but never hand an invalid
                # sample to geometry or serialize it as an encoder measurement.
                result = self._result(True, ("invalid_joint_measurement", {}))
                self._record(ticket, result.reason, result.detail)
                return result
            observer = getattr(rb, "after_step", None)
            if observer is not None:
                observer()
            self._next_wait = (phase, wait_session, rb.steps) if holding else None
            issue = post() if post is not None else None
            if issue is None or isinstance(issue, ArmReview):
                issue = self._arm_check(phase, measured, predicted=False, review=issue)
            if issue is None and measured_checks is not None:
                issue = measured_checks()
            dynamic = getattr(rb, "step_post", None)
            if issue is None and dynamic is not None:
                issue = dynamic(phase, cmd)
            result = self._result(True, issue)
            self._record(ticket, result.reason, result.detail)
            return result
        except BaseException as exc:
            self._record(ticket, getattr(exc, "reason", None) or str(exc) or type(exc).__name__,
                         getattr(exc, "info", {}))
            raise
        finally:
            rb._active_admission = rb._step_ticket = None
            receipt = ticket.get("receipt")
            # issue_step can create the journal on a standalone driver's first command.
            journal = getattr(rb, "step_ledger", None)
            if (returned is not None and isinstance(journal, StepLedger)
                    and isinstance(receipt, StepReceipt) and receipt.confirmed):
                journal._latency_ns.append((sending - entered, returned - sending, perf_counter_ns() - returned))

    @staticmethod
    def _record(ticket, reason, detail):
        row = ticket.get("row")
        if row is not None:
            row.update(post_status=reason, post_detail=detail)
        receipt = ticket.get("receipt")
        if receipt is not None and not receipt.interrupted:
            receipt.post_status = reason


def hold_ticks(gate, count, phase="terminal_settle"):
    """Only count steps with a successful measured postcheck."""
    for passed in range(count):
        tick = gate.hold_one(phase)
        if not tick.ok:
            return passed, tick
    return count, None
