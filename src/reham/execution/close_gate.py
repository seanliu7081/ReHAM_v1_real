"""Check lateral closure and certify non-linear fingertip advance using the calibrated sweep."""
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CloseGateParams:
    """Parameters for `close_gate` (anti-premature close back-off and lift probe)."""
    dg_move_m: float = 0.0015
    n_detect: int = 6
    n_relief: int = 10
    clearance_m: float = 0.002
    lag_steps: int = 3
    retreat_lead_m: float = 0.005
    probe_rise_m: float = 0.002
    probe_drop_m: float = 0.0015
    rise_cap_m: float = 0.020


GAP_WINDOW = 5  # ReHAMMotion.gaps: the 5-gap window of v8's stable_gap test ...
GAP_FLAT_M = 0.0008  # ... flat within 0.8 mm (v8 set_gripper exit); reused here as "the fingers have stopped"
EMPTY_GAP_M = 0.002  # v8's empty-hand bound: a close at or below it sets no gap_floor (ReHAMMotion._contact, _gap_event)


def gate_scope(previous_command: str, gap: float, tip, failed_gap=None, params=None):
    """Why a set_gripper(close) is gated, or None for v8's close->close path (plan §2.0 rule scope).

    "open_command": v8's command test (previous command "open"). Two physical cases keep the command "close" while the
    gripper is still open, and a re-close there would take v8's close->close path and could return stable_gap with
    unmoved fingers (round-2 loophole): "open_fingers" = the fingers are within dg_move of fully open;
    "after_f0_fail" = the previous gated close failed, or ended unresolved after a retreat (a guard cut it before the
    gate allowed the exit or failed it; Rev 6.3.1, ReHAMMotion._contact), and the fingers have not closed dg_move since."""
    p = CloseGateParams() if params is None else params
    if previous_command == "open":
        return "open_command"
    if gap >= tip.open_gap - p.dg_move_m:
        return "open_fingers"
    if failed_gap is not None and gap >= failed_gap - p.dg_move_m:
        return "after_f0_fail"
    return None


class CloseMotionGate:
    """Pin detection, fingertip-tracking retreat, exit probe, stable_gap eligibility and failure for one gated close.

    update(n, gap, p) once per control step (n = steps already taken, gap = finger gap in m, p = grip-site position)
    returns the step's events, a tuple of: "backoff" (retreat starts), "relieved" (first dg_move drop after a retreat
    started), "probe" (probe mode starts), "withdrawn" (Rev 6.5: a confirmation withdrawn before the exit), "fail".
    exit_blocked(n, gap, p) is asked whenever v8 would return stable_gap; it may start the retreat ("backoff"). While
    retreating, target() is the hold position; the hold orientation stays the entry orientation."""

    def __init__(self, entry_gap, entry_p, approach, tip, params=None, scope=None):
        self.p = CloseGateParams() if params is None else params
        self.tip = tip
        self.scope = scope  # gate_scope() of this close (logged with every event)
        self.entry_gap = float(entry_gap)
        self.entry_p = np.array(entry_p, dtype=float)
        a = np.asarray(approach, dtype=float)
        self.approach = a / np.linalg.norm(a)
        self.adv0 = self.tip.advance(self.entry_gap)
        self.moved = False  # the gap has dropped dg_move below entry_gap at some step (plan rule 5)
        self.retreat_at = None  # n at which the retreat started
        self.cause = None  # "unmoved" | "tips_at_entry_height"
        self.h_sup = None  # fingertip height (m, relative to entry) of the support the retreat starts from
        self.r_model = None  # model retreat target (m): tips a clearance above the support at the gap ahead
        self.rise = 0.0  # current hold-target retreat along -approach from entry_p (m)
        self.h_tip = 0.0  # fingertip height at the latest reading (logged; no longer an exit test)
        self.failed = False
        self.fail_cause = None  # "unmoved" | "pinned" | "no_rise"
        self.probe_at = None  # n at which probe mode started
        self.confirmed = False  # an object stop is confirmed (target frozen, exit allowed)
        # latest probe window [k, i] (the confirming one once confirmed; Rev 6.5): its measured rise up to its lag point
        # i - lag_steps, r[i - lag_steps] - r[k] (the rise it qualifies on), its whole measured rise r[i] - r[k], its
        # cumulative gap drop g[k] - min(g[k..i]) and its span (n at k, n at i)
        self.probe_rise = None
        self.probe_rise_full = None
        self.probe_drop = None
        self.probe_window = None
        self.withdrawals = 0  # confirmations withdrawn before the exit (Rev 6.5 (c): gap change of either sign)
        self.withdrawn_dir = None  # latest withdrawal: "close" (the gap fell) | "open" (the gap rose)
        self.withdrawn_gap = None  # confirmed gap (m) of the latest withdrawn confirmation
        self.exit_kind = None  # why the exit is allowed now: "object_stop" | "empty" | None
        self._checked = False  # the n_detect test runs once
        self._gaps = deque(maxlen=GAP_WINDOW)
        self._prev_gap = self.entry_gap
        # step n, measured rise and gap, one sample per step from the retreat start on
        self._n, self._r, self._g = [], [], []
        self._rise_i = None  # sample index from which the probe has been rising (probe start, last withdrawal)
        self._g_confirm = None  # gap at the confirmation
        self._freeze = None  # frozen target rise (m): confirmed object stop, or an empty close in probe mode
        self._clamped = 0  # consecutive probe steps with the target clamped at rise_cap

    # ---------------------------------------------------------------- geometry
    def measured_rise(self, p) -> float:
        """Hand rise along -approach since the close started (m), from the arm encoders."""
        return float((np.asarray(p, dtype=float) - self.entry_p) @ -self.approach)

    def tip_height(self, gap, p) -> float:
        """Fingertip height above its entry height along -approach (m): hand rise minus the tip advance since entry."""
        return self.measured_rise(p) - (self.tip.advance(gap) - self.adv0)

    def at_entry_height(self, h) -> bool:
        """Tips not past their entry height by more than half the clearance: they may rest on the surface they
        started on (free fingers stop with the tips past it by the advance, >= 1.8 mm for anything under 80 mm)."""
        return h >= -0.5 * self.p.clearance_m

    @property
    def retreating(self) -> bool:
        return self.retreat_at is not None

    @property
    def probing(self) -> bool:
        return self.probe_at is not None

    def target(self) -> np.ndarray:
        return self.entry_p - self.rise * self.approach

    # ---------------------------------------------------------------- per step
    def update(self, n, gap, p):
        gap = float(gap)
        r = self.measured_rise(p)
        self.h_tip = r - (self.tip.advance(gap) - self.adv0)
        self._gaps.append(gap)
        events = []
        if not self.moved and self.entry_gap - gap >= self.p.dg_move_m:
            self.moved = True
            if self.retreating:
                events.append("relieved")
        if self.failed:
            return ()
        if not self.retreating:
            if not self._checked and n >= self.p.n_detect:
                self._checked = True
                if not self.moved or self.at_entry_height(self.h_tip):
                    self._start(n, gap, r, self.h_tip, "unmoved" if not self.moved else "tips_at_entry_height")
                    events.append("backoff")
        else:
            self._sample(n, gap, r)
            self._step(n, gap, r, events)
        self._prev_gap = gap
        return tuple(events)

    def exit_blocked(self, n, gap, p):
        """v8 would return stable_gap now. Returns (blocked, event): after a retreat started, blocked until the probe has
        confirmed an object stop or the fingers are closed empty; a close that never started a retreat starts one here
        if its tips are at their entry height."""
        if not self.retreating:
            h = self.tip_height(gap, p)
            if self.at_entry_height(h):
                self._start(n, float(gap), self.measured_rise(p), h, "tips_at_entry_height")
                return True, "backoff"
            return False, None
        return self.exit_kind is None, None

    # ---------------------------------------------------------------- internals
    def _start(self, n, gap, r, h, cause):
        self.retreat_at, self.cause, self.h_sup = n, cause, h
        self._sample(n, gap, r)
        self._retarget(gap)
        self.rise = min(self.p.rise_cap_m, self.r_model)

    def _sample(self, n, gap, r):
        self._n.append(n)
        self._r.append(r)
        self._g.append(gap)

    def _step(self, n, gap, r, events):
        """One retreat step: model target, probe start, object-stop confirmation (or withdrawal), empty exit, the target
        and the fails."""
        i = len(self._r) - 1
        self._retarget(gap)
        empty = gap <= EMPTY_GAP_M
        stopped = len(self._gaps) == GAP_WINDOW and np.ptp(self._gaps) <= GAP_FLAT_M
        if not self.probing and self.moved and stopped and not empty:
            self.probe_at, self._rise_i = n, i
            events.append("probe")
        if self.confirmed:
            closed = gap <= self._g_confirm - self.p.probe_drop_m
            opened = gap >= self._g_confirm + self.p.probe_drop_m
            if closed or opened:
                # Rev 6.5 (c) withdrawn: the gap moved probe_drop from its confirmed value (closing, as in Rev 6.3, or
                # opening) before the exit; the probe resumes rising here and its windows start at or after this step
                self.withdrawals, self.withdrawn_gap = self.withdrawals + 1, self._g_confirm
                self.withdrawn_dir = "close" if closed else "open"
                self.confirmed, self._g_confirm, self._freeze, self._rise_i = False, None, None, i
                events.append("withdrawn")
        if self.probing and not self.confirmed and not empty:
            self._window(i, gap, r)
        if empty and self.probing and self._freeze is None:
            self._freeze = r  # closed empty while probing: stop rising (pre-probe the target stays r_model)
        self.exit_kind = "empty" if empty else ("object_stop" if self.confirmed else None)
        # hold target
        cap = self.p.rise_cap_m
        if self._freeze is not None:
            self.rise, clamped = self._freeze, False
        elif self.probing:
            want = max(self.r_model, r + self.p.retreat_lead_m)
            self.rise, clamped = min(cap, want), want > cap
        else:
            self.rise, clamped = min(cap, self.r_model), False
        # fails
        if not self.moved and n - self.retreat_at >= self.p.n_relief:
            self._fail("unmoved", events)
        elif self.probing and self.exit_kind is None:
            self._clamped = self._clamped + 1 if clamped else 0
            k = i - self.p.n_relief
            if self._clamped >= self.p.n_relief:
                self._fail("pinned", events)
            elif k >= self._rise_i and self._r[i] - self._r[k] < self.p.probe_rise_m:
                self._fail("no_rise", events)
        else:
            self._clamped = 0

    def _window(self, i, gap, r):
        """Rev 6.5 (a), (b): the shortest window [k, i] of the probe's current rise (k >= the probe's (re)start) that had
        risen probe_rise by its lag point j = i - lag_steps (r[j] - r[k] >= probe_rise, k <= j); confirm if its
        cumulative gap drop g[k] - min(g[k..i]) is < probe_drop. Without such a window yet, report the window from the
        probe's (re)start (its rise up to the lag point is then < probe_rise)."""
        rs, gs = self._r, self._g
        j = i - self.p.lag_steps
        k = next((m for m in range(j, self._rise_i - 1, -1) if rs[j] - rs[m] >= self.p.probe_rise_m), None)
        start = self._rise_i if k is None else k
        self.probe_rise, self.probe_rise_full = rs[max(j, start)] - rs[start], r - rs[start]
        self.probe_drop = gs[start] - min(gs[start:i + 1])
        self.probe_window = (self._n[start], self._n[i])
        if k is not None and self.probe_drop < self.p.probe_drop_m:
            self.confirmed, self._g_confirm, self._freeze, self._clamped = True, gap, r, 0

    def _retarget(self, gap):
        """Tips h_sup + clearance above their entry height at the gap predicted lag_steps ahead (the arm's PD lag)."""
        rate = min(0.0, gap - self._prev_gap)
        g_ahead = max(self.tip.closed_gap, gap + self.p.lag_steps * rate)
        sweep = self.tip.gripper_sweep(self.entry_gap, g_ahead)
        self.r_model = self.h_sup + self.p.clearance_m + sweep.max_advance_m

    def _fail(self, cause, events):
        self.failed, self.fail_cause = True, cause
        events.append("fail")

    def describe(self) -> dict:
        return {"scope": self.scope, "cause": self.cause, "retreat_at": self.retreat_at, "h_sup_mm": _mm(self.h_sup),
                "h_tip_mm": _mm(self.h_tip), "rise_target_mm": _mm(self.rise), "moved": self.moved,
                "probe_at": self.probe_at, "probe_rise_mm": _mm(self.probe_rise), "probe_drop_mm": _mm(self.probe_drop),
                "confirmed": self.confirmed, "exit_kind": self.exit_kind, "fail_cause": self.fail_cause,
                # Rev 6.5
                "probe_window_n": None if self.probe_window is None else list(self.probe_window),
                "probe_rise_full_mm": _mm(self.probe_rise_full), "confirm_gap_mm": _mm(self._g_confirm),
                "withdrawals": self.withdrawals, "withdrawn_dir": self.withdrawn_dir,
                "withdrawn_gap_mm": _mm(self.withdrawn_gap)}


def _mm(x):
    return None if x is None else round(1e3 * float(x), 2)
