"""Move a compliant setpoint, measure lost progress and bound force by native stiffness."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ApproachParams:
    tau_lead_s: float = 0.20
    v_free: float = 0.08
    a_dec: float = 0.25
    L_cap_m: float = 0.006
    L_floor_m: float = 0.005
    F_impact_N: float = 40.0
    touch_ratio: float = 0.5
    touch_min_pred_m: float = 0.0005
    chord_gate_m: float = 0.010
    constrained_steps: int = 2
    L_contact_cap_m: float = 0.005
    F_steady_N: float = 22.0
    lateral_cap_m: float = 0.004


LED_TOL = 1e-6  # relative rounding allowance for "the command is the full leash" (not a tuned threshold)


def _unit(v, fallback):
    n = float(np.linalg.norm(v))
    return np.asarray(v, float) / n if n > 1e-12 else np.asarray(fallback, float)


def leash_lengths(stiffness, P=None) -> tuple[float, float]:
    """(L_free, L_contact) in metres for the motion direction u."""
    P = ApproachParams() if P is None else P
    k = max(float(stiffness), 1.e-9)
    L_free = min(P.L_cap_m, max(P.L_floor_m, P.F_impact_N / k))
    return L_free, min(P.L_contact_cap_m, P.F_steady_N / k)


def free_setpoint_step(p_set, v_set, goal, p, L_free, dt, P=None):
    """One free-phase step. Returns (p_set, v_set, lead): the advanced setpoint (kept within L_free of p), its velocity,
    and the command lead |p_set + tau_lead * v_set - p| clipped to L_free."""
    P = ApproachParams() if P is None else P
    rem = np.asarray(goal, float) - p_set
    d_rem = float(np.linalg.norm(rem))
    if d_rem > 1e-12:
        advance = min(min(P.v_free, np.sqrt(2.0 * P.a_dec * d_rem)) * dt, d_rem)
        new = p_set + (advance / d_rem) * rem
        v_set = (new - p_set) / dt
    else:
        new, v_set = p_set.copy(), np.zeros(3)
    lead = min(float(np.linalg.norm(new + P.tau_lead_s * v_set - p)), L_free)
    offset = new - p
    distance = float(np.linalg.norm(offset))
    if distance > L_free:
        new = p + offset * (L_free / distance)
    return new, v_set, lead


def progress_touch(pred_sum, along_sum, P=None):
    """Touch decision once the accumulated predicted progress reaches touch_min_pred_m: None (not yet decided) or
    measured <= touch_ratio * predicted."""
    P = ApproachParams() if P is None else P
    if pred_sum < P.touch_min_pred_m:
        return None
    return along_sum <= P.touch_ratio * pred_sum


class ContactApproach:
    """State for a moving contact segment on either drive.

    Each tick compares measured and predicted travel, bounds the commanded lead
    by native stiffness and keeps the final command for the following tick.
    The force band is diagnostic. Unimpeded motion can produce a force change
    from gravity and controller acceleration alone.
    """

    def __init__(self, cm, entry_p, chord_len, params, stiffness, observer=None):
        self.cm, self.rm = cm, cm.rm
        self.P, self.stiffness = params, stiffness
        self.chord_len = float(chord_len)
        self.short = self.chord_len < self.P.chord_gate_m
        self.p_set = np.array(entry_p, float)
        self.v_set = np.zeros(3)
        self.bias = observer
        self.touch, self.touch_steps = False, 0
        self.pred = self.along = 0.0  # last step: predicted and measured progress along its command direction (m)
        self.ratio = None  # measured / predicted progress of the last decision
        self._pred_sum = self._along_sum = 0.0
        self.f_corr = 0.0
        self._q0 = self._q_pred = self._qd0 = None
        self._c = self._c_step = None  # unit position command of the current / the last executed step
        self._leash = None  # the leash this step's command was clipped to (free_lead / contact_leash)
        self._led = self._led_step = False  # current / last executed step commanded the full leash
        self._J = None
        self._row = None
        self.trace = []  # one tuple per step, see _ROW

    _ROW = ("mode", "touch", "constrained", "lead_m", "L_free_m", "L_contact_m", "pred_m", "along_m", "ratio",
            "f_corr_N", "f_bias_N", "led", "band")

    def sense(self, q_full, qd_full, J, df) -> int:
        q_full = np.asarray(q_full, float)
        self.q = q_full
        self._J = self.rm.jacobian(q_full[None])[0] if J is None else np.asarray(J, float)
        self._qd0 = np.asarray(qd_full, float)[:7].copy()
        self.pred = self.along = 0.0
        decided = None
        if self._q_pred is not None and self._c_step is not None:
            tail = q_full[7:]
            _, p = self.rm.site_pose(np.stack([np.r_[self._q0, tail], np.r_[self._q_pred, tail], q_full]))
            self.pred = float((p[1] - p[0]) @ self._c_step)
            self.along = float((p[2] - p[0]) @ self._c_step)
        if self._led_step and self._q_pred is not None and self._c_step is not None:
            self._pred_sum += self.pred
            self._along_sum += self.along
            hit = progress_touch(self._pred_sum, self._along_sum, self.P)
            if hit is not None:
                decided = self._along_sum / self._pred_sum
                self.ratio = decided
                self.touch = bool(hit) and not self.short
                self._pred_sum = self._along_sum = 0.0
        f_bias = self.bias.force(self._J) if self.bias is not None else np.zeros(3)
        self.f_corr = float(np.linalg.norm(np.asarray(df, float) - f_bias))
        self.touch_steps = self.touch_steps + 1 if self.touch else 0
        self._row = dict(touch=self.touch, constrained=self.touch_steps >= self.P.constrained_steps,
                         pred_m=self.pred, along_m=self.along, ratio=decided, f_corr_N=self.f_corr,
                         f_bias_N=float(np.linalg.norm(f_bias)))
        self._leash = None
        return self.touch_steps

    def free_lead(self, p, goal, dp, ep, direction) -> float:
        u = _unit(dp, direction)
        L_free, L_contact = leash_lengths(self.stiffness(self.q, self._J, u), self.P)
        if self.short:
            lead, mode = min(L_free, L_contact), "short"
        else:
            self.p_set, self.v_set, lead = free_setpoint_step(self.p_set, self.v_set, goal, p, L_free, self.cm.dt, self.P)
            mode = "free"
        self._leash = lead if self.short else L_free
        if self._row is not None:   # v9 F9 (PLAN 1.5 L2): no row on a step whose sensing is frozen (pin armed)
            self._row.update(mode=mode, L_free_m=L_free, L_contact_m=L_contact)
        return lead

    def contact_leash(self, lead, direction) -> float:
        L_free, L_contact = leash_lengths(self.stiffness(self.q, self._J, _unit(lead, direction)), self.P)
        self._leash = L_contact
        if self._row is not None:   # v9 F9 (PLAN 1.5 L2): as free_lead
            self._row.update(mode="contact", L_free_m=L_free, L_contact_m=L_contact)
        return L_contact

    def band(self, on) -> None:
        """Record the force-band observation independently of progress loss."""
        if self._row is not None:
            self._row["band"] = bool(on)

    def commanded(self, p, command_p, contact) -> None:
        """Record the final position command (its direction is the next progress test's; the step is led when the
        command is the full leash, LED_TOL for rounding). During touch the free setpoint follows it (the reference
        law)."""
        n = float(np.linalg.norm(command_p))
        self._c = np.asarray(command_p, float) / n if n > 1e-9 else None
        self._led = self._leash is not None and n >= self._leash * (1.0 - LED_TOL)
        if contact:
            self.p_set = np.asarray(p, float) + np.asarray(command_p, float)
            self.v_set = np.zeros(3)
        if self._row is not None:
            self._row.update(lead_m=n, led=self._led)

    def after_step(self, q0, q_pred, q_act=None, tau_load=None) -> None:
        """Right after rb.step(): keep the step's start, command direction and one-step prediction for the progress
        test, and fold the step into the observer-bias model. Without the applied target (fake robots) the bias model
        stays at zero."""
        self._q0 = np.asarray(q0, float)[:7].copy()
        self._q_pred = np.asarray(q_pred, float)[:7].copy()
        self._c_step, self._c = self._c, None
        self._led_step, self._led = self._led, False
        if q_act is not None and self.bias is not None:
            self.bias.push(q0, self._qd0, q_act, tau_load)
        if self._row is not None:
            self.trace.append(tuple(self._row.get(k) for k in self._ROW))
            self._row = None

    def summary(self) -> dict:
        """Per-segment diagnostics for events.jsonl (never sent to the agent)."""
        rows = [dict(zip(self._ROW, r)) for r in self.trace]
        modes = [r["mode"] for r in rows]
        touches = [bool(r["touch"]) for r in rows]
        first = next((i for i, t in enumerate(touches) if t), None)
        free = [r for r in rows if r["mode"] == "free"]

        def med(key, sel):
            vals = [r[key] for r in sel if r[key] is not None]
            return round(float(np.median(vals)), 5) if vals else None

        free_ratios = [r["ratio"] for r in free if r["ratio"] is not None]
        return dict(
            chord_m=round(self.chord_len, 4),
            short=self.short,
            steps=len(rows),
            free_steps=modes.count("free"),
            contact_steps=modes.count("contact"),
            band_steps=sum(1 for r in rows if r["band"]),
            short_steps=modes.count("short"),
            first_touch_step=first,
            first_touch_ratio=None if first is None else rows[first]["ratio"],
            touch_drops=sum(1 for a, b in zip(touches, touches[1:]) if a and not b),
            free_lead_med_m=med("lead_m", free),
            L_free_med_m=med("L_free_m", rows),
            L_contact_med_m=med("L_contact_m", rows),
            free_ratio_min=round(min(free_ratios), 3) if free_ratios else None,
            free_f_corr_max_N=round(max((r["f_corr_N"] for r in free), default=0.0), 3),
        )
