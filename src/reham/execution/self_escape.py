"""Self-clearance, bounded recovery and feedback for each contact segment."""
from typing import Callable, NamedTuple

import numpy as np


class SelfDistance(NamedTuple):
    """Capped clearance and witnesses on a pair of body indices in the robot model."""
    d: float
    pair: tuple[int, int] | None
    pa: np.ndarray | None
    pb: np.ndarray | None


class SelfClearance(NamedTuple):
    """The primary distance, refined minimum and any near-tied witness pairs."""
    d12: SelfDistance
    fine: SelfDistance
    pairs: list | None


HOLD_SKILLS = ("wait", "set_gripper")
D12_CAP = 0.06            # m: d12 cap of every F7 call (distance()'s default)
FINE_CAP = 0.03           # m: fine metric cap (fine_distance()'s default)
COAST_TOL = 1e-6          # rad: a command whose prediction equals the coast prediction this closely is coasting
# SegmentGuard.preview verdicts that stop or refuse the step ("enter_zone" may first be scaled, F7_DESIGN 2.3 (c)).
# DECISIONS D27: the in-zone refusals are floor / worse_than_coast (moving) and hold_worse (hold skills); the
# first-order `toward` and the fine `touch_worse` rules of PLAN R9 are no longer refusals (logged values only).
F7_STOPS = frozenset({"enter_zone", "floor", "hold_worse", "worse_than_coast"})
# Allowing verdicts of SegmentGuard.preview.
F7_ALLOWS = frozenset({"clear", "coast", "better_than_coast", "momentum", "momentum_band", "in_zone_ok"})
_SELF_STOP = {"enter_zone": "preview_enter_zone"}


def self_stop_name(kind: str) -> str:
    """The agent-visible `self_stop` value of an F7 verdict (F7_DESIGN 2.6): enter_zone -> preview_enter_zone, the
    other kinds unchanged (worse_than_coast, floor, hold_worse, entered_band, measured_worse, sweep_enter,
    sweep_worse)."""
    return _SELF_STOP.get(kind, kind)


# ------------------------------------------------------------------------------------------ shared entry points (F7, F9)

def full_q(q7, finger) -> np.ndarray:
    """(9,) `[q7, finger, -finger]`, equal to `rm.full_q(q7, finger)[0]`; finger = f_eff in m (measured `rb.q()[7]` or
    commanded `finger_target`)."""
    f = float(finger)
    return np.concatenate([np.asarray(q7, dtype=float).reshape(-1)[:7], [f, -f]])


def preview_clearance(sg, q7_pred, finger, cap: float = D12_CAP) -> SelfDistance:
    """d12 of a predicted arm state with a given finger opening: `sg.distance(full_q(q7_pred, finger), cap)`."""
    return sg.distance(full_q(q7_pred, finger), cap=cap)


def zone_verdict(d_now: float, d_pred: float, d_zero: float, zone_m: float, band_m: float, eps_m: float) -> str:
    """Outside-zone look-ahead on d12 (F7_DESIGN 2.1 + PLAN 1.5 R9), for a command judged against its coast:
    - "clear": the prediction stays outside the zone or does not approach (d_pred >= zone_m or d_pred >= d_now);
    - "better_than_coast": d_pred > d_zero + eps_m;
    - "momentum": not worse than coasting (d_pred >= d_zero - eps_m) while the coast stays outside the band;
    - "momentum_band" (R9): the same, when the coast itself enters the band (d_zero < band_m);
    - "enter_zone": otherwise (F7 then scales or stops the step)."""
    if d_pred >= zone_m or d_pred >= d_now:
        return "clear"
    if d_pred > d_zero + eps_m:
        return "better_than_coast"
    if d_pred >= d_zero - eps_m:
        return "momentum" if d_zero >= band_m else "momentum_band"
    return "enter_zone"


# ----------------------------------------------------------------------------------------------------- F7-only helpers

def has_finger(rm, pair) -> bool:
    """The sweep matters if either body belongs to the gripper assembly."""
    return pair is not None and any(int(b) not in rm.arm_chain for b in pair)


def witness_gradient(rm, q9, sd: SelfDistance, h: float = 1e-4) -> np.ndarray:
    """(7,) d|pa - pb| / dq7 with the witness points fixed in their bodies (envelope theorem): one forward difference
    per arm joint, from 8 batched FK rows whose row 0 is q9 itself (the calibration prototype `proto3.grad_w` takes
    the body frames from a separate 1-row FK; row 0 of the batch is bit-identical to it). Zeros when sd has no pair."""
    if sd.pair is None:
        return np.zeros(7)
    q9 = np.asarray(q9, dtype=float).reshape(-1)
    a, b = sd.pair
    Q = np.repeat(q9[None], 8, axis=0)
    Q[1:, :7] += h * np.eye(7)
    R, P = rm.fk(Q)
    la = R[0, a].T @ (np.asarray(sd.pa, dtype=float) - P[0, a])
    lb = R[0, b].T @ (np.asarray(sd.pb, dtype=float) - P[0, b])
    d = np.linalg.norm((P[:, a] + R[:, a] @ la) - (P[:, b] + R[:, b] @ lb), axis=1)
    return (-1. if sd.d < 0 else 1.) * (d[1:] - d[0]) / h


def _damped_pinv(J: np.ndarray, lam: float) -> np.ndarray:
    return J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(J.shape[0]))


def null_component(J, g, lam: float) -> np.ndarray:
    """(7,) the part of a joint-space gradient that only the posture (null space) can serve: g - J^+ J g, with the
    contact controller's damped pseudo-inverse J^+ = J^T (J J^T + lam^2 I)^-1."""
    J = np.asarray(J, dtype=float)
    g = np.asarray(g, dtype=float).reshape(-1)[:7]
    return g - _damped_pinv(J, lam) @ (J @ g)


def null_relief_posture(J, g, q7, relief_rad: float, lam: float) -> np.ndarray | None:
    """Posture target `q7 + relief_rad * unit(g - J^+ J g)` (F7_DESIGN 2.3 (b), `proto4`): it moves the elbow along
    the self-clearance gradient while the hand target stays. None when relief_rad <= 0 or the null part is below 1e-6.
    Not clipped to the joint limits (the caller composes it as `posture_base`)."""
    if not relief_rad > 0.0:
        return None
    gn = null_component(J, g, lam)
    n = float(np.linalg.norm(gn))
    if n <= 1e-6:
        return None
    return np.asarray(q7, dtype=float).reshape(-1)[:7] + float(relief_rad) * gn / n


def escape_twist(rm, q9, g, lam: float = 0.025) -> dict:
    """Grip-site twist that most increases the self clearance through the contact controller's damped inverse:
    xi = (J J^T + lam^2 I)^-1 J g (world frame, linear then angular; `f7lib.escape_twist`). Returns
    translation_dir / rotation_axis (unit 3-vectors, zeros when the part is null), mm_per_cm / mm_per_0p1_rad (first
    order clearance gain in mm of 1 cm along the direction / 0.1 rad about the axis) and null_share (|g - J^+ J g| /
    |g|, the share only the posture can serve)."""
    q9 = np.asarray(q9, dtype=float).reshape(-1)
    g = np.asarray(g, dtype=float).reshape(-1)[:7]
    J = rm.jacobian(q9[None])[0]
    A = np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(6))
    Jp = J.T @ A
    xi = A @ (J @ g)
    t, r = xi[:3], xi[3:]
    tu = t / max(float(np.linalg.norm(t)), 1e-12)
    ru = r / max(float(np.linalg.norm(r)), 1e-12)
    gain_t = float(g @ Jp @ np.r_[0.01 * tu, 0.0, 0.0, 0.0]) * 1e3
    gain_r = float(g @ Jp @ np.r_[0.0, 0.0, 0.0, 0.1 * ru]) * 1e3
    null = g - Jp @ (J @ g)
    return {
        "translation_dir": tu,
        "rotation_axis": ru,
        "mm_per_cm": gain_t,
        "mm_per_0p1_rad": gain_r,
        "null_share": float(np.linalg.norm(null) / max(float(np.linalg.norm(g)), 1e-12)),
    }


# D26 (DECISIONS, amends PLAN step 1 'Agent feedback' and r6): the agent-visible escape direction is measured, never
# only predicted. Candidates: escape_twist's direction (axis) and the six base-frame axes; each is stepped by DLS hand
# steps (re-linearised at every step) of 1 mm up to 10 mm (0.02 rad up to 0.1 rad), inside the joint limits, reading
# the fine metric at every step. A candidate's valid length is the largest length up to which fine never decreases
# from one step to the next (0.01 mm numerical tolerance: model evaluations, no sensor-noise allowance).
ESCAPE_STEP_M = 0.001
ESCAPE_STEPS = 10
ESCAPE_ROT_STEP_RAD = 0.02
ESCAPE_ROT_STEPS = 5
ESCAPE_TOL_M = 1e-5
ESCAPE_MIN_STEPS = 5          # a reported direction needs a valid length >= 5 mm ...
ESCAPE_MIN_ROT_STEPS = 2      # ... a reported axis >= 0.04 rad
BASE_AXES = (("+x", (1.0, 0.0, 0.0)), ("-x", (-1.0, 0.0, 0.0)), ("+y", (0.0, 1.0, 0.0)), ("-y", (0.0, -1.0, 0.0)),
             ("+z", (0.0, 0.0, 1.0)), ("-z", (0.0, 0.0, -1.0)))


def escape_profile(rm, fine_of: Callable[[np.ndarray], float], q9, vec, rotation: bool, step: float, n: int,
                   lam: float, tol: float = ESCAPE_TOL_M,
                   fine_of_fk: Callable[[np.ndarray, np.ndarray], float] | None = None) -> tuple[list, int]:
    """Fine clearance along up to n DLS hand steps of `step` (m, or rad about the grip site when rotation) along the
    unit world-frame vector vec, from q9: q <- q + J^+ twist with the contact controller's damped pseudo-inverse,
    re-linearised at every step, the fingers fixed. Stops after the first step whose fine clearance falls more than
    tol below the previous one, or before a step that would leave the joint limits. Returns (fines, valid): fines[k]
    after k steps (fines[0] at q9), valid = the largest k with fines non-decreasing (within tol) up to step k.
    `fine_of_fk` (DECISIONS D34, optional): fine_of from a state's FK rows, fine_of_fk(R[0], P[0]) == fine_of(q) for
    (R, P) = rm.fk(q[None]); each state's FK is then computed once and its Jacobian reuses the rows (same values)."""
    lim = np.asarray(rm.limits, dtype=float)[:7]
    q = np.array(q9, dtype=float, copy=True).reshape(-1)
    v = float(step) * np.asarray(vec, dtype=float).reshape(3)
    twist = np.r_[np.zeros(3), v] if rotation else np.r_[v, np.zeros(3)]

    def fine(q):
        if fine_of_fk is None:
            return float(fine_of(q)), None
        R, P = rm.fk(q[None])
        return float(fine_of_fk(R[0], P[0])), (R, P)

    f, fk = fine(q)
    fines, valid = [f], 0
    for k in range(1, int(n) + 1):
        J = (rm.jacobian(q[None]) if fk is None else rm.jacobian(q[None], *fk))[0]
        qn = q.copy()
        qn[:7] += _damped_pinv(J, lam) @ twist
        if np.any(qn[:7] < lim[:, 0]) or np.any(qn[:7] > lim[:, 1]):
            break
        q = qn
        f, fk = fine(q)
        fines.append(f)
        if fines[-1] < fines[-2] - tol:
            break
        valid = k
    return fines, valid


def escape_line_search(rm, fine_of: Callable[[np.ndarray], float], q9, twist: dict, lam: float,
                       fine_of_fk: Callable[[np.ndarray, np.ndarray], float] | None = None) -> dict:
    """D26's measured line search at q9 (robot model only). `twist` = escape_twist(rm, q9, g, lam) (its
    translation_dir / rotation_axis are the gradient candidates; a zero one is skipped). Among the candidates whose
    valid length reaches ESCAPE_MIN_STEPS (ESCAPE_MIN_ROT_STEPS), the one with the largest fine clearance at its valid
    length is reported (first in candidate order on a tie); none -> None. Returns translation_dir, valid_m, gain_m
    (fine at the valid length minus fine at q9), translation_candidate, rotation_axis, valid_rad, rot_gain_m,
    rotation_candidate, the per-candidate records (name, valid steps, fines) and the number of fine evaluations.
    `fine_of_fk`: as in escape_profile (D34: one FK per evaluated state; same values)."""
    out = {"evals": 0}
    for kind, grad, step, n, need in (("translation", twist["translation_dir"], ESCAPE_STEP_M, ESCAPE_STEPS,
                                       ESCAPE_MIN_STEPS),
                                      ("rotation", twist["rotation_axis"], ESCAPE_ROT_STEP_RAD, ESCAPE_ROT_STEPS,
                                       ESCAPE_MIN_ROT_STEPS)):
        cands = [("grad", np.asarray(grad, dtype=float))] if float(np.linalg.norm(grad)) > 0.5 else []
        cands += [(name, np.asarray(v, dtype=float)) for name, v in BASE_AXES]
        recs, best = [], None
        for name, v in cands:
            fines, valid = escape_profile(rm, fine_of, q9, v, kind == "rotation", step, n, lam, fine_of_fk=fine_of_fk)
            out["evals"] += len(fines)
            recs.append({"candidate": name, "vec": [float(x) for x in v], "valid_steps": valid,
                         "fines": [float(x) for x in fines]})
            if valid >= need and (best is None or fines[valid] > best[2][best[1]]):
                best = (name, valid, fines, v)
        key = "translation" if kind == "translation" else "rotation"
        out[key + "_candidates"] = recs
        if best is None:
            out.update({key + "_candidate": None, ("translation_dir" if key == "translation" else "rotation_axis"): None,
                        ("valid_m" if key == "translation" else "valid_rad"): None,
                        ("gain_m" if key == "translation" else "rot_gain_m"): None})
            continue
        name, valid, fines, v = best
        out.update({key + "_candidate": name,
                    ("translation_dir" if key == "translation" else "rotation_axis"): v / float(np.linalg.norm(v)),
                    ("valid_m" if key == "translation" else "valid_rad"): valid * step,
                    ("gain_m" if key == "translation" else "rot_gain_m"): fines[valid] - fines[0]})
    return out


def finger_sweep(sg, q9, f_target: float, n: int, fine: bool = False,
                 slack: float = 0.0045, spacing: float = 0.003, cap: float | None = None) -> SelfDistance:
    """Minimum self clearance over n finger openings `np.linspace(q9[7], f_target, n)` (the current one included), arm
    fixed: d12 (cap 0.06) or, with fine=True, the fine metric (cap 0.03). The first minimum in sweep order wins."""
    q9 = np.asarray(q9, dtype=float).reshape(-1)
    best = None
    target = np.asarray(f_target)
    fingers = target if target.ndim else [float(target), -float(target)]
    for gap in np.linspace(q9[7:9], fingers, max(int(n), 1)):
        q = np.r_[q9[:7], gap]
        sd = (sg.fine_distance(q, slack=slack, spacing=spacing, cap=FINE_CAP if cap is None else cap) if fine
              else sg.distance(q, cap=D12_CAP if cap is None else cap))
        if best is None or sd.d < best.d:
            best = sd
    return best


def scale_to_zone(d_of_scale: Callable[[float], float], zone_m: float, iters: int) -> float:
    """Largest step fraction s in [0, 1) found by `iters` bisection steps with d_of_scale(s) >= zone_m (`proto5`):
    0.0 when the coast itself (s = 0) is inside the zone. The full step (s = 1) is not evaluated: the caller scales
    only a step whose full prediction enters the zone. At most iters + 1 calls."""
    if d_of_scale(0.0) < zone_m:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if d_of_scale(mid) >= zone_m:
            lo = mid
        else:
            hi = mid
    return lo


BRAKE_ALPHA_ITERS = 4         # DECISIONS D32: bisection of v8's brake posture delta to 1/16 (alpha = 0 included)


def brake_alpha(allowed: Callable[[float], bool], iters: int = BRAKE_ALPHA_ITERS) -> float | None:
    """DECISIONS D32: the largest brake fraction alpha in [0, 1) on the 2**-iters grid with allowed(alpha), by bisection.
    alpha = 0 (no brake posture delta) is evaluated first: None when it is not allowed. alpha = 1 is the composed step,
    which the caller already found refused, so it is never evaluated; the bisection keeps lo allowed and hi refused.
    At most iters + 1 calls."""
    if not allowed(0.0):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if allowed(mid):
            lo = mid
        else:
            hi = mid
    return lo


def arm_sample_motion(sg, q_a, q_b, links=None) -> float:
    """Largest displacement (m) of the 12 mm guard samples of the given links (default panda_link2..7) between two
    q9 states: the relief cap's measure of relief-induced arm motion (PLAN 1.5 R8 clause 1; `relief_motion.py`)."""
    Q = np.stack([np.asarray(q_a, dtype=float).reshape(-1), np.asarray(q_b, dtype=float).reshape(-1)])
    R, P = sg.rm.fk(Q)
    links = sg.rm.arm_chain[2:] if links is None else links
    out = 0.0
    for b in links:
        pts = sg.samples[b]
        if not len(pts):
            continue
        wa = P[0, b] + pts @ R[0, b].T
        wb = P[1, b] + pts @ R[1, b].T
        out = max(out, float(np.linalg.norm(wb - wa, axis=1).max()))
    return out


class ReliefRatchet:
    """Anti-dither of F7's null-space relief (PLAN 1.5 R8), one per contact segment.

    `best` is the fine clearance when relief started in the segment, raised only by progress. A relieved step whose
    after-step fine clearance exceeds `best + noise_m` is progress (best := that value, counter reset); any other
    relieved step counts. After `relief_patience` relieved steps without progress, `active` is False for the rest of
    the segment. Calibration (relief_pd.json, patience 8): S2 1145 progresses at its 7th relieved step, TO 1741 and
    TO 2369 stop relieving after step 8, PM 1331 after step 10, TM 657 progresses at every step."""

    def __init__(self, P):
        self.noise_m = float(P.noise_m)
        self.patience = int(P.relief_patience)
        self.best: float | None = None
        self.stale = 0
        self.steps = 0

    @property
    def active(self) -> bool:
        return self.stale < self.patience

    def observe(self, f_before: float, f_after: float) -> bool:
        """Record one relieved step (fine clearance before and after it). Returns True on progress."""
        if self.best is None:
            self.best = float(f_before)
        self.steps += 1
        if float(f_after) > self.best + self.noise_m:
            self.best = float(f_after)
            self.stale = 0
            return True
        self.stale += 1
        return False


_NO_KEY = object()


class WristResidual:
    """Holding-hand predictor residual on the wrist joints (PLAN 1.5 R10). Kept on ReHAMMotion, so it carries across
    contact segments.

    `update(q_after, q_pred_sent, holding)` after every contact step: while holding, e := r on the first update and
    then e := (1 - alpha) e + alpha r, r = (q_after - q_pred_sent) on `resid_joints` (1-based, J5-J7); not holding
    resets it. `on_segment(grip_key)` resets it when the grip state (held label, finger command) changed.
    `correct(q)` returns a copy of q (7 or 9 columns) with e added on those joints (q itself when e is unset); F7
    judges corrected copies only, the command and every other check keep the plain prediction."""

    def __init__(self, P):
        self.alpha = float(P.resid_alpha)
        self.idx = np.array([int(j) - 1 for j in P.resid_joints], dtype=int)
        self.e: np.ndarray | None = None
        self.updates = 0
        self._key = _NO_KEY

    def reset(self) -> None:
        self.e = None
        self.updates = 0

    def on_segment(self, grip_key) -> bool:
        """Reset when grip_key differs from the previous segment's. Returns True when it reset an active residual."""
        changed = self._key is _NO_KEY or grip_key != self._key
        self._key = grip_key
        if changed and self.e is not None:
            self.reset()
            return True
        return False

    def update(self, q_after, q_pred_sent, holding: bool = True) -> None:
        if not holding:
            self.reset()
            return
        r = (np.asarray(q_after, dtype=float).reshape(-1)[:7] - np.asarray(q_pred_sent, dtype=float).reshape(-1)[:7])
        r = r[self.idx]
        self.e = r.copy() if self.e is None else (1.0 - self.alpha) * self.e + self.alpha * r
        self.updates += 1

    def correct(self, q) -> np.ndarray:
        if self.e is None:
            return q
        out = np.array(q, dtype=float, copy=True)
        out[self.idx] += self.e
        return out

    def applied(self) -> list | None:
        """The residual F7 adds (rad, rounded to 1e-6), or None when unset."""
        return None if self.e is None else [round(float(x), 6) for x in self.e]


# ------------------------------------------------------------------------------------------------------- SegmentGuard

def _m(x) -> float | None:
    return None if x is None else round(float(x), 5)


def _rad(x) -> float | None:
    return None if x is None else round(float(x), 6)


def _vec9(q) -> np.ndarray:
    return np.array(q, dtype=float, copy=True).reshape(-1)


class SegmentGuard:
    """Per-segment F7 state for one `_contact_run` (F7_DESIGN 2.3 with PLAN 1.5 R2/R3/R8-R10). Parameters are explicit
    (`P` = SelfCollisionEscapeParams or any object with its fields); `log(name, **fields)` is the switch log (the
    caller passes `switch_log` bound to the harness; None = no logging). Logging never raises here: errors are kept
    in `log_errors`.

    Call sequence (q9 = rb.q()):
    1. `kind = start(q9, finger_target)` once, before the loop; finger_target = the reachable commanded f_eff for a
       set_gripper that changes the opening (R9), else None (moving skills, wait, unchanged re-close). A non-None kind
       (sweep_enter | sweep_worse) refuses the segment at 0 actions; the refusal is already logged.
    2. Per step, moving skills only: `post = relief(q9, J, lam)` (None or the relief posture). The caller gates it
       (R8 L11a) and logs `v9_f7_relieved`; `relief_info` / `relief_skip` explain the result.
    3. Per step, last gate before rb.step: `v = preview(q9, q_pred, q_plain, relief_rad=<relief sent>)` with the
       final composed prediction q_pred (brake, biases and relief included: the step that is sent, D27.2) and the
       plain coast q_plain (zero hand displacement on posture_home, no brake / relief / bias, D27.1), 7 or 9 columns
       (the measured finger is used for 7). Allowing verdicts (F7_ALLOWS) are logged here (`v9_f7_allowed`, except
       "clear"); stops are not.
       - DECISIONS D32, first, when a verdict of F7_STOPS meets an active v8 brake composition (no F9 bias): `kept =
         keep()`; the caller looks for the largest brake fraction alpha (`brake_alpha`, with `judge()` on each
         posture(alpha) step) at which the full hand command is allowed; found: `adopt()` the sent step, v8's
         re-checks, `brake_scaled(alpha, ...)`; else, on an enter_zone, the hand-scale search below runs on the
         unbraked step (`adopt()` it first; `brake_scaled(0.0, hand_scale=s, ...)` when sent); else `put(kept)` and
         the stop below is judged and logged on the composed step.
       - "enter_zone" on a moving step without an F9 bias: `s = scale(lambda s: <q_pred of s * command>)`; if
         s >= P.min_scale the caller scales, re-checks joints and obstacles (R3) and calls `scaled(s, joint_blocked,
         obstacle_stop)`; else it stops.
       - Every F7 stop: `self_stop = stop(v, f9_biased=...)` logs `v9_f7_stopped` and returns the agent-visible name.
    4. After rb.step: `kind = measured(rb.q())`; a kind (entered_band | measured_worse) stops through `_guard_stop`
       (already logged). It also feeds the ReliefRatchet when the step carried relief, and logs `measured_in_band`.
    """

    def __init__(self, sg, rm, P, skill: str, log=None, resid: WristResidual | None = None,
                 ratchet: ReliefRatchet | None = None):
        self.sg, self.rm, self.P = sg, rm, P
        self.skill = str(skill)
        self.hold = self.skill in HOLD_SKILLS
        self.moving = not self.hold
        self._log_fn = log
        self.resid = resid
        self.ratchet = ratchet if ratchet is not None else ReliefRatchet(P)
        self.actions = 0                 # actions measured so far in the segment (seg_step)
        self.prev_d: float | None = None  # d12 of the current (last measured) state
        self.d_pred: float | None = None  # d12 predicted for the step about to run (entered_band)
        # D27.3: the segment-entry d12 (at start() inside Z, else the first in-zone measured state; None outside Z)
        self.d_entry: float | None = None
        self.d_plain: float | None = None  # d12 of the plain coast of the step about to run (measured_worse)
        self.last: dict = {}              # context of the last start / preview / measured judgement
        self.stop_kind: str | None = None
        self.relief_info: dict | None = None
        self.relief_skip: str | None = None
        self.log_errors: list = []
        self._key = None
        self._d12 = None
        self._clr = None
        self._grads: dict = {}
        self._judged: dict = {}           # _clearance of predicted states, per current state (judge() then preview())
        self._step_relief = 0.0
        self._step_f_now: float | None = None
        self._scale = None

    # ---------------------------------------------------------------- state cache (one state per segment step)
    def _state(self, q9: np.ndarray, fine: bool):
        key = q9.tobytes()
        if key != self._key:
            self._key, self._d12, self._clr, self._grads, self._judged = key, None, None, {}, {}
        if fine and self._clr is None:
            P = self.P
            self._clr = self.sg.clearance(q9, cap=D12_CAP, window=P.dir_pair_window_m, slack=P.fine_slack_m,
                                          spacing=P.fine_spacing_m, fine_cap=FINE_CAP, d12=self._d12)
            self._d12 = self._clr.d12
        elif self._d12 is None:
            self._d12 = self.sg.distance(q9, cap=D12_CAP)
        return self._d12, self._clr

    def _gradient(self, q9: np.ndarray, sd: SelfDistance) -> np.ndarray:
        """witness_gradient at the current state, cached per witness pair (relief and preview share it)."""
        self._state(q9, False)
        key = (sd.pair, None if sd.pa is None else np.asarray(sd.pa).tobytes())
        g = self._grads.get(key)
        if g is None:
            g = self._grads[key] = witness_gradient(self.rm, q9, sd)
        return g

    def d12_at(self, q9) -> SelfDistance:
        """d12 of a state (cached for the current state)."""
        return self._state(_vec9(q9), False)[0]

    def clearance_at(self, q9) -> SelfClearance:
        """d12, fine and the fine pairs within dir_pair_window_m of a state (cached for the current state)."""
        return self._state(_vec9(q9), True)[1]

    def _clearance(self, q9: np.ndarray) -> SelfClearance:
        key = q9.tobytes()
        c = self._judged.get(key)
        if c is None:
            P = self.P
            c = self._judged[key] = self.sg.clearance(q9, cap=D12_CAP, slack=P.fine_slack_m,
                                                       spacing=P.fine_spacing_m, fine_cap=FINE_CAP)
        return c

    def _as_q9(self, q, finger) -> np.ndarray:
        q = _vec9(q)
        if q.size == 7:
            q = np.r_[q, finger] if np.ndim(finger) else full_q(q, finger)
        return self.resid.correct(q) if self.resid is not None else q

    def inside(self, q9=None) -> bool:
        """Measured d12 below zone_m (at q9 when given, else at the last measured state)."""
        d = self.d12_at(q9).d if q9 is not None else self.prev_d
        return d is not None and d < self.P.zone_m

    # ---------------------------------------------------------------- logging
    def _log(self, name: str, **fields) -> None:
        if self._log_fn is None:
            return
        try:
            self._log_fn(name, **fields)
        except Exception as exc:  # the switch log never raises into the control loop
            self.log_errors.append((name, repr(exc)))

    def _pair_name(self, sd: SelfDistance | None) -> str | None:
        return None if sd is None else self.sg.pair_name(sd.pair)

    def _fields(self, ctx: dict) -> dict:
        return {
            "seg_step": self.actions,
            "skill": self.skill,
            "kind": ctx.get("kind"),
            "d_now": _m(ctx.get("d_now")),
            "d_pred": _m(ctx.get("d_pred")),
            "d_zero": _m(ctx.get("d_zero")),
            "f_now": _m(ctx.get("f_now")),
            "f_pred": _m(ctx.get("f_pred")),
            "f_zero": _m(ctx.get("f_zero")),
            "fine_min": _m(ctx.get("fine_min")),
            "ref": _m(ctx.get("ref")),
        }

    def _fine_min(self, ctx: dict) -> None:
        if ctx.get("fine_min") is None and ctx.get("q9") is not None:
            c = self.clearance_at(ctx["q9"])
            ctx["fine_min"] = c.fine.d
            if ctx.get("pair") is None:
                ctx["pair"] = c.fine.pair if c.fine.pair is not None else c.d12.pair

    def _allowed(self, ctx: dict) -> None:
        self._fine_min(ctx)
        rec = self._fields(ctx)
        s_dir = ctx.get("s_dir")
        rec.update(
            decision="allowed",
            s_dir=None if s_dir is None else round(float(s_dir), 7),
            n_dir_pairs=ctx.get("n_dir_pairs"),
            relief_rad=_rad(ctx.get("relief_rad", 0.0)),
            resid_applied=ctx.get("resid_applied"),
            v8_would_stop=bool(ctx.get("v8_would_stop")),
        )
        self._log("v9_f7_allowed", **rec)

    def _stopped(self, ctx: dict, f9_biased: bool = False) -> None:
        self._fine_min(ctx)
        rec = self._fields(ctx)
        rec.update(
            decision="stopped",
            actions=self.actions,
            bound=_m(ctx.get("bound")),
            pair=self.sg.pair_name(ctx.get("pair")),
            f9_biased=bool(f9_biased),
        )
        if ctx.get("scale") is not None:
            rec["scale"] = round(float(ctx["scale"]), 6)
        if ctx.get("brake_search"):
            rec["brake_search"] = True    # DECISIONS D32: the brake search ran and found no allowed step
        self._log("v9_f7_stopped", **rec)

    def allows(self, d: float, d_plain: float, d_entry: float) -> bool:
        """DECISIONS D27.3 (the user's F7 item 2) on d12: d stays >= the segment-entry clearance minus noise_m and
        >= floor_m, or d is no worse than the plain coast's d_plain (eps_m, prediction against prediction)."""
        P = self.P
        return (d >= d_entry - P.noise_m and d >= P.floor_m) or d >= d_plain - P.eps_m

    # ---------------------------------------------------------------- segment start
    def start(self, q9, finger_target: float | None = None) -> str | None:
        """Segment-start judgement (F7_DESIGN 2.3 (a), R9 sweep; DECISIONS D27). Inside Z the segment-entry d12 is
        this state's. The finger sweep of a set_gripper that changes the opening: from outside Z, sweep_enter when it
        enters the band while decreasing; inside Z, when a finger body is in the fine or the d12 witness pair (the
        user's F7 item 3; else no_finger_pair), sweep_worse unless its d12 minimum passes D27.3 against the entry
        clearance and the plain hold (which keeps the current opening, i.e. this state's d12). Returns None or the
        refusal kind."""
        P = self.P
        q9 = _vec9(q9)
        sd = self.d12_at(q9)
        self.prev_d = sd.d
        self.d_entry = None
        c = None
        if sd.d < P.zone_m:
            c = self.clearance_at(q9)
            self.d_entry = sd.d
        kind, sweep, sw, swf = None, None, None, None
        verdict = "moving" if self.moving else "no_sweep"
        finger_pair = c is not None and (has_finger(self.rm, c.fine.pair) or has_finger(self.rm, sd.pair))
        if self.hold and finger_target is not None:
            sw = finger_sweep(self.sg, q9, finger_target, P.sweep_n)
            sweep = {"min_d": _m(sw.d), "min_fine": None, "target_opening_m": _m(np.asarray(finger_target).flat[0])}
            if sd.d >= P.zone_m:
                verdict = "sweep_ok"
                if sw.d < P.band_m and sw.d < sd.d:
                    kind = "sweep_enter"
            elif not finger_pair:
                verdict = "no_finger_pair"
            else:
                swf = finger_sweep(self.sg, q9, finger_target, P.sweep_n, fine=True, slack=P.fine_slack_m,
                                   spacing=P.fine_spacing_m)                      # logged only (min_fine)
                sweep["min_fine"] = _m(swf.d)
                verdict = "sweep_ok"
                if not self.allows(sw.d, sd.d, self.d_entry):
                    kind = "sweep_worse"
        if kind is not None:
            verdict = kind
        if sd.d < P.zone_m:
            in_band = sd.d < P.band_m
            self._log(
                "v9_f7_segment_start",
                decision="allowed" if (in_band and kind is None) else "info",
                skill=self.skill,
                d=_m(sd.d),
                fine=_m(c.fine.d),
                pair=self._pair_name(c.fine) or self._pair_name(sd),
                in_band=bool(in_band),
                finger_in_pair=bool(finger_pair),
                sweep=sweep,
                verdict=verdict,
                v8_would_stop=bool(in_band),
            )
        self.last = {"kind": kind or verdict, "q9": q9, "d_now": sd.d, "d_pred": None if sw is None else sw.d,
                     "d_zero": sd.d, "f_now": None if c is None else c.fine.d, "f_pred": None if swf is None else swf.d,
                     "f_zero": None if c is None else c.fine.d, "fine_min": None if c is None else c.fine.d,
                     "ref": self.d_entry, "pair": None if c is None else (c.fine.pair or sd.pair)}
        if kind is not None:
            self.stop_kind = kind
            self._stopped(self.last)
        return kind

    # ---------------------------------------------------------------- null-space relief (moving skills, inside Z)
    def relief(self, q9, J, lam: float) -> np.ndarray | None:
        """Relief posture for this step (F7_DESIGN 2.3 (b), R8): moving skills only, measured d12 < zone_m,
        P.relief_rad > 0 and the ReliefRatchet active; the posture is null_relief_posture on the fine witness
        gradient. None otherwise, with `relief_skip` in hold | off | outside | ratchet | null. `relief_info` holds
        relief_rad, null_norm, f_now, expected_gain (g . (posture - q7), m, first order), fine_best and pair."""
        P = self.P
        q9 = _vec9(q9)
        self.relief_info = None
        if not self.moving:
            self.relief_skip = "hold"
            return None
        if not P.relief_rad > 0.0:
            self.relief_skip = "off"
            return None
        if self.d12_at(q9).d >= P.zone_m:
            self.relief_skip = "outside"
            return None
        if not self.ratchet.active:
            self.relief_skip = "ratchet"
            return None
        c = self.clearance_at(q9)
        g = self._gradient(q9, c.fine)
        J = np.asarray(J, dtype=float)
        post = null_relief_posture(J, g, q9[:7], P.relief_rad, lam)
        if post is None:
            self.relief_skip = "null"
            return None
        self.relief_skip = None
        self.relief_info = {
            "relief_rad": float(P.relief_rad),
            "null_norm": float(np.linalg.norm(null_component(J, g, lam))),
            "f_now": float(c.fine.d),
            "expected_gain": float(g @ (post - q9[:7])),
            "fine_best": self.ratchet.best,
            "pair": self.sg.pair_name(c.fine.pair),
        }
        return post

    # ---------------------------------------------------------------- step preview (last gate before rb.step)
    def preview(self, q9, q_pred, q_zero, relief_rad: float = 0.0) -> str:
        """Judge the final command (F7_DESIGN 2.3 (c) with R9, R10; DECISIONS D27). q_pred is the composed step that
        is sent; q_zero is the plain coast (D27.1: zero hand displacement on posture_home, no brake / relief / bias);
        both are judged residual-corrected. Outside Z: zone_verdict against the plain coast. Inside Z (D27.3/D27.4):
        allowed (in_zone_ok) iff `allows(d_pred, d_plain, d_entry)` on d12; else hold_worse for a hold skill, floor
        (d_pred < floor_m) or worse_than_coast for a moving one. relief_rad is the relief this step carries (0 when
        none or dropped). Returns a verdict of F7_ALLOWS or F7_STOPS; allowing verdicts are logged (v9_f7_allowed;
        "clear" is not), stops are logged by stop()."""
        P = self.P
        q9 = _vec9(q9)
        finger = q9[7:9]
        qp = self._as_q9(q_pred, finger)
        qz = self._as_q9(q_zero, finger)
        self._step_relief = float(relief_rad or 0.0)
        self._step_f_now = None
        self.d_plain = None
        self._scale = None
        d_now = self.d12_at(q9).d
        inside = d_now < P.zone_m
        entry = None
        ctx = {"kind": None, "q9": q9, "qp": qp, "d_now": d_now, "relief_rad": self._step_relief,
               "resid_applied": None if self.resid is None else self.resid.applied(),
               "v8_would_stop": d_now < P.band_m}
        c = None
        if inside:
            c = self.clearance_at(q9)
            entry = self.d_entry if self.d_entry is not None else d_now
            ctx.update(f_now=c.fine.d, fine_min=c.fine.d, pair=c.fine.pair or c.d12.pair, ref=entry)
            self._step_f_now = float(c.fine.d)
        if float(np.max(np.abs(qp[:7] - qz[:7]))) < COAST_TOL:
            if inside:
                cp = self._clearance(qp)
                d_pred = cp.d12.d
                ctx.update(f_pred=cp.fine.d, f_zero=cp.fine.d)
            else:
                d_pred = self.sg.distance(qp, cap=D12_CAP).d
            ctx.update(kind="coast", d_pred=d_pred, d_zero=d_pred)
            self.d_pred = self.d_plain = d_pred
            if inside or (d_pred < P.zone_m and d_pred < d_now):
                self._allowed(ctx)
            self.last = ctx
            return "coast"
        if not inside:
            d_pred = self.sg.distance(qp, cap=D12_CAP).d
            ctx["d_pred"] = d_pred
            self.d_pred = d_pred
            if d_pred >= P.zone_m or d_pred >= d_now:
                ctx["kind"] = "clear"
                self.last = ctx
                return "clear"
            d_zero = self.sg.distance(qz, cap=D12_CAP).d
            self.d_plain = d_zero
            v = zone_verdict(d_now, d_pred, d_zero, P.zone_m, P.band_m, P.eps_m)
            ctx.update(kind=v, d_zero=d_zero)
            if v != "enter_zone":
                self._allowed(ctx)
            self.last = ctx
            return v
        cp, cz = self._clearance(qp), self._clearance(qz)
        d_pred, f_pred, d_zero, f_zero = cp.d12.d, cp.fine.d, cz.d12.d, cz.fine.d
        self.d_pred, self.d_plain = d_pred, d_zero
        ctx.update(d_pred=d_pred, d_zero=d_zero, f_pred=f_pred, f_zero=f_zero)
        if self.moving:
            # the first-order directional value against the plain coast, on every window pair: logged only (D27.3)
            dq = qp[:7] - qz[:7]
            pairs = list(c.pairs) if c.pairs else [c.fine]
            ctx.update(s_dir=min(float(self._gradient(q9, sd) @ dq) for sd in pairs), n_dir_pairs=len(pairs))
        if self.allows(d_pred, d_zero, entry):
            v = "in_zone_ok"
            ctx["kind"] = v
            self._allowed(ctx)
        else:
            v = "hold_worse" if self.hold else ("floor" if d_pred < P.floor_m else "worse_than_coast")
            ctx["kind"] = v
        self.last = ctx
        return v

    def judge(self, q9, q_pred, q_zero, relief_rad: float = 0.0) -> str:
        """preview()'s verdict without logging and without changing the segment state: the caller's relief gate drops
        a relief whose step would be refused (PLAN 1.5 R8 with the part-B 'self' clause), before the real preview."""
        saved = (self._log_fn, self._step_relief, self._step_f_now, self.d_plain, self._scale, self.d_pred, self.last)
        self._log_fn = None
        try:
            return self.preview(q9, q_pred, q_zero, relief_rad=relief_rad)
        finally:
            (self._log_fn, self._step_relief, self._step_f_now, self.d_plain, self._scale, self.d_pred,
             self.last) = saved

    def scale(self, q_of_scale: Callable[[float], np.ndarray]) -> float:
        """scale_to_zone on the (residual-corrected) d12 of q_of_scale(s), the plain prediction of s * command (7 or
        9 columns; the measured finger of the previewed state for 7). Returns s; 0.0 when the coast is inside the
        zone. The caller scales only when s >= P.min_scale (and never an F9-biased step, R2)."""
        P = self.P
        finger = self.last["q9"][7:9]
        seen = {}

        def d_of(s: float) -> float:
            d = self.sg.distance(self._as_q9(q_of_scale(s), finger), cap=D12_CAP).d
            seen[s] = d
            return d

        s = scale_to_zone(d_of, P.zone_m, P.scale_iters)
        self._scale = (s, seen[s] if s in seen else d_of(s))
        self.last["scale"] = s
        return s

    def scaled(self, scale: float, joint_blocked: bool = False, obstacle_stop: bool = False) -> None:
        """Log `v9_f7_scaled` for a step the caller scaled by `scale` (after its R3 re-checks)."""
        ctx = self.last
        d_scaled = self._scale[1] if self._scale is not None and self._scale[0] == scale else None
        self._fine_min(ctx)
        self.d_pred = d_scaled
        ctx["kind"] = "scaled"
        self._log(
            "v9_f7_scaled",
            decision="scaled",
            seg_step=self.actions,
            skill=self.skill,
            scale=round(float(scale), 6),
            d_now=_m(ctx.get("d_now")),
            d_pred_full=_m(ctx.get("d_pred")),
            d_pred_scaled=_m(d_scaled),
            d_zero=_m(ctx.get("d_zero")),
            fine_min=_m(ctx.get("fine_min")),
            joint_blocked=bool(joint_blocked),
            obstacle_stop=bool(obstacle_stop),
        )

    def stop(self, kind: str, f9_biased: bool = False) -> str:
        """Log `v9_f7_stopped` for a pre-step stop of the previewed step and return its `self_stop` name."""
        ctx = dict(self.last)
        ctx["kind"] = self_stop_name(kind)
        ctx["bound"] = None
        self.stop_kind = kind
        self._stopped(ctx, f9_biased=f9_biased)
        return self_stop_name(kind)

    # ---------------------------------------------------------------- D32: v8's brake posture delta scaled
    def keep(self) -> tuple:
        """The judgement state of the previewed step (a copy), for put(): DECISIONS D32 judges and logs a stop on the
        composed step after its brake search judged other steps."""
        return (self._step_relief, self._step_f_now, self.d_plain, self._scale, self.d_pred, dict(self.last))

    def put(self, kept: tuple) -> None:
        (self._step_relief, self._step_f_now, self.d_plain, self._scale, self.d_pred, last) = kept
        self.last = dict(last)

    def adopt(self, q9, q_pred, q_zero, relief_rad: float = 0.0) -> str:
        """DECISIONS D32: preview() of the step the caller sends instead of the judged one (v8's brake posture delta
        scaled), without its v9_f7_allowed event (the step's one pre-step event is v9_f7_brake_scaled): d_pred, d_plain
        and last then describe the sent step, for measured(), scale() and brake_scaled(). Returns its verdict."""
        fn, self._log_fn = self._log_fn, None
        try:
            return self.preview(q9, q_pred, q_zero, relief_rad=relief_rad)
        finally:
            self._log_fn = fn

    def brake_scaled(self, alpha: float, *, trigger: str, d_full, d_plain, d_alpha_full, gaps_before, gaps_full,
                     gaps_sent, brake_joints, hand_scale: float | None = None, joint_blocked: bool = False,
                     obstacle_stop: bool = False) -> None:
        """Log `v9_f7_brake_scaled` (DECISIONS D32.6), the one pre-step event of a step the caller composed with v8's
        brake posture delta scaled by alpha (after adopt()). With hand_scale, F7's hand-scale search ran on the unbraked
        step (alpha 0, D32.3) and the sent prediction is the scaled one (as scaled()). Fields: trigger (the composed
        step's verdict), kind (the sent step's verdict, "scaled" with hand_scale), d_full (composed step), d_alpha_full
        (posture(alpha), full hand command), d_alpha (the sent step), d_plain (plain coast), the joint gaps (rad) before
        the step and predicted for the composed and the sent step, the joints in the brake (1-based), and the outcome of
        v8's re-checks on the sent step (joint_blocked, obstacle_stop: the step was then not sent)."""
        ctx = self.last
        if hand_scale is not None:
            self.d_pred = self._scale[1] if self._scale is not None and self._scale[0] == hand_scale else None
            ctx["kind"] = "scaled"
        self._fine_min(ctx)

        def gaps(x):
            return None if x is None else [round(float(v), 6) for v in np.asarray(x, dtype=float).reshape(-1)]

        self._log(
            "v9_f7_brake_scaled",
            decision="scaled",
            seg_step=self.actions,
            skill=self.skill,
            trigger=self_stop_name(trigger),
            kind=ctx.get("kind"),
            alpha=round(float(alpha), 6),
            hand_scale=None if hand_scale is None else round(float(hand_scale), 6),
            d_now=_m(ctx.get("d_now")),
            d_full=_m(d_full),
            d_alpha_full=_m(d_alpha_full),
            d_alpha=_m(self.d_pred),
            d_plain=_m(d_plain),
            ref=_m(ctx.get("ref")),
            fine_min=_m(ctx.get("fine_min")),
            gap_before_rad=gaps(gaps_before),
            gap_pred_full_rad=gaps(gaps_full),
            gap_pred_alpha_rad=gaps(gaps_sent),
            brake_joints=[int(j) + 1 for j in np.flatnonzero(np.asarray(brake_joints, dtype=bool))],
            joint_blocked=bool(joint_blocked),
            obstacle_stop=bool(obstacle_stop),
            resid_applied=ctx.get("resid_applied"),
            v8_would_stop=bool(ctx.get("v8_would_stop")),
        )

    # ---------------------------------------------------------------- post-step measured check
    def measured(self, q9) -> str | None:
        """Post-step check (F7_DESIGN 2.3 (d); DECISIONS D27.3 measured clause, d12): "entered_band" when the step
        entered the band from outside the zone and the look-ahead missed by more than noise_m; "measured_worse" when
        a step that started inside Z ended below the segment-entry d12 minus noise_m (or below floor_m) and more than
        noise_m below its plain coast's predicted d12 (`bound` in the event). Also the segment-entry d12 (the first
        in-zone measured state when the segment started outside Z; reset when the arm leaves Z), the ReliefRatchet
        (relieved steps) and `measured_in_band` (d12 < band_m, not stopped)."""
        P = self.P
        q9 = _vec9(q9)
        self.actions += 1
        sd = self.d12_at(q9)
        d = sd.d
        relieved = self._step_relief > 0.0 and self._step_f_now is not None
        c = self.clearance_at(q9) if (d < P.zone_m or relieved) else None
        d_pred, d_plain, entry, kind = self.d_pred, self.d_plain, self.d_entry, None
        if (self.prev_d is not None and self.prev_d >= P.zone_m and d < P.band_m
                and (d_pred is None or d < d_pred - P.noise_m)):
            kind = "entered_band"
        elif d < P.zone_m:
            if entry is None:
                self.d_entry = d
            elif d_plain is not None and (d < entry - P.noise_m or d < P.floor_m) and d < d_plain - P.noise_m:
                kind = "measured_worse"
        else:
            self.d_entry = None
        if relieved:
            self.ratchet.observe(self._step_f_now, c.fine.d)
        if kind is not None or d < P.band_m:
            if c is None:
                c = self.clearance_at(q9)
            ctx = {"kind": kind or "measured_in_band", "q9": q9, "d_now": d, "d_pred": d_pred, "f_now": c.fine.d,
                   "fine_min": c.fine.d, "ref": entry if entry is not None else self.d_entry, "bound": d_plain,
                   "pair": c.fine.pair or sd.pair}
            self.last = ctx
            if kind is not None:
                self.stop_kind = kind
                self._stopped(ctx)
            else:
                self._log("v9_f7_allowed", **self._fields(ctx), decision="allowed", bound=_m(d_plain),
                          v8_would_stop=True)
        self.prev_d, self.d_plain, self.d_pred = d, None, None
        self._step_relief, self._step_f_now, self._scale = 0.0, None, None
        return kind
