"""One arm rollout certificate and posture preference for both native drives."""
from __future__ import annotations

from dataclasses import dataclass
import time
from types import SimpleNamespace

import numpy as np

from traceplan.contract import ArmResult
from traceplan.clearance import DEFAULT_TRACKING, endpoint_floor
from traceplan.support import support_distance
from .guard import f8_depth_limit, f8_out_depth
from .levels import tube
from .motion import attached_exclusion
from .trace import JOINT_SLACK


@dataclass(frozen=True)
class SelfMargins:
    """Physical self-clearance floors and the sampling precision of the native sensor."""
    fine_spacing_m: float = .003
    fine_slack_m: float = .0045
    noise_m: float = .0003
    floor_m: float = .001
    trace_need_m: float = .0045
    trace_end_m: float = .0055
    trace_dip_m: float = .0005
    trace_cap_m: float = .006
    ik_prefer: bool = True


SELF = SelfMargins()
FINE_CAP = .03
TRACE_START_RELIEF = .0005
ARM = {"err_p": 0.003, "err_r": 0.03, "at_limit": 0.01, "dq_max": 0.35}


def _zone_need(margin, c, p, zone, end_floor=None, final_only=False):
    """Allow departure from low clearance while enforcing the guard floor near a planned end. final_only (v9 F8.3,
    zone_guard_align): the end floor holds on the final sample and on end-zone samples outside the start zone only, so
    inside the start zone the start relief stands until the destination."""
    need = np.full(len(c), margin, dtype=float)
    near0 = np.linalg.norm(p - p[0], axis=1) < zone
    need[near0] = np.minimum(need[near0], endpoint_floor(c[0]))
    near1 = np.linalg.norm(p - p[-1], axis=1) < zone
    need[near1] = np.minimum(need[near1], endpoint_floor(c[-1]))
    if end_floor is not None and final_only:
        sel = near1 & ~near0          # v9 F8.3: end-zone samples outside the start zone ...
        sel[-1] = True                # ... and the destination (cf. near_start[-1] = False in make_arm_check)
        need[sel] = np.maximum(need[sel], end_floor)
    elif end_floor is not None:
        # Applies even when the start and end zones overlap, e.g. on a wrist rotation.
        need[near1] = np.maximum(need[near1], end_floor)
    return need


def _f8_arm_close(c, cpl, Cw, W, p, zone, m_arm, m_plane, margins, plane_of, pr, box, lim):
    """v9 F8.3 zone_guard_align (PLAN step 2; F8_DESIGN 2.4 (9); DECISIONS D5, D21): make_arm_check's clearance
    refusals with the arm end floor on the destination only. c, cpl: per-sample arm scene / table clearance (the
    minima of the per-point Cw and of plane_of(W) - 0.5 pr), p: the path. D21: an arm point deeper outside the map box
    than `lim` (f8_depth_limit; None = no limit) keeps v8's need. Returns (close_v8, close, kept): v8's refusals,
    F8's (a subset: F8.3 only lowers needs) and the samples D21 kept refused."""
    n_c = _zone_need(m_arm, c, p, zone, end_floor=margins["guard"]["arm"], final_only=True)
    n_p = _zone_need(m_plane, cpl, p, zone, end_floor=margins["guard_plane"]["arm"], final_only=True)
    o_c = _zone_need(m_arm, c, p, zone, end_floor=margins["guard"]["arm"])
    o_p = _zone_need(m_plane, cpl, p, zone, end_floor=margins["guard_plane"]["arm"])
    close_v8 = (c < o_c) | (cpl < o_p)
    close = (c < n_c) | (cpl < n_p)
    kept = np.zeros(len(c), bool)
    if lim is not None and (close_v8 & ~close).any():
        # D21 (out_of_map): only where F8.3 relieves a sample does the per-point rule matter
        deep = np.ones(W.shape[:2], bool) if box is None or not np.isfinite(lim) else f8_out_depth(W, box) > lim
        if deep.any():
            Cp = plane_of(W) - 0.5 * pr
            sh_c, dp_c = np.where(deep, np.inf, Cw).min(1), np.where(deep, Cw, np.inf).min(1)
            sh_p, dp_p = np.where(deep, np.inf, Cp).min(1), np.where(deep, Cp, np.inf).min(1)
            close_d21 = (sh_c < n_c) | (sh_p < n_p) | (dp_c < o_c) | (dp_p < o_p)
            kept = close_d21 & ~close
            close = close_d21
    return close_v8, close, kept


def _f7_self_term(sg, P7, rm, Q, finger, f0, d0, stop=None, fk_rows=None):
    """v9 F7 self_collision_escape (PLAN step 1, F7_DESIGN 2.5; DECISIONS D33, D34): the arm check's self term on
    rolled-out joints Q (N,7) with the request's finger opening. Robot model only (the self-collision guard's samples).
    - d12 per sample (`distance_many`, capped at trace_cap_m); need trace_need_m mid-path, trace_end_m on the final
      sample (no _zone_need: no end-floor bleed in the self term).
    - Start relief, only when the start is below trace_need_m (f0 = its fine clearance, else None; d0 = its d12): from
      the first sample until the path first clears trace_need_m the d12 need is waived; the final sample is never
      relieved. Inside that window (D33):
      - the user's floor: a sample whose d12 < min(floor_m, d0 - noise_m) is refused;
      - on EVERY relief sample with d12 < trace_cap_m (all of them: the window ends below trace_need_m) the fine metric
        must stay within trace_dip_m of the best fine clearance so far (f0 included): a ratchet that lets a path
        leave the band through the d12 metric's bumps but not go deeper first.
    D34 (same answers, less work): one FK for the rollout (`fk_rows` = rm.fk(rm.full_q(Q, finger)) when the caller
    has it: make_arm_check passes the rows its v8 arm points were built from), whose rows the d12 and the fine checks
    reuse; the ratchet runs in path order and stops at the first refused sample, because the arm check answers with
    the first refused sample and nothing after it can change that: the term's own d12 refusals (need, floor), its
    first ratchet refusal and, given `stop` (make_arm_check passes v8's first refused sample), v8's. A rollout
    without a refused sample has every relief sample fine-checked, as in D33; on a refused one, idx / fk hold the
    samples checked before its first refusal (and the refusing one when the ratchet refused it).
    Returns a SimpleNamespace(bad, ds, pk, need, relief, idx, fk): per-sample refusals (the d12 refusals on every
    sample, ratchet refusals up to the first refused sample), d12, pair index (into sg.pairs, -1 at the cap), need,
    relief mask, the fine-checked sample indices and their fine clearances."""
    R, Pw = rm.fk(rm.full_q(Q, finger)) if fk_rows is None else fk_rows   # D34: one FK per rollout
    ds, pk = sg.distance_many_fk(R, Pw, cap=P7.trace_cap_m)
    need = np.full(len(Q), P7.trace_need_m)
    need[-1] = P7.trace_end_m
    relief = np.zeros(len(Q), bool)
    if f0 is not None:                                   # start in (or near) the band
        out = np.flatnonzero(ds >= P7.trace_need_m)
        relief[: out[0] if len(out) else len(Q)] = True
        relief[-1] = False                               # the destination always needs trace_end_m
    bad = (ds < need) & ~relief
    idx, fk = [], []
    if relief.any():
        bad |= relief & (ds < min(P7.floor_m, d0 - P7.noise_m))          # D33: the floor inside the window
        first = np.flatnonzero(bad)                                       # D34: nothing after the first refusal counts
        end = min(int(first[0]) if len(first) else len(Q), len(Q) if stop is None else int(stop))
        best = f0
        for k in np.flatnonzero(relief[:end] & (ds[:end] < P7.trace_cap_m)):   # D33: every relief sample
            f = sg.fine_distance_fk(R[k], Pw[k], slack=P7.fine_slack_m, spacing=P7.fine_spacing_m,
                                    cap=FINE_CAP, d12=ds[k]).d
            idx.append(int(k))
            fk.append(f)
            if f < best - P7.trace_dip_m:                # the ratchet: within trace_dip_m of the best so far
                bad[k] = True
                break
            best = max(best, f)
    return SimpleNamespace(bad=bad, ds=ds, pk=pk, need=need, relief=relief, idx=np.asarray(idx, dtype=np.intp),
                           fk=np.asarray(fk, dtype=float))


def _f7_count(stats, term, v8_bad, bad, ms):
    """v9 F7: book one arm call into make_arm_check's f7_stats (`refused` = the call's answer is the self term's, i.e.
    its first refused sample is refused by the self term alone; `last` = this call, which is the certified one when
    TRACE certifies: it returns on the first certificate whose arm check passes)."""
    stats["calls"] += 1
    stats["ms"] += ms
    stats["relieved"] += bool(term.relief.any())
    stats["refused"] += bool(bad.any()) and not bool(v8_bad[int(np.argmax(bad))])
    stats["last"] = {"ok": not bool(bad.any()), "min_d": float(term.ds.min()), "end_d": float(term.ds[-1]),
                     "relief_samples": int(term.relief.sum()), "fine_samples": int(len(term.idx)),
                     "fine_min": float(term.fk.min()) if len(term.fk) else None,
                     "fine_best": (float(max(stats["start_fine"], term.fk.max())) if len(term.fk) else None)}


def make_arm_check(h, margins, zone, finger=0.04, cfg=ARM):
    """TRACE's arm check: the controller rollout from the measured joints (reach, joint limits, continuity) plus
    exact whole-arm clearance (CP-5 arm samples, scene and table) against guard + tube(v_min) + perception."""
    cm, rm, ck = h.cm, h.rm, h.checker
    q0 = h.rb.q()[:7].copy()
    lim = rm.limits[:7]
    m_lim = cm.cfg["limit_margin"] + cfg["at_limit"]
    at_limit = cfg["at_limit"]
    retreat = np.minimum(q0 - lim[:, 0], lim[:, 1] - q0).min() < m_lim
    arm = rm.points.group == 0
    pr = ck.pr[arm]
    held = attached_exclusion(ck.attached)
    tv = tube(margins, margins["v_min"])
    m_arm = margins["guard"]["arm"] + tv + margins["perception"]
    m_plane = margins["guard_plane"]["arm"] + tv
    # v9 F8.3 (PLAN step 2, DECISIONS D5, D21): the map box and the start's out-of-box arm depth, once per request
    box8 = (np.asarray(h.scene.lo, float), np.asarray(h.scene.hi, float)) \
        if getattr(h.scene, "lo", None) is not None and getattr(h.scene, "hi", None) is not None else None
    lim8 = f8_depth_limit(rm.points_world(rm.full_q(q0[None], finger), groups=[0])[0], box8,
                          DEFAULT_TRACKING)
    stats8 = {"calls": 0, "relieved": 0, "v8_at_t": [], "out_of_map_kept": 0}
    # v9 F7 (PLAN step 1, F7_DESIGN 2.5): set up once per request, outside the closure, so f7_stats counts calls
    t7 = time.perf_counter()
    P7 = SELF
    sg = h.motion.self_guard
    q0f = rm.full_q(q0, finger)[0]
    d0 = sg.distance(q0f, cap=P7.trace_cap_m).d
    f0 = sg.fine_distance(q0f, slack=P7.fine_slack_m, spacing=P7.fine_spacing_m,
                          cap=FINE_CAP).d if d0 < P7.trace_need_m else None
    stats = {"calls": 0, "refused": 0, "relieved": 0, "start_d": float(d0), "start_fine": f0, "last": None,
             "ms": 1e3 * (time.perf_counter() - t7)}

    def plane(points):
        if h.scene.table_z is None:
            return np.full(points.shape[:-1], np.inf)
        return support_distance(points, h.scene.table_z, getattr(h.scene, "table_xy", None))

    def arm_check(R, p, s, q_ref, *, reference=False):
        Q, ep, er = cm.rollout(q0, R, p, q_ref, reference=reference)
        # v9 F7 (DECISIONS D34): one FK of the rollout, shared by v8's arm points and the self term (same rows)
        fk9 = rm.fk(rm.full_q(Q, finger))
        W = rm.points_world(rm.full_q(Q, finger), groups=[0], fk=fk9)
        Cw = ck.point_clearance(W, held, unknown=False) - pr      # observed geometry: the hard check
        c = Cw.min(1)
        # unseen space is not refused: the arm crosses it slowly (it lowers the slack the retimer sets speed from)
        cu = (ck.point_clearance(W, held, unknown=True) - pr).min(1)
        cpl = (plane(W) - 0.5 * pr).min(1)          # CP-5's plane rule: sample spacing counts half
        unreach = (ep > cfg["err_p"]) | (er > cfg["err_r"])
        if retreat:
            raw_gap = np.minimum(Q - lim[:, 0], lim[:, 1] - Q)
            lim_min = raw_gap.min(1)
            near_start = np.linalg.norm(p - p[0], axis=1) < zone
            near_start[-1] = False  # even a path ending inside the start zone needs a safe destination
            need_lim = np.where(near_start, max(0.002, min(m_lim, float(lim_min[0]) - 0.001)), m_lim)
            # F5: TRACE may start from a joint pinned at its limit (q5 = +-2.8975): relieve the start-zone need
            need_lim = np.where(near_start, np.minimum(need_lim, float(lim_min[0]) - TRACE_START_RELIEF), need_lim)
            at_lim = lim_min < need_lim
            gap = raw_gap - need_lim[:, None]
        else:
            # Preserve the nominal certificate, including its reported margin and boundary arithmetic.
            gap = np.minimum(Q - cm.lo, cm.hi - Q)
            at_lim = gap.min(1) < at_limit
        jump = np.r_[False, np.abs(np.diff(Q, axis=0)).max(1) > cfg["dq_max"]]
        # v9 F8.3: the arm end floor on the destination only; close is a subset of v8's (kept for the annotation)
        close_v8, close, kept8 = _f8_arm_close(c, cpl, Cw, W, p, zone, m_arm, m_plane, margins,
                                               plane, pr, box8, lim8)
        stats8["calls"] += 1
        stats8["out_of_map_kept"] += int(kept8.sum())
        if not reference and getattr(cm, "_fused_rollout", None) is not None:
            # Numerical acceleration cannot determine the sign of a borderline margin.
            joint_boundary = gap.min(1) if retreat else gap.min(1) - cfg["at_limit"]
            boundaries = [joint_boundary, ep - cfg["err_p"], er - cfg["err_r"],
                          np.abs(np.diff(Q, axis=0)) - cfg["dq_max"]]
            for final_only in (True, False):
                for dist, margin, floor in ((c, m_arm, margins["guard"]["arm"]),
                                            (cpl, m_plane, margins["guard_plane"]["arm"])):
                    valid = np.isfinite(dist)
                    if valid.any():
                        floor_by_sample = _zone_need(margin, dist, p, zone, floor, final_only)
                        boundaries.append(dist[valid] - floor_by_sample[valid])
            if any(np.any(np.abs(row) < 1e-10) for row in boundaries):
                return arm_check(R, p, s, q_ref, reference=True)
        bad = unreach | at_lim | jump | close
        # v9 F7: the self term after every v8 term (its clearance and slack stay v8's: no self term in them)
        t7 = time.perf_counter()
        f7_term = _f7_self_term(sg, P7, rm, Q, finger, f0, d0,
                                stop=int(np.argmax(bad)) if bad.any() else None,   # D34: v8's first refusal
                                fk_rows=fk9)                                       # D34: v8's FK rows
        if not reference and getattr(cm, "_fused_rollout", None) is not None:
            if np.any(np.abs(f7_term.ds - f7_term.need) < 1.e-10):
                return arm_check(R, p, s, q_ref, reference=True)
        v8_bad, bad = bad, bad | f7_term.bad
        _f7_count(stats, f7_term, v8_bad, bad, 1e3 * (time.perf_counter() - t7))
        slack = np.minimum(np.minimum(c, cu) - margins["guard"]["arm"] - margins["perception"],
                           cpl - margins["guard_plane"]["arm"])
        if not bad.any():
            if close_v8.any():
                # v9 F8.3: v8 would have refused this path (OK details are never shown to the agent)
                stats8["relieved"] += 1
                stats8["v8_at_t"].append(float(s[int(np.argmax(close_v8))]))
                return ArmResult(True, Q, None, None, float(min(c.min(), cpl.min())), slack,
                                 {"f8_end_floor": {"samples": int((close_v8 & ~close).sum()),
                                                   "v8_at_t": float(s[int(np.argmax(close_v8))])}})
            return ArmResult(True, Q, None, None, float(min(c.min(), cpl.min())), slack)
        i = int(np.argmax(bad))
        why = ("joint_limit" if at_lim[i] else "unreachable") if unreach[i] else \
            "joint_limit" if at_lim[i] else "discontinuous" if jump[i] else "arm_clearance" if close[i] else \
            "self_collision"                         # v9 F7's self term; with F7 off close[i] always holds here
        if why == "joint_limit":
            j = int(np.argmin(gap[i]))
            detail = {"joint": j + 1, "q": round(float(Q[i, j]), 3), "margin": round(float(gap[i, j]), 3)}
        elif why == "unreachable":
            detail = {"err_p": round(float(ep[i]), 4), "err_r": round(float(er[i]), 4)}
        elif why == "arm_clearance":
            k = int(np.argmin(Cw[i]))
            detail = {"at": np.round(W[i, k], 4).tolist(), "clearance": round(float(min(c[i], cpl[i])), 4),
                      "plane": bool(cpl[i] < c[i])}
        elif why == "self_collision":
            # v9 F7: the closest self pair (d12 metric), its distance, the need and whether the start relief applied
            detail = {"pair": sg.pair_name(int(f7_term.pk[i])), "d": round(float(f7_term.ds[i]), 4),
                      "need": round(float(f7_term.need[i]), 4), "relief": bool(f7_term.relief[i])}
        else:
            detail = {"jump": round(float(np.abs(np.diff(Q, axis=0)).max(1)[i - 1]), 3)}
        return ArmResult(False, Q, why, float(s[i]), float(min(c.min(), cpl.min())), slack, detail)
    arm_check.f7_stats = stats
    arm_check.f8_stats = stats8
    return arm_check


def _f7_ik_prefer(sg, P7, sols, ok, finger, R, p, q_seed, q0, n, reorders):
    """v9 F7 ik_prefer (PLAN step 1 and section 2, F7_DESIGN 2.5 with the corrected index): the JOINT_SLACK solutions
    `ok` (indices into sols, nearest first) in the stable order "self-clear end postures first", i.e.
    ok[argsort(self_d < trace_end_m, kind="stable")] with self_d = d12 (cap trace_end_m) of sols[ok], the request's
    finger opening. Only ok[0] is used, so the other solutions' distances are computed only when the nearest one ends
    in the zone; the answer equals the full stable reorder. When the chosen solution differs from v8's (ok[0]), one
    record is appended to `reorders` (archived as req.meta["f7_ik"]): the call (p, R, q_seed, the start q0,
    n_random), the candidates in v8's order with their self_d, and v8's and F7's choices with theirs. Robot model only."""
    cap = P7.trace_end_m
    d = [sg.distance(np.r_[sols[ok[0]], finger, -finger], cap=cap).d]
    if d[0] >= cap:
        return ok
    d += [sg.distance(np.r_[sols[j], finger, -finger], cap=cap).d for j in ok[1:]]
    order = ok[np.argsort(np.asarray(d) < cap, kind="stable")]
    if order[0] == ok[0]:                                # no self-clear solution: v8's choice stands
        return ok
    k = int(np.flatnonzero(ok == order[0])[0])
    reorders.append({
        "p": np.asarray(p, float).tolist(), "R": np.asarray(R, float).tolist(),
        "q_seed": None if q_seed is None else np.asarray(q_seed, float).tolist(),
        "q0": np.asarray(q0, float)[:7].tolist(), "n_random": int(n), "finger": float(finger), "cap_m": float(cap),
        "ok_index": [int(j) for j in ok], "ok_self_d": [float(x) for x in d],
        "v8_index": int(ok[0]), "chosen_index": int(order[0]),
        "q_v8": np.asarray(sols[ok[0]], float).tolist(), "q_chosen": np.asarray(sols[order[0]], float).tolist(),
        "self_d_v8": float(d[0]), "self_d_chosen": float(d[k])})
    return order


def make_ik_check(h, finger=0.04):
    """TRACE's ik_check for free ends: CP-5's multi-seed IK."""
    lim = h.rm.limits[:7]
    P7, sg = SELF, h.motion.self_guard
    reorders, f7_stats = [], {"checked": 0, "ms": 0.0}

    def ik_check(R, p, q_seed=None):
        # few seeds first; more before an end is given up (a narrow IK query misses postures that exist). Among the
        # solutions, the nearest one that keeps every joint JOINT_SLACK from its limits (the next move starts there)
        q0 = h.rb.q()[:7] if q_seed is None else q_seed
        for n in (8, 32):
            sols = h.rm.solve_ik(R, p, q0, n_random=n, finger=finger)
            if len(sols):
                m = np.minimum(sols - lim[:, 0], lim[:, 1] - sols).min(1)
                ok = np.flatnonzero(m >= JOINT_SLACK)
                if len(ok):
                    t7 = time.perf_counter()
                    ok = _f7_ik_prefer(sg, P7, sols, ok, finger, R, p, q_seed, q0, n, reorders)
                    f7_stats["checked"] += 1
                    f7_stats["ms"] += 1e3 * (time.perf_counter() - t7)
                    return True, sols[ok[0]]
                if n == 32:
                    return True, sols[int(np.argmax(m))]
        return False, None
    ik_check.f7_reorders, ik_check.f7_stats = reorders, f7_stats
    return ik_check
