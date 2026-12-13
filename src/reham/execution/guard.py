"""Certified waypoint, endpoint and braking clearance rules for all drives."""
from __future__ import annotations

from copy import copy
from .finger import StaticFingerCover, check_sweep
from .limit_pin import StartPinGuard
from .motion import collision_surface
from .trace_body import LoadSnapshot, load_snapshot, payload_spheres
from dataclasses import dataclass, field
from traceplan.clearance import DEFAULT_TRACKING, endpoint_floor

import numpy as np
from traceplan.contract import GROUPS
from traceplan.support import support_distance

GUARD = {"joint_margin": 0.01}


@dataclass
class _BrakeReference:
    """Freeze the stop origin and retain additional observed load geometry until stopped."""

    launch: dict
    R: np.ndarray
    p: np.ndarray
    known: set
    load: LoadSnapshot | None = None
    extra: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))
    floor: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    minimum_margin_m: float = np.inf


def f8_box(snap):
    """v9 F8 zone_guard_align (DECISIONS D21): the scene map box (lo, hi) of a snapshot (its grids' extent), or None."""
    origin, occ = getattr(snap, "origin", None), getattr(snap, "occ", None)
    if origin is None or occ is None:
        return None
    lo = np.asarray(origin, float)
    return lo, lo + float(snap.res) * np.asarray(np.shape(occ), float)


def f8_out_depth(pts, box):
    """v9 F8 (D21): Euclidean distance (m) of points (..., 3) outside the box (lo, hi); 0 inside."""
    lo, hi = box
    pts = np.asarray(pts, float)
    return np.linalg.norm(np.maximum(np.maximum(lo - pts, 0.0), np.maximum(pts - hi, 0.0)), axis=-1)


def f8_depth_limit(W0, box, align):
    """v9 F8 (D21, out_of_map): the out-of-box depth up to which an arm point gets F8.3's relaxed need. None: no limit
    ("as_designed"); 0.0: inside the box only ("in_map_only"); "no_deeper": the deepest out-of-box arm point at the
    request's start (W0: its arm points at req.start_q) + map_excursion_tol_m. -inf when no box is known: every arm
    point keeps v8's rule (the conservative reading)."""
    if align.out_of_map == "as_designed":
        return None
    if align.out_of_map not in ("no_deeper", "in_map_only"):
        raise ValueError(f"zone_guard_align: unknown out_of_map rule {align.out_of_map!r}")
    if box is None:
        return -np.inf
    if align.out_of_map == "in_map_only":
        return 0.0
    W0 = np.asarray(W0, float).reshape(-1, 3)
    return (float(f8_out_depth(W0, box).max()) if len(W0) else 0.0) + align.map_excursion_tol_m


class StepGuard(StartPinGuard):
    """Per-step guard of one certified execution (built from its request, snapshot and timed path)."""

    def __init__(self, h, snap, req, timed, ladder, zone, cfg=GUARD, contact=None, align=DEFAULT_TRACKING, pin=None,
                 self_check=None):
        """contact: the entity whose clearance the certified end waived for the fingers (contract.contact_exempt).
        The fingers then get a second check without it, with its own end floors, as the certificate's zone-rule
        companions (traceplan.search.contact_companions): the fingers' overlap with the entity, which floors their
        check with everything near the end, no longer floors their distance to anything else.
        align sets the allowance relative to the local certified path.
        A measured joint target and a self-distance model permit bounded
        breakaway grace on an eligible departure."""
        self.rm, self.exact, self.zone, self.cfg = h.rm, snap.exact, zone, cfg
        self._h = h
        self.arm_exact = getattr(snap, "upstream_exact", self.exact)
        b = req.bodies
        self.c, self.r, self.g = b.centers, b.radii, b.groups
        self.names = [GROUPS[i] for i in np.unique(self.g)]
        self.contact = contact if "finger" in self.names else None
        # A pure rigid test rig may have no articulated finger samples.
        fingers = self.rm.points.group == 2
        self.rb = h.rb
        self._finger_cover = StaticFingerCover(self.rm) if "finger" in self.names and np.any(fingers) else None
        if self._finger_cover is not None:
            self._finger_radius = self.rm.points.radius[fingers]
        self.base = {n: n for n in self.names}          # check name -> the group whose guard distances it uses
        if self.contact is not None:
            self.base[f"finger_except_{self.contact}"] = "finger"
        self.arm = self.rm.points.group == 0
        self.pr = h.checker.pr[self.arm]
        self.tz, self.table_xy = snap.table_z, getattr(snap, "meta", {}).get("table_xy")
        self.guard, self.plane = ladder["guard"], ladder["guard_plane"]
        self.ends = (timed.p[0], timed.p[-1])
        self.lim = self.rm.limits[:7]
        q_plan, q_init = timed.q[0][:7], h.rb.q()[:7]
        self.j0 = min(float(np.minimum(q - self.lim[:, 0], self.lim[:, 1] - q).min())
                      for q in (q_plan, q_init))
        # Endpoint clearances used for the certificate's local relaxations.
        self.at_ends = [self._clear(R, p, q) for R, p, q in ((timed.R[0], timed.p[0], timed.q[0]),
                                                            (timed.R[-1], timed.p[-1], timed.q[-1]))]
        self.align = align
        self.index_aware = align is not None        # run_timed passes the step index only to index-aware guards
        if align is not None:
            self._f8_init(snap, req, timed)
        self.pin = pin
        if pin is not None:
            self._f9_init(h, req, timed, self_check)

    def _f8_init(self, snap, req, timed):
        """v9 F8 state (PLAN 1.4; F8_DESIGN 2.4 (1)): the timed path, the plan-clearance cache seeded with the ends, the
        buffered records (logged by tracemotion after the run) and their summary counters; D21's map box and arm depth
        limit (the request's start: req.start_q, else the plan's first sample)."""
        A = self.align
        self._timed, self._K = timed, len(timed.p)
        self._plan = {0: self.at_ends[0], self._K - 1: self.at_ends[1]}   # sample -> _clear() of the plan
        self.f8_events = []                     # relief / zone_stop records, logged by tracemotion._log_f8
        self.f8_stats = {"zone_steps": 0, "relieved_steps": 0, "bound_binds": 0, "min_margin_f8_m": None,
                         "min_margin_v8_m": None, "max_deficit_m": None, "out_of_map_kept": 0}
        self._f8_box, self._f8_lim = None, None
        if A.arm_end_floor_final_only:
            self._f8_box = f8_box(snap)
            q0 = getattr(req, "start_q", None)
            q0 = timed.q[0] if q0 is None else q0
            W0 = self.rm.points_world(self.rm.full_q(np.asarray(q0, float)[None, :7]), groups=[0])[0]
            self._f8_lim = f8_depth_limit(W0, self._f8_box, A)

    def _exact(self, x):
        """Observed geometry only: unseen space is crossed slowly with the contact detector on (DESIGN §3.4 as changed
        by CONTACT_STAGE_PLAN 4.2.4), so the guard must not stop a certified slow crossing at its border."""
        return self.exact(x, (), False)

    def _clear(self, R, p, q):
        """Group -> (scene clearance, table clearance) at one pose (spheres) and joint configuration (arm)."""
        x = p + self.c @ R.T
        cs = self._exact(x) - self.r
        zs = support_distance(x, self.tz, self.table_xy) - self.r
        out = {n: (cs[self.g == GROUPS.index(n)].min(), zs[self.g == GROUPS.index(n)].min()) for n in self.names}
        if self.contact is not None:            # the fingers without the waived entity (table: checked above)
            f = self.g == GROUPS.index("finger")
            out[f"finger_except_{self.contact}"] = ((self.exact(x[f], (self.contact,), False) - self.r[f]).min(),
                                                    np.inf)
        W = self.rm.points_world(self.rm.full_q(np.asarray(q, float)[None, :7]), groups=[0])[0]
        out["arm"] = ((self.arm_exact(W, (), False) - self.pr).min(), (support_distance(W, self.tz, self.table_xy) - 0.5 * self.pr).min())
        return out

    def _finger_clearances(self, points, radii):
        """Match the request's static, support and contact-companion channels."""
        scene = self._exact(points) - radii
        plane = support_distance(points, self.tz, self.table_xy) - radii
        mask = (scene < self.guard["finger"]) | (plane < self.plane["finger"])
        result = {"finger": (scene.min(), plane.min())}
        if self.contact is not None:
            other = self.exact(points, (self.contact,), False) - radii
            result[f"finger_except_{self.contact}"] = (other.min(), np.inf)
            mask |= other < self.guard["finger"]
        return result, mask

    def _observed_clear(self, R, p, q):
        """Keep the certified hand and also test the full measured linkage."""
        current = self._clear(R, p, q)
        if self._finger_cover is not None and len(q) >= 9:
            points = self.rm.points_world(np.asarray(q)[None], groups=(2,))[0]
            measured, _ = self._finger_clearances(points, self._finger_radius)
            for name, pair in measured.items():
                current[name] = tuple(np.minimum(current[name], pair))
        return current

    def preview_fingers(self, q, predicted, grip, k=None, *, path=None, brake_reference=None):
        """Verify the native motor interval at all arm poses, without consuming F8/F9 state."""
        if self._finger_cover is None:
            return None
        if len(q) < 9 or grip is None or not hasattr(self.rb, "finger_bounds"):
            return {"group": "finger", "reason": "missing_finger_evidence"}
        trial = self._trial()

        def check(points, radii, site, excursion):
            # Use zone allowances only if the entire reviewed span is inside.
            near = [np.linalg.norm(site - end) + excursion < self.zone for end in self.ends]
            cur, mask = self._finger_clearances(points, radii)
            hit = trial._review_clearances(cur, near, k, q, brake_reference)
            if hit is None:
                return None, None
            return dict(hit, source="native_finger_sweep"), mask if mask.any() else None

        return check_sweep(self.rm, self.rb, q, predicted, grip, self.rb.dt_s, check,
                           static_cover=self._finger_cover, arm_path=path)

    # ------------------------------------------------------------------ v9 F8 zone_guard_align (PLAN step 2)
    def _plan_clear(self, i):
        """F8: _clear() of the certified timed sample i (lazy; each zone sample costs one _clear)."""
        c = self._plan.get(i)
        if c is None:
            T = self._timed
            c = self._plan[i] = self._clear(T.R[i], T.p[i], T.q[i])
        return c

    def _f8_zc(self, n, j, near, k1, f83=True):
        """F8: the zone contract Zc of check (n, j) (F8_DESIGN 2.2) and its anchor clearance (the clearance of the zone
        end(s) Zc follows; both ends in the overlap). For the arm in the end zone Zc is v8's end floor (the guard),
        except (F8.3, f83) inside the start zone before the final sample."""
        g = self.base.get(n, n)
        base = (self.guard[g], self.plane[g])[j]
        zc, anchor = base, np.inf
        if near[0]:
            zc = min(zc, endpoint_floor(self.at_ends[0][n][j]))
            anchor = self.at_ends[0][n][j]
        if near[1]:
            anchor = min(anchor, self.at_ends[1][n][j])
            if n == "arm" and (not f83 or not near[0] or k1 == self._K - 1):
                zc = base
            else:
                zc = min(zc, endpoint_floor(self.at_ends[1][n][j]))
        return float(zc), float(anchor)

    def _f8_contract(self, zc, p_win, anchor):
        """F8: need = min(Zc, max(P - a, Zc - b)) (F8_DESIGN 2.2). Only with an explicit positive_anchor_floor_m (None,
        the default, disables it: DECISIONS D46): need >= min(Zc, floor) when the anchor clearance is > 0 (physics
        m8). Returns (need, bound, clamped); bound: P - a < Zc - b (the bound binds)."""
        from traceplan.clearance import zone_floor
        return zone_floor(zc, p_win, anchor, self.align)

    def _f8_arm_split(self, q, j):
        """F8 (D21): the measured arm points' clearances (check j: scene or table) split into the points that may take
        F8.3's need and those deeper outside the map than allowed: ((min, mask) shallow, (min, mask) deep)."""
        W = self.rm.points_world(self.rm.full_q(np.asarray(q, float)[None, :7]), groups=[0])[0]
        v = self.arm_exact(W, (), False) - self.pr if j == 0 else \
            support_distance(W, self.tz, self.table_xy) - 0.5 * self.pr
        if self._f8_box is None or not np.isfinite(self._f8_lim):
            deep = np.ones(len(W), bool)
        else:
            deep = f8_out_depth(W, self._f8_box) > self._f8_lim
        return (float(v[~deep].min()) if (~deep).any() else np.inf), (float(v[deep].min()) if deep.any() else np.inf)

    def _f8_check(self, n, j, val, need_v8, near, k, k1, zone, q):
        """F8 (F8_DESIGN 2.4 (3)): one in-zone check under the zone contract. Returns (stop dict or None, relieved)."""
        A = self.align
        name = n if j == 0 else "plane_" + n
        lo, hi = max(k1 - A.window, 0), min(k1 + A.window, self._K - 1)
        vals = [float(self._plan_clear(i)[n][j]) for i in range(lo, hi + 1)]
        i_min = int(np.argmin(vals))
        p_win = vals[i_min]
        zc, anchor = self._f8_zc(n, j, near, k1)
        if n == "arm" and not A.arm_end_floor_final_only:
            # F8.3 sub-toggle off (PLAN test 17): the arm keeps v8's need; the hand groups keep F8.1
            zc, need, bound, clamped = float(need_v8), float(need_v8), False, False
            cand = [(float(val), need, zc, bound, clamped)]
        else:
            need, bound, clamped = self._f8_contract(zc, p_win, anchor)
            cand = [(float(val), need, zc, bound, clamped)]
            if n == "arm" and self._f8_lim is not None and zc < self._f8_zc(n, j, near, k1, f83=False)[0]:
                # D21: where F8.3 lowers the arm's Zc, arm points deeper outside the map than the start (+ tol) keep
                # v8's need (PLAN test 20; the toggle-off rule of test 17 for those points)
                v_sh, v_dp = self._f8_arm_split(q, j)
                if np.isfinite(v_dp):
                    cand = [c for c in ((v_sh, need, zc, bound, clamped),
                                        (v_dp, float(need_v8), float(need_v8), False, False)) if np.isfinite(c[0])]
                    if need <= v_dp < need_v8:
                        self.f8_stats["out_of_map_kept"] += 1
        # the binding pair: a violated one with the largest deficit, else the pair holding the smallest clearance
        viol = [c for c in cand if c[0] < c[1]]
        val_r, need, zc, bound, clamped = min(viol, key=lambda c: c[0] - c[1]) if viol else min(cand, key=lambda c: c[0])
        st = self.f8_stats
        margin = min(c[0] - c[1] for c in cand)
        st["min_margin_f8_m"] = margin if st["min_margin_f8_m"] is None else min(st["min_margin_f8_m"], margin)
        m8 = float(val) - float(need_v8)
        st["min_margin_v8_m"] = m8 if st["min_margin_v8_m"] is None else min(st["min_margin_v8_m"], m8)
        dfc = p_win - float(val)
        st["max_deficit_m"] = dfc if st["max_deficit_m"] is None else max(st["max_deficit_m"], dfc)
        st["bound_binds"] += bound
        rec = {"k": int(k), "k1": int(k1), "check": name, "zone": zone, "need_v8": float(need_v8), "need": need,
               "zone_need": zc, "plan_clearance": p_win, "plan_index": lo + i_min, "bound": bound,
               "anchor_c": anchor, "anchor_clamped": clamped, "plan_ahead": lo + i_min == k1 + 1}
        if viol:
            out = {"group": name, "clearance": val_r, "need": need, "zone": zone, "need_v8": float(need_v8),
                   "plan_clearance": p_win, "allowance": A.tracking_allowance_m}
            self.f8_events.append({"kind": "zone_stop", **rec, "clearance": val_r,
                                   "allowance": A.tracking_allowance_m})
            return out, False
        if val < need_v8:
            self.f8_events.append({"kind": "relief", **rec, "clearance": float(val)})
            return None, True
        return None, False

    def brake_reference(self, q):
        Rs, ps = self.rm.site_pose(self.rm.full_q(np.asarray(q)[None, :7]))
        held = self.g == GROUPS.index("payload")
        known = set(map(tuple, np.column_stack((self.c[held], self.r[held]))))
        origin = _BrakeReference(self._observed_clear(Rs[0], ps[0], q), Rs[0].copy(), ps[0].copy(), known)
        self._extend_brake(origin)
        return origin

    def _payload_clearance(self, rows, R, p):
        world = rows[:, :3] @ R.T + p
        plane = support_distance(world, self.tz, self.table_xy)
        return np.column_stack((self._exact(world), plane)) - rows[:, 3, None]

    def _extend_brake(self, origin):
        """Keep both versions when a fresh observation expands or moves a held surface."""
        load = load_snapshot(self._h)
        if origin.load == load:
            return
        origin.load = load
        attached = getattr(self._h.checker, "attached", None)
        spheres = load.envelope()
        if attached is not None and len(collision_surface(attached)):
            native = payload_spheres(attached)
            spheres = native if spheres is None else native + spheres
        if spheres is None:
            return
        rows = np.column_stack((spheres.centers, spheres.radii))
        new = rows[[tuple(row) not in origin.known for row in rows]]
        if not len(new):
            return
        # Independent floors prevent one already tight sample from excusing a
        # second point approaching a wall. New surfaces have no certified end zone.
        measured = self._payload_clearance(new, origin.R, origin.p)
        floors = np.minimum(measured - 1e-9, [self.guard["payload"], self.plane["payload"]])
        origin.extra = np.vstack((origin.extra, new))
        origin.floor = np.vstack((origin.floor, floors))
        origin.known.update(map(tuple, new))

    def _brake_payload_hit(self, origin, R, p):
        self._extend_brake(origin)
        if not len(origin.extra):
            return
        clearance = self._payload_clearance(origin.extra, R, p)
        margin = clearance - origin.floor
        margin[np.isnan(margin)] = -np.inf
        index = np.unravel_index(margin.argmin(), margin.shape)
        origin.minimum_margin_m = min(origin.minimum_margin_m, float(margin[index]))
        if margin[index] < 0:
            return {"group": "payload" if index[1] == 0 else "plane_payload",
                    "clearance": float(clearance[index]), "need": float(origin.floor[index]),
                    "source": "brake_observed_payload"}

    def _trial(self):
        trial = copy(self)
        if self.pin is not None:
            trial.f9_free = self.f9_free.copy()
            trial._f9_event = lambda *args, **kw: None
        if self.align is not None:
            trial.f8_events, trial.f8_stats = [], self.f8_stats.copy()
        return trial

    def preview(self, q, k):
        """Use the same test without consuming measured-step grace, logging or freeing a pin."""
        trial = self._trial()
        hit = StepGuard.check(trial, q, k)
        self.f9_preview_waived = trial.f9_waived if hit is None and self.pin is not None else ()
        return hit

    def check(self, q, k=None, *, brake_reference=None):
        """None when the measured configuration is clear, else {group, clearance, need} of the first violation.
        k: run_timed's loop index, passed only to an index-aware guard (v9 F8: in a zone the need follows the certified
        plan near k1 = min(k + 1, K - 1); a stop then also carries zone, need_v8, plan_clearance and allowance)."""
        q_in = q                                    # v9 F9: the full reading (fingers) for the self distance
        q = np.asarray(q, float)[:7]
        Rs, ps = self.rm.site_pose(self.rm.full_q(q[None]))
        near = [np.linalg.norm(ps[0] - e) < self.zone for e in self.ends]
        jgap = float(np.minimum(q - self.lim[:, 0], self.lim[:, 1] - q).min())
        jneed = self.cfg["joint_margin"]
        if near[0]:
            jneed = min(jneed, max(0.001, self.j0 - 0.001))
        if brake_reference is not None:
            # Joint stopping distance is checked on the complete actuator rollout.
            if hit := self._brake_payload_hit(brake_reference, Rs[0], ps[0]):
                return hit
        elif self.pin is not None:                  # v9 F9 PE-12: relief only where v8's rule fails (PLAN 1.4)
            bad = self._f9_joint(np.asarray(q_in, float), q, jneed, near)
            if bad is not None:
                return bad
        elif jgap < jneed:
            return {"group": "joint_limit", "clearance": float(jgap - jneed), "need": 0.0}
        cur = self._observed_clear(Rs[0], ps[0], q_in)
        return self._review_clearances(cur, near, k, q, brake_reference)

    def _review_clearances(self, cur, near, k, q, brake_reference):
        f8 = self.align is not None and k is not None and (near[0] or near[1])
        if f8:
            k1 = min(k + 1, self._K - 1)
            zone = "both" if near[0] and near[1] else "start" if near[0] else "end"
            self.f8_stats["zone_steps"] += 1
            relieved = False
        for n, (cs, zs) in cur.items():
            g = self.base.get(n, n)
            for val, need, j in ((cs, self.guard[g], 0), (zs, self.plane[g], 1)):
                if near[0]:
                    need = min(need, endpoint_floor(self.at_ends[0][n][j]))
                if near[1]:
                    if n == "arm":
                        need = (self.guard[n], self.plane[n])[j]
                    else:
                        need = min(need, endpoint_floor(self.at_ends[1][n][j]))
                if brake_reference is not None:
                    need = min(need, brake_reference.launch[n][j] - 1e-9)
                if f8 and np.isfinite(val):
                    # v9 F8: the zone contract replaces v8's comparison (F8_DESIGN 2.4 (3)); need is v8's need here
                    out, rel = self._f8_check(n, j, val, need, near, k, k1, zone, q)
                    if out is not None:
                        return out
                    relieved = relieved or rel
                    continue
                if val < need:
                    return {"group": n if j == 0 else "plane_" + n, "clearance": float(val), "need": float(need)}
        if f8 and relieved:
            self.f8_stats["relieved_steps"] += 1
        return None
