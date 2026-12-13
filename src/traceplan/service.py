"""TraceService.plan: the contract's single entry point (DESIGN §2.10, TRACE integration.md).

Flow: lint -> compile (start/end clearances, auto standoffs, fusion) -> program tests -> terminal candidates ->
straight-line fast path -> seeds and coupled continuation within budget_ms -> certificate (dense exact check, the
harness's arm check, retiming) -> diagnosis of the best failure (conflict quote, look, no path). Seeded by the
request and logged per call. Pose grouping is requested through meta["pose_search"].
The same compiler, dense certificate, arm callback and retimer serve both search strategies.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .clearance import ENDPOINT_ALLOWANCE

from .certify import certify
from .contract import GROUPS, TraceResponse, contact_exempt, to_jsonable
from .diagnose import auto_standoff, conflict, end_window_term, look_rule, window_flag
from .objective import LEVELS, Objective
from .program import Program, fuse, lint, run_program_tests
from .scene import PlanExactCache, field_distance, probe_field_distance
from .support import support_distance
from .retry_certificate import check_straight_cached, payload_lift
from .search import CFG as SEARCH
from .search import (Cand, contact_companions, continuation, end_test, free_end_candidates, path_seeds,
                     score_candidates)
from .spline import SE3Spline

CFG = {
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "n_dense": 128, "z": 1.64, "search": {},
    "zone_acceptance": False,        # compensate for one sigma at safety endpoints
    "contact_companions": True,      # bind non-target geometry independently
    "clip_standoff": True,           # clamp an automatic standoff to the supplied interval
    "allow_flat_harness_terms": True,
}
FAST_PATH_ENDS = 4          # straight lines certified per request (the kept ends, best first)


class TraceService:
    """Plan one free-space segment using a robot-supplied arm check.

    The numerical backend and certificate settings belong to the service.
    A request may override the endpoint compensation with meta["zone_acceptance"].
    The setting is boolean. Its enabled value adds one acceptance tolerance
    to the compiled safety floor, once, before dense certification.
    meta["pose_search"] selects per-pose ranking and posture retries. Otherwise
    candidate order is preserved, including the precedence of supplied seeds.
    """

    def __init__(self, cfg=None, log_dir=None):
        self.cfg = {**CFG, **(cfg or {})}
        self.scfg = {**SEARCH, **self.cfg["search"]}
        self.device = torch.device(self.cfg["device"])
        if self.cfg.get("gpu_trace"):
            # CUDA fields and graph execution are independent of the optional
            # CPU compiler. The uncompiled corridor has the same seed priority.
            self.scfg["gpu_trace"] = True
            try:
                from .fast_search import warmup
            except (ImportError, AttributeError):
                self.scfg["compiled_corridor"] = False
            else:
                warmup()
                self.scfg["compiled_corridor"] = True
        self.log_dir = None if log_dir is None else Path(log_dir)

    def warmup(self):
        """Prime CUDA search libraries before the episode clock; write no episode records."""
        if not self.cfg.get("gpu_trace") or self.device.type != "cuda" or getattr(self, "_warmed", False):
            return
        from .scene import device_snapshot
        from .synthetic import make_request, standard_scenes, trivial_arm_check
        scene = standard_scenes()["S2"]
        snap = device_snapshot(scene["snap"], self.device)
        req = make_request(scene, budget_ms=60_000)
        _Plan(self, req, snap, trivial_arm_check, None, time.perf_counter()).run()
        torch.cuda.synchronize(self.device)
        self._warmed = True

    def plan(self, request, snapshot, arm_check, ik_check=None):
        if request.mode not in ("trace", "straight"):
            raise ValueError("TRACE mode must be 'trace' or 'straight'")
        t0 = time.perf_counter()
        exact = PlanExactCache(snapshot) if self.cfg.get("cache_exact_queries") else None
        local_snapshot = exact.snapshot() if exact is not None else snapshot
        if self.cfg.get("gpu_trace") and self.device.type == "cuda":
            from .scene import device_snapshot
            local_snapshot = device_snapshot(local_snapshot, self.device)
        resp = _Plan(self, request, local_snapshot, arm_check, ik_check, t0).run()
        if exact is not None:
            resp.stats.update(exact_cache_hits=exact.hits, exact_cache_misses=exact.misses)
        resp.stats["solve_ms"] = (time.perf_counter() - t0) * 1e3
        self._log(request, snapshot, resp)
        return resp

    def _log(self, req, snap, resp):
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        dump_replay = self.cfg.get("dump_replay", True)
        if dump_replay:
            (self.log_dir / "snapshots").mkdir(exist_ok=True)
            f = self.log_dir / "snapshots" / f"v{snap.version}.npz"
            if not f.exists():
                snap.save(f)
        rec = {"time": time.time(),
               "request": {"request_id": req.request_id, "scene_version": req.scene_version, "seed": req.seed,
                           "mode": req.mode, "budget_ms": req.budget_ms, "n_ends": len(req.ends),
                           "n_terms": len(req.terms), "holding": req.holding, "start_p": req.start_p,
                           "tag": req.meta.get("tag")},
               "response": {"result": resp.result, "end_index": resp.end_index, "standoff": resp.standoff,
                            "tube_mm": (resp.valid_while or {}).get("tube_mm"), "quote": resp.quote,
                            "look_at": resp.look_at, "findings": resp.findings, "stats": resp.stats}}
        with open(self.log_dir / "trace.jsonl", "a") as fh:
            fh.write(json.dumps(to_jsonable(rec)) + "\n")
        if dump_replay:
            with open(self.log_dir / f"req_{req.request_id}.pkl", "wb") as fh:
                pickle.dump((replace(req, meta={k: v for k, v in req.meta.items() if not callable(v)}), resp), fh)


def _clean(rows):
    """Report rows for the response: the worst sphere position stays (as "at"), so the caller can name what blocks."""
    out = []
    for r in rows:
        row = {k: v for k, v in r.items() if k != "at_x"}
        if r.get("at_x") is not None:
            row["at"] = np.round(np.asarray(r["at_x"], float), 4).tolist()
        out.append(row)
    return out


def _jsonable_test(d):
    return {k: (np.round(np.asarray(v, float), 4).tolist() if k == "at" else v) for k, v in d.items()}


def _violated(rows):
    return [r for r in rows if r["role"] != "prefer" and r["max_violation"] > 1.0]


def _excess(rows):
    return sum(r["max_violation"] - 1. for r in _violated(rows))


def pose_key(c):
    """Ends with the same pose after standoff, approach, entity and window compile the same program, so their
    search is the same; only the arm check (the posture) tells them apart."""
    r = lambda a: None if a is None else (np.round(np.asarray(a, float), 5) + 0.0).tobytes()    # noqa: E731
    return r(c.R), r(c.p), r(c.approach), c.entity, c.window


def path_key(src):
    """Identity of a seed path: its joint path and grip-site path."""
    h = hashlib.sha1()
    for a in (src.q_path, src.p_path, src.R_path):
        if a is None:
            h.update(b"none")
        else:
            data = np.asarray(a, dtype=np.float64)
            h.update(str(data.shape).encode())
            h.update((data + 0.).tobytes())
    return h.hexdigest()


class _Plan:
    """State of one plan call."""

    def __init__(self, svc, req, snap, arm_check, ik_check, t0):
        self.svc, self.req, self.snap, self.arm, self.ik = svc, req, snap, arm_check, ik_check
        self.cfg, self.dev, self.n_dense = svc.scfg, svc.device, svc.cfg["n_dense"]
        self.deadline = t0 + req.budget_ms / 1e3
        # Request-local streams keep planning independent of other workers and the simulator.
        self.rng = np.random.default_rng(req.seed)
        self.gen = torch.Generator().manual_seed(req.seed)       # CPU draws: identical noise on any device
        self.stats = {"stage": None, "certify_ms": 0.0, "evals": 0, "seeds": 0, "levels_run": 0,
                      "candidates_tried": 0, "budget_exhausted": False,
                      "diagnose_ms": 0.0, "diagnose_probes": 0, "diagnose_evals": 0}
        self.failed_certificates = {} if svc.cfg.get("certify_seed_first") else None
        self.zone_cache = {} if self.cfg.get("gpu_trace") else None
        self.dropped = []                                         # ends that left before any search, and why
        self.start = {"R": np.asarray(req.start_R, float), "p": np.asarray(req.start_p, float)}
        self.levels = [dict(L, K=k) for L, k in zip(LEVELS, self.cfg["k_schedule"])]
        self.allow = req.meta.get("allow_contact", [])

    def resp(self, result, **kw):
        return TraceResponse(self.req.request_id, result, stats=self.stats, **kw)

    # ------------------------------------------------------------------ compile
    def group_clear(self, t, pose, field=field_distance):
        if self.zone_cache is not None and field is field_distance:
            return self.cached_group_clear(t, pose)
        b = self.req.bodies
        sel = np.ones(len(b.radii), bool) if t.args["body"] == "all" else b.groups == GROUPS.index(t.args["body"])
        if not sel.any():
            return None
        x = b.centers[sel] @ pose["R"].T + pose["p"]
        if t.prim == "clearance":
            d = field(self.snap, t.args.get("field"), x)
        else:
            d = support_distance(x, t.args["z"], self.snap.meta.get("table_xy"))
        return float((d - b.radii[sel]).min())

    def cached_group_clear(self, t, pose):
        """One batch of exact field queries for all groups sharing this pose and field in this request."""
        body, spheres = t.args["body"], self.req.bodies
        field = t.args.get("field") or {}
        geometry = (tuple(field.get("exclude", ())), field.get("only"), bool(field.get("unknown")))
        key = (t.prim, t.args.get("z"), geometry, body == "all", pose["R"].tobytes(), pose["p"].tobytes())
        if key not in self.zone_cache:
            groups = [("all", np.arange(len(spheres.radii)))] if body == "all" else [
                (g, np.flatnonzero(spheres.groups == i)) for i, g in enumerate(GROUPS)]
            groups = [(g, ids) for g, ids in groups if len(ids)]
            minima = {}
            if groups:
                # Keep the original group-wise matrix multiplies, concatenate only
                # their query rows, and publish one scalar per original reduction.
                x = np.concatenate([spheres.centers[ids] @ pose["R"].T + pose["p"] for _, ids in groups])
                if t.prim == "clearance":
                    d = field_distance(self.snap, field, x)
                else:
                    d = support_distance(x, t.args["z"], self.snap.meta.get("table_xy"))
                offset = 0
                for g, ids in groups:
                    minima[g] = float((d[offset:offset + len(ids)] - spheres.radii[ids]).min())
                    offset += len(ids)
            self.zone_cache[key] = minima
        return self.zone_cache[key].get(body)

    def program(self, terms, end, contact=None):
        """Measure the zone floors and keep contact companions that tighten an active endpoint constraint."""
        program, flags = fuse(Program(terms, self.req.holding, self.allow), self.snap, self.svc.cfg["z"])
        cfg = self.svc.cfg
        meta = getattr(self.req, "meta", None) or {}
        compensate = meta.get("zone_acceptance", cfg.get("zone_acceptance", False))
        if not cfg.get("contact_companions", True):
            contact = None
        poses = {"c_start": self.start}
        if end is not None:
            poses["c_end"] = end
        out = []
        for t in program.terms:
            if t.prim not in ("clearance", "plane_clearance"):
                out.append(t)
                continue
            if compensate and t.role == "safety":
                # zone_margin adds exactly the tolerance accepted by dense_report.
                sigma = t.args.get("sigma_accept", t.sigma)
                t = replace(t, args=dict(t.args, zone_acceptance=sigma))
            floors = {k: c for k, pose in poses.items() if (c := self.group_clear(t, pose)) is not None}
            out.append(replace(t, args={**t.args, **floors}))
            if contact is None or t.prim != "clearance":
                continue
            cutoff = t.args["margin"] + ENDPOINT_ALLOWANCE - t.args.get("zone_acceptance", 0.0)
            active = {k: c for k, c in floors.items() if c < cutoff}
            if not active:
                continue
            for u in contact_companions(t, self.req.bodies, contact):
                # Probing a few spheres avoids building an excluded SDF for a companion we discard.
                if any(self.group_clear(u, poses[k], probe_field_distance) > c + 1e-6 for k, c in active.items()):
                    own = {k: self.group_clear(u, pose) for k, pose in poses.items()}
                    out.append(replace(u, args={**u.args, **own}))
                    if t.id in flags:
                        flags[u.id] = flags[t.id]
        return replace(program, terms=out), flags

    def candidate(self, i, e):
        a = None if e.approach is None else np.asarray(e.approach, float) / np.linalg.norm(e.approach)
        s, flag, extra = 0.0, None, []
        slide = tuple(e.standoff) if isinstance(e.standoff, (tuple, list)) else None
        if a is not None:
            auto = e.standoff == "auto" or slide is not None
            s = auto_standoff(a, e.entity, self.snap, self.req.margins) if auto else float(e.standoff)
            if slide is not None:
                s = max(s, float(slide[0]))
                if self.svc.cfg["clip_standoff"]:
                    s = min(s, float(slide[1]))
            if e.window is not None:
                flag = window_flag(a, e.entity, e.window, self.snap, self.req.margins)
                extra = [end_window_term(a, e.window, e.entity)]
        R, p = np.asarray(e.R, float), np.asarray(e.p, float) - (0.0 if a is None else s * a)
        q = None if e.q is None else np.asarray(e.q, float)
        test, ik_done = None, False
        if slide is not None and a is not None:
            s, p, q, test, ik_done = self.slide(e, R, a, s, float(slide[1]), q)
        c = Cand(i, R, p, q, a, s, e.entity, e.window, e, flag=flag)
        c.test, c.ik_done = test, ik_done
        held = (self.req.holding,) if self.req.holding else ()
        contact = contact_exempt(self.snap, e.entity, a is not None, held)
        c.program, c.flags = self.program(list(self.req.terms) + extra, c.end(), contact)
        return c

    def slide(self, e, R, a, s0, s_max, q):
        """The hand-off sits where certification ends: from the contact pose back along the approach, the first
        standoff (1 cm steps) whose end pose passes the end test and has an arm posture. Returns (s, p, q, test,
        ik_done); when none passes, the last test (the caller's terminal screen drops the end with its reason)."""
        held = (self.req.holding,) if self.req.holding else ()
        test, last, ik_tries, next_ik = None, None, 0, -np.inf
        for s in np.arange(s0, s_max + 1e-9, 0.01):
            p = np.asarray(e.p, float) - s * a
            test = end_test(self.snap, self.req.bodies, R, p, held, e.entity, contact=True)
            if last is None or not last[3].get("no_posture"):
                last = (float(s), p, q, test, False)
            if not test["ok"] or s < next_ik - 1e-9:
                continue
            if self.ik is None:
                return float(s), p, q, test, False
            ok, q_s = self.ik(R, p, q)
            if ok:
                return float(s), p, q_s, test, True
            # no posture here: two more tries, 4 cm further back each (IK is the costly part of the slide)
            last = (float(s), p, q, dict(test, ok=False, no_posture=True), False)
            ik_tries += 1
            if ik_tries >= 3:
                break
            next_ik = s + 0.04
        if last is None:
            p0 = np.asarray(e.p, float) - s0 * a
            return s0, p0, q, {"ok": False, "reason": "empty_standoff_range"}, False
        return last

    # ------------------------------------------------------------------ helpers
    def objective(self, c, K):
        sp = SE3Spline(self.start["R"], self.start["p"], c.R, c.p, K, pin_end=True, device=self.dev)
        return Objective(c.program, self.snap, self.req.bodies, sp, self.start, c.end(), self.dev,
                         self.cfg["n_eval"], self.req.margins, self.cfg["hard"], self.levels, flags=c.flags,
                         graph_stats=self.stats if self.cfg.get("gpu_trace") and self.dev.type == "cuda" else None), sp

    def certify(self, obj, th, c, rep=None):
        t = time.perf_counter()
        if self.failed_certificates is not None:
            # Only this request and candidate can share a result: the live map, program, endpoint,
            # start joints, and q_reference are then identical. Dense certification evaluates float64.
            sp = obj.spline
            key = (c.index, sp.K, sp.pin_end, sp.phi_max, th.detach().cpu().double().numpy().tobytes())
            if key in self.failed_certificates:
                return self.failed_certificates[key]
        out = certify(obj, th, self.req, c, self.arm, self.n_dense, rep)
        if self.failed_certificates is not None and not out[0]:
            self.failed_certificates[key] = out
        self.stats["certify_ms"] += (time.perf_counter() - t) * 1e3
        arm = out[1].get("arm")
        if not out[0] and arm is not None and not arm.get("ok"):
            self.stats["arm"] = {k: v for k, v in arm.items() if k != "ok"} | {"end": c.index}
        return out

    def certified(self, c, sp, th, cert, stage):
        self.stats["stage"] = stage
        if c.closed:
            self.stats["closed_by_contact"] = c.closed
        if getattr(c, "unseen", None):
            self.stats["end_unseen"] = _jsonable_test(c.unseen)
        tm = cert["timed"]
        return self.resp("certified", timed=tm, spline=sp.to_dict(th), end_index=c.index, end_R=c.R, end_p=c.p,
                         standoff=c.standoff, report=_clean(cert["report"]),
                         valid_while={"scene_version": self.snap.version, "tube_mm": float(tm.tube.max() * 1e3),
                                      "holding": self.req.holding, "start_q": np.asarray(self.req.start_q, float)})

    def provided(self, c):
        if c.src is None or c.src.p_path is None:
            return None, None
        sp = SE3Spline(self.start["R"], self.start["p"], c.R, c.p, self.levels[-1]["K"], device=self.dev)
        return sp, sp.theta_from_path(c.src.p_path, c.src.R_path)

    def close_window(self, c):
        if c.flag and c.flag["uncertainty"] <= self.req.margins.get("look_floor", 0.0):
            c.closed, c.flag = c.flag, None

    def check_straight(self, c):
        obj, sp = self.objective(c, self.levels[0]["K"])
        th = sp.straight_theta()
        shared = getattr(self.req, "_turbo_dense_failures", None)
        if shared is None:
            ok, cert = self.certify(obj, th, c)
        else:
            ok, cert = check_straight_cached(self, obj, th, c, shared)
        self.stats["candidates_tried"] += 1
        if ok:
            return self.certified(c, sp, th, cert, "fast_path"), None
        return None, (c, obj, sp, th, cert["report"])

    def check_provided(self, c, sp, th):
        obj = Objective(c.program, self.snap, self.req.bodies, sp, self.start, c.end(), self.dev,
                        self.cfg["n_eval"], self.req.margins, flags=c.flags)
        ok, cert = self.certify(obj, th, c)
        if ok:
            return self.certified(c, sp, th, cert, "seed")
        return None

    # ------------------------------------------------------------------ flow
    def run(self):
        req, snap = self.req, self.snap
        found = lint(req.terms, snap)
        if found:
            return self.resp("program_error", findings=found)
        keep = int(req.meta.get("keep_ends", self.cfg["G"]))
        grouped = req.meta.get("pose_search")
        # Pose retries need every posture before the first dense check.
        lazy = not grouped and bool(req.ends) and keep > 0 and self.svc.cfg.get("lazy_first_end")
        if req.ends:
            cands = [self.candidate(i, e) for i, e in enumerate(req.ends[:1] if lazy else req.ends)]
            prog, R_t, p_t, a_t = cands[0].program, cands[0].R, cands[0].p, cands[0].approach
        else:
            fe = req.free_end
            ent = snap.entities[fe["entity"]]
            p_t = ent.keypoint("top_center" if fe["relation"] == "above" else "centroid") + [0, 0, fe.get("height", 0)]
            prog, _ = self.program(list(req.terms), None)
            R_t, a_t = self.start["R"], None
        test_device = self.dev if self.cfg.get("gpu_trace") else "cpu"
        found = run_program_tests(prog, snap, lambda: SE3Spline(self.start["R"], self.start["p"], R_t, p_t, 4, False,
                                                                device=test_device, dtype=torch.float64),
                                  req.bodies, self.rng, a_t,
                                  allow_flat_harness_terms=self.svc.cfg["allow_flat_harness_terms"])
        if found:
            return self.resp("program_error", findings=found)
        first_ranked, first_failure = None, None
        if lazy:
            first = cands[0]
            self.close_window(first)
            if not first.flag:
                first_ranked = score_candidates([first], snap, req.bodies, self.start, req.holding, self.ik,
                                                1, self.dropped)
                # Candidate scores are nonnegative and sorting is stable. A zero-scored first end
                # heads the eager ranking regardless of the remaining goals or their slide postures.
                if first_ranked and first.score == 0:
                    resp, first_failure = self.check_straight(first)
                    if resp is not None:
                        self.stats["ends_dropped"] = []
                        self.stats["ends_unscreened"] = len(req.ends) - 1
                        return resp
            cands.extend(self.candidate(i, e) for i, e in enumerate(req.ends[1:], 1))
        if not req.ends:
            cands = []
            for i, (R, p, q) in enumerate(free_end_candidates(req.free_end, prog, snap, req.bodies, self.start,
                                                              req.holding, self.ik, self.gen, self.cfg, self.dev)):
                c = Cand(i, R, p, q, None, 0.0, req.free_end["entity"], None, None)
                c.program, c.flags = self.program(list(req.terms), c.end())
                cands.append(c)
        for c in cands:      # at the perception floor a closer look cannot help: the lateral axis is closed by contact
            self.close_window(c)
        flagged = [c for c in cands if c.flag]
        cands = [c for c in cands if not c.flag]
        if flagged and not cands:
            self.stats["stage"] = "terminal"
            return self.resp("not_certifiable", look_at=flagged[0].flag)
        if first_ranked is not None:
            # Merge in original order before stable sorting: a positive first score can be outranked.
            cands = [c for c in cands if c.index != first.index]
        cands = score_candidates(cands, snap, req.bodies, self.start, req.holding, self.ik, keep, self.dropped)
        if first_ranked is not None:
            cands = sorted(first_ranked + cands, key=lambda c: c.score)[:keep]
        self.stats["ends_dropped"] = [_jsonable_test(d) for d in self.dropped]
        if not cands:
            self.stats["stage"] = "terminal"
            return self.resp("no_path")

        if grouped:
            return self.pose_search(cands, grouped)

        best = None                                   # (cand, obj, spline, theta, rows) of the best failure
        for c in cands[:FAST_PATH_ENDS]:              # fast path: certify the straight line
            if first_failure is not None and c is first_failure[0]:
                failure = first_failure
            else:
                resp, failure = self.check_straight(c)
                if resp is not None:
                    return resp
            best = best or failure
        if req.mode == "straight":
            self.stats["stage"] = "fast_path"
            return self.diagnose(best, search=False)

        searched = None
        warm = req.meta.get("warm_spline")
        # the search gets the whole budget: screening a set of hand-off ends (end test, slide, arm postures) and their
        # straight lines must not starve it (a set of ends is the point of the hand-off, CONTACT_STAGE_PLAN 4.2)
        search_deadline = time.perf_counter() + req.budget_ms / 1e3
        for k, c in enumerate(cands):
            if k and time.perf_counter() >= search_deadline:     # the first candidate certifies at least its seeds
                self.stats["budget_exhausted"] = True
                break
            obj, sp = self.objective(c, self.levels[0]["K"])
            sp_p, th_p = self.provided(c)
            seed_first = sp_p is not None and self.svc.cfg.get("certify_seed_first")
            if seed_first:
                # Preserve the ranking across ends. A later end's seed cannot pre-empt an
                # earlier end's search. A rejected optional probe keeps the original search budget.
                t_probe = time.perf_counter()
                resp = self.check_provided(c, sp_p, th_p)
                if resp is not None:
                    return resp
                search_deadline += time.perf_counter() - t_probe
            if warm is not None and np.linalg.norm(np.asarray(warm["pg"]) - c.p) < 0.01:
                # closed-loop reuse: refit the previous solution from the current start, rerun the last level
                spw, thw = SE3Spline.from_dict(warm)
                Rw, pw = spw.sample_np(thw, np.linspace(0.0, 1.0, 64))
                sp = sp.like(K=self.levels[-1]["K"])
                seeds, kw = sp.theta_from_path(pw, Rw)[None], {"warm": True}
            else:
                seeds, kw = path_seeds(sp, c, snap, req.bodies, self.gen, self.cfg, search_deadline), {}
            prov = None if th_p is None else th_p[None]
            self.stats["seeds"] += len(seeds) + (0 if prov is None else 1)
            sp2, th, J, info = continuation(obj, sp, seeds, self.gen, self.cfg, search_deadline, provided=prov, **kw)
            self.stats["levels_run"] += info["levels_run"]
            if info["levels_run"] < (1 if kw else len(self.levels)) or info["cut"]:
                self.stats["budget_exhausted"] = True
            self.stats["evals"] += obj.evals
            self.stats["candidates_tried"] += 1
            for i in range(len(th)):                  # certify in order of J
                ok, cert = self.certify(obj, th[i], c)
                if ok:
                    return self.certified(c, sp2, th[i], cert, "search")
                searched = searched or (c, obj, sp2, th[i], cert["report"])
            if sp_p is not None and not seed_first:
                resp = self.check_provided(c, sp_p, th_p)
                if resp is not None:
                    return resp
        return self.finish_search(searched or best)

    # ------------------------------------------------------------------ pose search (meta["pose_search"])
    def dense(self, obj, th):
        t = time.perf_counter()
        rep = obj.dense_report(th, self.n_dense)
        self.stats["certify_ms"] += (time.perf_counter() - t) * 1e3
        return rep

    def certify_pose(self, obj, th, group, retry, rep=None):
        """Certify th with the pose's first end. A path that passes the dense check but fails the arm check is
        arm-checked again with up to `retry` more postures of its pose (the dense report is the same).
        -> (ok, cert, cand); a failure returns the first posture's certificate."""
        rep = self.dense(obj, th) if rep is None else rep
        first = None
        for c in group[:1 + retry]:
            ok, cert = self.certify(obj, th, c, rep)
            if ok:
                return True, cert, c
            first = first or cert
            if "arm" not in cert:                 # the dense check failed: the same for every posture
                break
        return False, first, group[0]

    def pose_search(self, cands, opt):
        """The search by pose, for a request with meta["pose_search"] = {seeds, posture_retry, start_slack}:
        1. The ranked ends are grouped by pose (pose_key), in rank order. Each pose gets one straight line and one
           search; the posture retry (certify_pose) covers its other ends.
        2. Straight lines go to the first FAST_PATH_ENDS poses, except those whose ends meta["straight_failed"] lists
           (the straight request on this snapshot failed them). A straight request returns the ends it tried in
           stats["straight_failed"].
        3. Every planner seed is certified before any search, each distinct path once per pose. A certified seed
           is returned at once.
        4. One search per pose, in rank order, with `seeds` seeds, all on one clock: budget_ms counts from the
           start of the call. The first pose always starts; a later one starts only if start_slack times the time
           of the pose before it is left. The clock is also checked inside explore and exploit. A search the clock
           cut certifies its best path only. A finished search certifies its paths in J order, with the posture
           retry on the first that passes the dense check; past the deadline no later path gets an arm check.
        5. The failure report (report_pose): the first searched pose blocked by unseen space only, else the pose
           with the smallest total violation. stats["poses"] lists every searched pose."""
        req, snap = self.req, self.snap
        groups, where = [], {}
        for c in cands:
            k = pose_key(c)
            if k not in where:
                where[k] = len(groups)
                groups.append([])
            groups[where[k]].append(c)
        retry = int(opt.get("posture_retry", 2))
        cfg = dict(self.cfg, H=int(opt.get("seeds", self.cfg["H"])))
        slack = float(opt.get("start_slack", 1.0))
        self.stats["n_poses"] = len(groups)
        best = None                                   # the first failure, until a search has run
        done, tried = {int(i) for i in req.meta.get("straight_failed") or ()}, []
        for g in groups[:FAST_PATH_ENDS]:
            if all(c.index in done for c in g):
                continue
            obj, sp = self.objective(g[0], self.levels[0]["K"])
            th = sp.straight_theta()
            ok, cert, c = self.certify_pose(obj, th, g, retry)
            self.stats["candidates_tried"] += 1
            tried += [x.index for x in g]
            if ok:
                return self.certified(c, sp, th, cert, "fast_path")
            best = best or (g[0], obj, sp, th, cert["report"])
        if req.mode == "straight":
            self.stats["stage"] = "fast_path"
            self.stats["straight_failed"] = tried
            return self.diagnose(best, search=False) if best is not None else self.resp("no_path")

        todo, seen = [], set()                        # each distinct seed path once per pose, in rank order
        for k, g in enumerate(groups):
            for c in g:
                key = None if c.src is None or c.src.p_path is None else (k, path_key(c.src))
                if key is not None and key not in seen:
                    seen.add(key)
                    todo.append(c)
        # A candidate owns a fixed start, pinned endpoint and path for the
        # duration of this request. Reuse its exact fit, never a neighbour's.
        fitted = {}
        def seed(c):
            if c.index not in fitted:
                fitted[c.index] = self.provided(c)
            return fitted[c.index]

        for c in todo:
            if time.perf_counter() >= self.deadline:
                self.stats["budget_exhausted"] = True
                break
            sp_p, th_p = seed(c)
            objp = Objective(c.program, snap, req.bodies, sp_p, self.start, c.end(), self.dev,
                             self.cfg["n_eval"], req.margins, flags=c.flags)
            ok, cert = self.certify(objp, th_p, c)
            if ok:
                return self.certified(c, sp_p, th_p, cert, "seed")
            best = best or (c, objp, sp_p, th_p, cert["report"])

        warm = req.meta.get("warm_spline")
        failures, prev = [], 0.0
        for k, g in enumerate(groups):
            now = time.perf_counter()
            if k and now + slack * prev >= self.deadline:     # it would not finish: do not start it
                self.stats["budget_exhausted"] = True
                break
            self.stats["poses_searched"] = k + 1
            c = g[0]
            obj, sp = self.objective(c, self.levels[0]["K"])
            prov = {path_key(x.src): seed(x)[1] for x in g if x.src is not None and x.src.p_path is not None}
            prov = torch.stack(list(prov.values())) if prov else None
            if warm is not None and np.linalg.norm(np.asarray(warm["pg"]) - c.p) < 0.01:
                spw, thw = SE3Spline.from_dict(warm)
                Rw, pw = spw.sample_np(thw, np.linspace(0.0, 1.0, 64))
                sp = sp.like(K=self.levels[-1]["K"])
                seeds, kw = sp.theta_from_path(pw, Rw)[None], {"warm": True}
            else:
                seeds, kw = path_seeds(sp, c, snap, req.bodies, self.gen, cfg, self.deadline), {}
            self.stats["seeds"] += len(seeds) + (0 if prov is None else len(prov))
            sp2, th, J, info = continuation(obj, sp, seeds, self.gen, cfg, self.deadline, provided=prov, fine=True,
                                            **kw)
            self.stats["levels_run"] += info["levels_run"]
            self.stats["budget_exhausted"] |= info["cut"]
            self.stats["evals"] += obj.evals
            self.stats["candidates_tried"] += 1
            fail, dense_ok = None, False
            for i in range(1 if info["cut"] else len(th)):
                rep = self.dense(obj, th[i])
                passes = not _violated(rep["rows"])
                if passes and dense_ok and time.perf_counter() >= self.deadline:
                    break
                ok, cert, cc = self.certify_pose(obj, th[i], g, 0 if dense_ok or info["cut"] else retry, rep)
                if ok:
                    return self.certified(cc, sp2, th[i], cert, "search")
                dense_ok |= passes
                fail = fail or (c, obj, sp2, th[i], cert["report"], cert.get("arm"))
            prev = time.perf_counter() - now
            failures.append({"group": g, "fail": fail, "levels_run": info["levels_run"], "cut": info["cut"],
                             "ms": prev * 1e3})
        return self.finish_search(self.report_pose(failures), failures)

    def finish_search(self, best, failures=None):
        """After ordinary search fails, try one strict carry detour before diagnosis."""
        self.stats["stage"] = "search"
        if self.req.holding is None or self.stats["budget_exhausted"]:
            return self.diagnose(best, search=True)
        # A one-voxel detour is most likely to suffice for the smallest
        # violation. Keep rank order for ties and diagnosis independent of
        # this choice. Only the first eligible detour gets a certificate.
        start = time.perf_counter()
        paths = [f["fail"][:5] for f in failures] if failures else [best]
        for c, obj, sp, th, rows in sorted(paths, key=lambda p: _excess(p[4])):
            if time.perf_counter() >= self.deadline:
                return self.diagnose(best, search=True)
            trial = payload_lift(self.req, self.snap, obj, sp, th, rows)
            if trial is not None:
                break
        else:
            return self.diagnose(best, search=True)
        if time.perf_counter() >= self.deadline:
            return self.diagnose(best, search=True)
        # Never reuse the failed report or arm result for the altered spline.
        rep = self.dense(obj, trial)
        prior_arm = self.stats.get("arm")
        response, status = None, "deadline"
        if time.perf_counter() < self.deadline:
            ok, cert = self.certify(obj, trial, c, rep)
            if ok and time.perf_counter() < self.deadline:
                response = self.certified(c, sp, trial, cert, "search")
            status = "certified" if ok else cert["reason"]
        end = time.perf_counter()
        self.stats["payload_lift"] = dict(end=c.index, status=status if end < self.deadline else "deadline",
                                          ms=(end - start) * 1e3)
        if response is not None and end < self.deadline:
            return response
        # A failed auxiliary path must not replace the original failure.
        if prior_arm is None:
            self.stats.pop("arm", None)
        else:
            self.stats["arm"] = prior_arm
        return self.diagnose(best, search=True)

    def report_pose(self, failures):
        """The failure the response reports: the first searched pose whose best path is blocked by unseen space only
        (every violated term's field includes unknown space; the harness can look there or cross it slowly), else
        the pose with the smallest total violation (sum of max_violation - 1 over the violated terms; an arm
        rejection has none). stats["poses"] lists every searched pose; stats["arm"] is the reported pose's arm
        rejection, when it has one."""
        def unseen_only(f):
            c, rows = f["fail"][0], f["fail"][4]
            unk = {t.id for t in c.program.terms if (t.args.get("field") or {}).get("unknown")}
            bad = _violated(rows)
            return bool(bad) and all(r["term"] in unk for r in bad)

        def total(f):
            return _excess(f["fail"][4])

        poses = []
        for f in failures:
            bad, arm = _violated(f["fail"][4]), f["fail"][5]
            poses.append({"ends": [c.index for c in f["group"]], "levels_run": f["levels_run"], "cut": f["cut"],
                          "ms": round(f["ms"], 1), "blocked_by": "terms" if bad else "arm",
                          "terms": [r["term"] for r in bad][:4], "violation": round(total(f), 3),
                          "unseen_only": unseen_only(f), "arm": None if arm is None else arm.get("reason")})
        self.stats["poses"] = poses
        pick = next((f for f, p in zip(failures, poses) if p["unseen_only"]), None) or min(failures, key=total)
        arm = pick["fail"][5]
        if arm is not None and not arm.get("ok"):
            self.stats["arm"] = {k: v for k, v in arm.items() if k != "ok"} | {"end": pick["fail"][0].index}
        return pick["fail"][:5]

    def diagnose(self, best, search):
        """Keep failure analysis within the original absolute request deadline."""
        start = time.perf_counter()
        response = self._diagnose(best, search) if start < self.deadline else None
        end = time.perf_counter()
        self.stats["diagnose_ms"] = (end - start) * 1e3
        if response is None or end >= self.deadline:
            # Incomplete advice must never trigger a relaxed retry or a camera move.
            self.stats.update(stage="budget", budget_exhausted=True)
            self.stats.pop("look_rule_f8", None)
            self.stats.pop("arm", None)
            return self.resp("no_path")
        return response

    def _diagnose(self, best, search):
        c, obj, sp, th, rows = best
        if self.stats["budget_exhausted"]:
            return self.resp("no_path", report=_clean(rows), end_index=c.index)
        if search and any(r["role"] != "prefer" and r["max_violation"] > 1.0 for r in rows):
            quotes = conflict(obj, sp, th, rows, self.gen, self.cfg, self.n_dense,
                              deadline=self.deadline, stats=self.stats)
            if quotes is None:
                return None
            if quotes:
                return self.resp("conflict", quote=quotes, report=_clean(rows), end_index=c.index)
        # v9 F8 (PE-14): the request meta key look_exclude_held (only from a zone_guard_align harness) keeps the held
        # entity out of look_rule; stats["look_rule_f8"] records v8's answer when the two differ (audit only)
        held = self.req.holding if (self.req.meta or {}).get("look_exclude_held") else None
        if held:
            look = look_rule(rows, self.snap, self.req.margins, (held,))
            v8 = look_rule(rows, self.snap, self.req.margins)
            if (v8 or {}).get("entity") != (look or {}).get("entity"):
                self.stats["look_rule_f8"] = {"held": held, "v8_entity": (v8 or {}).get("entity"),
                                              "v8_term": (v8 or {}).get("term"), "entity": (look or {}).get("entity"),
                                              "result": "not_certifiable" if look else "no_path"}
        else:
            look = look_rule(rows, self.snap, self.req.margins)
        if look is not None:
            return self.resp("not_certifiable", look_at=look, report=_clean(rows), end_index=c.index)
        return self.resp("no_path", report=_clean(rows), end_index=c.index)
