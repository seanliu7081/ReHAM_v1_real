"""Deadline-bounded joint-space routes. Only TRACE can certify a proposed seed."""
from contextlib import contextmanager
from copy import copy
from inspect import signature
import signal
import threading
import time

import numpy as np

from .motion import Planner, densify
from .trace_ik import ArmIK

TRANSIT = {
    "arm": 0.02,
    "palm": 0.02,
    "finger": 0.015,
    "payload": 0.015,
    "plane_arm": 0.03,
    "plane_palm": 0.02,
    "plane_finger": 0.015,
    "plane_payload": 0.012,
}
NEAR = {
    "arm": 0.008,
    "palm": 0.008,
    "finger": 0.004,
    "payload": 0.004,
    "plane_arm": 0.015,
    "plane_palm": 0.008,
    "plane_finger": 0.002,
    "plane_payload": 0.001,
}


class _SeedExpired(Exception):
    """Abort an optional planner seed. TRACE still has to certify every route."""


def _check(deadline):
    if time.perf_counter() >= deadline:
        raise _SeedExpired


@contextmanager
def _seed_watchdog(deadline):
    """Bound a slow native IK/clearance call as well as the planner's Python loops."""
    # The main thread can bound native calls. Worker threads check the same
    # deadline between batches and discard any late answer.
    arm = threading.current_thread() is threading.main_thread() and not signal.getitimer(signal.ITIMER_REAL)[0]
    if arm:
        previous = signal.getsignal(signal.SIGALRM)

        def expired(signum, frame):
            raise _SeedExpired

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, deadline - time.perf_counter()))
    try:
        yield
    finally:
        if arm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


class SeedPlanner(Planner):
    """One local planner for one seed attempt; relaxation never leaks into the episode planner."""

    def __init__(self, source, deadline):
        checker = copy(source.ck)
        # Native near-field preparation updates multiple cache fields. A timeout
        # must never expose a half-built seed cache to certification or execution.
        if hasattr(checker, "near"):
            checker.near = copy(checker.near)
            # Large-query compilation belongs outside the seed's hard wall-clock deadline.
            checker.near.use_cell_candidates = False
            checker.near._struct = checker.near._struct.copy()
        # Do not advance the episode random stream until this attempt succeeds.
        rng = copy(source.rng)
        super().__init__(checker, rng=rng, log=source.log)
        self.deadline = deadline
        self.batch_size = 32
        self.checked_path = None
        self._lift_cache = None

    def plan(self, *args, **kwargs):
        # The shared solve_ik starts a fresh default_rng(0) on every call.
        # A custom solver may advance its own RNG even for identical requests.
        if (getattr(getattr(self.rm, "solve_ik", None), "__func__", None) is ArmIK.solve_ik
                and getattr(getattr(self.rm, "ik", None), "__func__", None) is ArmIK.ik):
            self._lift_cache = {}
        try:
            return super().plan(*args, **kwargs)
        finally:
            self._lift_cache = None

    def path_ok(self, path, margins, exclude=(), finger=.04, max_step=.03):
        # RRT extend/connect, direct/lift routes and shortcut all pass here.
        # Limit each indivisible FK and exact-distance batch. Preserve the
        # original set of samples and both start/goal margin relaxations.
        _check(self.deadline)
        dense = densify(path, max_step)
        for start in range(0, len(dense), self.batch_size):
            _check(self.deadline)
            group = dense[start:start + self.batch_size]
            good, _, _ = self._check_dense(group, margins, exclude, finger)
            _check(self.deadline)
            if not good:
                return False, None, dense
        return True, None, dense

    def rrt_connect(self, *args, **kwargs):
        _check(self.deadline)
        kwargs["time_budget"] = self.deadline - time.perf_counter()
        return super().rrt_connect(*args, **kwargs)

    def shortcut(self, path, margins, exclude=(), finger=.04, iters=40):
        self.checked_path = np.asarray(path)
        points = list(self.checked_path)
        # Same scene, margins and payload for this one shortcut. Draw all pairs
        # in order, but don't recheck a known blocked edge on an unchanged path.
        rejected = set()
        for _ in range(iters):
            _check(self.deadline)
            if len(points) < 3:
                break
            points = self._shortcut_step(points, margins, exclude, finger, rejected)
            if len(points) < len(self.checked_path):
                self.checked_path = np.asarray(points)
        return self.checked_path

    def _lift_ik(self, R, p, q, finger, deadline):
        _check(self.deadline)
        if self._lift_cache is None:
            return super()._lift_ik(R, p, q, finger, deadline)
        # A lift shared by different goals often starts at the exact same pose.
        # Reuse only IK solutions. Every proposed route still goes through path_ok.
        key = R.tobytes(), p.tobytes(), q.tobytes(), np.asarray(finger).tobytes()
        if key not in self._lift_cache:
            solutions = super()._lift_ik(R, p, q, finger, deadline)
            _check(self.deadline)  # Never cache a solve stopped by its deadline.
            self._lift_cache[key] = solutions
        return self._lift_cache[key]

    def lift_route(self, *args, **kwargs):
        _check(self.deadline)
        if "deadline" in signature(self.rm.solve_ik).parameters:
            kwargs["deadline"] = self.deadline
        return super().lift_route(*args, **kwargs)


def add_seeds(tm, ends, finger, seed_goal, goal_near):
    """Apply one deadline to setup, all routes, RRT and post-processing combined."""
    started = time.perf_counter()
    h = tm.h
    budget_s = min(tm.cfg["seed_budget_s"], tm.remaining_ms() / 1000.)
    if budget_s <= .025:
        return
    deadline = started + budget_s
    pairs = ([(ends[0], np.asarray(seed_goal, float))] if seed_goal is not None else
             [(e, np.asarray(e.q, float)) for e in ends if e.q is not None])
    if not pairs:
        return
    goals = [g for _, g in pairs]
    q0 = h.rb.q()[:7]
    # Reserve a small tail for turning any checked joint path into a TRACE seed.
    planner = SeedPlanner(h.planner, deadline - .025)
    path, how, prepared = None, "seed_deadline", None
    try:
        with _seed_watchdog(deadline):
            try:
                planner.set_relax(q0, finger=finger)
                planner.goal_relax = (goals, NEAR) if goal_near else None
                path, how = planner.plan(q0, goals, TRANSIT, finger=finger,
                                         lift_z=h._lift_heights(q0, goals, finger), time_budget=budget_s)
            except _SeedExpired:
                _check(deadline)
                path = planner.checked_path
            # The fallback direct joint-space seed still needs a fresh TRACE
            # certificate. Never publish a partially processed seed.
            proposed = np.array([q0, goals[0]]) if path is None else path
            Q = densify(proposed, .03)
            Rq, pq = h.rm.site_pose(h.rm.full_q(Q, finger))
            distance = np.array([np.abs(Q[-1] - g).max() for g in goals])
            _check(deadline)
            prepared = (Q, pq, Rq)
    except _SeedExpired:
        path, how = None, "seed_deadline"
        prepared = None
    if prepared is not None:
        for (end, _), d in zip(pairs, distance):
            if d <= distance.min() + 1e-6:
                end.q_path, end.p_path, end.R_path = prepared
        if how != "seed_deadline":
            h.planner.rng.bit_generator.state = planner.rng.bit_generator.state
    elapsed = time.perf_counter() - started
    h.timing["plan"] = h.timing.get("plan", 0.) + elapsed
    h.log("trace_seed", how=how, ok=path is not None, seconds=round(elapsed, 4))
