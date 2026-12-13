"""Shared residual and force detector for certified free-space motion."""
from __future__ import annotations

import numpy as np

from .limit_pin import margins


class TransitContactDetector:
    """Drivers predict a position. Progress and wrist evidence decide whether to stop."""

    def __init__(self, controller_model, f_thr=None, e_min=None, cfg=None):
        self.cm = controller_model
        self.cfg = self.calibration if cfg is None else cfg
        self.f_thr = self.cfg["f_thr"] if f_thr is None else f_thr
        self.e_min = self.cfg["e_min"] if e_min is None else e_min
        self.reset()

    def reset(self):
        self.prev = None
        self.free = []
        self.F_ref = None
        self.hits = self.k = 0
        self.last = {}

    def update(self, robot, F, F0, hold):
        """Project prediction error and wrist load along expected travel at each measured tick."""
        c = self.cfg
        q = np.asarray(robot.q(), float)
        qd = np.asarray(robot.joint_vel(), float)[:7]
        R, p = self.cm.rm.site_pose(q[None])
        previous = self.prev
        self.prev = q[:7].copy(), p[0], self._state(q, qd, R[0])
        if previous is None:
            return False
        self.k += 1
        p_pred = self._predict(robot, *previous, hold)
        step = p_pred - previous[1]
        n = np.linalg.norm(step)
        if self.k == c["n_free"]:
            self.F_ref = F
        if n <= c["min_step"]:
            self.hits = 0
            self.last = {"err": 0.0, "thr": 0.0, "mu": 0.0, "force": 0.0}
            return False
        u = step / n
        err = float((p_pred - p[0]) @ u)
        free = self.free[-c["win"]:]
        mu, sd = (float(np.mean(free)), float(np.std(free))) if len(free) >= 2 else (0.0, 0.0)
        thr = max(self.e_min, c["k_sigma"] * sd)
        x = err - mu
        self.hits = self.hits + 1 if x > thr else 0
        if x <= thr:
            self.free.append(err)
        push = None if F is None else float((F - (F0 if self.F_ref is None else self.F_ref)) @ u)
        self.last = {"err": err, "thr": thr, "mu": mu, "force": push}
        return x > c["strong"] * thr or self.hits >= c["hits"] or (push is not None and push > self.f_thr and err > c["e_push"])

    def guard(self, reason, rule=None, hold_pinned=None):
        """Start a new baseline. A pinned drive may not supply free-motion load samples."""
        self.reset()

        def check(robot, F, F0, k):
            why = rule(robot, F, F0, k) if rule is not None and F is not None else None
            if why:
                return why
            hold = None
            if hold_pinned is not None and self.prev is not None:
                mask, pinned_rad = hold_pinned
                hold = np.asarray(mask, bool) & (margins(self.prev[0], self.cm.rm.limits) <= pinned_rad)
            if self.update(robot, F, F0, hold):
                return reason
            if (self.k and self.hits == 0 and hasattr(robot, "accept_free_motion_step")
                    and not (hold is not None and hold.any())):
                robot.accept_free_motion_step()
            return None

        return check
