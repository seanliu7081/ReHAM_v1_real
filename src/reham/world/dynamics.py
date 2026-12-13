"""Motion state from independent, calibrated material observations."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.spatial.transform import Rotation


def requires_prediction(track):
    """Prior motion remains a hazard until the settled geometry is back in the map."""
    return bool(getattr(track, "ever_moved", False) and getattr(track, "settled_map_step", None) is None)


@dataclass
class MotionEvidence:
    """Motion classification is independent of the persistent occupancy history."""
    state: str = "unknown"
    t: float | None = None
    stable_s: float = 0.
    reason: str = "single_exposure"
    horizon_s: float = .4
    _observations: deque = field(default_factory=deque, repr=False)
    _supported_since: float | None = None
    _lost_at: float | None = None
    _settle_after: float = 0.

    @property
    def confirmation_due_s(self):
        """Earliest exposure that can resolve the current quantized quiet period."""
        if self.state == "suspect" and self.reason == "unresolved_plateau":
            return self._settle_after
        return None

    def snapshot(self):
        return dict(state=self.state, reason=self.reason, last_seen_s=self.t,
                    stable_s=round(self.stable_s, 6), horizon_s=self.horizon_s)

    def missing(self, t):
        if not math.isfinite(t):
            raise ValueError("invalid time of occlusion")
        if (self.t is None or t >= self.t) and (self._lost_at is None or t >= self._lost_at):
            self._lost_at = t
            self.state, self.reason = "lost", "unobservable"
            self.stable_s, self.horizon_s = 0., 0.
            self._supported_since = None
            self._settle_after = 0.
            self._observations.clear()

    def sample(self, t, transform, origin=None, *, sigma=0., contact=False, conflict=False):
        t = float(t)
        matrix = np.asarray(transform, float)
        if not math.isfinite(t) or matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("invalid material exposure or pose")
        if self.t is not None and t < self.t - 1.e-8:
            raise ValueError("motion observation predates the previous one")
        if self._lost_at is not None and t < self._lost_at - 1.e-8:
            return self.state
        if self.t is not None and abs(t - self.t) < 1.e-8:
            # Another camera cannot add time. It can still invalidate a path.
            if conflict and self.state != "lost":
                self.state, self.reason, self.horizon_s = "suspect", "path_conflict", .4
            return self.state
        reacquired = self._lost_at is not None
        self._lost_at = None
        r = matrix[:3, :3]
        x = matrix[:3, 3].copy()
        if origin is not None:
            x += r @ origin
        measured = (t, x, r.copy())
        if self.t is not None and t - self.t > 1.2:
            self._observations.clear()
            self.stable_s = 0.
            self._supported_since = None
            self._settle_after = 0.
        self.t = t
        history = self._observations
        while history and t - history[0][0] > 1.2 + 1.e-8:
            history.popleft()
        if not history:
            self.state, self.reason = "unknown", "reacquired" if reacquired else "single_exposure"
        else:
            def displacement(prior):
                return (float(np.linalg.norm(x - prior[1])),
                        Rotation.from_matrix(r @ prior[2].T).magnitude())

            step, angle = displacement(history[-1])
            total, turn = displacement(history[0])
            noise = max(.00075, float(sigma))
            strong = step >= max(.012, 4 * noise) - 1.e-8 or angle >= math.radians(5)
            weak = step >= max(.003, 2 * noise) or angle >= math.radians(1.5)
            # A slow surface can hold the same pixels for longer than the
            # normal stop window. After an isolated weak change, allow two
            # such intervals for the next crossing, capped by the history.
            # Rapid motion and strong displacements keep the normal stop test.
            if strong:
                self._settle_after = 0.
            elif weak:
                interval = self.stable_s + t - history[-1][0]
                self._settle_after = t + min(1.2, 2. * interval)
            accumulated = total >= max(.006, 3 * noise) - 1.e-8 or turn >= math.radians(3) - 1.e-8
            persistent = False
            if len(history) >= 2 and accumulated:
                # Increasing the sampling rate after a suspicious change can
                # produce several identical raster positions between pixel
                # crossings. Compare distinct displacements across the plateau.
                if step > .0001:
                    for _, prior, _ in reversed(history):
                        previous_step = history[-1][1] - prior
                        if previous_step @ previous_step > 1.e-8:
                            persistent = bool(previous_step @ (x - history[-1][1]) > 1.e-8)
                            break
                if turn >= math.radians(3) - 1.e-8 and angle > math.radians(.02):
                    current_spin = Rotation.from_matrix(r @ history[-1][2].T).as_rotvec()
                    for _, _, prior in reversed(history):
                        prior_spin = Rotation.from_matrix(history[-1][2] @ prior.T).as_rotvec()
                        if prior_spin @ prior_spin > 1.e-8:
                            persistent |= bool(prior_spin @ current_spin > 1.e-8)
                            break
            # Bound the whole quiet interval. Individually sub-threshold
            # increments at high frame rates can still be continuous motion.
            self.stable_s = 0.
            quiet_count = 0
            for prior in reversed(history):
                dist, rotation = displacement(prior)
                if dist >= .0015 or rotation >= math.radians(.8):
                    break
                self.stable_s = t - prior[0]
                quiet_count += 1
            if strong or (persistent and accumulated):
                self.state = "moving"
                self.reason = "strong_residual" if strong else "consistent_drift"
                if self._supported_since is None:
                    self._supported_since = history[0][0]
            elif self.stable_s >= .4 - 1.e-8 and quiet_count >= 2:
                if t + 1.e-8 < self._settle_after:
                    self.state, self.reason = "suspect", "unresolved_plateau"
                else:
                    self.state, self.reason = "stationary", "stable_physical_window"
                self._supported_since = None
            elif weak or accumulated or quiet_count < len(history):
                if self.state != "moving":
                    self.state, self.reason = "suspect", "weak_residual"
        if contact:
            self.state, self.reason = "contact", "hand_driven"
        if conflict:
            self.state, self.reason = "suspect", "path_conflict"
        history.append(measured)
        if self.state != "moving":
            self._supported_since = None
        span = 0. if self._supported_since is None else t - self._supported_since
        self.horizon_s = min(4., max(.4, span * 3.))
        return self.state
