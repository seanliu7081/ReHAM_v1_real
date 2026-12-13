"""Auditable decision budgets. The host and the transport can both impose hard caps."""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import monotonic


def remaining_wall_s(h, *, clock=None):
    """Shortest live host limit, independent of the solver and physical clocks."""
    limits = []
    if getattr(h, "max_wall_s", None):
        limits.append(h.max_wall_s - h.elapsed())
    if getattr(h, "deadline", None) is not None:
        limits.append(h.deadline - (clock or monotonic)())
    return max(0., min(limits)) if limits else None


@dataclass
class EpisodeBudget:
    h: object
    dt_s: float
    expected_wait_s: float = 0.

    @property
    def calls(self):
        return len(self.h.astra.calls)

    @property
    def calls_left(self):
        limits = [v for v in (getattr(self.h.astra, "max_calls", None), getattr(self.h, "cap_calls", None)) if v]
        return max(0, min(limits) - self.calls) if limits else None

    @property
    def wall_left_s(self):
        return remaining_wall_s(self.h)

    @property
    def steps_left(self):
        maximum = getattr(self.h.rb, "max_steps", None)
        if maximum is None:
            return None
        return max(0, maximum - self.h.rb.steps - getattr(self.h, "terminal_observation_steps", 0))

    @property
    def wait_steps(self):
        rb = self.h.rb
        fixed = getattr(rb, "sim_model_latency", None)
        delay = self.expected_wait_s if fixed is None else fixed
        seconds = delay * getattr(rb, "realtime_factor", 0.) + getattr(rb, "_fraction", 0.)
        return math.floor(seconds / self.dt_s + 1.e-10)

    def stop(self, *, request=False, review=False):
        rb = self.h.rb
        if getattr(rb, "latched_terminal", False):
            return getattr(rb, "brake_state", None) or "unsafe_to_wait"
        if getattr(getattr(rb, "step_ledger", None), "pending", None) is not None:
            return "unreconciled_command"
        wall = self.wall_left_s
        if wall is not None and wall <= (self.expected_wait_s if review else 0.):
            return "timeout"
        steps = self.steps_left
        if steps is not None and steps <= (self.wait_steps if request else 0):
            return "step_budget"
        if request and self.calls_left == 0:
            cap = getattr(self.h, "cap_calls", None)
            return "cap_model_calls" if cap and self.calls >= cap else "call_budget"
        return None

    def snapshot(self):
        return dict(calls_used=self.calls, calls_remaining=self.calls_left, wall_remaining_s=self.wall_left_s,
                    steps_remaining=self.steps_left, expected_wait_steps=self.wait_steps,
                    reserved_terminal_steps=getattr(self.h, "terminal_observation_steps", 0))
