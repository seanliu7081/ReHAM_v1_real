"""Recover measured joint margin while protecting every other joint."""
from dataclasses import dataclass

import numpy as np

from .trace_arm import TRACE_START_RELIEF


SOFT_LIMIT_RAD = .010


@dataclass(frozen=True)
class LimitEscapeParams:
    """Parameters for `limit_escape` (unidirectional joint-limit release, inward escape, upright-first wrist)."""
    near_limit_rad: float = 0.002
    release_floor_rad: float = 1e-4
    other_joint_margin_rad: float = SOFT_LIMIT_RAD
    brake_target_offset_rad: float = 0.002
    bias_trigger_rad: float = 5e-4
    inward_bias_rad: float = 0.008
    trace_start_relief_rad: float = TRACE_START_RELIEF


def emergency(prev_gap, coast_gap):
    """A joint near a limit will cross it even if the task command is removed."""
    return bool(((np.asarray(prev_gap) < SOFT_LIMIT_RAD) & (np.asarray(coast_gap) < 0.)).any())


def preview_blocked(predicted_gap, prev_gap, coast_gap):
    """The exact candidate must preserve margin unless it improves on uncommanded drift."""
    baseline = np.where(predicted_gap > coast_gap + 1e-5, np.minimum(prev_gap, coast_gap), prev_gap)
    return (predicted_gap < SOFT_LIMIT_RAD) & (predicted_gap < baseline - 1e-5)


def released(prev_gap, gap, params):
    """Joints the post-step check must not stop for: they started within near_limit_rad of a limit and the step moved
    them away from it by more than release_floor_rad (the joint-reading noise of an arm at rest; M0 round 3: a strict
    gap > prev_gap released 22 of v8's 42 J5 stops on changes <= 0.015 mrad of a joint held at its stop by an external
    load). Every other joint keeps v8's rule, so a step still stops when another joint degrades below 0.010 rad.
    A biased step without that gain therefore ends the segment with v8's joint_limit result on that step: the bias
    can never run two steps without margin gain and be released again (round 3 (iii))."""
    prev_gap, gap = np.asarray(prev_gap, dtype=float), np.asarray(gap, dtype=float)
    return (prev_gap <= params.near_limit_rad) & (gap > prev_gap + params.release_floor_rad)


def brake_target(gap, target, params):
    """_brake_posture's coast-margin target with the inward target for joints within near_limit_rad of a limit:
    at least gap + brake_target_offset_rad (v8 asks only to keep the margin there). max() keeps v8's stopping
    target where it is larger (a joint still moving into its limit)."""
    gap, target = np.asarray(gap, dtype=float), np.asarray(target, dtype=float)
    near = gap <= params.near_limit_rad
    return np.where(near, np.maximum(target, gap + params.brake_target_offset_rad), target)


def inward_sign(q, limits):
    """+1 for joints nearer their lower limit (inward = increasing q), -1 nearer the upper (as _brake_posture)."""
    q, limits = np.asarray(q, dtype=float), np.asarray(limits, dtype=float)
    return np.where(q - limits[:, 0] <= limits[:, 1] - q, 1.0, -1.0)


def escape_bias(q, limits, prev_gap, pred_gap, params):
    """Joint-command bias (7,) or None: inward_bias_rad toward the inside for each joint within near_limit_rad of a
    limit whose predicted margin gain from the nominal step is below bias_trigger_rad (the PD sits in its boundary
    dead zone), else 0. The gain is measured from max(prev_gap, 0): the controller model clips its prediction at the
    limit, so for a joint already past it pred_gap - prev_gap would count |prev_gap| of gain that is not there."""
    prev_gap, pred_gap = np.asarray(prev_gap, dtype=float), np.asarray(pred_gap, dtype=float)
    if params.inward_bias_rad <= 0.:
        return None
    stuck = (prev_gap <= params.near_limit_rad) & (pred_gap - np.maximum(prev_gap, 0.0) < params.bias_trigger_rad)
    if not stuck.any():
        return None
    return np.where(stuck, inward_sign(q, limits) * params.inward_bias_rad, 0.0)
