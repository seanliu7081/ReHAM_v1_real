"""One physical endpoint contract for TRACE, its dense certificate and the step guard.

All lengths are metres. The solver's accepted residual is added to its *input*
exactly once. A step guard starts from the physical endpoint, never the relaxed
solver output. Its tracking floor is bounded relative to that physical value.
"""
from __future__ import annotations

from dataclasses import dataclass


ENDPOINT_ALLOWANCE = 0.001


def endpoint_floor(clearance, accepted_residual=0.0):
    """Works on scalars and batched Torch tensors without moving them to the host."""
    return clearance - ENDPOINT_ALLOWANCE + accepted_residual


@dataclass(frozen=True)
class TrackingAllowance:
    tracking_allowance_m: float = .002
    max_relax_m: float = .004
    positive_anchor_floor_m: float | None = None
    window: int = 1
    arm_end_floor_final_only: bool = True
    out_of_map: str = "no_deeper"
    map_excursion_tol_m: float = .005


DEFAULT_TRACKING = TrackingAllowance()


def zone_floor(zc, p_win, anchor, align=None):
    """Return the step floor, whether its hard bound binds, and any anchor clamp.

    zc is the original physical requirement within the active zone(s). p_win
    is the minimum certified clearance in the tracking window. No solver or
    tracking allowance may previously have been deducted from zc.
    """
    rule = DEFAULT_TRACKING if align is None else align
    slope = p_win - rule.tracking_allowance_m
    bound = zc - rule.max_relax_m
    need = min(zc, max(slope, bound))
    clamped = False
    if rule.positive_anchor_floor_m is not None and anchor > 0:
        floor = min(zc, rule.positive_anchor_floor_m)
        if floor > need:
            need, clamped = floor, True
    return float(need), bool(slope < bound), clamped
