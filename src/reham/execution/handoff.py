"""One measured endpoint, its optional approach allowance and its validity domain."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from reham.geometry import rot_err
from .levels import GOAL_TOL
from .trace_body import load_snapshot


@dataclass(frozen=True)
class StandoffRelayParams:
    """Parameters for `standoff_relay` (bounded axial contact relay after a certified TRACE standoff)."""
    max_span_m: float = 0.08
    eps_relay_m: float = 0.005


RELAY = StandoffRelayParams()
ARRIVAL_TOL = (.002, .04)


def valid_until(entity):
    """An explicit expiry and a maximum prediction horizon are both binding."""
    explicit = getattr(entity, "valid_until_s", None)
    horizon = getattr(entity, "prediction_horizon_s", None)
    expiry = math.inf if explicit is None else float(explicit)
    if horizon is not None:
        end = float(entity.current_time) + float(horizon)
        if math.isnan(end):
            return -math.inf
        expiry = min(expiry, end)
    return -math.inf if math.isnan(expiry) else expiry


def _anchor_version(frame):
    return None if frame is None else (id(frame), getattr(frame, "revision", None))


def _load(motion, h, world):
    machine = getattr(motion, "release_machine", None)
    return load_snapshot(h, world), getattr(machine, "state", None)


@dataclass(frozen=True)
class Handoff:
    nominal_p: np.ndarray
    approach: np.ndarray
    standoff_m: float
    R: np.ndarray | None = None
    carried: int = 0
    anchor_id: str | None = None
    step: int = 0
    anchor_transform: np.ndarray | None = None
    certified_p: np.ndarray | None = None
    measured_R: np.ndarray | None = None
    measured_p: np.ndarray | None = None
    eligible: tuple[int, ...] | None = None
    anchor_version: tuple | None = None
    payload_version: tuple | None = None
    arrival_s: float = 0.
    valid_until_s: float = math.inf
    interrupted: bool = False

    @classmethod
    def capture(cls, motion, result, *, runtime=None, until=math.inf):
        h = runtime.h if runtime is not None else motion.h
        rb = h.rb
        world = runtime if runtime is not None else getattr(motion, "runtime", None)
        frame = getattr(world, "frame", None)
        now = float(getattr(world, "now", rb.steps * getattr(rb, "dt_s", 0.)))
        R, p = rb.eef_pose()
        rotation = np.asarray(result["standoff_rotation"], float)
        target = np.asarray(result["standoff_target_m"], float)
        nominal = np.asarray(result.get("nominal_pose_m", target), float)
        entry = result.get("next_entry", {})
        eligible = (None if entry.get("status") in (None, "pending_observation", "not_applicable")
                    else tuple(entry.get("eligible_candidate_indices", ())))
        return cls(nominal.copy(), rotation[:,2].copy(), float(result.get("standoff_m", 0.)), rotation.copy(),
                   anchor_id=getattr(frame, "anchor_id", None), step=rb.steps,
                   anchor_transform=frame.transform_at(now).copy() if frame is not None else None,
                   certified_p=target.copy(), measured_R=R.copy(), measured_p=p.copy(), eligible=eligible,
                   anchor_version=_anchor_version(frame), payload_version=_load(motion, h, world),
                   arrival_s=now, valid_until_s=min(until, valid_until(frame)))

    @classmethod
    def stopped(cls, ident, step):
        return cls(np.zeros(3), np.zeros(3), 0., anchor_id=ident, step=step, interrupted=True)

    @classmethod
    def from_record(cls, record):
        """Read five- and six-field historical handoff fixtures."""
        if not isinstance(record, tuple):
            return record
        ident, step, old, R, p, *nominal = record
        if old is None:
            return cls.stopped(ident, step)
        return cls(nominal[0] if nominal else p, R[:,2], 0., R, anchor_id=ident,
                   step=step, anchor_transform=old, certified_p=p)

    def __getitem__(self, key):
        return (self.anchor_id, self.step, self.anchor_transform, self.R, self.standoff_p, self.nominal_p)[key]

    def domain_valid(self, motion, world, h, now):
        if self.interrupted or now < self.arrival_s - 1.e-9 or now > self.valid_until_s + 1.e-9:
            return False
        if self.payload_version is not None and self.payload_version != _load(motion, h, world):
            return False
        if self.anchor_version is not None:
            frame = getattr(world, "frame", None)
            if (self.anchor_version != _anchor_version(frame) or frame.anchor_id != self.anchor_id
                    or frame.state == "UNTRACKED" or now > valid_until(frame) + 1.e-9):
                return False
        return True

    def valid_for(self, motion, index=None):
        """A relay only extends the *same* measured arrival, never a displaced one."""
        if self.standoff_m <= 0 or (index is not None and self.eligible is not None and index not in self.eligible):
            return False
        world, rb = getattr(motion, "runtime", None), motion.rb
        now = float(getattr(world, "now", rb.steps * getattr(rb, "dt_s", 0.)))
        if not self.domain_valid(motion, world, motion.h, now):
            return False
        if self.anchor_version is not None:
            if not np.allclose(world.frame.transform_at(now), self.anchor_transform, atol=1.e-6, rtol=0.):
                return False
        if self.measured_p is not None:
            R, p = rb.eef_pose()
            if (np.linalg.norm(p-self.measured_p) > ARRIVAL_TOL[0]
                    or np.linalg.norm(rot_err(self.measured_R, R)) > ARRIVAL_TOL[1]):
                return False
        return True

    @classmethod
    def after_transit(cls, end, standoff_m):
        if end is None or end.approach is None or not standoff_m or standoff_m <= 0.:
            return None
        axis = np.asarray(end.approach, float)
        length = np.linalg.norm(axis)
        return cls(np.array(end.p), axis/length, float(standoff_m), getattr(end, "R", None)) if length > 0 else None

    @property
    def standoff_p(self):
        return self.certified_p if self.certified_p is not None else self.nominal_p - self.standoff_m*self.approach

    def stays(self, R, p, tol=ARRIVAL_TOL):
        """(kept, position error m, rotation error rad) of the measured hand pose (R, p) against the certified standoff
        pose, after a segment that did not move the hand: kept when both are within v8's arrival tolerance (as
        free_arrived: <= 2 mm and <= 0.04 rad). A relay without the end's orientation is not kept."""
        position_error = float(np.linalg.norm(np.asarray(p, dtype=float) - self.standoff_p))
        rotation_error = None if self.R is None else float(np.linalg.norm(rot_err(self.R, np.asarray(R, dtype=float))))
        kept = rotation_error is not None and position_error <= tol[0] and rotation_error <= tol[1]
        return kept, position_error, rotation_error

    def carried_on(self):
        """The same relay, passed through one more segment that did not move the hand."""
        # Successor indices belong to one segment. A later segment must
        # re-evaluate its own candidates against the same measured pose.
        return replace(self, carried=self.carried + 1, eligible=None)

    def offset(self, p0):
        """(axial, lateral) offset of the measured start p0 from the nominal end; axial is along +approach, so a
        standoff arrival has axial ~ -standoff_m."""
        d = np.asarray(p0, dtype=float) - self.nominal_p
        axial = float(d @ self.approach)
        return axial, float(np.linalg.norm(d - axial * self.approach))

    def accepts(self, p, p0, params=RELAY, lateral_tol=GOAL_TOL[0]) -> bool:
        """Translation part of the contact envelope for target p from the measured start p0 (the 0.5 rad rotation
        check stays the caller's, unchanged from v8). The 1e-9 slack on the distance bounds matches v8's envelope
        test."""
        p, p0 = np.asarray(p, dtype=float), np.asarray(p0, dtype=float)
        axial, lateral = self.offset(p0)
        return bool(
            np.linalg.norm(p - self.nominal_p) <= params.max_span_m + 1e-9
            and np.linalg.norm(p - p0) <= params.max_span_m + self.standoff_m + params.eps_relay_m + 1e-9
            and axial <= 0.0
            and lateral <= lateral_tol + 1e-9
        )

    def verdict(self, p, p0, params=RELAY, lateral_tol=GOAL_TOL[0]) -> dict:
        """The four checks of accepts() one by one, for the v9_f3_relay log (same comparisons; accepted ==
        accepts(p, p0))."""
        p, p0 = np.asarray(p, dtype=float), np.asarray(p0, dtype=float)
        axial, lateral = self.offset(p0)
        span_nominal, span_total = float(np.linalg.norm(p - self.nominal_p)), float(np.linalg.norm(p - p0))
        checks = {"span_nominal_ok": span_nominal <= params.max_span_m + 1e-9,
                  "span_total_ok": span_total <= params.max_span_m + self.standoff_m + params.eps_relay_m + 1e-9,
                  "axial_ok": axial <= 0.0, "lateral_ok": lateral <= lateral_tol + 1e-9}
        return {"span_nominal_m": round(span_nominal, 5), "span_total_m": round(span_total, 5),
                "axial_m": round(axial, 5), "lateral_m": round(lateral, 5),
                **{k: bool(v) for k, v in checks.items()}, "accepted": bool(all(checks.values()))}

    def describe(self, p0) -> dict:
        """Log fields (events.jsonl only)."""
        axial, lateral = self.offset(p0)
        return {"nominal_xyz_m": self.nominal_p.tolist(), "standoff_m": self.standoff_m,
                "start_axial_m": round(axial, 5), "start_lateral_m": round(lateral, 5)}
