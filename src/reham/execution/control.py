"""Segment policy independent of camera layout, host clock and actuator representation."""
from itertools import groupby

import numpy as np

from reham.geometry import rot_err
from .motion import load_identity
from .targets import measured_entry, resolve_target


def _ordered_alternatives(motion, segment, indices, relay):
    R0, p0 = motion.rb.eef_pose()
    targets, valid, relayed, verdicts = {}, [], [], []
    eligible = segment.get("_eligible_indices")
    for i, candidate in enumerate(segment["candidates"]):
        if eligible is not None and indices[i] not in eligible:
            continue
        if candidate.get("_anchor_unavailable_reason"):
            continue
        R, p, limits, accepted = resolve_target(motion, candidate, R0, p0)
        if candidate["skill"] not in ("wait", "set_gripper"):
            targets[i] = p
        if (not accepted and relay is not None and relay.valid_for(motion, indices[i])
                and candidate["profile"] == "contact"
                and candidate["skill"] == "move_to_pose"
                and np.linalg.norm(rot_err(R, R0)) <= limits[1] + 1e-9 and relay.accepts(p, p0)):
            accepted = True
            relayed.append(i)
        if accepted:
            valid.append((i, candidate, R, p))
        if relay is not None:
            verdicts.append(_relay_verdict(relay, i, candidate, R, R0, p, p0, limits, relayed))
    if relay is not None and hasattr(motion.h, "log"):
        motion.h.log("v9_f3_relay", relayed=relayed, **relay.describe(p0), carried_segments=relay.carried,
                     next_skills=[f'{c["profile"]}:{c["skill"]}' for c in segment["candidates"]],
                     candidates=verdicts)
    # A single planning request can choose any IK solution within a consecutive
    # block of transit goals. Contact alternatives are independent trials.
    trials = []
    for profile, group in groupby(valid, key=lambda row: row[1]["profile"]):
        if profile == "transit":
            trials.append(list(group))
        else:
            trials.extend([row] for row in group)
    return trials, targets


def _move(motion, group, segment, successor):
    rb = motion.rb
    goals = [(i, R, p) for i, c, R, p in group]
    before = getattr(motion, "before_transit", None)
    if before is not None:
        failure = before(goals, segment["object"], motion.gripper_command)
        if failure is not None:
            return False, *failure
    checkpoint = segment.get("checkpoint", "none") != "none"
    if checkpoint or successor is None:
        ok, why, detail = motion._transit(goals, segment["object"])
    else:
        ok, why, detail = motion._transit(goals, segment["object"], next_segment=successor)
        if ok and "next_entry" not in detail:
            detail["next_entry"] = measured_entry(motion, successor, *rb.eef_pose())
        if (ok and detail.get("arrival_state") == "at_standoff"
                and detail.get("next_entry", {}).get("status") == "infeasible"):
            ok, why, detail = motion._recert_standoff(segment, successor, detail)
    if ok and checkpoint:
        motion._standoff_relay = motion._last_handoff = None
        detail["next_entry"] = measured_entry(motion, None, *rb.eef_pose(), checkpoint=True)
    return ok, why, detail


def retry_entry(motion):
    """Snapshot the physical entry shared by adjacent candidates of one segment."""
    rb = motion.rb
    checker = getattr(motion.h, "checker", None)
    release = getattr(motion, "release_machine", None)
    ledger = getattr(rb, "step_ledger", None)
    measurements = tuple(np.array(read(), dtype=float, copy=True)
                         for name in ("q", "joint_vel", "finger_opening")
                         if callable(read := getattr(rb, name, None)))
    generation = (rb.steps, len(getattr(ledger, "receipts", ())),
                  getattr(getattr(motion, "runtime", None), "_track_epoch", None),
                  getattr(motion, "box_revision", None), getattr(release, "state", None),
                  getattr(motion.h, "held", None), getattr(release, "last_committed_step", None),
                  load_identity(getattr(checker, "attached", None)),
                  load_identity(getattr(release, "measured_load", None)))
    return generation, measurements


def retry_valid(motion, entry, reason, detail):
    rb = motion.rb
    if rb.steps != entry[0][0] or getattr(rb, "latched_terminal", False):
        return False
    if getattr(getattr(rb, "step_ledger", None), "pending", None) is not None:
        return False
    if reason in ("no_feasible_brake", "unsafe_to_wait", "step_budget", "stale_step_prediction"):
        return False
    if detail.get("unsafe_to_wait") or detail.get("require_reobserve"):
        return False
    generation, now = retry_entry(motion)
    if (generation != entry[0] or len(now) != len(entry[1])
            or any(not np.isfinite(b).all() or not np.array_equal(a, b) for a, b in zip(entry[1], now))):
        detail.update(require_reobserve=True, retry_invalidated="entry_changed")
        return False
    return True


def execute_segment(motion, segment, *, next_segment=None):
    """Try the next candidate only after a verified in-place refusal."""
    rb = motion.rb
    start = rb.steps
    entry = retry_entry(motion)
    rb.step_segment_id = segment.get("id", getattr(rb, "step_segment_id", None))
    rb.step_candidate_indices = indices = segment.get("_candidate_indices", range(len(segment["candidates"])))
    relay, motion._standoff_relay = getattr(motion, "_standoff_relay", None), None
    if relay is not None and not relay.valid_for(motion):
        relay = None
    trials, targets = _ordered_alternatives(motion, segment, indices, relay)
    saved = motion._obstacle_stop
    first_stop = self_refusal = None
    after = []
    ok, why, detail = False, "target_exceeds_profile_envelope", {}
    for position, group in enumerate(trials):
        i, candidate, R, p = group[0]
        profile, skill = candidate["profile"], candidate["skill"]
        rb.step_phase = "gripper" if skill == "set_gripper" else profile
        rb.step_candidate_index = indices[i] if profile != "transit" or len(group) == 1 else None
        try:
            if profile == "transit":
                ok, why, detail = _move(motion, group, segment, next_segment)
            else:
                motion._obstacle_stop = saved
                ok, why, detail = motion._contact(candidate, R, p, segment["object"])
                detail["candidate"] = i
                diagnostic = getattr(motion, "_f2_segment", None)
                if diagnostic is not None and hasattr(motion.h, "log"):
                    motion.h.log("v9_f2_contact", skill=skill, candidate=indices[i],
                                 ok=ok, reason=why, **diagnostic.summary())
        except getattr(motion, "interrupts", ()):
            motion._episode_end_cut(rb.step_candidate_index if rb.step_candidate_index is not None else indices[i],
                                    None if profile == "transit" else candidate)
            raise
        if ok or not retry_valid(motion, entry, why, detail):
            break
        if first_stop is None:
            first_stop = motion._obstacle_stop
        if self_refusal is not None:
            after.append(dict(candidate=i, reason=why, self_stop=detail.get("self_stop")))
        if why == "robot_self_collision":
            self_refusal = self_refusal or (why, detail)
            remaining = len(trials) - position - 1
            if remaining and hasattr(motion.h, "log"):
                motion.h.log("v9_f7_escalated", decision="escalated", candidate=indices[i], profile=profile,
                             remaining=remaining, self_stop=detail.get("self_stop"))
    else:
        if self_refusal is not None and after:
            why, detail = self_refusal[0], dict(self_refusal[1], self_escalated_reason=why,
                                                self_escalated_candidates=after)
        if motion._obstacle_stop is None:
            motion._obstacle_stop = first_stop
    result = dict(ok=ok, reason=why, actions=rb.steps - start, **detail)
    target = targets.get(result.get("candidate", 0))
    if target is not None:
        result.setdefault("target_xyz_m", [round(float(x), 4) + 0. for x in target])
    annotate = getattr(motion, "segment_evidence", None)
    if annotate is not None:
        annotate(result)
    if (relay is not None and ok and segment.get("checkpoint", "none") == "none" and
            all(c["skill"] in ("set_gripper", "wait") for c in segment["candidates"])):
        motion._carry_relay(relay, segment)
    return result


def _relay_verdict(relay, index, c, R, R0, p, p0, limits, relayed):
    """v9 F3 logging: one candidate of the segment that consumes a standoff relay; v8's envelope verdict and, for a
    contact move_to_pose outside it, the relay's span / axial / lateral / rotation checks (StandoffRelay.verdict)."""
    rotation = float(np.linalg.norm(rot_err(R, R0)))
    out = {"candidate": index, "skill": c["skill"], "profile": c["profile"],
           "span_m": round(float(np.linalg.norm(p - p0)), 5), "rotation_rad": round(rotation, 4),
           "v8_envelope": bool(np.linalg.norm(p - p0) <= limits[0] + 1e-9 and rotation <= limits[1] + 1e-9)}
    if c["profile"] == "contact" and c["skill"] == "move_to_pose" and not out["v8_envelope"]:
        out.update(relay.verdict(p, p0), rotation_ok=bool(rotation <= limits[1] + 1e-9))
    out["relayed"] = index in relayed
    return out
