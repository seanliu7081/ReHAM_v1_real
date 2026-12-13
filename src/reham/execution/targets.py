"""Resolve a world-frame target at segment entry, including the robot's hand calibration."""
import numpy as np

from reham.geometry import rot_err


def envelope(profile, preferred=False):
    if profile == "transit":
        return 1., 3.15
    return (.075, .45) if preferred else (.080, .5)


def resolve_target(motion, candidate, R0, p0):
    p = p0 if candidate["xyz_m"] is None else np.asarray(candidate["xyz_m"], float)
    if candidate["skill"] in ("move_relative", "approach"):
        p = p0 + p
    quaternion = candidate["quaternion_wxyz"]
    R = R0 if quaternion is None else motion.bridge.site_rotation(quaternion)
    limits = envelope(candidate["profile"])
    valid = np.linalg.norm(p - p0) <= limits[0] + 1e-9 and np.linalg.norm(rot_err(R, R0)) <= limits[1] + 1e-9
    return R, p, limits, valid


def standoff_intervals(motion, candidate, R, p, *, preferred=False):
    """Intersect this candidate's native translation ball and rotation gate with its approach ray."""
    if candidate.get("_anchor_unavailable_reason"):
        return None
    length, angle = envelope(candidate["profile"], preferred)
    quat = candidate.get("quaternion_wxyz")
    if quat is not None and np.linalg.norm(rot_err(motion.bridge.site_rotation(quat), R)) > angle + 1e-9:
        return None
    xyz = candidate.get("xyz_m")
    if xyz is None:
        return None if candidate.get("anchor_id") is not None else (0., .030)
    if candidate["skill"] in ("move_relative", "approach"):
        return (0., .030) if np.linalg.norm(xyz) <= length + 1e-9 else None
    if candidate["skill"] in ("set_gripper", "wait"):
        return (0., .030)
    u = R[:, 2]
    delta = np.asarray(xyz, float) - p
    along = delta @ u
    cross = delta - along * u
    radius_sq = (length + 1e-9)**2 - cross @ cross
    if radius_sq < 0:
        return None
    span = np.sqrt(radius_sq)
    lo, hi = max(0., -along - span), min(.030, -along + span)
    return (lo, hi) if lo <= hi else None


def standoff_grid(auto):
    """The exact nominal pose and TRACE's actual 10 mm slide grid."""
    return (0., *map(float, np.arange(auto, .030 + 1e-9, .010)))


def measured_entry(motion, segment, R, p, *, checkpoint=False):
    """Re-evaluate every successor with its original protocol index at a measured hand pose."""
    entry = dict(status="pending_observation" if checkpoint else "not_applicable",
                 eligible_candidate_indices=[], candidates=[], handoff_gate=None)
    if checkpoint or segment is None:
        return entry
    indices = segment.get("_candidate_indices", range(len(segment["candidates"])))
    for i, candidate in zip(indices, segment["candidates"]):
        missing = candidate.get("_anchor_unavailable_reason")
        unresolved = bool(missing) or (candidate.get("anchor_id") is not None and candidate.get("xyz_m") is None)
        ok = not unresolved and motion.candidate_pose(candidate, R, p) is not None
        reason = "anchor_measurement_unavailable" if unresolved else "target_exceeds_profile_envelope"
        entry["candidates"].append(dict(index=i, envelope_ok=ok, preview_status="not_applicable",
                                        reason=None if ok else (missing or reason)))
        if ok:
            entry["eligible_candidate_indices"].append(i)
    entry["status"] = "executable" if entry["eligible_candidate_indices"] else "infeasible"
    return entry
