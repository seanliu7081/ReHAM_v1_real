"""Evidence and budgets for one tentative finish and at most one semantic review."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np

from reham.execution.review import REVIEW
from reham.execution.contact import supporting_track
from reham.execution.motion import observed_surface
from reham.execution.steps import acknowledged_steps
from reham.world.dynamics import requires_prediction


def checklist(params=REVIEW):
    return (
        "Check the requested inventory, including objects no longer visible.",
        f"Use the latest views. An open hand below {params.retract_low_m:.2f} m or within "
        f"{params.retract_near_m:.2f} m of a surface can rise up to {params.retract_m:.2f} m for visibility.",
        "Verify full seating, support and stability for each placed object.",
        f"Verify release and clearance. For a lifted object check the whole object is at least "
        f"{params.lift_clear_m:.2f} m above its former support when a lift is required.",
    )


def review_evidence(motion, last_open):
    evidence = {}
    if motion.gripper_command == "close":
        evidence["held_heights_above_table_m"] = motion.held_heights()
        if motion.holds_object():
            evidence["held_object_lowest_z_above_table_m"] = motion.held_object_lowest()
    if last_open is not None and not last_open["ok"]:
        evidence["last_release"] = dict(reason=last_open["reason"], note="The opening did not settle.")
    return evidence


def visible(frames, point):
    """At least one valid ray to a critical region. A completely occluded region remains unresolved."""
    if point is None:
        return True
    for frame in frames.values():
        uv, z = frame.project(np.asarray(point, float).reshape(1, 3))
        if not np.isfinite(uv).all() or z[0] <= .03:
            continue
        u, v = np.floor(uv[0]).astype(int)
        h, w = frame.depth.shape
        if not 0 <= u < w or not 0 <= v < h:
            continue
        patch = np.s_[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
        depth = frame.depth[patch]
        clear = (~frame.robot_mask[patch] & np.isfinite(depth) & (depth >= z[0] - .035))
        if frame.meta.get("edge_mask") is not None:
            clear &= ~frame.meta["edge_mask"][patch]
        if clear.mean() >= .40:
            return True
    return False


class _RelativePose(NamedTuple):
    support: str | None
    center: np.ndarray
    material: object
    carrier: object | None


def _support_frames(world, reference=None):
    """Identify a shared moving reference from exposures, without changing the tracker."""
    tracks = world.tracks
    supports = {k: getattr(t, "support_id", None) for k, t in tracks.items()}
    aliases = getattr(world, "aliases", {})
    now = getattr(world, "now", None)
    if now is None:
        return supports
    moving = {k: t for k, t in tracks.items()
              if k not in world.grasped and t.state != "UNTRACKED" and requires_prediction(t)
              and abs(t.current_time - now) <= 1.e-7}
    if len(moving) < 2:
        return supports
    for key, track in moving.items():
        if supports[key] is not None or getattr(track, "independent_release", False):
            continue
        # A new support must be broader than the object and have a separate,
        # synchronous motion history. Do not let an alias support itself.
        candidates = [t for k, t in moving.items() if aliases.get(k, k) != aliases.get(key, key)]
        support = supporting_track(track, candidates, require_history=True)
        if support is not None:
            # Two segmentations of a carrier can trade places in the fit
            # ranking as it turns. Keep measuring in the original coordinates
            # only if that same carrier passes the full support test again.
            # Neither an alias nor a recycled ID can replace it.
            prior = reference.get(key) if reference is not None else None
            if (prior is not None and prior.material is track and prior.carrier is not None
                    and prior.support != support.anchor_id and moving.get(prior.support) is prior.carrier
                    and aliases.get(prior.support, prior.support) == aliases.get(support.anchor_id, support.anchor_id)
                    and supporting_track(track, [prior.carrier], require_history=True) is prior.carrier):
                support = prior.carrier
            supports[key] = support.anchor_id
    return supports


def relative_positions(world, previous=None):
    """Measure material displacement in the supporting body or gripper's reference frame."""
    reference = {}
    h = world.h
    aliases = getattr(world, "aliases", {})
    supports = _support_frames(world, previous)
    carriers = {aliases.get(key, key) for key in supports.values() if key in world.tracks}
    for key, track in world.tracks.items():
        if track.state == "UNTRACKED" or aliases.get(key, key) in carriers:
            continue
        center = track.center
        # Two segments of the same carrier must not make its world motion
        # count again as slip. The relative pose still needs the actual
        # support's measurement, never a replacement alias as a pose frame.
        support = supports[key]
        carrier = None
        if key in world.grasped:
            rotation, site = h.rb.eef_pose()
            center = rotation.T @ (center - site)
            support = "hand"
        elif support and support != key:
            carrier = world.tracks.get(support)
            if carrier is None or carrier.state == "UNTRACKED":
                continue
            transform = carrier.measured_transform
            center = transform[:3, :3].T @ (center - transform[:3, 3])
        reference[key] = _RelativePose(support, np.asarray(center).copy(), track, carrier)
    return reference


def position_changes(reference, world):
    after = relative_positions(world, reference)
    for key, prior in reference.items():
        current = after.get(key)
        drift = None
        if (current is None or current.material is not prior.material
                or current.carrier is not prior.carrier or current.support != prior.support):
            reason = "lost_reference"
        else:
            drift = float(np.linalg.norm(current.center - prior.center))
            if np.isfinite(drift) and drift <= .008:
                continue
            reason = "relative_drift" if np.isfinite(drift) else "lost_reference"
        if hasattr(world.h, "log"):
            world.h.log("finish_reference_change", anchor=key, reason=reason, support=prior.support,
                        current_support=current.support if current else None,
                        displacement_m=drift if drift is not None and np.isfinite(drift) else None)
        yield reason


def _depth_hits(frame, points):
    """Count distinct non-robot pixels agreeing with a newly measured surface."""
    uv, z = frame.project(points)
    h, w = frame.depth.shape
    take = ((z > .03) & np.isfinite(z) & (uv[:, 0] >= 0) & (uv[:, 0] < w)
            & (uv[:, 1] >= 0) & (uv[:, 1] < h))
    u, v = uv[take].astype(int).T
    depth = frame.depth[v, u]
    hit = (~frame.robot_mask[v, u] & np.isfinite(depth) & (np.abs(depth - z[take]) <= .004))
    if (edge := frame.meta.get("edge_mask")) is not None:
        hit &= ~edge[v, u]
    return int(np.unique((v * w + u)[hit]).size)


def _surface_view(frames, points, **detail):
    counts = {name: _depth_hits(frame, points) for name, frame in frames.items()}
    reason = "visible" if max(counts.values(), default=0) >= 5 else "occluded_target"
    return dict(detail, frame_step=frames.step, pixels=counts, reason=reason)


def held_view(session, frames):
    """Use the grip pose at this exposure, before a compensated request can move it."""
    machine = session.motion.release_machine
    if machine.state != "HELD":
        return None
    rb = session.h.rb
    base = dict(frame_step=frames.step, committed_step=machine.last_committed_step)
    if frames.step != rb.steps:
        return dict(base, reason="lost_reference")
    rotation, site = rb.eef_pose()
    attachment = getattr(getattr(session.h, "checker", None), "attached", None) or machine.measured_load
    if attachment is None:
        # An encoder-only hold has no surface to project. It still needs a
        # clear view of the grasp, even after a lift away from the close site.
        return dict(base, reason="visible" if visible(frames, site) else "occluded_target")
    points = site + observed_surface(attachment) @ rotation.T
    return _surface_view(frames, points, **base)


def release_view(world, frames):
    """Freeze visibility at this exposure before tracking advances during a request."""
    release = getattr(world, "last_observed_release", None)
    if release is None:
        return None
    opened, key, carrier = release
    view = dict(release_step=opened, frame_step=frames.step, track=key, support=carrier, pixels={})
    for ident in (key, carrier):
        if ident is None:
            continue
        material = world.tracks.get(ident)
        if (material is None or material.state == "UNTRACKED"
                or abs(material.current_time - frames.t_phys_s) > 1.e-7):
            return dict(view, reason="lost_reference")
    track = world.tracks[key]
    if (not track.independent_release or track.release_step != opened
            or getattr(track, "support_id", None) != carrier):
        return dict(view, reason="lost_reference")
    return _surface_view(frames, track.live_points, **view)


def _same_release(a, b):
    return a is not None and b is not None and all(
        a[key] == b[key] for key in ("release_step", "track", "support"))


@dataclass
class Finish:
    reviewed: bool = False
    relevant_step: int | None = None
    critical_xyz: object = None
    release_after_step: int | None = None
    settle_required: bool = False
    unresolved_reason: str | None = None

    def _correction(self, step):
        self.reviewed = False
        self.unresolved_reason = None
        self.relevant_step = step

    def committed(self, action, result, rb):
        """The segment's elapsed steps include planning holds and may contain no correction."""
        rows = acknowledged_steps(rb, rb.steps - result.get("actions", 0))
        # Both an explicit wait and grip stabilization before transit use the contact servo.
        contact_move = action.get("profile") == "contact" and action["skill"] not in ("wait", "set_gripper")
        active = [r for r in rows if r.phase in ("trajectory", "retreat", "escape", "gripper")
                  or (r.phase == "contact" and contact_move)]
        if not active:
            return
        self._correction(active[-1].step)
        self.settle_required |= any(r.phase != "trajectory" for r in active)
        grip = next((r for r in active if r.phase == "gripper"), None)
        if grip is not None:
            self.release_after_step = grip.step - 1 if action.get("gripper") == "open" else None
        # An escape or withdrawal must not replace the object of a prior release.
        if grip is not None or (self.release_after_step is None and any(r.phase == "contact" for r in active)):
            self.critical_xyz = np.asarray(rb.eef_pose()[1]).copy()

    def _clock_escape(self, rb):
        # A model or perception wait can require an active escape outside any segment.
        for row in reversed(getattr(getattr(rb, "step_ledger", None), "receipts", ())):
            if row.step <= (self.relevant_step or 0):
                break
            if (row.segment is None and row.phase == "escape" and row.clock_reason
                    and row.step <= rb.steps and row.confirmed):
                self._correction(row.step)
                self.settle_required = True
                break

    def _release_at(self, view):
        if view and self.release_after_step is not None and view["release_step"] > self.release_after_step:
            return view
        return None

    def _end(self, h, reason, **detail):
        self.unresolved_reason = reason
        h.finished = False
        h.log("finish_unconfirmed", reason=reason, **detail)
        return "finish_unconfirmed", None

    def decide(self, session, frames, grasp):
        """The current reply has already consumed one call when this runs."""
        h, motion, budget, world = session.h, session.motion, session.budget, session.world
        rb = h.rb
        rb.step_phase = "review_hold"
        release = motion.release_machine
        if reason := budget.stop():
            return self._end(h, reason)
        self._clock_escape(rb)
        issues = list(getattr(session, "return_changes", ()))
        # A step is committed at its start. Frame k is measured after the kth action.
        if self.relevant_step is not None and (frames.step < self.relevant_step or
                frames.t_phys_s <= (self.relevant_step - 1) * world.dt_s + 1.e-9):
            issues.append("pre_action_exposure")
        observed = self._release_at(getattr(session, "request_release", None))
        returned = self._release_at(getattr(session, "return_release", None))
        at_request = session.request_held if hasattr(session, "request_held") else held_view(session, frames)
        latest = getattr(session, "return_frames", None)
        if at_request or release.state == "HELD":
            updated = held_view(session, latest) if latest is not None else at_request
            h.log("finish_hold_visibility", request=at_request, at_return=updated)
            if not at_request or not updated or at_request["committed_step"] != updated["committed_step"]:
                issues.append("lost_reference")
            for view in (at_request, updated):
                if view and view["reason"] != "visible":
                    issues.append(view["reason"])
        elif observed or returned:
            h.log("finish_visibility", request=observed, at_return=returned)
            if observed and latest is not None and not _same_release(observed, returned):
                issues.append("lost_reference")
            if returned and not _same_release(observed, returned):
                issues.append("new_release_evidence")
            for view, exposure in ((observed, frames), (returned, latest)):
                if view and exposure is not None and view["frame_step"] != exposure.step:
                    issues.append("lost_reference")
                if view and view["reason"] != "visible":
                    issues.append(view["reason"])
        elif not visible(frames, self.critical_xyz) or (
                latest is not None and not visible(latest, self.critical_xyz)):
            issues.append("occluded_target")
        if release.unconfirmed:
            issues.append("gripper_unconfirmed")
        if grasp.last_open and not grasp.last_open["ok"]:
            issues.append("opening_failed")
        if self.reviewed:
            if issues:
                return self._end(h, "review_unresolved", evidence=issues)
            h.finished = True
            return "finished", None
        before = relative_positions(world)
        retract, lost, held = None, None, 0
        if self.settle_required or issues:
            remaining = budget.steps_left
            retract = motion.clear_view_retract(math.inf if remaining is None else remaining,
                                                grasp.release_settled and not release.unconfirmed)
            if retract and retract.get("steps", 0) > 0:
                issues.append("view_changed")
            if reason := budget.stop():
                return self._end(h, reason)
            ticks = math.ceil(session.policy.review_settle_s / world.dt_s - 1.e-9)
            if budget.steps_left is not None and budget.steps_left < ticks:
                return self._end(h, "settle_window_short", required=ticks)
            held, lost = motion.settle_hold(ticks)
            if held != ticks or getattr(rb, "latched_terminal", False):
                return self._end(h, "settle_interrupted", held_steps=held)
            if lost is not None:
                issues.append("grip_lost")
            current = session.capture()
            session.observe(current)
            if reason := budget.stop():
                return self._end(h, reason, held_steps=held)
            if release.unconfirmed and "gripper_unconfirmed" not in issues:
                issues.append("gripper_unconfirmed")
            settled_hold = held_view(session, current)
            settled = self._release_at(release_view(world, current))
            if at_request or settled_hold:
                h.log("finish_hold_visibility", settled=settled_hold)
                if not at_request or not settled_hold or at_request["committed_step"] != settled_hold["committed_step"]:
                    issues.append("lost_reference")
                if settled_hold and settled_hold["reason"] != "visible":
                    issues.append("settled_target_occluded")
            elif settled or observed or returned:
                h.log("finish_visibility", settled=settled)
                if not _same_release(observed, settled):
                    issues.append("lost_reference" if not settled else "new_release_evidence")
                if settled and settled["reason"] != "visible":
                    issues.append("settled_target_occluded")
            elif not visible(current, self.critical_xyz):
                issues.append("settled_target_occluded")
            issues.extend(position_changes(before, world))
        self.settle_required = False
        if not issues:
            h.finished = True
            return "finished", None
        why = budget.stop(request=True, review=True)
        if why is None and budget.wait_steps and not world.is_safe_to_wait_world():
            why = "unsafe_to_wait"
        if why:
            return self._end(h, why, evidence=issues, budget=budget.snapshot())
        self.reviewed = True
        feedback = dict(kind="execution_feedback", reason="finish_settle_review", held_steps=held,
                        held_s=round(held * world.dt_s, 4), checklist=list(checklist()),
                        evidence_changes=sorted(set(issues)))
        if retract:
            feedback["clear_view_retract"] = retract
        if lost:
            feedback["thin_grip_lost_during_hold"] = lost
        extra = review_evidence(motion, grasp.last_open)
        if extra:
            feedback.update(extra)
            h.log("settle_evidence", **extra)
        return None, feedback
