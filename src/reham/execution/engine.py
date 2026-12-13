"""The episode's only segment queue. Robot controllers own local feedback laws."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .clock import UnsafeClockWait
from .ownership import BatchGrasps
from .batch import TransitObstacleMap


@dataclass
class GraspHistory:
    """Keep semantic attribution separate from measured attachment and release."""
    last_grasp: str | None = None
    last_release: str | None = None
    last_open: dict | None = None
    release_settled: bool = True

    def update(self, segment, action, result):
        if action["skill"] != "set_gripper":
            return
        if action["gripper"] == "open":
            self.last_open = {"ok": bool(result["ok"]), "reason": result["reason"]}
            self.release_settled = bool(result["ok"] and result.get("actions", 0) > 0)
            if result["ok"] and result.get("actions", 0) > 0:
                self.last_release, self.last_grasp = self.last_grasp, None
        elif action["gripper"] == "close":
            if result["ok"] and result.get("actions", 0) > 0:
                self.last_open = None
                self.release_settled = True
                self.last_grasp = segment["object"]


def suspend(segments):
    """Store unresolved intents, never extrapolated poses or internal execution flags."""
    keys = ("skill", "xyz_m", "quaternion_wxyz", "profile", "gripper", "anchor_id", "offset_xyz_m")
    return [{**{k: s[k] for k in ("id", "object", "checkpoint", "checkpoint_object")},
             "candidates": [{k: c[k] for k in keys if k in c} for c in s["candidates"]]}
            for s in segments]


_STOP_SKIP = frozenset({"ok", "reason", "actions", "candidate", "target_xyz_m", "request", "entry_xyz_m"})


def stop_details(result):
    """P1 segment_history "stop" (spec B2): the interrupted result's scalar detail fields (numbers rounded to 4 decimals,
    lists of <= 3 numbers kept), without ok/reason/actions/candidate; nested dicts, longer lists and None are left out
    (the latest segment's full result stays in feedback.evidence)."""
    def scalar(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return round(v, 4)
        if isinstance(v, str):
            return v
        return None

    out = {}
    for key, value in result.items():
        if key in _STOP_SKIP or key.startswith("_"):
            continue
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if len(value) <= 3 and all(isinstance(x, (int, float, np.integer, np.floating))
                                       and not isinstance(x, (bool, np.bool_)) for x in value):
                out[key] = [round(x, 4) for x in value]
            continue
        item = scalar(value)
        if item is not None:
            out[key] = item
    return out


class ExecutionEngine:
    def __init__(self, session, finish):
        self.session = session
        self.finish = finish
        self.ownership = BatchGrasps()
        self.obstacles = TransitObstacleMap()
        self.grasp = GraspHistory()
        self.pending = []

    def execute(self, batch, queue, measurements, history):
        """Return (terminal status, feedback). Each candidate retains its wire index."""
        session = self.session
        h, motion, world = session.h, session.motion, session.world
        anchors = session.protocol.active_anchors
        rb = h.rb
        self.obstacles.update(batch.obstacle_map, batch.frame_id)
        motion.set_obstacles(self.obstacles.snapshot())
        self.pending = []
        eligible, pending_contact = None, {}
        segments = batch.segments
        for index, segment in enumerate(segments):
            if reason := session.budget.stop():
                return reason, None
            remaining = list(segments[index + 1:])
            selected = segment if eligible is None else dict(segment, _eligible_indices=eligible)
            if pending_contact:
                selected["_pending_contact"] = pending_contact
            rb.step_queue, rb.step_segment_id, rb.step_candidate_index = queue, segment["id"], None
            rb.step_phase = segment["candidates"][0]["profile"]
            meta = dict(queue=queue, index=index, segment=segment)
            h.log("v3_segment_start", **meta)
            start = rb.steps
            try:
                result = world.execute(motion, selected, anchors, measurements, remaining)
                before_recovery = rb.steps
                world.record_segment(motion, selected, result)
                if rb.steps > before_recovery:
                    # An interrupted segment may still need a guarded retreat. Include
                    # its receipts in the review window, even after a zero-step refusal.
                    result = dict(result, actions=rb.steps - start, recovery_steps=rb.steps - before_recovery,
                                  attempted_steps=before_recovery - start)
            except (UnsafeClockWait, *getattr(motion, "interrupts", ())) as exc:
                # An interrupted planner wait also ends the active segment. If
                # the host stopped, it alone can resolve a pending publication.
                receipt = getattr(getattr(rb, "step_ledger", None), "pending", None)
                stopped = dict(ok=False, reason="episode_end", actions=rb.steps - start,
                               pending_step=getattr(receipt, "step", None), candidate=rb.step_candidate_index)
                if isinstance(exc, UnsafeClockWait):
                    stopped.update(reason=exc.reason, clock_reason=exc.phase)
                h.log("v3_segment_end", **meta, result=stopped)
                raise
            pose = session.protocol.measured_pose()
            opening = rb.finger_opening()
            self.ownership.observe(result, segment, anchors, opening, np.asarray(pose[:3]),
                                   held=motion.gripper_command == "close" and motion.holds_object())
            target = result.get("target_xyz_m")
            extra = dict(target_xyz_m=None if target is None else [round(float(x), 3) + 0. for x in target])
            if not result["ok"] and (stop := stop_details(result)):
                extra["stop"] = stop
            gap = round(1000.0 * opening, 2)
            h.log("v3_segment_end", **meta, result=result, gap_mm=gap,
                  gripper_command=motion.gripper_command, robot_pose_wxyz=pose)
            candidate = result.get("candidate", (result.get("eligible_candidate_indices") or [0])[0])
            action = segment["candidates"][candidate]
            self.grasp.update(segment, action, result)
            self.finish.committed(action, result, rb)
            evidence = dict(result, measured_pose_wxyz=pose, measured_gap_mm=gap)
            entry = dict(step=rb.steps, queue=queue, segment_id=segment["id"], object=segment["object"],
                         skill=action["skill"], profile=action["profile"],
                         status="succeeded" if result["ok"] else "interrupted",
                         reason=result["reason"], actions=result["actions"], measured_gap_mm=gap, **extra)
            history.append(entry)
            h.ledger.append(entry)
            if getattr(rb, "latched_terminal", False) or result["reason"] == "no_feasible_brake":
                return "no_feasible_brake", None
            if result.get("unsafe_to_wait"):
                h.log("dyna_safety_stop", segment=segment["id"], reason=result["reason"])
                return "unsafe_to_wait", None
            checkpoint = segment["checkpoint"]
            successor = result.get("next_entry") or {}
            pending_contact = {}
            eligible = (successor.get("eligible_candidate_indices")
                        if successor.get("status") == "executable" else None)
            if successor.get("status") == "pending_contact":
                pending_contact = dict.fromkeys(successor["pending_contact_indices"], successor["contact_anchor"])
                eligible = sorted(set(successor["eligible_candidate_indices"]).union(pending_contact))
            if not result["ok"] or checkpoint != "none" or successor.get("status") == "infeasible":
                reason = (result["reason"] if not result["ok"] else
                          "visual_checkpoint" if checkpoint != "none" else "next_entry_infeasible")
                if reason == "visual_checkpoint":
                    obj = self.grasp.last_release if checkpoint == "released" else self.grasp.last_grasp
                    evidence.update(state=checkpoint, object=segment["checkpoint_object"] or obj,
                                    semantic_verdict="awaiting_Astra_RGB_review")
                self.pending = suspend(remaining)
                break
        else:
            reason = "batch_complete"
        removed = self.ownership.handoff(anchors)
        if removed:
            evidence["stale_grasp_anchors"] = removed
        feedback = dict(kind="execution_feedback", reason=reason, segment_id=segment["id"], evidence=evidence,
                        remaining_segment_ids=[s["id"] for s in self.pending])
        h.log("v3_handoff", queue=queue, feedback=feedback)
        return None, feedback
