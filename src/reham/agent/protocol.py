"""Single policy prompt, calibrated observation encoding and per-episode measurement memory."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
import math

import numpy as np

from reham.geometry import mat_to_quat_wxyz, quat_wxyz_to_mat
from reham.perception.frames import FrameSet, exposure
from reham.perception.measurement import _round_p1, measure_and_register
from .actions import ProtocolRepairError, compile_dsl, down_reference, is_anchor_id, measurement_ids
from .wire import FORMAT_NAME, INSTRUCTIONS, harness_schema, protocol_hash
from .llm import image_part, text_part
from .policy import DEFAULT_POLICY


@dataclass(frozen=True)
class Calibration:
    hand_to_site: np.ndarray
    gripper: dict
    views: Mapping[str, str]    # model view -> sensor name
    dt_s: float
    tracking_views: tuple[str, str] | None = None

    def __post_init__(self):
        R = np.asarray(self.hand_to_site)
        if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3)) or not np.isclose(np.linalg.det(R), 1.):
            raise ValueError("expected a proper hand-to-site rotation")
        if not math.isfinite(self.dt_s) or self.dt_s <= 0.:
            raise ValueError("expected a positive control period")
        if not self.views or len(set(self.views.values())) != len(self.views):
            raise ValueError("camera names must be unique")
        if self.tracking_views is not None and (len(self.tracking_views) != 2
                or len(set(self.tracking_views)) != 2 or not set(self.tracking_views) <= self.views.keys()):
            raise ValueError("tracking views must name two distinct calibrated cameras")

    def tracking_sensors(self):
        """Camera roles belong to the rig. Adding an unrelated view must not change the pair."""
        if self.tracking_views is None:
            raise ValueError("a live session requires calibrated tracking views")
        return tuple(self.views[name] for name in self.tracking_views)


CONTEXT_KEYS = frozenset({
    "task_prompt",
    "step",
    "max_steps",
    "steps_remaining",
    "frame_id",
    "current_segment",
    "queue_remaining",
    "segment_history",
    "feedback",
    "gripper_command",
    "obstacle_map",
    "tool_results",
    "capabilities",
    "timing",
    "measured_anchors", "budget", "clock", "world", "motion_evidence",
})

_PRIVATE_KEYS = frozenset({
    "success",
    "score",
    "task_success",
    "task_name",
    "env_name",
    "goal",
    "robolab_success",
    "libero_success",
    "libero_success_observed",
    "first_libero_done_step",
    "post_retreat_settled_goal",
    "strict_dynamic_success",
    "carrier_score",
    "physically_lifted",
    "physically_released",
    "bilateral_contact",
    "final_stable_10",
    "last10_relative_position_spread_m",
    "last10_relative_rotation_spread_rad",
    "reward",
    "oracle",
    "evaluator",
    "physical_truth",
    "ground_truth",
    "answer_key",
    "bddl",
    "task_bddl",
    "simulator_contacts",
    "scene_object_poses",
    "object_truth",
    "success_predicates",
    "subtask_scores",
    "subtask_progress",
    "task_id",
    "benchmark",
    "success_step",
    "scene_collision_free",
    "added_obstacle_collision_free",
    "collision_free",
    "colliding_pairs",
    "robot_contacts_over_1mm",
    "new_object_contacts",
    "physical_contact_onsets",
    "robot_max_depth",
    "object_max_depth",
    "max_wall_penetration_m",
    "robot_scene_max_penetration_m",
    "onsets",
    "violations",
    "evaluator_safety_brake",
    "collision_free_success",
    "raw_goal_success",
    "success_wo_collision",
    "object_poses",
    "contact_truth",
    "official_score",
})

_HEAVY_KEYS = frozenset({
    "scene_points",
    "scene_point_object_ids",
    "points_world",
    "point_cloud",
    "mask",
    "masks",
    "arrays",
    "rgb",
    "images",
    "image_url",
    "backend_provenance",
})


def _jsonable(value):
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _public(value, path="context", *, mask_candidate=False):
    # Only these two top-level tables use track IDs as keys. "mask" and "reward"
    # are legal IDs, but every field in the corresponding record is still filtered.
    if path in {"context.active_anchors", "context.motion_evidence"}:
        if not isinstance(value, Mapping) or any(not isinstance(k, str) or not isinstance(v, Mapping)
                                                 for k, v in value.items()):
            raise ValueError(f"expected an ID-to-evidence mapping at {path}")
        return {ident: _public(record, f"{path}[{ident!r}]") for ident, record in value.items()}
    if isinstance(value, Mapping):
        forbidden = set(value) & _PRIVATE_KEYS
        # A segmentation confidence is public only in the measured mask record.
        # Do not propagate this exception into nested objects or other feedback.
        if (mask_candidate and path.startswith("context.tool_results[")
                and set(value) == {"bbox_pixels", "area_pixels", "score", "score_calibrated"}
                and value["score_calibrated"] is False and type(value["score"]) in (float, int)):
            forbidden = forbidden - {"score"}
        if forbidden:
            raise ValueError(f"private evaluator fields at {path}: {sorted(forbidden)}")
        result = {
            str(key): _public(item, f"{path}.{key}")
            for key, item in value.items()
            if key not in _HEAVY_KEYS and key != "mask_candidates"
        }
        candidates = value.get("mask_candidates")
        if isinstance(candidates, (list, tuple)):
            result["mask_candidates"] = [
                _public(record, f"{path}.mask_candidates[{i}]", mask_candidate=True)
                for i, record in enumerate(candidates[:3])]
            result["mask_candidate_count"] = result.get("mask_candidate_count", len(candidates))
            result["mask_candidates_omitted"] = max(0, len(candidates) - 3)
        return result
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return {"array_omitted": True, "shape": list(value.shape)}
        return _public(value.tolist(), path)
    if isinstance(value, (tuple, list)):
        return [_public(item, f"{path}[{i}]") for i, item in enumerate(value)]
    return _jsonable(value)


def _camera(frame, dt_s):
    h, w = frame.rgb.shape[:2]
    if (frame.rgb.shape != (h, w, 3) or frame.depth.shape != (h, w) or frame.robot_mask.shape != (h, w)
            or not min(h, w)):
        raise ValueError("RGB, depth and masks must share a calibrated display raster")
    K, T = frame.K, frame.T_wc
    if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all()
            or min(K[0, 0], K[1, 1]) <= 0):
        raise ValueError("invalid camera calibration")
    native = frame.meta.get("native")
    H, W = native["depth"].shape if native is not None else (h, w)
    sx, sy = W / w, H / h
    if native is not None and not np.allclose(np.diag((sx, sy, 1.)) @ K, native["K"]):
        raise ValueError("display pixels must be registered to native depth")
    return dict(display_wh=[w, h], depth_wh=[W, H], native_scale_xy=[sx, sy], t_phys_s=exposure(frame, dt_s),
                focal_length_px=[float(K[0, 0]), float(K[1, 1])],
                principal_point_px=[float(K[0, 2] - .5), float(K[1, 2] - .5)],
                position_world_m=T[:3, 3].tolist(), rotation_world_from_camera=T[:3, :3].tolist())


class AgentProtocol:
    def __init__(self, harness, calibration: Calibration):
        self.h, self.rb, self.calibration = harness, harness.rb, calibration
        self.model = self.rb.model
        self.hand_to_site = np.asarray(calibration.hand_to_site, float)
        self._last_hand_q = None
        policy = getattr(harness, "policy", None) or DEFAULT_POLICY
        self.history = deque(maxlen=policy.history_size)
        self.measured_anchors = deque(maxlen=policy.anchor_memory_size)
        self.active_anchors = {}
        self.directional_candidates = set()
        self.down0 = None

    def _views(self, frames):
        if not isinstance(frames, FrameSet):
            raise TypeError("expected a synchronized FrameSet")
        labels = {name: label for label, name in self.calibration.views.items()}
        public = [labels.get(name, name) for name in frames]
        if any(not name or any(c.isspace() for c in name) for name in public):
            raise ValueError("invalid view name")
        period = self.calibration.dt_s
        calibrated = [f if f.dt_s is not None else replace(f, dt_s=period) for f in frames.values()]
        return FrameSet(public, calibrated, dt_s=period)

    def metadata(self, frames):
        """Use integer pixel centres on both rasters. T_wc maps OpenCV camera axes into the world."""
        return dict(frame="world", camera_axes="right,down,forward", pixel_centres="integer",
                    native_mapping="(display_uv + 0.5) * native_scale_xy - 0.5",
                    gripper=_public(self.calibration.gripper, "geometry.gripper"), hand_to_site=self.hand_to_site.tolist(),
                    cameras={k: _camera(f, self.calibration.dt_s) for k, f in self._views(frames).items()})

    def site_rotation(self, hand_quaternion_wxyz):
        return quat_wxyz_to_mat(hand_quaternion_wxyz) @ self.hand_to_site

    def pose_wxyz(self, R, p):
        return np.r_[p, mat_to_quat_wxyz(R @ self.hand_to_site.T)].tolist()

    def measured_pose(self, q=None):
        q = self.rb.q() if q is None else q
        site, position = self.model.site_pose(np.atleast_2d(q))
        hand_q = mat_to_quat_wxyz(site[0] @ self.hand_to_site.T)
        if self._last_hand_q is not None and hand_q @ self._last_hand_q < 0:
            hand_q *= -1
        self._last_hand_q = hand_q
        gripper = self.calibration.gripper
        opened = gripper["nominal_open_inner_gap_m"]
        closed = gripper.get("nominal_empty_closed_inner_gap_m", 0.)
        closure = np.clip((opened - self.rb.finger_opening()) / (opened - closed), 0., 1.)
        return np.r_[position[0], hand_q, closure].tolist()

    def execution_timing(self, step):
        step = int(step)
        dt = self.calibration.dt_s
        maximum = getattr(self.rb, "max_steps", None)
        remaining = max(0, maximum-step) if maximum is not None else None
        limit = getattr(self.h.astra, "max_calls", None)
        return dict(control_hz=1./dt, dt_s=dt, executed_steps=step, executed_s=step * dt, max_steps=maximum,
                    steps_remaining=remaining, execution_remaining_s=None if remaining is None else remaining * dt,
                    model_wait_physics_rate=getattr(self.rb, "realtime_factor", 0.),
                    calls_remaining=None if not limit else max(0, limit-len(self.h.astra.calls)))

    def measure(self, frames: FrameSet, requests, captured_at_s=None):
        requests = list(requests)
        try:
            measurement_ids(requests)
        except (TypeError, KeyError, ValueError) as exc:
            raise ProtocolRepairError(f"contract: {exc}", requests) from None
        views = self._views(frames)
        table = getattr(self.h, "visual_table_z", getattr(self.h, "table_z", None))
        q = next(iter(views.values())).q
        _, grip_site = self.model.site_pose(np.atleast_2d(q))
        output = measure_and_register(views, requests, frames.step, self.h.seg, self.active_anchors,
                                      captured_at_s=captured_at_s, table_z=table, grip_site_xyz=grip_site[0])
        for item in output["results"]:
            if item["kind"] != "point" or item["status"] != "ok":
                continue
            view = item["view"]
            t = exposure(views[view], self.calibration.dt_s)
            point = dict(id=item["id"], xyz_m=item["point_world_m"], frame_id=frames.step, t_phys_s=t,
                         view=view, pixel=item["pixel"])
            self.measured_anchors.append(_round_p1(point, 3))
            if item["id"] in self.active_anchors:
                self.active_anchors[item["id"]]["t_phys_s"] = t
        return output

    def _remember(self, step, answer):
        summary = {"historical_contract_frame": step, "status": answer["status"], "why": answer["why"][:240],
            "segments": [{k: s[k] for k in ("id", "object", "checkpoint")} |
                         {"skill": s["candidates"][0]["skill"], "candidate_count": len(s["candidates"])}
                         for s in answer["segments"]],
            "measurement_intents": [{k: m[k] for k in ("id", "kind", "query", "view", "frame_id", "pixel")}
                                    for m in answer["measurements"]]}
        self.history.append({"role": "assistant", "content": json.dumps(summary, ensure_ascii=False)})

    def request(self, frames: FrameSet, context):
        views = self._views(frames)
        step = int(frames.step)
        q = next(iter(views.values())).q
        if step != self.rb.steps or any(not np.array_equal(frame.q, q) for frame in views.values()):
            raise ValueError("all views and proprioception must refer to the same robot state")
        if unexpected := set(context) - CONTEXT_KEYS:
            raise ValueError(f"unexpected context keys {sorted(unexpected)}")
        if not isinstance(self.h.instruction, str):
            raise ValueError("expected a text instruction")
        pose = self.measured_pose(q)
        if self.down0 is None:
            self.down0 = down_reference(pose[3:7], self.hand_to_site)
        geometry = self.metadata(frames)
        available = {key: {k: v[k] for k in ("xyz_m", "frame_id", "t_phys_s", "valid_until_s") if k in v}
                     for key, v in self.active_anchors.items() if is_anchor_id(key)
                     if not any(v.get(k) for k in ("needs_reverify", "stale", "invalid_reason", "read_only"))}
        timing = {**self.execution_timing(step), **context.get("timing", {})}
        current = _public({**context, "timing": timing,
                           "gripper_command": "close" if self.rb.grip_cmd > 0 else "open",
                           "measured_anchors": list(self.measured_anchors), "active_anchors": available,
                           "tool_results": _round_p1(context.get("tool_results", []), 4)})
        fields = dict(task=self.h.instruction, step=step, frame_id=step, robot_pose_wxyz=pose,
                      down0_hand_wxyz=self.down0.tolist(), measured_gap_mm=1000. * self.rb.finger_opening(),
                      joint_position_rad=q[:7].tolist(), joint_velocity_rad_s=self.rb.joint_vel()[:7].tolist(),
                      geometry=geometry, context=current)
        sense = getattr(self.rb, "finger_joint_rad", None)
        if callable(sense):
            fields["finger_joint_rad"] = _public(sense(), "finger_joint_rad")
        fields = _round_p1(fields, 6)
        content = [text_part(json.dumps(fields, allow_nan=False, ensure_ascii=False, separators=(",", ":")))]
        for name, frame in views.items():
            content.extend((text_part(f"{name} upright RGB, frame {step}"), image_part(frame.rgb)))
        self.h.log("model_request", frame_id=step, protocol_sha256=protocol_hash(), calibration=geometry,
                   history_contracts=len(self.history), robot_pose_wxyz=pose)
        call = getattr(self.h, "model_call", None) or self.h.astra.call
        raw, _ = call(FORMAT_NAME, INSTRUCTIONS, content, harness_schema(),
                      effort=self.h.astra.effort, history=list(self.history))
        answer = compile_dsl(raw, frame_id=step, views={k: v.rgb.shape[:2] for k, v in views.items()},
                             active_anchors=available, down0_hand_wxyz=self.down0)
        self.directional_candidates = set(answer["directional"])
        self._remember(step, answer)
        return answer
