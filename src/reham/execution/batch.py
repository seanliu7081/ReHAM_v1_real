"""Typed intentions bound to a single exposure. Coordinates stay symbolic until execution."""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from math import isfinite
from typing import Literal


def _vector(values, size):
    if len(values) != size or any(type(x) not in (float, int) or not isfinite(x) for x in values):
        raise ValueError(f"expected {size} finite coordinates")
    return tuple(map(float, values))


@dataclass(frozen=True)
class Target:
    reference: Literal["world", "entry", "anchor"]
    xyz_m: tuple[float, float, float]   # absolute position, entry delta, or anchor offset
    anchor_id: str | None
    source_frame_id: int
    rotation: Literal["keep", "down", "quaternion"]
    hand_wxyz: tuple[float, float, float, float] | None
    offset_frame: Literal["world"] = "world"
    valid_until_s: float | None = None  # absent deadline still requires fresh anchor evidence

    @classmethod
    def parse(cls, data, frame_id, source):
        anchor = data.get("anchor_id")
        position = data["xyz_m"]
        q = data.get("quaternion_wxyz")
        rotation = source.get("rotation", "keep" if q is None else "quaternion")
        if rotation not in ("keep", "down", "quaternion") or (rotation == "keep") != (q is None):
            raise ValueError("unknown or inconsistent rotation intent")
        if anchor is not None:
            if position is not None or data["skill"] != "move_to_pose" or not anchor:
                raise ValueError("ambiguous anchor reference")
            reference, position = "anchor", data["offset_xyz_m"]
        else:
            reference = "world" if data["skill"] == "move_to_pose" else "entry"
        exposure = source.get("frame_id", frame_id)
        if type(exposure) is not int or not 0 <= exposure <= frame_id:
            raise ValueError("anchor must come from the current or an earlier frame")
        return cls(reference, _vector(position, 3), anchor, exposure, rotation,
                   None if q is None else _vector(q, 4), valid_until_s=source.get("valid_until_s"))


@dataclass(frozen=True)
class Candidate:
    index: int
    skill: Literal["move_to_pose", "move_relative", "approach", "wait", "set_gripper"]
    profile: Literal["transit", "contact"]
    gripper: Literal["open", "close", "keep"]
    max_steps: int
    target: Target | None
    directional: bool

    @classmethod
    def parse(cls, index, data, frame_id, source, directional):
        skill, profile, grip = data["skill"], data["profile"], data["gripper"]
        steps = data["max_steps"]
        if profile not in ("contact", "transit") or type(steps) is not int or not 1 <= steps <= 120:
            raise ValueError("invalid motion profile or step budget")
        if skill in ("move_to_pose", "move_relative", "approach"):
            if grip != "keep" or (skill == "approach" and profile != "contact"):
                raise ValueError("invalid arm command")
            target = Target.parse(data, frame_id, source)
        elif (skill == "wait" and grip == "keep") or (skill == "set_gripper" and grip in ("open", "close")):
            if any(data.get(k) is not None for k in ("xyz_m", "quaternion_wxyz", "anchor_id")):
                raise ValueError("non-motion candidate cannot carry a target")
            target = None
        else:
            raise ValueError("invalid command")
        return cls(index, skill, profile, grip, steps, target, directional)

    def command(self):
        """Lower a typed candidate to the control API without resolving its reference."""
        result = dict(skill=self.skill, profile=self.profile, gripper=self.gripper, max_steps=self.max_steps,
                      xyz_m=None, quaternion_wxyz=None, observation_after=False, route=None)
        if self.target is not None:
            target = self.target
            result.update(anchor_id=target.anchor_id, offset_xyz_m=None)
            result["offset_xyz_m" if target.reference == "anchor" else "xyz_m"] = list(target.xyz_m)
            if target.hand_wxyz is not None:
                result["quaternion_wxyz"] = list(target.hand_wxyz)
        return result


@dataclass(frozen=True)
class Segment:
    id: str
    object: str | None
    checkpoint: Literal["none", "observe", "held", "released"]
    checkpoint_object: str | None
    candidates: tuple[Candidate, ...]

    def command(self):
        return dict(id=self.id, object=self.object, checkpoint=self.checkpoint,
                    checkpoint_object=self.checkpoint_object, candidates=[c.command() for c in self.candidates])


@dataclass(frozen=True)
class ActionBatch:
    frame_id: int
    status: Literal["execute", "measure", "finish", "blocked"]
    actions: tuple[Segment, ...]
    measurements: tuple[dict, ...]
    obstacle_map: dict | None
    directional: frozenset[tuple[str, int]]

    @property
    def segments(self):
        return tuple(s.command() for s in self.actions)

    @classmethod
    def parse(cls, answer, frame_id, directional=()):
        if type(frame_id) is not int or frame_id < 0 or answer.get("frame_id", frame_id) != frame_id:
            raise ValueError("response frame mismatch")
        state = answer["status"]
        segments = answer["segments"]
        queries = tuple(deepcopy(answer["measurements"]))
        if state not in ("execute", "measure", "finish", "blocked"):
            raise ValueError(f"unknown batch status {state}")
        if (state == "execute") != bool(segments) or len(segments) > 24:
            raise ValueError("only executable batches can contain nonempty segments")
        if state == "measure" and not queries or state in ("blocked", "finish") and queries:
            raise ValueError("inconsistent measurement batch")
        if len(queries) > 8 or any(q["frame_id"] != frame_id for q in queries):
            raise ValueError("measurement frame mismatch or too many measurements")
        directional = frozenset(map(tuple, answer.get("directional", directional)))
        intents = answer.get("intents", {})
        actions = []
        for s in segments:
            sid = s["id"]
            if not 1 <= len(s["candidates"]) <= 3 or s["checkpoint"] not in ("none", "observe", "held", "released"):
                raise ValueError("invalid candidates or checkpoint")
            metadata = intents.get(sid, [{}] * len(s["candidates"]))
            candidates = tuple(Candidate.parse(i, c, frame_id, metadata[i], (sid, i) in directional)
                               for i, c in enumerate(s["candidates"]))
            actions.append(Segment(sid, s["object"], s["checkpoint"], s["checkpoint_object"], candidates))
        return cls(frame_id, state, tuple(actions), queries, deepcopy(answer["obstacle_map"]), directional)


class TransitObstacleMap:
    """A model's latest transit exclusions. Reuse preserves the evidence timestamp."""

    def __init__(self):
        self._route = {"avoid_boxes": [], "clearance_m": 0.0}
        self.revision = 0
        self.updated_at_step = None

    def update(self, value, step):
        if value is None:
            return
        self._route = deepcopy({k: value[k] for k in self._route})
        self.revision += 1
        self.updated_at_step = int(step)

    def snapshot(self):
        return dict(**deepcopy(self._route), revision=self.revision, updated_at_step=self.updated_at_step,
                    source="model_estimate" if self.revision else "uninitialized")
