"""The only model-facing syntax. Validate a complete proposal before any action or tool runs."""
from __future__ import annotations

import json
import math
import re

import numpy as np

from .wire import _STATUS, harness_schema
from reham.execution.batch import ActionBatch
from reham.geometry import mat_to_quat_wxyz, quat_wxyz_to_mat, top_down_rotation

_CHECKPOINT = {"@obs": "observe", "@held": "held", "@rel": "released"}
_ID = r"[^\s:+@|,=\[\]]{1,64}"
_SUFFIX = re.compile(r"(?<!\S)(obj=|@(?:obs|held|rel)(?=\s|=|$))")
_NUM = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")


class ProtocolRepairError(ValueError):
    def __init__(self, message, raw_plan=None):
        super().__init__(message)
        draft = "" if raw_plan is None else json.dumps(raw_plan, ensure_ascii=False, default=str)
        # A rejected JSON string can contain an unpaired surrogate. Keep its repair record writable.
        draft = draft.encode("utf-8", "backslashreplace").decode("utf-8")
        self.evidence = {"reason": str(message), "source": "rejected_model_proposal",
                         "draft_json": draft[:12000], "draft_truncated": len(draft) > 12000,
                         "no_candidate_executed": True}


def is_anchor_id(name):
    """Names starting with __ belong to motion, prior and released-object tracks."""
    return (isinstance(name, str) and not name.startswith("__") and name.isprintable()
            and re.fullmatch(_ID, name) is not None)


def measurement_ids(requests):
    """Validate the whole batch before a measurement can overwrite an existing anchor."""
    seen = set()
    for i, request in enumerate(requests):
        name = request["id"]
        if not is_anchor_id(name):
            raise ValueError(f"meas[{i}]: expected a printable short id without a reserved __ prefix")
        if name in seen:
            raise ValueError(f"meas[{i}]: measurement ids must be unique within a response")
        seen.add(name)
    return seen


def _conform(value, schema, path="response"):
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                _conform(value, option, path)
                return
            except ValueError:
                pass
        raise ValueError(f"invalid {path}")
    kind = schema["type"]
    valid = {"object": lambda: isinstance(value, dict), "array": lambda: isinstance(value, list),
             "string": lambda: isinstance(value, str) and bool(value.strip()),
             "number": lambda: type(value) in (int, float) and math.isfinite(value),
             "integer": lambda: type(value) is int,
             "null": lambda: value is None}[kind]()
    if not valid or ("enum" in schema and value not in schema["enum"]):
        raise ValueError(f"invalid {path}")
    if kind == "object":
        if set(value) != set(schema["properties"]):
            raise ValueError(f"missing or unexpected fields in {path}")
        for key, item in value.items():
            _conform(item, schema["properties"][key], f"{path}.{key}")
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 100):
            raise ValueError(f"invalid length of {path}")
        for index, item in enumerate(value):
            _conform(item, schema["items"], f"{path}[{index}]")
    elif kind == "string":
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"invalid Unicode in {path}") from None
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
            raise ValueError(f"invalid length of {path}")
    elif kind in ("number", "integer"):
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError(f"invalid range for {path}")


def down_reference(initial_hand_wxyz, hand_to_site):
    """Level the measured site's jaw heading, then transform the exact downward pose to hand space."""
    initial_site = quat_wxyz_to_mat(initial_hand_wxyz) @ hand_to_site
    jaw_xy = initial_site[:2, 0]
    if np.linalg.norm(jaw_xy) < 1e-8:
        # In a side-on reset the jaw can be vertical; the orthogonal site axis fixes the yaw.
        jaw_xy = [-initial_site[1, 1], initial_site[0, 1]]
    site = top_down_rotation(math.atan2(jaw_xy[1], jaw_xy[0]))
    q = mat_to_quat_wxyz(site @ hand_to_site.T)
    return -q if np.dot(q, initial_hand_wxyz) < 0 else q


def _number(token):
    if not _NUM.fullmatch(token) or not math.isfinite(value := float(token)):
        raise ValueError(f"invalid finite number {token!r}")
    return value


def _vector(token, size):
    if token.startswith("[") and token.endswith("]"):
        token = token[1:-1]
    axes = token.split(",")
    if len(axes) != size:
        raise ValueError(f"expected {size} comma-separated numbers")
    return [_number(v) for v in axes]


def _rotation(token, down0):
    if token == "keep":
        return None
    if token.startswith("down"):
        angle = math.radians(math.remainder(_number(token[4:]), 360)) / 2.
        c, s = math.cos(angle), math.sin(angle)
        w, x, y, z = map(float, down0)
        q = [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]
        norm = math.hypot(*q)
        if not math.isfinite(norm) or abs(norm - 1.) > .05:
            raise ValueError("invalid calibrated downward quaternion")
        return [value / norm for value in q]
    if token.startswith("q="):
        q = _vector(token[2:], 4)
        n = math.hypot(*q)
        if abs(n - 1.) > .05 + 1e-12:
            raise ValueError("q= norm must be within 0.05 of one")
        return [axis / n for axis in q]
    raise ValueError(f"unknown rotation {token!r}")


def _measurement(line, frame_id, views):
    name, colon, detail = line.partition(":")
    name = name.strip()
    if not colon:
        raise ValueError("expected 'id: view pixel' or 'id: kind view ...'")
    query_start = re.search(r"(?<!\S)q=", detail)
    body = detail[:query_start.start()] if query_start else detail
    query = detail[query_start.end():].strip() if query_start else None
    terms = re.sub(r"\s*,\s*", ",", body.strip()).split()
    read_only = bool(terms and terms[0] == "inspect")
    if read_only:
        terms.pop(0)
    kind = terms.pop(0) if terms and terms[0] in {"point", "surface", "segment"} else "point"
    if not terms or (view := terms.pop(0)) not in views:
        raise ValueError(f"unknown view, choose from {list(views)}")
    if query is not None and not 1 <= len(query) <= 160:
        raise ValueError("mask query must have 1..160 characters")
    pixel = region = None
    for term in terms:
        if term.startswith("box="):
            if region is not None:
                raise ValueError("duplicate box")
            region = _vector(term[4:], 4)
        else:
            if pixel is not None:
                raise ValueError("duplicate pixel or unexpected measurement option")
            pixel = _vector(term, 2)
    if kind == "segment" and (query is None or pixel is not None):
        raise ValueError("segment needs a query and optional region, without a pixel")
    if kind == "surface" and query is None and region is None and pixel is None:
        raise ValueError("surface needs a query, region or pixel")
    if kind == "point" and pixel is None:
        raise ValueError("point needs a pixel")
    height, width = views[view]
    if region is not None:
        x0, y0, x1, y1 = region
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("region outside the displayed image or unordered")
    if pixel is not None:
        u, v = pixel
        if not (0 <= u <= width-1 and 0 <= v <= height-1):
            raise ValueError("pixel outside the displayed image")
        if region is not None and not (x0 <= u < x1 and y0 <= v < y1):
            raise ValueError("pixel outside the requested region")
    item = dict(id=name, kind=kind, view=view, pixel=pixel, region=region, query=query, frame_id=frame_id)
    if read_only:
        item["read_only"] = True
    return item


def _candidate(text, available, down0):
    words = re.sub(r"\s*,\s*", ",", text.strip()).split()
    if not words:
        raise ValueError("empty candidate")
    cmd, *args = words
    if cmd in {"open", "close"}:
        if args:
            raise ValueError(f"unexpected {cmd} option")
        return dict(skill="set_gripper", gripper=cmd, profile="contact", xyz_m=None, quaternion_wxyz=None,
                    max_steps=16 if cmd == "open" else 20), {}
    if cmd == "wait":
        if len(args) != 1 or not re.fullmatch(r"[0-9]+", args[0]):
            raise ValueError("wait requires one integer step count")
        steps = int(args[0])
        if not 1 <= steps <= 120:
            raise ValueError("wait must be 1..120 control steps")
        return dict(skill="wait", gripper="keep", profile="contact", xyz_m=None, quaternion_wxyz=None,
                    max_steps=steps), {}
    if cmd not in {"T", "C"}:
        raise ValueError(f"unknown operation {cmd!r}")
    skill = "move_to_pose"
    if args and args[0] in {"a", "d"}:
        skill = "approach" if args.pop(0) == "a" else "move_relative"
    if len(args) not in (1, 2):
        raise ValueError("motion needs a position and optional rotation")
    target, *rot = args
    anchor = offset = xyz = None
    if target.startswith("@"):
        if skill != "move_to_pose":
            raise ValueError("anchor targets require enabled anchors and an absolute move")
        anchor, plus, delta = target[1:].partition("+")
        if not plus or not is_anchor_id(anchor):
            raise ValueError("expected @id+dx,dy,dz without a reserved __ prefix")
        offset = _vector(delta, 3)
    else:
        xyz = _vector(target, 3)
    candidate = dict(skill=skill, profile="transit" if cmd == "T" else "contact", xyz_m=xyz,
                     quaternion_wxyz=_rotation(rot[0], down0) if rot else None)
    if anchor is not None:
        if anchor not in available:
            raise ValueError(f"unknown or inactive point anchor {anchor!r}")
        if max(map(abs, offset)) > .50:
            raise ValueError("anchor offsets must be within 0.50 m per axis")
    if skill == "approach" and cmd != "C":
        raise ValueError("approach requires contact")
    if skill != "move_to_pose" and math.hypot(*xyz) > (1. if cmd == "T" else .08) + 1e-12:
        raise ValueError("relative translation exceeds the motion envelope")
    candidate.update(anchor_id=anchor, offset_xyz_m=offset, gripper="keep", max_steps=120 if cmd == "T" else 80)
    source = available.get(anchor, {})
    intent = {key: source[key] for key in ("frame_id", "valid_until_s") if key in source}
    intent["rotation"] = ("keep" if not rot or rot[0] == "keep" else
                          "down" if rot[0].startswith("down") else "quaternion")
    return candidate, intent


def _segment(line, available, down0):
    tokens = _SUFFIX.split(line)
    alternatives = tokens[0].split("|")
    if not 1 <= len(alternatives) <= 3:
        raise ValueError("expected 1..3 alternatives")
    obj, checkpoint, check_obj = None, "none", None
    for tag, value in zip(tokens[1::2], tokens[2::2]):
        value = value.strip()
        if "|" in value or re.search(r"(?<!\S)@", value):
            raise ValueError("object and checkpoint must follow alternatives")
        if tag == "obj=" and obj is None and checkpoint == "none" and 1 <= len(value) <= 64:
            obj = value
        elif tag in _CHECKPOINT and checkpoint == "none" and (not value or value.startswith("=")):
            checkpoint = _CHECKPOINT[tag]
            check_obj = (value[1:].strip() or None) if value else obj
            if check_obj and len(check_obj) > 64:
                raise ValueError("checkpoint name too long")
        else:
            raise ValueError("invalid or duplicate obj/checkpoint suffix")
    if any(name and name.startswith("__") for name in (obj, check_obj)):
        raise ValueError("object and checkpoint names must not use the reserved __ prefix")
    candidates, metadata = [], []
    for i, text in enumerate(alternatives):
        try:
            candidate, source = _candidate(text, available, down0)
        except ValueError as exc:
            raise ValueError(f"candidate {i+1}: {exc}") from None
        candidate.update(observation_after=False, route=None)
        candidates.append(candidate)
        metadata.append(source)
    if len({(c["gripper"], c["skill"] == "wait") for c in candidates}) > 1:
        raise ValueError("alternatives must preserve motion/gripper/wait and open/close semantics")
    return dict(object=obj, checkpoint=checkpoint, checkpoint_object=check_obj, candidates=candidates), metadata


def _rows(label, values, parse):
    parsed = []
    for i, line in enumerate(values):
        try:
            if not line.isprintable():
                raise ValueError("expected one printable line without control characters")
            parsed.append(parse(line))
        except ValueError as exc:
            raise ValueError(f"{label}[{i}]: {exc}") from None
    return parsed


def directional_candidates(lines, segments):
    """Retain explicit heading intent lost when the parser normalizes rotations to quaternions."""
    directional = set()
    for line, segment in zip(lines, segments):
        for i, alternative in enumerate(_SUFFIX.split(line, maxsplit=1)[0].split("|")):
            for token in alternative.split():
                if token.startswith("q=") or (token.startswith("down") and float(token[4:]) % 360 != 0):
                    directional.add((segment["id"], i))
    return directional

def compile_dsl(raw, *, frame_id, views, active_anchors=None, down0_hand_wxyz=(0., 1., 0., 0.)):
    """Views map camera aliases to (display height, display width) for this exposure."""
    try:
        _conform(raw, harness_schema())
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError("expected current nonnegative frame id")
        measurements = _rows("meas", raw["meas"], lambda line: _measurement(line, frame_id, views))
        declared = measurement_ids(measurements)
        available = {k: v for k, v in (active_anchors or {}).items() if k not in declared
                     and not any(v.get(key) for key in ("stale", "needs_reverify", "invalid_reason", "read_only"))}
        available.update({q["id"]: {"frame_id": frame_id} for q in measurements if q["kind"] == "point"
                          and not q.get("read_only")})
        parsed = _rows("ops", raw["ops"], lambda line: _segment(line, available, down0_hand_wxyz))
        segments, intents = [], {}
        for index, (segment, metadata) in enumerate(parsed):
            segment["id"] = f"segment_{index+1:02d}"
            segments.append(segment)
            intents[segment["id"]] = metadata
        route = None
        if raw["boxes"] is not None:
            if raw["s"] != "exec":
                raise ValueError("only execute may update transit exclusions")
            boxes = raw["boxes"]["b"]
            if any(any(a >= b for a, b in zip(row[:3], row[3:])) for row in boxes):
                raise ValueError("box lower coordinates must be below upper coordinates")
            route = dict(clearance_m=raw["boxes"]["c"], avoid_boxes=[
                dict(lower_xyz_m=row[:3], upper_xyz_m=row[3:]) for row in boxes])
        answer = dict(status=_STATUS[raw["s"]], why=raw["why"], obstacle_map=route, segments=segments,
                      measurements=measurements, frame_id=frame_id, intents=intents,
                      directional=sorted(directional_candidates(raw["ops"], segments)))
        ActionBatch.parse(answer, frame_id)
        return answer
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ProtocolRepairError(f"contract: {exc}", raw) from None
