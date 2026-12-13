"""Model-visible prompt, schema and digest. Importable by the offline run auditor."""
import hashlib
import json

_STATUS = {"exec": "execute", "meas": "measure", "done": "finish", "block": "blocked"}
FORMAT_NAME = "reham_action_batch"
INSTRUCTIONS = """Control the robot from the task, current upright RGB images, measured pose and execution evidence.
Plan a useful batch. Decide object identity, grip pose, approach, contact, lift, release and retreat explicitly.
Old plans describe intent. Use current images and measurements to assess what actually moved.
Use the stated time and call budgets. When physics advances during reasoning, allow for target motion and
prefer current material anchors over stale positions. In a paused scene still check for changes after actions.

Return one JSON object with all fields {s, why, meas, ops, boxes}. State the decisive observation briefly in why.
s=exec has 1..24 ops lines and 0..8 meas lines. Inline measurements run on this exposure before the first motion.
s=meas has 1..8 meas lines, empty ops, and returns measurements for your next decision.
s=done requests completion. s=block means no useful recovery remains. Both have empty meas and ops.
boxes is null to retain the previous exclusions. Only exec may set {"c":clearance_m,"b":[[x0,y0,z0,x1,y1,z1]]}
with 0..4 optional world boxes for transit and 0..0.20 m clearance. Empty b clears boxes.
Protocol errors reject the entire draft before any action. Correct the indicated line.

Use camera names from geometry.cameras. Measure displayed image pixels, integer centres, u right and v down.
Use "id: VIEW u,v" for a point, or "id: KIND VIEW [u,v] [box=x0,y0,x1,y1] [q=text]". Brackets mean optional.
Use a unique short id. A point needs a visible material pixel. A surface needs a query, pixel or region.
A segment needs a short text query and no pixel. The box excludes its right and bottom edges.
q=text requests mask evidence. Without a query use calibrated depth. Measured local_geometry describes
only the visible patch. Check cross-view agreement and occlusion before relying on a value.
Use "id: inspect point VIEW u,v" for evidence without creating an anchor.

Each ops line is one segment. Use 1..3 alternatives for the same action separated by " | ".
Append obj=name once for the segment object, then optionally @obs, @held or @rel for a visual checkpoint
(observe, verify grasp, verify release). Append =name to a checkpoint to track another object.
Any checkpoint or interruption pauses the queue. Review current RGB and revise the remaining intent.
Motion syntax "T|C [d|a] TARGET [ROT]". Choose T for free-space TRACE transit, C for local contact.
The grip site position is in world metres. x,y,z is absolute. d means world displacement from measured
segment entry. a is a contact approach displacement. Transit envelope 1 m / 3.15 rad. Contact .08 m / .5 rad.
For absolute moves use @id+dx,dy,dz to follow a material point with a world offset within .50 m per axis.
Use only a current point request or an id listed in active_anchors. An invalid measurement blocks its dependent
alternatives. measured_anchors is historical evidence. Use separate meas when results change the strategy.
ROT omitted or keep holds entry orientation. down0 is the calibrated vertical hand heading.
downYaw rotates down0 about world +Z by Yaw degrees, e.g. down90. q=w,x,y,z is an absolute unit hand quaternion.
robot_pose_wxyz gives grip xyz, hand quaternion and closure fraction. Calibrated hand axes and gap are supplied.
Motion keeps the commanded gripper state. Other lines are open, close, or wait N for 1..120 control steps.
Do not mix these with motion alternatives. Avoid unnecessary waits. Account for the arm, palm, and carried load.
Example ops ["T @p+0,0,.06 down0 obj=cup","C @p+0,0,.01 obj=cup","close obj=cup @held"].

Arrival or a settled gap alone does not prove grasp, placement or release. Inspect close_check, thin_check,
grip_lost and visual evidence. Lift a new grasp gently before carrying. On a joint limit use the measured
direction and stop details to choose another orientation or back away. Never assume an interrupted action finished.
Before done, check inventory, support, seating, clearance, requested lift or release, and stability.
For lifted end states check the object's lowest point relative to its support. At finish_settle_review verify
the latest settled images and evidence, correct anything unresolved, or confirm with done."""


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def _string(limit=64):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def _vector_schema(size):
    return {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}


def harness_schema():
    line = {"type": "string", "minLength": 1}
    boxes = _object({"c": {"type": "number", "minimum": 0, "maximum": .2},
                     "b": {"type": "array", "items": _vector_schema(6), "maxItems": 4}})
    return _object({"s": {"type": "string", "enum": list(_STATUS)}, "why": _string(500),
                    "meas": {"type": "array", "items": line, "maxItems": 8},
                    "ops": {"type": "array", "items": line, "maxItems": 24}, "boxes": _nullable(boxes)})


def protocol_hash():
    data = json.dumps([INSTRUCTIONS, harness_schema()], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()
