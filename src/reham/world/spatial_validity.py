"""Material-point and lost-surface validity in physical camera time."""
from enum import Enum
from reham.execution.steps import acknowledged_steps
from reham.perception.frames import exposure
from reham.perception.measurement import material_appearance

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


class SpatialKind(str, Enum):
    WORLD_WAYPOINT = "WORLD_WAYPOINT"
    MATERIAL_POINT = "MATERIAL_POINT"
    LOST_REACHABLE_REGION = "LOST_REACHABLE_REGION"


def _free_cells(frame, points, radius):
    """A whole cell must project into measured, unoccluded free space at this exposure."""
    uv, z = frame.project(points)
    valid = (z > .02 + radius) & np.isfinite(uv).all(axis=1)
    x, y = np.floor(np.where(valid[:, None], uv, 0.)).astype(int).T
    h, w = frame.depth.shape
    valid &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    free = np.zeros(len(points), bool)
    if not valid.any():
        return free
    ids = np.flatnonzero(valid)
    # Bound the perspective footprint of the enclosing sphere, including the
    # extra apparent motion toward the image edge for a nearer corner.
    fx, fy = frame.K[0, 0], frame.K[1, 1]
    du = fx + abs(uv[ids, 0] - frame.K[0, 2])
    dv = fy + abs(uv[ids, 1] - frame.K[1, 2])
    widths = np.ceil(radius * np.maximum(du, dv) / (z[ids] - radius)).astype(int)
    mask = frame.robot_mask | frame.meta.get("held_mask", False)
    depth = np.where(np.isfinite(frame.depth) & ~mask, frame.depth, 0.)
    for width in np.unique(widths):
        if width * 2 >= min(h, w):
            continue
        part = ids[widths == width]
        near = ndimage.minimum_filter(depth, size=2*int(width)+1, mode="constant", cval=0.)
        free[part] = near[y[part], x[part]] > z[part] + radius + .012
    return free


class LostReachableState:
    """Isotropic absolute-speed reach from the last trusted surface, carved at exposure time."""
    kind = SpatialKind.LOST_REACHABLE_REGION
    initial_radius = .020
    cell_size = .020

    def __init__(self, track):
        self.track = track
        self.pts_last = np.array(track.points, dtype=float, copy=True).reshape(-1, 3)
        self.T_last = np.array(getattr(track, "measured_transform", np.eye(4)), copy=True)
        self.center_last = np.array(getattr(track, "center", np.zeros(3)), copy=True)
        self.v_last = np.array(track.linear_velocity, copy=True)
        self.omega_last = np.array(getattr(track, "angular_velocity", np.zeros(3)), copy=True)
        lever = np.linalg.norm(self.pts_last - self.center_last, axis=1).max(initial=0.)
        self.speed_bound = max(.12, np.linalg.norm(self.v_last) + lever*np.linalg.norm(self.omega_last))
        self.t_last = self.t_state = float(track.current_time)
        self.origin = cKDTree(self.pts_last)
        self.residual = None
        self.cell_radius = 0.
        self.last_exposure = self.t_last
        self.views = set()
        self.empty = False

    def distance(self, points, t):
        """Lower bound to the surviving occupied set. Later optical cuts cannot clear an earlier pose."""
        original = self.origin.query(points)[0] - self.initial_radius - self.speed_bound*max(0., t-self.t_last)
        if self.residual is None or t < self.t_state - 1.e-9:
            return original
        residual = self.residual.query(points)[0] - self.cell_radius - self.speed_bound*max(0., t-self.t_state)
        return np.maximum(original, residual)

    def observe(self, frame, bounds):
        if frame is None or self.empty or not len(self.pts_last):
            return
        t = exposure(frame)
        view = (frame.step, frame.name)
        if t < self.last_exposure-1.e-9 or view in self.views:
            return
        if t > self.last_exposure+1.e-9:
            self.views.clear()
        self.views.add(view)
        self.last_exposure = t
        reach = self.initial_radius + self.speed_bound*max(0., t-self.t_last)
        lo, hi = self.pts_last.min(0)-reach, self.pts_last.max(0)+reach
        if bounds is not None:
            lo, hi = np.maximum(lo, bounds[0]), np.minimum(hi, bounds[1])
        if np.any(hi < lo):
            self.empty = True
            return
        # Bound memory on very long horizons. A coarser cell must still pass
        # the full projection/depth test before it is removed.
        size = max(self.cell_size, (hi-lo).max()/80.)
        radius = np.sqrt(3.)*size/2
        axes = [np.arange(np.floor(a/size), np.floor(b/size)+1)*size+size/2 for a,b in zip(lo,hi)]
        cells = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1,3)
        cells = cells[self.distance(cells,t) <= radius+1.e-9]
        free = _free_cells(frame, cells, radius)
        if free.any():
            self.residual = cKDTree(cells[~free])
            self.cell_radius = radius
            self.empty = not len(self.residual.data)
            self.t_state = t


def mark_interaction(motion, segment, result, anchors):
    """A committed physical interaction makes nearby or named material points provisional."""
    if result.get("actions", 0) <= 0 or not anchors:
        return
    idx = result.get("candidate")
    if idx is None:
        return
    candidate = segment["candidates"][idx]
    rb = getattr(motion, "rb", None)
    last_step = getattr(rb, "steps", 0)
    start = last_step - result["actions"]
    phase = "gripper" if candidate.get("skill") == "set_gripper" else "contact"
    if rb is None or not any(r.phase == phase and r.segment == segment.get("id")
                             for r in acknowledged_steps(rb, start)):
        return
    observed = getattr(motion, "_last_constrained_evidence", None)
    if observed and start < observed["step"] <= last_step:
        result = {**observed, **result}
    reason = result.get("reason")
    force = np.linalg.norm(result.get("force_change_world_N", [0., 0., 0.]))
    if candidate.get("skill") == "set_gripper":
        evidence = candidate["gripper"]
    elif result.get("constrained") or "lateral_deflection_m" in result:
        evidence = "constrained"
    elif reason == "wrist_force_jump" or (reason == "segment_stall" and force >= 1.5):
        evidence = reason
    else:
        return
    point = result.get("interaction_xyz_m", result.get("actual_xyz_m"))
    if point is None and hasattr(rb, "eef_pose"):
        point = rb.eef_pose()[1]
    name = (segment.get("object") or "").casefold()
    for ident, entry in anchors.items():
        if entry.get("spatial_kind") == SpatialKind.WORLD_WAYPOINT or "xyz_m" not in entry:
            continue
        named = {str(entry.get(k, "")).casefold() for k in ("query", "object", "target_object")}
        nearby = point is not None and np.linalg.norm(np.subtract(entry["xyz_m"], point)) <= .08
        if nearby or (name and name in named) or ident == candidate.get("anchor_id"):
            entry.update(needs_reverify=True, interaction_reason=evidence,
                         interaction_step=getattr(rb, "steps", 0), interaction_force_N=float(force))


def reverify_static(motion, entry):
    if not entry.get("needs_reverify"):
        return None
    if (refresh := getattr(motion, "_refresh", None)) is not None:
        refresh()
    xyz = np.array([entry["xyz_m"]])
    unchanged = False
    for frame in getattr(motion, "frames", ()):
        if frame.step < entry["interaction_step"]:
            continue
        uv, z = frame.project(xyz)
        if not np.isfinite(uv[0]).all() or z[0] <= .03:
            continue
        u, v = np.floor(uv[0]).astype(int)
        h, w = frame.depth.shape
        if not (0 <= u < w and 0 <= v < h) or frame.robot_mask[v,u]:
            continue
        held = frame.meta.get("held_mask")
        if held is not None and held[v,u]:
            continue
        depth = frame.depth[v,u]
        if not np.isfinite(depth) or not .03 < depth < 5.:
            continue
        if abs(depth-z[0]) > .008:
            return "anchor_moved_after_interaction"
        original = entry.get("appearance")
        if original is not None and original["camera"] == frame.name and np.allclose(original["pose"], frame.T_wc, atol=1.e-5):
            patch = material_appearance(frame, [u,v])
            if patch is not None:
                unchanged |= np.max(np.abs(patch - original["rgb"])) <= 4.
    if unchanged:
        entry.pop("needs_reverify", None)
        return None
    return "anchor_stale_after_interaction"
