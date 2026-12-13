"""Evidence of a completed observable passage during a model request."""

import numpy as np
from scipy import ndimage

from reham.geometry import transform_points
from reham.perception.frames import exposure
from reham.world.tracker import pose_time


def departure_evidence(anchor, frames, bounds):
    last = anchor._frame
    if last is None or not anchor.ever_moved or len(anchor.live_points) < 8:
        return None
    history = [
        (pose_time(anchor, step), transform_points(T, anchor._origin))
        for step, T in sorted(anchor._poses.items())
        if pose_time(anchor, step) >= anchor.current_time - 1.20
    ]
    if len(history) < 5 or history[-1][0] - history[0][0] < 0.75:
        return None
    t = np.array([row[0] for row in history])
    dt = getattr(anchor, "dt_s", None)
    if np.any(np.diff(t) <= 0) or abs(t[-1] - exposure(last, dt)) > 1e-7:
        return None
    xyz = np.array([row[1] for row in history])
    xy, _ = last.project(xyz)
    pixel_axis = int(np.argmax(np.abs(xy[-1] - xy[0])))
    sign = np.sign(xy[-1, pixel_axis] - xy[0, pixel_axis])
    h, w = last.depth.shape
    dimension = (w, h)[pixel_axis]
    along = sign * np.diff(xy[:, pixel_axis])
    if np.min(along) < -0.75 or along.sum() < 0.045 * dimension or np.mean(along > 0.25) < 0.8:
        return None
    live, z = last.project(anchor.live_points)
    span = live[:, pixel_axis]
    valid = (z > 0.03) & (live[:, 0] >= 0) & (live[:, 0] < w) & (live[:, 1] >= 0) & (live[:, 1] < h)
    distance = (dimension - 1 - span) if sign > 0 else span
    border = valid & (distance >= -1) & (distance < max(3.0, 0.015 * dimension))
    if border.sum() < 3:
        return None
    points = anchor.live_points[valid & (distance < 0.075 * dimension)]
    if len(points) < 8:
        return None
    # Actual, unoccluded depth behind the last observed edge, for multiple fresh
    # keyframes. An occluder produces an earlier depth and cannot prove departure.
    clear = []
    for fr in frames:
        if (fr.name != last.name or fr.step <= last.step or not np.allclose(fr.T_wc, last.T_wc, atol=0.003)
                or not np.allclose(fr.K, last.K, atol=1e-5)):
            continue
        stamp = exposure(fr, dt)
        if stamp <= t[-1] or (clear and (fr.step <= clear[-1][0] or stamp <= clear[-1][2])):
            continue
        uv, z = fr.project(points)
        idx = np.floor(uv).astype(int)
        fh, fw = fr.depth.shape
        on = (idx[:, 0] >= 1) & (idx[:, 0] < fw - 1) & (idx[:, 1] >= 1) & (idx[:, 1] < fh - 1) & (z > 0.03)
        if on.sum() < 8:
            continue
        yy, xx = idx[on, 1], idx[on, 0]
        depth = ndimage.minimum_filter(
            np.where(np.isfinite(fr.depth) & ~fr.robot_mask, fr.depth, 0.0), size=3
        )
        confirmed = float(np.mean(depth[yy, xx] > z[on] + 0.006))
        if confirmed >= 0.70:
            clear.append((fr.step, confirmed, stamp))
        else:
            clear.clear()
    if len(clear) < 3 or clear[-1][2] - clear[0][2] < .4 - 1e-9:
        return None
    axis = int(np.argmax(np.abs(xyz[-1] - xyz[0])))
    direction = float(np.sign(xyz[-1, axis] - xyz[0, axis]))
    slopes = [
        direction * (xyz[j, axis] - xyz[i, axis]) / (t[j] - t[i])
        for j in range(1, len(t))
        for i in range(j)
        if t[j] - t[i] >= 0.55
    ]
    speed = float(np.quantile(slopes, 0.10) - 2 * max(0.0005, anchor.position_sigma) / (t[-1] - t[0]))
    if speed < 0.020:
        return None
    bound = float(bounds[1 if direction > 0 else 0][axis])
    return dict(
        last_step=last.step,
        end_step=clear[-1][0],
        last_time_s=float(t[-1]),
        end_time_s=clear[-1][2],
        camera=last.name,
        pixel_axis=pixel_axis,
        pixel_sign=float(sign),
        edge_pixels=int(border.sum()),
        in_view_samples=len(history),
        observed_s=float(t[-1] - t[0]),
        clear_frames=len(clear),
        clear_fraction_min=min(row[1] for row in clear),
        world_axis=axis,
        world_sign=direction,
        speed_lower_m_s=speed,
        last_position_m=float(xyz[-1, axis]),
        map_boundary_m=bound,
    )


def passed_window(evidence, now):
    if not evidence:
        return False
    # This verdict concerns only the completed observed pass. The measured
    # outward trend must also place the first opportunity beyond the mapped
    # interaction window. The track stays UNTRACKED, including for collision.
    last = evidence["last_time_s"]
    elapsed = now - last
    if elapsed <= 0 or now > evidence["end_time_s"] + 15.0:
        return False
    displacement = evidence["speed_lower_m_s"] * elapsed
    gap = evidence["world_sign"] * (evidence["map_boundary_m"] - evidence["last_position_m"])
    return displacement > max(0.0, gap) + 0.015
