"""Localize a transit obstruction from measured robot poses and the certified path."""
from __future__ import annotations

import numpy as np

from reham.world.scene import OCC, UNKNOWN


def _measured_path(rb, stop, q, measured_q):
    """The trigger precedes braking. A static obstacle must survive both measured sweeps."""
    measured = np.asarray(measured_q, float)
    if (measured.ndim != 2 or len(measured) < 2 or not np.array_equal(measured[-1], q)
            or not np.isfinite(measured).all()):
        return None
    brakes = int(stop.get("brake_ticks", 0))
    first = stop.get("first_step")
    last = stop.get("last_step", rb.steps)
    if brakes < 0 or last != rb.steps:
        return None
    if first is not None and len(measured) != last - brakes - first + 2:
        return None
    if brakes:
        rows = getattr(getattr(rb, "step_ledger", None), "receipts", ())[-brakes:]
        if len(rows) != brakes or any(
                row.step != last - brakes + i or row.phase != "brake" or not row.acknowledged
                or row.measured is None or len(row.measured) != len(q)
                or not np.isfinite(row.measured).all() for i, row in enumerate(rows, 1)):
            return None
        measured = np.vstack((measured, [row.measured for row in rows]))
    return measured


def contact_front(h, timed, stop, finger, measured_q, sweep, previous):
    """Rank the leading surfaces of individual links. Only unseen, unswept points can add evidence."""
    scene = h.scene
    q = np.asarray(stop.get("stop_q", h.rb.q()), float)
    if len(q) < 9:
        # A nominal finger setting can explain nearby geometry but never a tactile witness.
        q = h.rm.full_q(q, finger)[0]
        measured_q = None
    k = stop["step"]
    dq = timed.q[min(k + 1, len(timed.q) - 1)] - timed.q[max(k - 1, 0)]
    poses = np.tile(q, (4, 1))
    poses[1, :7] -= .5 * dq
    poses[2, :7] += .5 * dq
    poses[3, :7] = timed.q[k]
    # Preserve independent measured finger coordinates when rotating the arm.
    fk = h.rm.fk(poses)
    W = h.rm.points_world(poses, fk=fk)
    groups, bodies = h.checker.pg, h.rm.points.body
    names = list(h.rm.body_names)
    if h.checker.attached is not None:
        R, p = h.rm.site_pose(poses, *fk)
        payload = p[:, None] + np.einsum("nij,kj->nki", R, h.checker.attached.pts_site)
        W = np.concatenate((W, payload), axis=1)
        groups = np.r_[groups, np.full(payload.shape[1], 3)]
        bodies = np.r_[bodies, np.full(payload.shape[1], len(names))]
        names.append("payload")
    pts, v = W[0], W[2] - W[1]
    speed = np.linalg.norm(v, axis=1)
    direction = v / np.maximum(speed[:, None], 1e-12)
    group_names = ("arm", "palm", "finger", "payload")
    static_dist, obstacles = h.observed_obstacles(pts)

    def nearest(i):
        if not np.isfinite(static_dist[i]):
            return None
        return {"object": obstacles[i], "distance_m": round(float(static_dist[i]), 4)}

    group_near = {}
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        group_near[group_names[g]] = nearest(ix[np.argmin(static_dist[ix])])

    def blind(points):
        ix = scene.index(points)
        valid = scene.inside(ix)
        keys = tuple(ix[valid].T)
        valid[valid] = ((scene.prior_free[keys] | (scene.state[keys] == UNKNOWN)) & (scene.state[keys] != OCC)
                        & (scene.label[keys] == 0) & ~scene.inferred[keys])
        return valid

    # A receding side of a rotating link cannot be its leading contact.
    # Project points in each physical body's *local direction of travel*,
    # allowing wrist/forearm and payload to have different tangents.
    front = np.zeros(len(pts), bool)
    moving = speed >= max(1e-6, .1 * speed.max())
    for body in np.unique(bodies[moving]):
        part = bodies == body
        ix = np.flatnonzero(part & moving)
        lead = np.einsum("ij,ij->i", pts[ix] - pts[part].mean(0), direction[ix])
        front[ix[lead >= lead.max() - scene.res]] = True
    ahead = pts + .003 * direction
    covered = front & (static_dist <= .025)
    unseen = front & blind(ahead) & (static_dist > .025)
    measured = _measured_path(h.rb, stop, q, measured_q)
    if sweep is None or measured is None:
        return {"contact_group": None, "contact_body": None, "approx_contact_xyz_m": None,
                "contact_localization": "uncertain_unverified_sweep", "contact_near": nearest(np.argmin(static_dist)),
                "contact_near_by_group": group_near, "tactile_patch_points": 0}, None
    poses = h.rm.fk(measured)
    sweep_ids = np.flatnonzero(unseen)
    swept = np.zeros(len(pts), bool)
    swept[sweep_ids] = sweep.excludes(ahead[sweep_ids], poses)
    unseen &= ~swept
    patch = None
    candidates = unseen.copy()
    if previous is not None:
        # A recently written, still-covered front remains a candidate if
        # revisited. Its new OCC must not redirect the estimate elsewhere.
        candidates |= covered & (np.linalg.norm(ahead - previous, axis=1) < scene.res)
    if swept.any() and not candidates.any() and not covered.any():
        return {"contact_group": None, "contact_body": None, "approx_contact_xyz_m": None,
                "contact_localization": "uncertain_after_measured_sweep", "contact_near": None,
                "contact_near_by_group": group_near, "swept_front_points": int(swept.sum()),
                "tactile_patch_points": 0}, None
    if not candidates.any():
        candidates = covered if covered.any() else front & ~swept
    if candidates.any():
        ix = np.flatnonzero(candidates)
        # First rank how far each part fell behind its certified reference
        # along its own tangent. For equal lag use speed and leading extent.
        lag = np.maximum(0., np.einsum("ij,ij->i", W[3, ix] - pts[ix], direction[ix]))
        extent = np.einsum("ij,ij->i", pts[ix] - pts.mean(0), direction[ix])
        i = ix[np.lexsort((extent, np.round(speed[ix], 8), np.round(lag, 5)))[-1]]
    else:
        i = int(np.argmin(static_dist))
    if unseen[i]:
        source = "blind_moving_surface_estimate"
        u = direction[i]
        a = np.cross(u, np.eye(3)[np.abs(u).argmin()])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        x, y = np.meshgrid(np.linspace(-.015, .015, 7), np.linspace(-.015, .015, 7))
        patch = ahead[i] + x.reshape(-1, 1) * a + y.reshape(-1, 1) * b
        patch = patch[blind(patch)]
        patch = patch[~sweep.excludes(patch, poses)]
    elif covered[i]:
        source = "moving_surface_near_mapped_obstacle"
    else:
        source = "motion_front_estimate" if front.any() else "stationary_nearest_geometry"
    return {"contact_group": group_names[groups[i]], "contact_body": names[bodies[i]],
            "contact_step": int(stop.get("last_step", h.rb.steps) - stop.get("brake_ticks", 0)),
            "approx_contact_xyz_m": ahead[i].round(5).tolist(), "contact_localization": source,
            "contact_near": nearest(i),
            "contact_near_by_group": group_near, "swept_front_points": int(swept.sum()),
            "tactile_patch_points": 0 if patch is None else len(patch)}, patch
