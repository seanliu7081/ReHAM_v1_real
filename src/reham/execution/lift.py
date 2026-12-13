"""Attribute a newly visible side of a grasp using independent RGB-D and hand motion."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def co_moving_surface(source, patch, hand_poses, old_step, step, gap):
    """Return grip-site samples only for a contiguous surface moving rigidly with the hand.

    A lid and its side wall need not share texture or a segmentation mask. Require
    both measured surfaces to follow the same actual lift between the same two
    exposures. A single proximity observation cannot establish ownership.
    """
    if old_step >= step or not np.isfinite(gap) or gap <= 0:
        return None, "invalid_sample", {}
    rotations, sites = hand_poses
    movement = sites[1] - sites[0]
    travel = float(np.linalg.norm(movement))
    detail = dict(travel_m=travel, rise_m=float(movement[2]))
    if travel < .005 or movement[2] < .004:
        return None, "insufficient_lift", detail
    local = []
    for key, track in (("source", source), ("patch", patch)):
        if (track.state == "UNTRACKED" or getattr(track, "independent_release", False)
                or old_step not in track._poses or step not in track._poses
                or track._frame.step != step or len(track.points) < 24):
            return None, key + "_missing", detail
        # Compare the same physical points in the two encoder-derived hand frames.
        xyz = np.asarray(track.points)
        delta = track._poses[old_step] @ np.linalg.inv(track._poses[step])
        prior = (xyz @ delta[:3, :3].T + delta[:3, 3] - sites[0]) @ rotations[0]
        current = (xyz - sites[1]) @ rotations[1]
        if not np.all(np.isfinite(current)) or not np.all(np.isfinite(prior)):
            return None, key + "_invalid", detail
        residual = np.linalg.norm(current - prior, axis=1)
        error = float(np.quantile(residual, .95))
        detail[key + "_p95_m"] = error
        if error > min(.0045, .45 * travel):
            return None, key + "_slip", detail
        local.append(current)
    known, seen = local
    # New points must touch the named material and pass through the grasp
    # footprint. A neighbouring item travelling on a common support is distinct.
    distance = cKDTree(known).query(seen)[0]
    near = distance <= .008
    detail.update(seam_samples=int(near.sum()), separation_m=float(distance.min()))
    if near.sum() < 8 or len(np.unique(np.floor(seen[near] / .002), axis=0)) < 4:
        return None, "disjoint", detail
    band = (abs(seen[:, 0]) <= .5 * gap + .012) & (np.abs(seen[:, 1]) <= .5 * gap + .012)
    if band.mean() < .85 or np.count_nonzero(band & (abs(seen[:, 2]) < .020)) < 8:
        return None, "outside_grip", detail
    return np.vstack(local), "verified", detail
