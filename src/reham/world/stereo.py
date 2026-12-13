"""Register a recently observed material independently in two calibrated RGB-D views."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from reham.geometry import transform_points
from reham.perception.evidence import independent_pair
from reham.perception.frames import exposure
from reham.world.tracker import _chroma, _contradicts_depth, _excluded, _project_mask


def _visible_projection(frame, world):
    uv, z = frame.project(world)
    h, w = frame.depth.shape
    x, y = np.floor(np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1)).astype(int).T
    inside = (x>=1) & (x<w-1) & (y>=1) & (y<h-1) & (z>.02)
    x, y = x.clip(1, w-2), y.clip(1, h-2)
    visible = inside & ~_excluded(frame)[y, x] & (frame.depth[y, x] >= z-.005)
    return x, y, z, visible


def _correspondences(frame, world, pigment):
    x, y, z, visible = _visible_projection(frame, world)
    exclude = _excluded(frame)

    def camera_points(u, v):
        d = frame.depth[v, u]
        return np.column_stack(((u+.5-frame.K[0, 2])*d/frame.K[0, 0],
                                (v+.5-frame.K[1, 2])*d/frame.K[1, 1], d))

    observed = camera_points(x, y)
    measured = _chroma(frame.rgb[y, x]/255.)
    usable = visible & (abs(observed[:, 2]-z)<.005) & (np.linalg.norm(pigment-measured, axis=1)<.085)
    # A calibrated surface normal requires four valid neighbors on the same material.
    for du, dv in ((1,0), (-1,0), (0,1), (0,-1)):
        neighbor = _chroma(frame.rgb[y+dv, x+du]/255.)
        usable &= ~exclude[y+dv, x+du] & (abs(frame.depth[y+dv, x+du]-observed[:, 2]) < .004)
        usable &= np.linalg.norm(neighbor-measured, axis=1)<.065
    ids = np.flatnonzero(usable)
    if len(ids)<max(32, .24*visible.sum(), .07*len(world)):
        return None
    x, y = x[ids], y[ids]
    tangent_x = camera_points(x+1,y)-camera_points(x-1,y)
    tangent_y = camera_points(x,y+1)-camera_points(x,y-1)
    normal = np.cross(tangent_x,tangent_y) @ frame.T_wc[:3, :3].T
    normal /= np.maximum(1.e-12, np.linalg.norm(normal, axis=1, keepdims=True))
    return ids, transform_points(frame.T_wc, observed[ids]), normal, visible


def _fit(frame, source, pigment, predicted, *, max_iterations=7):
    T = predicted.copy()
    center = np.median(transform_points(T, source), axis=0)
    scale = np.quantile(np.linalg.norm(source-np.median(source, axis=0), axis=1), .8)
    if scale < .008:
        return None
    for _ in range(max_iterations):
        world = transform_points(T, source)
        matched = _correspondences(frame, world, pigment)
        if matched is None:
            return None
        ids, observed, normal, visible = matched
        residual = np.sum((observed-world[ids])*normal, axis=1)
        jacobian = np.column_stack((np.cross(world[ids]-center, normal)/scale, normal))
        weights = np.sqrt(np.minimum(1., .001/np.maximum(1.e-9, abs(residual))))
        update, _, rank, singular = np.linalg.lstsq(jacobian*weights[:,None], residual*weights, rcond=None)
        # A plane, a single edge or repeated points cannot establish a rigid pose.
        if rank!=6 or singular[-1]<.045*singular[0]:
            return None
        rotation = Rotation.from_rotvec(update[:3]/scale).as_matrix()
        T[:3, :3] = rotation @ T[:3, :3]
        T[:3, 3] = rotation@(T[:3, 3]-center) + center + update[3:]
        if np.linalg.norm(update)<.00005:
            break
    else:
        return None
    p50, p90 = np.quantile(abs(residual), [.5,.9])
    if p50>.0015 or p90>.0035:
        return None
    if np.count_nonzero(_contradicts_depth(frame, transform_points(T, source))) > .035*visible.sum():
        return None
    return T, float(len(ids)/visible.sum()), float(p50)


def two_view_pose(anchor, head, wrist, predicted):
    """Return a fused pose only if each view independently constrains all six degrees."""
    if (anchor.state != "SE3_POSE" or not anchor.ever_moved or len(anchor.points) < 32
            or not independent_pair(head, wrist, anchor.dt_s)
            or not 0. < exposure(head, anchor.dt_s) - exposure(anchor._frame, anchor.dt_s) <= .2 + 1.e-8):
        return None
    if np.linalg.norm(head.T_wc[:3, 3]-wrist.T_wc[:3, 3])<.04:
        return None
    occupied = transform_points(np.linalg.inv(anchor.measured_transform), anchor.points)
    if anchor._geometry is not None and len(anchor._geometry):
        geometry, colors = anchor._geometry[:, :3], anchor._geometry[:, 3:]/.024
    else:
        geometry, colors = anchor._reference, _chroma(anchor._colors)
    distance, nearest = cKDTree(geometry).query(occupied)
    keep = np.flatnonzero(distance<.006)
    if len(keep)<32:
        return None
    if len(keep)>2600:
        keep = keep[np.linspace(0,len(keep)-1,2600,dtype=int)]
    source, pigment = occupied[keep], colors[nearest[keep]]
    result = _paired_registration(head, wrist, predicted, source, pigment, source)
    if result is not None or anchor._geometry is None or len(anchor._geometry) < 32:
        return result
    # Collision occupancy includes the most recent depth returns. Its nearest
    # historical color may belong to a different face near edges. Use the
    # stored physical point-color pairs as another independent registration
    # template, retaining every occupied point in the pose-disagreement bound.
    keep = np.linspace(0, len(geometry)-1, min(2600, len(geometry)), dtype=int)
    envelope = np.vstack((geometry, occupied))
    result = _paired_registration(head, wrist, predicted, geometry[keep], colors[keep], envelope)
    if result is None:
        return None
    world = transform_points(result[3], occupied)
    for frame in (head, wrist):
        _, _, _, visible = _visible_projection(frame, world)
        if np.count_nonzero(_contradicts_depth(frame, world)) > .035 * visible.sum():
            return None
    return result


def _paired_registration(head, wrist, predicted, source, pigment, envelope):
    head_fit = _fit(head, source, pigment, predicted)
    if head_fit is None:
        return None
    wrist_fit = _fit(wrist, source, pigment, predicted)
    if wrist_fit is None:
        return None
    first, second = head_fit[0], wrist_fit[0]
    disagreement = np.linalg.norm(transform_points(first, envelope)-transform_points(second, envelope), axis=1)
    if np.max(disagreement)>.004 or Rotation.from_matrix(first[:3,:3]@second[:3,:3].T).magnitude()>.045:
        return None
    pivot = np.median(source, axis=0)
    T = np.eye(4)
    half = Rotation.from_matrix(second[:3,:3]@first[:3,:3].T).as_rotvec()*.5
    T[:3,:3] = Rotation.from_rotvec(half).as_matrix()@first[:3,:3]
    T[:3,3] = .5*(first[:3,:3]@pivot+first[:3,3]+second[:3,:3]@pivot+second[:3,3])-T[:3,:3]@pivot
    world = transform_points(T, source)
    if np.max(np.linalg.norm(transform_points(T,envelope)-transform_points(predicted,envelope),axis=1))>.012:
        return None
    cloud, rc = head.backproject(_project_mask(head,world))
    if not len(cloud):
        return None
    rgb = head.rgb[tuple(rc.T)]/255.
    dist, nearest = cKDTree(world).query(cloud)
    match = (dist<.004) & (np.linalg.norm(_chroma(rgb)-pigment[nearest], axis=1)<.085)
    mask = np.zeros_like(head.robot_mask)
    mask[tuple(rc[match].T)] = True
    idx = np.flatnonzero(match)
    if len(idx)<32:
        return None
    if len(idx)>1800:
        idx = idx[np.linspace(0,len(idx)-1,1800,dtype=int)]
    return mask, cloud[idx], rgb[idx], T, min(head_fit[1],wrist_fit[1]), max(head_fit[2],wrist_fit[2])
