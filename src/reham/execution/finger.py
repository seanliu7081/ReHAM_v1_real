"""Check measured, asymmetric finger motion and native curved linkages."""
import numpy as np
from scipy.spatial import cKDTree

from .motion import attached_exclusion


def encoder_slides(q):
    """Measured linkage coordinates for FK, independent of the pad width calibration."""
    slides = np.asarray(q, float)[7:9]
    if slides.shape != (2,) or not np.isfinite(slides).all():
        raise ValueError("both finger encoders are required")
    return float(slides[0]) if slides[0] == -slides[1] else slides[None].copy()


def native_slide_bounds(robot, grip, dt):
    """Obtain per-encoder intervals in effective coordinates from the drive."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("invalid finger prediction interval")
    low, high = np.asarray(robot.finger_bounds(grip, dt), dtype=float)
    if (low.shape != (2,) or high.shape != (2,) or np.any(low > high)
            or not np.isfinite([low, high]).all()):
        raise ValueError("invalid finger sweep")
    return low, high


def finger_volumes(model, q_now, q_next, low, high, *, slices=2, max_bin=.002, start=0., stop=1.):
    """Cover each sub-interval for any admissible drive position at that time."""
    times = np.linspace(start, stop, 2*slices+1)
    arms = q_now[:7]+times[:,None]*(q_next[:7]-q_now[:7])
    radius = model.points.radius[model.points.group==2]
    # For a serial chain linear in the arm coordinates the second derivative
    # is bounded by reach times total angular travel squared.
    reach = np.linalg.norm(model.local_p,axis=1).sum()+max(
        np.linalg.norm(p,axis=1).max(initial=0.) for p in model.points.local)+np.max(np.abs([low,high]))
    curvature = reach*((stop-start)/slices*abs(q_next[:7]-q_now[:7]).sum())**2/8
    bins = getattr(model, "finger_bins", None)
    if bins is None:
        # Each independent prismatic slide translates linearly, so low/high
        # FK covers both unsymmetrical fingers without a Cartesian product.
        n = max(1, int(np.ceil(np.max(high-low)/max_bin)))
        configs = np.vstack([np.column_stack((arms, np.broadcast_to(f, (len(times),2)))) for f in (low, high)])
        edges = model.points_world(configs, groups=(2,)).reshape(2, len(times), -1, 3)
        fraction = (np.arange(n)+.5)/n
        centers = edges[0,None] + fraction[:,None,None,None]*(edges[1]-edges[0])[None]
        half_bin = .5*np.linalg.norm(edges[1]-edges[0],axis=-1)/n
    else:
        # Mimic joints follow a curve. The native model supplies inner
        # samples and an arc-length bound for each distinct collision point.
        qf, margin = bins(low, high, max_bin)
        n = len(qf)
        def sample(q):
            return model.points_world(np.column_stack((np.broadcast_to(q,(n,7)), qf)), groups=(2,))
        previous = sample(arms[0])
    for i in range(1, len(times), 2):
        if bins is None:
            before, middle, after = centers[:,i-1], centers[:,i], centers[:,i+1]
            padding = half_bin[i]
        else:
            if start == stop:
                before = middle = after = previous
            else:
                before, middle, after = previous, sample(arms[i]), sample(arms[i+1])
            previous, padding = after, margin
        motion = np.maximum(np.linalg.norm(middle-before, axis=-1), np.linalg.norm(middle-after, axis=-1))
        radii = radius + padding + motion + curvature
        yield times[i], middle.reshape(-1,3), radii.ravel(), (radii-.5*radius).ravel()


def check_sweep(model, robot, q_now, q_next, grip, dt, check_volume, *, static_cover=None, arm_path=None):
    """Check both native slide intervals, refining ambiguous time and aperture cells."""
    lo, hi = native_slide_bounds(robot, grip, dt)
    # A delayed actuator may not move at all during this command.
    lo, hi = np.minimum(lo, q_now[7:9]), np.maximum(hi, q_now[7:9])
    if static_cover is not None:
        return static_cover.check(q_now, q_next, lo, hi, arm_path, check_volume)
    for volume in finger_volumes(model, q_now, q_next, lo, hi):
        if not check_volume(volume, .25 * dt):
            continue
        start, stop = volume[0] - .25, volume[0] + .25
        resolution = getattr(robot, "guard_resolution_s", .002)
        slices = max(1, int(np.ceil((stop - start) * dt / resolution)))
        for fine in finger_volumes(model, q_now, q_next, lo, hi, slices=slices, max_bin=.0005,
                                   start=start, stop=stop):
            if hit := check_volume(fine, (stop - start) * dt / (2 * slices)):
                return hit
    return None


class StaticFingerCover:
    """Sweep both jaws through a native TRACE rollout against a stationary scene.

    The finger linkage moves in a rigid site frame. Only local geometry is
    cached. Every tick evaluates distances against the current scene again.
    """

    def __init__(self, model):
        self.model = model
        self.key = None

    def _local(self, lo, hi):
        # Outward rounding allows for encoder noise when the grip is latched.
        # The extra interval is part of the proof, not subtracted from margins.
        low, high = np.floor(lo * 5000.) / 5000., np.ceil(hi * 5000.) / 5000.
        key = (id(self.model.points), *low, *high)
        if key == self.key:
            return
        q = self.model.full_q(np.zeros((1, 7)))[0]
        R, p = self.model.site_pose(q[None])
        _, world, radii, _ = next(finger_volumes(self.model, q, q, low, high, slices=1,
                                                  start=0., stop=0., max_bin=.001))
        local = (world - p[0]) @ R[0]
        # Each coarse sphere encloses every native sample sphere in its
        # voxel. Keep the members for refinement near the clearance floor.
        cells = np.floor(local / .006).astype(np.int64)
        cells -= cells.min(axis=0)
        flat = np.ravel_multi_index(cells.T, cells.max(axis=0) + 1)
        _, first, inv = np.unique(flat, return_index=True, return_inverse=True)
        inv = inv.ravel()
        centers = (np.floor(local[first] / .006) + .5) * .006
        bound = np.zeros(len(centers))
        np.maximum.at(bound, inv, radii + np.linalg.norm(local - centers[inv], axis=1))
        self.coarse = centers, bound
        self.fine = local, radii, inv
        self.reach = (np.linalg.norm(self.model.local_p, axis=1).sum()
                      + np.linalg.norm(getattr(self.model, "site_p", 0.))
                      + np.max(np.linalg.norm(local, axis=1) + radii)
                      + np.max(np.abs([low, high])))
        self.key = key

    def check(self, q_now, q_next, lo, hi, path, check):
        if path is None:
            path = np.linspace(q_now[:7], q_next[:7], 5)
        path = np.asarray(path, float)
        if (path.ndim != 2 or len(path) < 2 or path.shape[1] != 7 or not np.isfinite(path).all()
                or not np.allclose(path[0], q_now[:7], atol=1e-12, rtol=0.)
                or not np.allclose(path[-1], q_next[:7], atol=1e-12, rtol=0.)):
            return {"group": "finger", "reason": "invalid_arm_sweep"}
        self._local(lo, hi)
        R, p = self.model.site_pose(self.model.full_q(path))
        local, radii, inv = self.fine
        centers, bound = self.coarse
        # Between consecutive native samples, a serial chain's deviation
        # from its chord is bounded by reach * total angular travel² / 8.
        curvature = self.reach * np.abs(np.diff(path, axis=0)).sum(axis=1)**2 / 8

        def visit(a, b):
            m = (a + b) // 2
            span = slice(a, b + 1)
            # The midpoint of each point's chord can be formed by averaging
            # its two affine transforms (no orientation interpolation).
            pm, rm = .5 * (p[a] + p[b]), .5 * (R[a] + R[b])
            dp = np.linalg.norm(p[span] - pm, axis=1).max() + curvature[a:b].max()
            dr = np.linalg.norm(R[span] - rm, axis=(1, 2)).max()

            def query(x, radius):
                margin = dp + dr * np.linalg.norm(x, axis=1)
                return check(x @ rm.T + pm, radius + margin, pm, dp)

            hit, mask = query(centers, bound)
            if not hit:
                return None
            if b > a + 1:
                return visit(a, m) or visit(m, b)
            # Refinement must cover *all* ambiguous groups, including the
            # companion that excludes only the contact target.
            if mask is None:
                return hit
            sel = mask[inv]
            return query(local[sel], radii[sel])[0]

        return visit(0, len(path) - 1)


def static_fingers(checker, points, radii, plane_radii, target, now):
    # Dynamic bodies are masked out of the static map and audited separately.
    # If a still-visible contact target is in both maps, only its matched
    # observations can exempt the fingers. A different labelled object remains.
    free = None
    if target is not None and target.state!='UNTRACKED' and abs(now-target.current_time)<.201:
        material = target.live_points
        if len(material):
            free = [(material, .002, True)]
    near = checker.near
    excluded = attached_exclusion(checker.attached)
    dist = near.distance(points, excluded, free_near=free, unknown=False)
    margins = dist-radii-.005
    plane = checker.scene.table_z
    if plane is not None:
        distance = getattr(checker.scene, "plane_distance", None)
        plane_margins = (distance(points) if distance else points[:,2]-plane) - plane_radii - .004
        index = int(np.argmin(plane_margins))
        if plane_margins[index]<0:
            return dict(group='plane_finger',witness_m=points[index].tolist(),margin_m=float(plane_margins[index]))
    index = int(np.argmin(margins))
    if margins[index]<0:
        point=points[index]
        cloud,cubes,centers,res,_=near._structs(excluded,None,free,False)
        detail={}
        if cloud is not None:
            d,j=cloud.query(point)
            obstacle=cloud.data[j]
            detail.update(nearest_surface_m=obstacle.tolist(),surface_distance_m=float(d),
                          target=target.anchor_id if target is not None else None)
            if target is not None and len(target.live_points):
                detail['surface_to_target_m']=float(cKDTree(target.live_points).query(obstacle)[0])
            if target is not None and len(target.points):
                detail['surface_to_occupied_target_m']=float(cKDTree(target.points).query(obstacle)[0])
        if cubes is not None:
            _,j=cubes.query(point,k=min(6,len(centers)))
            c=centers[np.atleast_1d(j)]
            faces=np.clip(point,c-res/2,c+res/2)
            d=np.linalg.norm(faces-point,axis=1)
            detail.update(nearest_inferred_m=faces[d.argmin()].tolist(),inferred_distance_m=float(d.min()))
        return dict(group='finger',witness_m=point.tolist(),margin_m=float(margins[index]),**detail)
