"""Measured object surfaces, avoidance boxes and scene history shared by all drives."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree

from reham.world.scene import FREE, OCC, UNKNOWN, SceneMap, estimate_table_support, mask_points, voxel_down
from traceplan.support import support_distance
from .motion import Checker, Planner, observed_surface


HELD_MAX_RADIUS = .38
HELD_MASK_MARGIN = .015


class BoxChecker(Checker):
    """Avoidance boxes also apply to the private checker used by contact control."""
    boxes = ()

    def point_clearance(self, P, exclude=(), ignore_box=None, exact=True, unknown=True):
        if getattr(self.near, "gpu", None) is not None:
            return self.near.gpu.query(self.near, P, exclude, ignore_box, free_near=self.free_near,
                                       unknown=unknown, lookup=True, exact=exact, boxes=self.boxes)
        P = np.asarray(P, float)
        dist = super().point_clearance(P, exclude, ignore_box, exact=exact, unknown=unknown)
        for lo, hi in self.boxes:
            delta = np.maximum(lo - P, P - hi)
            box_dist = np.linalg.norm(delta.clip(min=0), axis=-1) + np.minimum(delta.max(axis=-1), 0)
            dist = np.minimum(dist, box_dist)
        return dist


def _support(h, points):
    height = getattr(h, "visual_table_z", getattr(h, "table_z", None))
    scene = getattr(h, "scene", None)
    if height is None:
        height = getattr(scene, "table_z", None)
    if height is None:
        return np.full(len(points), np.inf)
    return support_distance(points, height, getattr(h, "table_xy", getattr(scene, "table_xy", None)))


class LoadObservation:
    """Select the same observed material for planning, grasping and contact control."""

    def set_obstacles(self, snapshot):
        if snapshot is None:
            return
        pad = snapshot["clearance_m"]
        self.h.checker.boxes = [
            (np.asarray(b["lower_xyz_m"]) - pad, np.asarray(b["upper_xyz_m"]) + pad)
            for b in snapshot["avoid_boxes"]
        ]
        self.box_revision += 1

    def _payload_world(self):
        att = self.h.checker.attached
        if att is not None:
            R, p = self.rb.eef_pose()
            return p + att.pts_site @ R.T

    def _contact_checker(self):
        # A nearby connected component alone does not prove that an unlabelled
        # wall belongs to this hold. Contact exemptions require material identity.
        checker = copy(self.h.checker)
        checker.free_near = None
        if checker.attached is None:
            checker.attached = self.release_machine.measured_load
        return checker

    def _object_points(self, name, refs, holding=False, *, frames=None):
        """Choose a named, non-support mask nearest the requested pose in each camera."""
        clouds = []
        if name:
            for fr in self.frames if frames is None else frames:
                nearest = None
                for mask, score in self.h.seg.detect(fr.rgb, name):
                    pts = voxel_down(mask_points(fr, mask, erode=1), .004)
                    pts = pts[_support(self.h, pts) > .004]
                    if len(pts) < 3:
                        continue
                    distance = float(np.min(cKDTree(pts).query(refs)[0]))
                    if holding and distance > .05:
                        continue
                    if nearest is None or (distance, -score) < nearest[:2]:
                        nearest = (distance, -score, pts)
                if nearest is not None:
                    clouds.append(nearest[2])
        return voxel_down(np.concatenate(clouds), .004) if clouds else np.empty((0, 3))

    def _pad_component(self, R, p, opening, max_radius=HELD_MAX_RADIUS, link=.008, seed_margin=.008, *, frames=None):
        """Connected depth returns seeded by the physical pads, excluding measured supports."""
        geom = self.h.gripper_geom
        views = self.frames if frames is None else frames
        if not views:
            return np.empty((0, 3))
        pts = voxel_down(np.concatenate([fr.backproject(~fr.robot_mask, 2)[0] for fr in views]), .004)
        if not len(pts):
            return np.empty((0, 3))
        off_table = _support(self.h, pts) > .006
        off_support = off_table & ~self._support_planes(pts, off_table, p)
        sweep = getattr(getattr(self.h, "rm", None), "gripper_sweep", None)
        zlo, zhi = geom["pad_z"]
        if sweep is not None:
            axial = sweep(2. * geom["pad_inner_open"], opening).axial_delta_m
            zlo, zhi = zlo + axial, zhi + axial
        local = (pts - p) @ R
        center = np.array([0., 0., (zlo+zhi)/2])
        near = off_support & (np.linalg.norm(local - center, axis=1) < max_radius)
        candidates, local = pts[near], local[near]
        seed = ((np.abs(local[:, 0]) <= .5 * opening + seed_margin) &
                (np.abs(local[:, 1]) < geom["pad_y"] + seed_margin) &
                (local[:, 2] >= zlo - seed_margin) & (local[:, 2] <= zhi + seed_margin))
        if not seed.any():
            return np.empty((0, 3))
        tree = cKDTree(candidates)
        _, labels = connected_components(tree.sparse_distance_matrix(tree, link, output_type="coo_matrix"))
        return candidates[labels == np.bincount(labels[seed]).argmax()]

    def _acquisition_samples(self, measured, views):
        """Recover direct RGB-D returns lost to grasp-cloud downsampling.

        A denser map may contain several samples for one 4 mm grasp sample.
        Require the same visible depth in an acquisition view before admitting
        an additional sample. A nearby but occluded point has no such evidence.
        """
        scene = self.h.scene
        if not views or not len(scene.cloud):
            return measured
        radius = min(.004, .5*scene.res)
        points = scene.cloud
        within = np.all((points >= measured.min(0) - radius) & (points <= measured.max(0) + radius), axis=1)
        indices = np.flatnonzero(within & (scene.cloud_last_step == scene.observation_step))
        distance, nearest = cKDTree(measured).query(points[indices], distance_upper_bound=radius)
        match = np.isfinite(distance)
        points, neighbor = points[indices[match]], measured[nearest[match]]
        if not len(points):
            return measured
        witnessed = np.zeros(len(points), bool)
        for frame in views:
            if frame.step != scene.observation_step:
                continue
            uv, z = frame.project(points)
            height, width = frame.depth.shape
            valid = ((z > .03) & (uv[:, 0] >= 0.) & (uv[:, 0] < width)
                     & (uv[:, 1] >= 0.) & (uv[:, 1] < height))
            rows = np.flatnonzero(valid)
            u, v = uv[rows].astype(int).T
            same_pixel = ~frame.robot_mask[v, u] & (np.abs(frame.depth[v, u] - z[rows]) <= .0005)
            edge = frame.meta.get("edge_mask")
            if edge is not None:
                same_pixel &= ~edge[v, u]
            dz = (points[rows] - neighbor[rows]) @ frame.T_wc[:3, 2]
            witnessed[rows] |= same_pixel & (np.abs(dz) <= .0005)
        return np.concatenate([measured, points[witnessed]])

    def _retire_grasp(self, obj, R, p, pts, close_surface, frames):
        """Use the grasp exposure for old material and only live samples at the current pose."""
        h = self.h
        pts = self._acquisition_samples(pts, self.frames if frames is None else frames)
        Rc, pc = self.close_pose if self.close_pose is not None else (R, p)
        origin = pc + ((pts - p) @ R) @ Rc.T if close_surface is None else np.asarray(close_surface).reshape(-1, 3)
        cutoff = getattr(self, "close_step", None)
        if cutoff is None and h.scene.observation_step == 0:
            cutoff = 0
        h._vacated = []
        if len(origin) and cutoff is not None:
            lo, hi = origin.min(0) - HELD_MASK_MARGIN, origin.max(0) + HELD_MASK_MARGIN
            h._clear_vacated(obj.name, lo, hi, origin, last_step=cutoff)
        # The measured surface at a stationary grasp was already retired.
        # A second nearest-neighbour query after withdrawal could then pick
        # an unrelated point that was the runner-up on that very same ray.
        if not len(origin) or cutoff is None or not (np.array_equal(R, Rc) and np.array_equal(p, pc)):
            h._clear_held_ghost(R, p, pts)


@dataclass(frozen=True)
class Workspace:
    """Bounds in metres. XY and the mount are base-relative, grid Z is support-relative."""
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    mount_radius: float
    mount_z: tuple[float, float]


class SceneHistory:
    """Only direct observations and occupied robot links can establish free space."""

    def _finger(self):
        """Effective slide for planning, even before a payload has been assigned a label."""
        q = self.rb.q()
        return float((q[7] - q[8]) / 2.)

    def build_scene(self, external_frames):
        """Estimate the same finite support and fuse actual returns in the calibrated workspace."""
        base, bounds = np.asarray(self.rm.root_p, float), self.workspace
        z, xy = estimate_table_support(external_frames, base[:2], base_z=base[2])
        self.table_z = self.visual_table_z = self.table_z_visual = z
        self.table_xy = xy
        origin = np.r_[base[:2], z]
        lo, hi = origin + bounds.lower, origin + bounds.upper
        self.scene = SceneMap(lo, hi, res=.01, table_z=z, table_xy=xy)
        self.scene.robot_zone = (*base[:2], bounds.mount_radius, *np.add(base[2], bounds.mount_z))
        self.scene.out_of_view_free_z = z + .12
        self.checker = Checker(self.rm, self.scene, self.objects)
        self.planner = Planner(self.checker, log=self.log)
        self.log("scene_built", table_z=z, visual_table_z=z, table_xy=xy, grid_bottom_z=float(lo[2]),
                 lo=lo.tolist(), hi=hi.tolist(), shape=self.scene.shape,
                 far_ray_fraction={f.name: float(np.isposinf(f.depth).mean()) for f in external_frames})

    def observed_obstacles(self, P, exclude=()):
        """For each query, the nearest measured non-payload surface or calibrated support."""
        near = self.checker.near
        near._labels(self.scene)
        excl = set(int(e) for e in exclude) | set(near.held) | ({self.held} if self.held is not None else set())
        keep = ~np.isin(near.lab, list(excl)) if excl else np.ones(len(near.lab), bool)
        dist = self.scene.plane_distance(P) if self.scene.table_z is not None else np.full(len(P), np.inf)
        names = np.full(len(P), "table", dtype=object)
        if keep.any():
            d, i = cKDTree(near.cloud[keep]).query(P)
            closer = d < dist
            labels = near.lab[keep][i]
            for lab in np.unique(labels[closer]):
                names[closer & (labels == lab)] = self.objects[lab].name if lab in self.objects else "unsegmented surface"
            dist = np.minimum(dist, d)
        return dist, names

    def nearest_obstacle(self, P, exclude=()):
        P = np.asarray(P, float).reshape(-1, 3)
        if not len(P):
            return None
        distances, names = self.observed_obstacles(P, exclude)
        k = int(np.argmin(distances))
        best = names[k], float(distances[k])
        excl = set(exclude) | set(self.checker.near.held) | ({self.held} if self.held is not None else set())
        c = self.scene.clearance(P, tuple(excl))
        if float(c.min()) + 0.01 < best[1] - 0.01:
            best = ("unobserved space", max(0.0, float(c.min())))
        return {"object": best[0], "distance_m": round(best[1], 4)}

    def _lift_heights(self, q0, goals, finger):
        """Grip-site heights for the up-over-down route: the lowest point of the hand and of a hanging payload
        must pass above the tallest observed thing under the corridor from start to goal."""
        if not goals:
            return [self.table_z + 0.30]
        Q = np.array([np.asarray(q0, float)[:7], np.asarray(goals[0], float)[:7]])
        W, att = self.checker.world_points(Q, finger)
        _, ps = self.rm.site_pose(self.rm.full_q(Q, finger))
        hang = W[0][self.checker.pg >= 1]
        if att is not None:
            hang = np.concatenate([hang, att[0]])
        below = float(ps[0][2] - hang[:, 2].min())
        reach = float(np.linalg.norm(hang[:, :2] - ps[0][:2], axis=1).max()) + 0.03
        a, b = ps[0][:2], ps[1][:2]
        lo, hi = np.minimum(a, b) - reach, np.maximum(a, b) + reach
        excl = (self.held,) if self.held is not None else ()
        hmap, org = self.scene.heightmap((lo[0], hi[0]), (lo[1], hi[1]), exclude=excl)
        ij = np.argwhere(np.isfinite(hmap))
        top = self.table_z
        if len(ij):
            xy = np.array(org) + (ij + 0.5) * self.scene.res
            ab = b - a
            tt = np.clip(((xy - a) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
            dseg = np.linalg.norm(xy - (a + tt[:, None] * ab), axis=1)
            sel = dseg <= reach
            if sel.any():
                top = max(top, float(hmap[ij[sel, 0], ij[sel, 1]].max()))
        need = top + below + 0.035
        cap = self.scene.hi[2] - .09
        base = self.table_z + 0.30                 # the default route height (enough for an empty hand)
        if need <= base:
            return [base] + ([need] if self.held is not None and base - need > 0.03 else [])
        out = [min(need, cap)]
        if need + 0.08 <= cap:
            out.append(need + 0.08)
        if self.held is None:
            out.append(base)
        return out

    def capture(self, cam):
        from .held import mark_held
        frame = self.rb.capture(cam)
        att = getattr(getattr(self, "checker", None), "attached", None)
        motion = getattr(self, "motion", None)
        if att is not None and (motion is None or not motion.release_machine.pending):
            R, p = self.rb.eef_pose()
            mark_held(frame, p + observed_surface(att) @ R.T)
        return frame

    def _remember_free(self):
        mem = getattr(self, "free_mem", None)
        if mem is None or mem.shape != self.scene.shape:
            self.free_mem = mem = np.zeros(self.scene.shape, bool)
        scene = self.scene
        mem |= (scene.state == FREE) & ~scene.prior_free
        mem[(scene.state == OCC) | scene.inferred | scene.vacated_unknown] = False
        if scene.dynamic_shadow is not None:
            mem[scene.dynamic_shadow] = False

    def _recall_free(self):
        mem = getattr(self, "free_mem", None)
        if mem is None or mem.shape != self.scene.shape:
            return
        sel = (self.scene.state == UNKNOWN) & mem & ~self.scene.vacated_unknown & ~self.scene.inferred
        if self.scene.dynamic_shadow is not None:
            sel &= ~self.scene.dynamic_shadow
        if sel.any():
            self.scene.state[sel] = FREE
            self.scene._touch()

    def _forget_free(self, pts, pad=0.015):
        mem = getattr(self, "free_mem", None)
        pts = np.asarray(pts, float).reshape(-1, 3)
        if mem is None or len(pts) == 0:
            return
        a = np.clip(self.scene.index(pts.min(0) - pad), 0, np.array(mem.shape) - 1)
        b = np.clip(self.scene.index(pts.max(0) + pad), 0, np.array(mem.shape) - 1)
        mem[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] = False

    def _clear_vacated(self, name=None, lo=None, hi=None, observed_origin=None, *, last_step=None):
        """Withdraw the acquired surface. Only later free rays can resolve its old cells."""
        if name is not None:
            if last_step is None:
                return
            self._vacated = [(name, lo, hi, last_step, np.asarray(observed_origin).copy())]
        pending = getattr(self, "_vacated", None)
        if not pending or getattr(self.scene, "_retired_grasp", None) is pending:
            return
        for key, lower, upper, cutoff, origin in pending:
            withdrawn = self.scene.clear_box(np.eye(3), np.zeros(3), lower, upper, 0., origin,
                                             max_step=cutoff, keep_unknown=True)
            if withdrawn.any():
                if getattr(self, "free_mem", None) is not None:
                    self.free_mem[withdrawn] = False
                self.log("vacated_cleared", object=key, cells=int(withdrawn.sum()), through_step=cutoff)
        # A later contact can arrive at the same control timestamp. Never replay
        # an old withdrawal on this map, including across repeated TRACE calls.
        self.scene._retired_grasp = pending

    def _clear_held_ghost(self, R, p, observed_world, margin=HELD_MASK_MARGIN):
        """Limit the current grasp mask to observed returns in a confirmed hold."""
        motion = getattr(self, "motion", None)
        if motion is not None and motion.release_machine.unconfirmed:
            return
        attached = self.checker.attached
        if attached is None or attached.oid != self.held:
            return
        shape = observed_surface(attached)
        step = self.scene.observation_step
        n = self.scene.clear_box(R, p, shape.min(0), shape.max(0), margin, observed_world, max_step=step)
        if n:
            self.log("held_ghost_cleared", points=int(n), through_step=step)

    def carve_robot(self, Q=None, hulls=True):
        """Carve physical robot links and witnessed load samples, never a synthetic payload hull."""
        live = Q is None
        Q = np.atleast_2d(self.rb.q() if live else Q)
        if Q.shape[1] != 9 or not len(Q) or not np.isfinite(Q).all():
            raise ValueError("carving requires measured arm and both jaw positions")
        # A trajectory's nominal posture and a successful status cannot certify
        # the volume the real fingers traversed. Use each pair of encoder slides.
        world, _ = self.checker.world_points(Q[:, :7], finger=Q[:, 7:9])
        pts = world.reshape(-1, 3)
        if live and hasattr(self.rb, "robot_surface_world"):
            pts = np.concatenate([pts, self.rb.robot_surface_world()])
        self.scene.carve_points(pts, radius=.012)

        motion = getattr(self, "motion", None)
        load = self.checker.attached
        if (getattr(load, "model_site", None) is not None and load.oid == self.held
                and motion is not None and not motion.release_machine.unconfirmed):
            R, p = self.rm.site_pose(Q)
            samples = p[:, None] + np.einsum("nij,kj->nki", R, load.model_site)
            self.scene.carve_points(samples.reshape(-1, 3), radius=0.)
        if not hulls:
            return
        if not hasattr(self, "_link_tri"):
            self._link_tri = []
            for bi, loc in enumerate(self.rm.points.local):
                if len(loc) < 8:
                    continue
                try:
                    tri = Delaunay(loc)
                except QhullError:
                    continue
                self._link_tri.append((bi, tri, loc[np.unique(tri.convex_hull)]))
        Qh = Q[::max(1, int(np.ceil(len(Q)/8)))]
        R, P = self.rm.fk(Qh)
        posed = [(tri, R[n, bi], P[n, bi], P[n, bi] + verts @ R[n, bi].T)
                 for n in range(len(Qh)) for bi, tri, verts in self._link_tri]
        self.scene.carve_hulls(posed)
