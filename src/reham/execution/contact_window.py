"""Observed load geometry in a proposed, single-branch material contact window."""

import numpy as np
from scipy.spatial import cKDTree

from .motion import attached_exclusion, collision_surface
from reham.geometry import inv_T, transform_points
from reham.world.scene import NearField
from .contact import RimExit, close_latch, lift_clear, supporting_track


class ContactWindow:
    def __init__(self, scheduler, anchor):
        self.scheduler, self.anchor = scheduler, anchor
        self.rt, self.h = scheduler.rt, scheduler.h
        cached = getattr(self.h.motion, "_dyna_release", None)
        # Trial withdrawal must never commit a per-finger clearance to the real latch.
        self.latch = dict(cached) if cached and cached["id"] == anchor.anchor_id else None
        self.rim = None
        native = self.h.checker.attached
        self.local = collision_surface(native) if native is not None else getattr(self.rt, "payload_local", None)
        self.native = native is not None
        self.source = None
        self.support = None
        self.support_at_grip = None
        self.grasp_support = None
        self.on_support = None
        self.opening_contacts = None
        self.source_samples = None
        self.support_faces = {}
        self.previous_support_load = None
        probe = getattr(self.rt, "opening_load", None)
        if probe is not None and probe.carrier is not None:
            # A new model batch can start during optical release confirmation.
            # Recover the original opening site, even if the hand has since moved.
            self.support = probe.carrier
            inverse = inv_T(probe.carrier_start)
            self._record_open_material(inverse, probe.site + probe.local @ probe.rotation.T,
                                       getattr(probe, "initial_finger_points", None),
                                       getattr(probe, "initial_palm_points", None))

    def body(self, q, finger):
        checker = self.h.checker
        return checker.world_points(q[None], finger)[0][0]

    def closing(self, R, p, t):
        a = self.anchor
        carrier = supporting_track(a, self.rt.entities)
        hand_driven = a.anchor_id == getattr(self.rt, "hand_driven_id", None)
        self.latch = close_latch(a, carrier or a, p, t, hand_driven)
        if self.local is not None:
            return
        cloud = getattr(a, "collision_points", None)
        if cloud is None:
            cloud = a.points
        if not len(cloud):
            return
        self.source = a
        self.source_samples = transform_points(a.transform_at(t) @ inv_T(a.measured_transform), cloud)
        self.local = (self.source_samples - p) @ R
        self.grasp_support = carrier
        if carrier is not None:
            self.support_at_grip = inv_T(carrier.transform_at(t))

    def opening(self, R, p, q, finger, t):
        if self.local is None or self.on_support is not None:
            return
        # Same material-frame hypothesis as OpeningLoad.search_pose. The held
        # envelope remains active until independent release observations exist.
        self.support = self.anchor
        body_pts = self.body(q, finger)
        self._record_open_material(inv_T(self.support.transform_at(t)), p + self.local @ R.T,
                                   body_pts[self.h.checker.pg == 2],
                                   body_pts[self.h.checker.pg == 1])

    def _record_open_material(self, inverse, world, fingers, palms=None):
        self.on_support = transform_points(inverse, world)
        self.released_tree = cKDTree(self.on_support)
        self.finger_groups = self.h.checker.pg == 2
        self.finger_indices = np.flatnonzero(self.finger_groups)
        self.finger_needs = self.h.checker.pr[self.finger_groups] + .005 + NearField.SAMPLING
        self.palm_groups = self.h.checker.pg == 1
        self.palm_indices = np.flatnonzero(self.palm_groups)
        self.palm_needs = self.h.checker.pr[self.palm_groups] + .008 + NearField.SAMPLING
        if palms is None:
            self.opening_palm_contacts = [{} for _ in self.palm_indices]
        else:
            local_palm = transform_points(inverse, palms)
            p_pairs = self.released_tree.query_ball_point(local_palm, self.palm_needs)
            self.opening_palm_contacts = [dict(zip(ids, np.linalg.norm(self.on_support[ids] - x, axis=1)))
                                          for x, ids in zip(local_palm, p_pairs)]
        if fingers is None:
            self.opening_contacts = [{} for _ in self.finger_indices]
            self.finger_cleared = np.ones(len(self.finger_indices), dtype=bool)
            self.finger_max_dist = np.full(len(self.finger_indices), np.inf)
            return
        local_jaw = transform_points(inverse, fingers)
        d0 = self.released_tree.query(local_jaw)[0] if len(local_jaw) else np.empty(0)
        self.finger_cleared = d0 >= self.finger_needs
        self.finger_max_dist = d0.copy()
        pairs = self.released_tree.query_ball_point(local_jaw, self.finger_needs + .003)
        self.opening_contacts = [dict(zip(ids, np.linalg.norm(self.on_support[ids] - x, axis=1)))
                                 for x, ids in zip(local_jaw, pairs)]

    def withdrawal(self, q_full, p, t):
        if self.latch is None:
            return False, None
        if self.latch["grip"] == "close":
            return lift_clear(self.latch, p, t), None
        if self.rim is None or self.rim.latch is not self.latch:
            self.rim = RimExit(self.latch, self.anchor)
        rm = self.h.motion._contact_model
        return self.rim.check(self.scheduler, rm.points_world(q_full, groups=(2,))[0],
                              rm.points.radius[rm.points.group == 2], t, commit=True)

    def _released_against_robot(self, q, finger, t):
        a, ck = self.support, self.h.checker
        local = transform_points(inv_T(a.transform_at(t)), self.body(q, finger))
        needs = ck.pr + np.take([.010, .008, .005], ck.pg) + NearField.SAMPLING
        dist, nearest = self.released_tree.query(local)
        bad = dist < needs
        for j, i in enumerate(self.finger_indices):
            if not bad[i]:
                self.opening_contacts[j] = {}
                self.finger_cleared[j] = True
            elif not self.finger_cleared[j] and dist[i] > self.finger_max_dist[j]:
                self.finger_max_dist[j] = dist[i]
        for j, i in enumerate(self.palm_indices):
            if not bad[i]:
                self.opening_palm_contacts[j] = {}
        for i in np.flatnonzero(bad):
            if ck.pg[i] == 2:
                j = np.searchsorted(self.finger_indices, i)
                if not self.finger_cleared[j]:
                    ids = self.released_tree.query_ball_point(local[i], needs[i])
                    old = self.opening_contacts[j]
                    # Allow initial jaw/material contact pairs separating under moving-frame DLS tracking,
                    # or open jaws sliding monotonically upward outside the released block without re-closing.
                    now = dict(zip(ids, np.linalg.norm(local[i] - self.on_support[ids], axis=1)))
                    dls_tol = .0035 if finger < .038 else .0010
                    if all(k in old and d >= old[k] - dls_tol for k, d in now.items()):
                        self.opening_contacts[j] = now
                        continue
                    min_open_clear = .0005 if finger >= .038 else NearField.SAMPLING
                    if dist[i] >= ck.pr[i] + min_open_clear and dist[i] >= self.finger_max_dist[j] - .0010:
                        continue
            elif ck.pg[i] == 1 and dist[i] >= ck.pr[i] + .003 + NearField.SAMPLING:
                j = np.searchsorted(self.palm_indices, i)
                ids = self.released_tree.query_ball_point(local[i], needs[i])
                old = self.opening_palm_contacts[j]
                now = dict(zip(ids, np.linalg.norm(local[i] - self.on_support[ids], axis=1)))
                if all(k in old and d >= old[k]-1e-4 for k,d in now.items()):
                    self.opening_palm_contacts[j] = now
                    continue
            return dict(group=("arm", "palm", "finger")[ck.pg[i]], anchor="released_payload",
                        clearance=float(dist[i] - ck.pr[i]), need=float(needs[i] - ck.pr[i]),
                        obstacle_predicted_m=transform_points(a.transform_at(t), self.on_support[nearest[i]]).tolist())
        return None

    def _original_support(self, surface, world, t, need):
        """Allow only previously close pairs separating above an observed support face."""
        # The initial object may already be resting on the carrier. Work in
        # its measured coordinates so translation/rotation cannot manufacture
        # clearance; each candidate wall or previously distant point is tested.
        a = surface.entity
        initial = transform_points(a.measured_transform @ self.support_at_grip, self.source_samples)
        current = transform_points(a.measured_transform @ inv_T(a.transform_at(t)), world)
        previous = self.previous_support_load if self.previous_support_load is not None else initial
        self.previous_support_load = current
        distances = surface.tree.query(current)[0]
        conflicts = np.flatnonzero(distances < need)
        normal = a.measured_transform[:3, 2]
        for i in conflicts:
            neighbors = surface.tree.query_ball_point(current[i], need)
            for j in neighbors:
                obstacle = surface.tree.data[j]
                start = initial[i] - obstacle
                before, now = previous[i] - obstacle, current[i] - obstacle
                if (np.linalg.norm(start) >= need or start @ normal < -1e-9 or
                        np.linalg.norm(before) >= need or now @ normal < before @ normal - 1e-9 or
                        np.linalg.norm(now) < np.linalg.norm(before) - 1e-9):
                    return False
                if j not in self.support_faces:
                    # A lip or edge also has points near the bottom plane. Require
                    # a local, two-dimensional patch with only plane-scale depth.
                    near = surface.tree.query_ball_point(obstacle, .012)
                    local = surface.tree.data[near] - obstacle
                    if len(local) < 6:
                        self.support_faces[j] = False
                    else:
                        vals, axes = np.linalg.eigh(local.T @ local / len(local))
                        self.support_faces[j] = (vals[1] >= .002**2 and
                            np.max(np.abs(local @ normal)) <= NearField.SAMPLING and
                            abs(axes[:, 0] @ normal) >= .97)
                if not self.support_faces[j]:
                    return False
        return True

    def _static(self, world):
        ck = self.h.checker
        exclude = attached_exclusion(ck.attached)
        clearance = ck.point_clearance(world, exclude, unknown=False) - .004
        if np.min(clearance) < 0:
            i = int(np.argmin(clearance))
            return dict(group="payload", clearance=float(clearance[i]), need=0., witness_m=world[i].tolist())
        if ck.scene.table_z is not None:
            distance = getattr(ck.scene, "plane_distance", None)
            plane = distance(world) if distance else world[:, 2] - ck.scene.table_z
            i = int(np.argmin(plane))
            if plane[i] < 0:
                return dict(group="plane_payload", clearance=float(plane[i]), need=0.,
                            witness_m=world[i].tolist())
        return None

    def check(self, R, p, q, finger, t, obstacle_time):
        if self.local is None and self.on_support is None:
            return None
        probes = []
        if not self.native and self.local is not None and len(self.local):
            probes.append(("held", p + self.local @ R.T))
        if self.on_support is not None:
            if self.support.state == "UNTRACKED":
                return dict(reason="anchor_tracking_lost", anchor=self.support.anchor_id, load_state="supported")
            if hit := self._released_against_robot(q, finger, t):
                return dict(hit, reason="released_payload_clearance")
            probes.append(("supported", transform_points(self.support.transform_at(t), self.on_support)))
        if not probes:
            return None
        ck = self.h.checker
        for state, world in probes:
            if hit := self._static(world):
                return dict(hit, load_state=state, reason="static_collision")
            if getattr(self.rt, "has_unseen", False):
                if hit := self.rt.unseen_hit(ck, q[None], finger, obstacle_time, obstacle_time, extra_points=world):
                    return dict(group="untracked_dynamic", unseen=hit, load_state=state, reason="dynamic_collision")
            groups = np.full(len(world), 3, dtype=int)
            radii = np.full(len(world), .004)
            entities = self.rt.entities
            owner = None
            if (state == "held" and len(self.anchor.points)
                    and (self.source is self.anchor or any(a is self.anchor for a in entities))):
                owner = self.scheduler._surface(self.anchor)
            for a in entities:
                if a is self.source or not len(a.points):
                    continue
                surface = self.scheduler._surface(a)
                original_support = self.source_samples is not None and self.grasp_support is a and state == "held"
                hit = surface.check(world, radii, groups, obstacle_time, None, 0.)
                if original_support:
                    if hit is None:
                        # All pairs already cleared their normal guard this tick.
                        self.previous_support_load = transform_points(
                            a.measured_transform @ inv_T(a.transform_at(obstacle_time)), world)
                        continue
                    if self._original_support(surface, world, obstacle_time, .004 + .005 + NearField.SAMPLING):
                        continue
                if hit and a is self.anchor and state == "held":
                    if self._destination_floor_clear(surface, world, obstacle_time, .004 + .005 + NearField.SAMPLING):
                        continue
                if hit and surface.alias_of(owner):
                    # The source itself is already carried. A second view of a
                    # destination must also satisfy the floor rule on its own
                    # geometry. In both cases every unpaired sample stays solid.
                    if self.source is self.anchor or self._destination_floor_clear(
                            surface, world, obstacle_time, .004 + .005 + NearField.SAMPLING):
                        hit = surface.check(world, radii, groups, obstacle_time, None, 0., covered_load=owner)
                if hit:
                    return dict(hit, load_state=state, reason="dynamic_collision")
        return None

    def _destination_floor_clear(self, surface, world, t, full_need):
        """Allow pre-release settling to >=2.5 mm above flat horizontal destination floor while keeping full 7 mm wall guard."""
        a = surface.entity
        T = a.transform_at(t) @ surface.inv_pose
        x = (world - T[:3, 3]) @ T[:3, :3]
        src = surface.tree.data
        if len(src) < 16:
            return False
        floor_z = float(np.quantile(src[:, 2], .10))
        floor_mask = src[:, 2] <= floor_z + .006
        if np.count_nonzero(floor_mask) < 12:
            return False
        wall_pts = src[~floor_mask]
        if len(wall_pts) and np.any(cKDTree(wall_pts).query(x)[0] < full_need):
            return False
        dist, idx = surface.tree.query(x)
        close = np.flatnonzero(dist < full_need)
        for k in close:
            if dist[k] < .004 + .0025 or not floor_mask[idx[k]]:
                return False
            q = src[idx[k]]
            if x[k, 2] - q[2] < .65 * max(1.e-6, dist[k]):
                return False
            nbr = surface.tree.query_ball_point(q, .018)
            if len(nbr) < 6:
                return False
            pts_n = src[nbr]
            if np.quantile(pts_n[:, 2], .90) - np.quantile(pts_n[:, 2], .10) > .006:
                return False
        return True
