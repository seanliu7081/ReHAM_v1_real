"""Evidence and lifecycle shared by static and moving-frame gripper controllers."""
from functools import wraps
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from reham.perception.evidence import matches_capture


def measured_gap(q, pad_offset_m, *, conservative=False):
    """Translate effective jaw coordinates into the observed inner pad spacing in metres."""
    left, right = float(q[7]) + pad_offset_m, -float(q[8]) + pad_offset_m
    if conservative:
        return float(max(0., 2 * min(left, right)))
    return float(left + right)


@dataclass(frozen=True)
class GripperSweep:
    """Interval in grip-site coordinates, with outward axial travel relative to entry."""
    gap_from_m: float
    gap_to_m: float
    axial_delta_m: float
    max_advance_m: float
    tip_z_bounds_m: tuple[float, float]
    half_gap_bounds_m: tuple[float, float]

    @classmethod
    def from_curve(cls, start, end, gaps, tips):
        gaps, tips = np.asarray(gaps, float), np.asarray(tips, float)
        if not (np.isfinite([start, end]).all() and np.isfinite(gaps).all() and np.isfinite(tips).all()):
            raise ValueError("non-finite encoder sweep")
        order = np.argsort(gaps)
        a, b = np.interp([start, end], gaps[order], tips[order])
        low, high = sorted((float(start), float(end)))
        inside = tips[(gaps > low) & (gaps < high)]
        lo = float(min(a, b, inside.min(initial=np.inf)))
        hi = float(max(a, b, inside.max(initial=-np.inf)))
        return cls(float(start), float(end), float(b-a), float(hi-a), (lo, hi), (low/2, high/2))


class PayloadReleaseMachine:
    def __init__(self):
        self.last_intent = self.last_committed = None
        self.last_committed_step = self.evidence_step = None
        self.reset()

    def reset(self):
        self.state = "EMPTY"
        self.measured_load = None
        self.grasp_surface = None
        self.grasp_edges = ()
        self.opening = 0.
        self.origin = None
        self.pad_contacts = None
        self.opening_surface = None

    @property
    def pending(self):
        return self.state in ("OPEN_REQUESTED", "RELEASE_UNCONFIRMED")

    @property
    def unconfirmed(self):
        return self.pending or self.state in ("CLOSING", "UNCERTAIN")

    def commit(self, intended, step):
        """Encoder evidence is separate from requested and executed drive state."""
        self.last_committed, self.last_committed_step = intended, step
        if intended == "close" and self.state in ("EMPTY", "RELEASED", "UNCERTAIN"):
            self.state = "CLOSING"

    def uncertain(self, step):
        self.evidence_step = step
        self.state = "UNCERTAIN"

    def attach(self):
        self.state = "HELD"
        self.origin = None
        self.pad_contacts = None
        self.opening_surface = None

    def secure_material(self, measured, guarded, step):
        """Preserve a two-pad RGB-D hold even before a transit has built its scene object."""
        from .motion import Attached
        from reham.world.scene import voxel_down
        if (self.last_committed != "close" or self.state != "CLOSING"
                or self.last_committed_step is None or step < self.last_committed_step):
            return False
        measured, guarded = np.asarray(measured, float), np.asarray(guarded, float)
        if any(x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all()
               for x in (measured, guarded)):
            return False
        observed = voxel_down(measured, .002)
        if len(observed) < 3:
            return False
        # Extra tracked surfaces enlarge the guard only. They cannot prove
        # separation and are never used to withdraw map occupancy.
        shell = np.concatenate((guarded, observed))
        self.measured_load = Attached(None, shell, float(shell[:, 2].min()), observed)
        self.evidence_step = step
        self.attach()
        return True

    def begin_open(self, width, rotation, site):
        if self.state in ("HELD", "UNCERTAIN", "CLOSING"):
            self.state = "OPEN_REQUESTED"
            self.opening = float(width)
            self.origin = rotation.copy(), site.copy()

    def self_surfaces(self, attachment):
        """Surface ownership for the load only, including its reported closest obstacle."""
        kw = {}
        if self.opening_surface is not None:
            kw["opening_surface"] = self.opening_surface
        if self.grasp_surface is not None and attachment is self.measured_load and attachment is not None:
            kw["grasp_surface"] = self.grasp_surface
            if self.grasp_edges:
                kw["grasp_edges"] = self.grasp_edges
        return kw

    def finish_open(self):
        if self.state == "OPEN_REQUESTED":
            self.state = "RELEASE_UNCONFIRMED"

    def can_observe_opening(self, step, *, start_step=None):
        ack = self.last_committed_step
        return (self.pending and self.last_committed == "open" and ack is not None
                and ack < step and (start_step is None or ack >= start_step))

    def expanded(self, width, *, stable):
        return width >= self.opening + .012 or (stable and width >= .068)

    def observe_surface(self, frames, local):
        """Only new returns on measured material at the release origin can be self-overlap."""
        self.opening_surface = None
        if not self.pending or self.origin is None or self.last_committed_step is None or len(local) < 8:
            return
        R, p = self.origin
        material = p + local @ R.T
        support = []
        for frame in frames:
            if frame.step < self.last_committed_step:
                continue
            mask = held_surface_mask(frame, material)
            for key in ("dynamic_mask", "edge_mask"):
                covered = frame.meta.get(key)
                if covered is not None:
                    mask &= ~covered
            points, _ = frame.backproject(mask)
            if len(points):
                support.append(points)
        if support:
            tree = cKDTree(np.concatenate(support))
            matches = tree.query(material, distance_upper_bound=.003)[0] < .003
            if np.count_nonzero(matches) >= max(8, .20 * len(local)):
                self.opening_surface = (self.last_committed_step, tree)

    def pad_separation(self, frames, local, rotation, site, width, stable, geometry):
        """Look for two observed air gaps separating the released material from the pads.

        The aperture comes from the less-open side. A previously grasped object
        projected inside the hand cannot by itself authorize a release.
        """
        if (not self.pending or not stable or self.opening_surface is None or self.origin is None
                or width < self.opening + .020 or not geometry
                or "pad_z" not in geometry or "pad_y" not in geometry):
            return False, {}
        start_R, start_p = self.origin
        at_open = start_p + local @ start_R.T
        _, tree = self.opening_surface
        seen = tree.query(at_open, distance_upper_bound=.003)[0] < .003
        details = {"matched_fraction": float(np.mean(seen))}
        if seen.sum() < max(16, .35 * len(local)):
            return False, details
        relative = (at_open - site) @ rotation
        if np.ptp(relative[seen, 0]) < .65 * self.opening:
            return False, details
        valid = [f for f in frames if f.step >= self.last_committed_step]
        half = .5 * width
        # Probe the plane between each pad and the outermost material sample.
        # A free ray traverses an additional 8 mm of space beyond this plane.
        yz = np.stack(np.meshgrid(np.linspace(-.8, .8, 7) * geometry["pad_y"],
                                  np.linspace(*geometry["pad_z"], 7)), axis=-1).reshape(-1, 2)
        checks = []
        for side in (-1., 1.):
            edge = max(.5 * self.opening, float(np.max(side * relative[:,0])))
            if half - edge < .010:
                return False, details
            x = side * .5 * (half + edge)
            probe = site + np.column_stack((np.full(len(yz), x), yz)) @ rotation.T
            free, blocked = _surface_rays(valid, probe, neighborhood=False)
            grid = free.reshape(7, 7)
            # Free rays have to span the pad face. A visible surface in
            # the gap invalidates the result even if another view seems clear.
            checks.append(bool(free.mean() >= .40 and grid.any(axis=0).sum() >= 4
                               and grid.any(axis=1).sum() >= 4 and not blocked.any()))
            key = "negative" if side < 0 else "positive"
            details[key] = dict(gap_m=half-edge, free=int(free.sum()), occupied=int(blocked.sum()))
        return all(checks), details

    def confirms_static(self, frames, local, rotation, site, width, *, stable, pad_separated=False):
        if (not self.pending or self.origin is None or len(local) < 3
                or not self.expanded(width, stable=stable)):
            return False
        # Use the measured model (including the material held at the pads). Hull
        # interiors without a valid measurement cannot establish an empty ray.
        if self.last_committed_step is not None:
            # Never certify a newly executed release from pre-open imagery.
            frames = [f for f in frames if getattr(f, "step", -1) >= self.last_committed_step]
        current = site + local @ rotation.T
        start_R, start_p = self.origin
        origin = start_p + local @ start_R.T
        free, occupied = _surface_rays(frames, current)
        # Neither a free ray nor a pad gap resolves contradictory observations
        # of the same material point. Occlusion itself votes for neither.
        if (free & occupied).any():
            return False
        moved = np.linalg.norm(site - start_p) >= .020
        if not moved and not pad_separated:
            return not occupied.any() and free.mean() >= .85
        old_free, stationary = _surface_rays(frames, origin)
        if (old_free & stationary).any():
            return False
        if occupied.any():
            # A released face can overlap the retreating hand's predicted
            # load. Only directly observed points at the original surface
            # explain this overlap. A second copy in the hand must block.
            old = cKDTree(origin[stationary])
            if (old.query(current[occupied])[0] > .008).any():
                return False
        if pad_separated or (not occupied.any() and free.mean() >= .85):
            return True
        if moved and stationary.mean() >= .8:
            distinct = cKDTree(current).query(origin[stationary])[0] > .008
            return np.count_nonzero(distinct) >= max(3, .20 * len(local))
        return False

    def confirm(self):
        if self.pending:
            self.state = "RELEASED"
            return True
        return False


class OpeningPadContacts:
    """Point identities of the two calibrated pad faces and material touching them at open."""
    def __init__(self, fingers, radii, material, pad_face):
        self.material = cKDTree(material)
        self.pairs = []
        self.cloud_key = None
        self.cloud_tree = None
        for i, finger in enumerate(fingers):
            ids = self.material.query_ball_point(finger, radii[i] + .003) if pad_face[i] else ()
            self.pairs.append({j: np.linalg.norm(finger - material[j]) for j in ids})

    def clearance(self, scene, fingers, radii):
        # Consult all measured points, including unlabelled points and those assigned to a
        # held object by NearField's 6 mm association. Only exact material observations
        # in this particular pad's opening contact set can be exempt.
        key = (id(scene), scene.cloud_version)
        if self.cloud_key != key:
            self.cloud_tree = cKDTree(scene.cloud)
            self.cloud_key = key
        best, witness = .08, fingers[0]
        if len(self.cloud_tree.data):
            for i, ids in enumerate(self.cloud_tree.query_ball_point(fingers, radii + .008)):
                if not ids:
                    continue
                cloud = self.cloud_tree.data[ids]
                distance = np.linalg.norm(cloud - fingers[i], axis=1)
                match, indices = self.material.query(cloud, distance_upper_bound=1e-6)
                constrained = np.array([not (np.isfinite(error) and j in self.pairs[i]
                                        and d >= self.pairs[i][j] - 1.e-5)
                                        for error, j, d in zip(match, indices, distance)])
                if constrained.any():
                    margin = distance[constrained].min() - radii[i] - .002
                    if margin < best:
                        best, witness = margin, fingers[i]
        return best, witness, .003


def _surface_rays(frames, world, *, neighborhood=True):
    """Preserve positive free and occupied sightings independently across cameras."""
    free = np.zeros(len(world), bool)
    occupied = np.zeros_like(free)
    for frame in frames:
        uv, z = frame.project(world)
        height, width = frame.depth.shape
        idx = np.flatnonzero((z > .03) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                             & (uv[:, 1] >= 0) & (uv[:, 1] < height))
        u, v = uv[idx].astype(int).T
        d = frame.depth[v, u]
        blocked = frame.robot_mask
        for key in ("edge_mask", "dynamic_mask"):
            covered = getattr(frame, "meta", {}).get(key)
            if covered is not None:
                blocked = blocked | covered
        valid = np.isfinite(d) & (d > .03) & (d < 5.) & ~blocked[v, u]
        clear = valid & (d > z[idx] + .008)
        if neighborhood and clear.any():
            # A single pixel beyond a silhouette is not evidence of a missing
            # surface. Require the surrounding valid rays to pass it as well.
            # Pad gaps already have independent 7x7 spatial coverage checks.
            offsets = np.arange(-1, 2)
            rows = np.clip(v[clear, None, None] + offsets[:, None], 0, height - 1)
            cols = np.clip(u[clear, None, None] + offsets, 0, width - 1)
            patch = frame.depth[rows, cols]
            clear[clear] = (~blocked[rows, cols] & np.isfinite(patch) & (patch < 5.)
                            & (patch > z[idx[clear], None, None] + .008)).all(axis=(1, 2))
        free[idx] |= clear
        occupied[idx] |= valid & (np.abs(d - z[idx]) <= .004 + 1e-10)
    return free, occupied


def held_surface_mask(frame, world):
    """Mask matching depth returns within 3 mm of the measured payload surface."""
    mask = np.zeros_like(frame.robot_mask)
    if not len(world):
        return mask
    uv, z = frame.project(world)
    # Restrict backprojection to the visible payload's screen extent.
    uv = uv[(z > .03) & np.isfinite(uv).all(axis=1)]
    if not len(uv):
        return mask
    lo = np.maximum(0, np.floor(uv.min(0)).astype(int) - 4)
    hi = np.minimum(mask.shape[::-1], np.ceil(uv.max(0)).astype(int) + 5)
    mask[lo[1]:hi[1],lo[0]:hi[0]] = True
    points, rc = frame.backproject(mask & ~frame.robot_mask)
    mask.fill(False)
    if len(points):
        own = cKDTree(world).query(points, distance_upper_bound=.003)[0] < .003
        mask[tuple(rc[own].T)] = True
    return mask


class ThinHoldWindow:
    """Off-stop readings must remain consecutive throughout a measured lift."""
    def __init__(self, lift_m):
        self.lift_m = float(lift_m)
        self.clear()

    def clear(self):
        self.step, self.z_low, self.rise, self.readings = None, np.inf, 0., 0

    def observe(self, step, z, off_stop):
        if not off_stop:
            self.clear()
            return False
        if step is None or self.step is None or not 0 <= step - self.step <= 1:
            self.clear()
        if step is None or self.step != step:
            self.readings += 1
        self.step = step
        self.z_low = min(self.z_low, float(z))
        self.rise = max(self.rise, float(z) - self.z_low)
        return self.certified

    @property
    def certified(self):
        return self.readings > 0 and self.rise >= self.lift_m


class PayloadOwner:
    """One owner of occupancy and gripper evidence, shared with moving-frame tracking."""
    @property
    def release_machine(self):
        machine = getattr(self, "_release_machine", None)
        if machine is None:
            machine = self._release_machine = PayloadReleaseMachine()
        return machine

    def gripper_sweep(self, gap_from, gap_to):
        return self.h.rm.gripper_sweep(gap_from, gap_to)

    def _gap_event(self, gap):
        self.gaps.append(gap)
        if self.release_machine.pending:
            return None
        if self.h.held is None:
            self._thin_run_read(gap)
        if self.gap_floor is None:
            return None
        if getattr(self, "_thin_attached", False):
            lost = self._thin_release_read(gap)
        else:
            lost = gap <= .002
            if lost and self._off_stop(gap):
                self._grip_handover(gap)
                return None
        if lost:
            self._detach()
            self.release_machine.uncertain(getattr(self.rb, "steps", None))
            return "grip_lost"
        if gap >= self.gap_floor + .006:
            # A contradictory reading alone does not prove separation.
            self.release_machine.uncertain(getattr(self.rb, "steps", None))
            return "gap_rise"
        self.gap_floor = min(self.gap_floor, gap)
        return None

    def _bind_payload(self, obj, attachment, opening):
        h = self.h
        h.held, h.held_width = obj.oid, opening
        h.objects[obj.oid], h.id_map[obj.name] = obj, obj.oid
        h.checker.attached = attachment
        self.gap_floor = min(opening, self.gap_floor) if getattr(self, "gap_floor", None) is not None else opening
        self.release_machine.attach()
        self.release_machine.evidence_step = getattr(self.rb, "steps", None)
        self._payload_evidence("bound_geometry")

    def _clear_payload(self):
        """Only discard an opening load after explicit evidence of separation."""
        release = self.release_machine
        if release.pending:
            return False
        h = self.h
        if h.held is not None:
            world = self._payload_world()
            if world is not None:
                h._forget_free(world)
            if hasattr(h, "_vacated"):
                h._vacated = []
            obj = h.objects.pop(h.held, None)
            if obj is not None:
                h.id_map.pop(obj.name, None)
                h.log("v3_detached", object=obj.name)
        h.held = h.held_width = h.checker.attached = self.gap_floor = None
        if getattr(self, "_thin_run", None) is not None:
            self._thin_run.clear()
        self._thin_attached, self._thin_low = False, 0
        setter = getattr(self.rb, "set_payload_attached", None)
        if setter is not None:
            setter(False)
        release.reset()
        release.evidence_step = getattr(self.rb, "steps", None)
        return True

    def _register_opening_contacts(self, entry_pose):
        release = self.release_machine
        model = getattr(self.h, "objects", {}).get(getattr(self.h, "held", None))
        if getattr(model, "_grasp_surface", None) is not None:
            model.register_grasp_shell((), ())
        rm = getattr(self, "_contact_model", None)
        if rm is None:
            return
        radii = rm.points.radius[rm.points.group == 2]
        if len(radii):
            rotation, site = entry_pose
            fingers = rm.points_world(self._open_entry_q, groups=(2,))[0]
            geom = self.h.gripper_geom
            # Contact ownership follows the measured pad surface at the entry gap.
            sweep = getattr(rm, "gripper_sweep", None)
            offset = 0.
            if sweep is not None and "pad_inner_open" in geom:
                offset = sweep(2 * geom["pad_inner_open"], self._open_entry_width).axial_delta_m
            local = (fingers - site) @ rotation
            pad = ((np.abs(np.abs(local[:,0]) - .5*self._open_entry_width) <= radii + .002) &
                   (np.abs(local[:,1]) <= geom["pad_y"] + .001) &
                   (local[:,2] >= geom["pad_z"][0] + offset - .001) &
                   (local[:,2] <= geom["pad_z"][1] + offset + .001))
            att = self.h.checker.attached or release.measured_load
            material = att.model_site if att.model_site is not None else att.pts_site
            release.pad_contacts = OpeningPadContacts(fingers, radii, site + material @ rotation.T, pad)

    def _on_committed_open(self):
        if getattr(self, "_open_entry_pose", None) is None:
            return
        release = self.release_machine
        attachment = getattr(getattr(self.h, "checker", None), "attached", None)
        if attachment is None and release.measured_load is None:
            return
        if release.state == "EMPTY":
            release.attach()
        if not release.pending:
            release.begin_open(self._open_entry_width, *self._open_entry_pose)
            register = getattr(self, "_register_opening_contacts", None)
            if register is not None:
                register(self._open_entry_pose)

    def _payload_evidence(self, source):
        log = getattr(self.h, "log", None)
        if log is None:
            return
        machine = self.release_machine
        attached = getattr(getattr(self.h, "checker", None), "attached", None)
        log("payload_evidence", source=source, state=machine.state, intent=machine.last_intent,
            committed=machine.last_committed, committed_step=machine.last_committed_step,
            evidence_step=machine.evidence_step, attached=attached is not None,
            material_bound=machine.measured_load is not None,
            owner=getattr(self.h, "held", None))

    def _accept_gripper(self, intended, name, entry_pose):
        self.gripper_command = intended
        self.gaps.clear()
        self.release_machine.commit(intended, self.rb.steps)
        if intended == "open":
            if hasattr(self, "_f0_failed_gap"):
                self._f0_failed_gap = None
            self._on_committed_open()
            if not self.release_machine.pending:
                self.gap_floor = None
            self.grasp_name = self.close_pose = None
        elif self.gap_floor is None:
            self.grasp_name, self.close_pose, self.close_step = name, entry_pose, self.rb.steps
        self._payload_evidence("actuator_ack")

    def _observe_opening(self, frames, rotation, site, width, stable):
        release, att = self.release_machine, self.h.checker.attached
        if not release.pending:
            return
        if att is None:
            att = release.measured_load
        for frame in frames:
            frame.meta.pop("held_mask", None)
            frame.meta.pop("held_box", None)
        world = getattr(self, "runtime", None)
        probe = getattr(world, "opening_load", None)
        if att is None or (probe is not None and probe.carrier is not None):
            return
        dt_s = getattr(world, "dt_s", None) or getattr(self.rb, "dt_s", None)
        start = probe.start_step if probe is not None else None
        if (not release.can_observe_opening(self.rb.steps, start_step=start)
                or not np.isfinite(width) or not matches_capture(frames, self.rb.q(), self.rb.steps, dt_s)):
            release.opening_surface = None
            return
        local = att.model_site if att.model_site is not None else att.pts_site
        separated = False
        if att.model_site is not None:
            release.observe_surface(frames, local)
            separated, details = release.pad_separation(frames, local, rotation, site, width, stable,
                                                        getattr(self.h, "gripper_geom", None))
            log = getattr(self.h, "log", None)
            if log is not None and release.origin is not None:
                log("opening_observation", committed_step=release.last_committed_step,
                    aperture_m=float(width), stable=bool(stable), samples=len(local),
                    pad_separation=separated, pad_evidence=details,
                    matched_points=release.opening_surface[1].n if release.opening_surface else 0,
                    travel_m=float(np.linalg.norm(site - release.origin[1])))
        if release.confirms_static(frames, local, rotation, site, width, stable=stable, pad_separated=separated):
            release.confirm()
            if probe is not None:
                world.opening_load = None
            self._detach()
            self._payload_evidence("observed_separation")


def release_command(run):
    """A request rejected before its first tick must leave attachment and drive intact."""
    @wraps(run)
    def command(motion, candidate, *args, **kwargs):
        if candidate.get("skill") != "set_gripper":
            return run(motion, candidate, *args, **kwargs)
        machine = motion.release_machine
        machine.last_intent = intended = candidate["gripper"]
        start = motion.rb.steps
        if intended == "open":
            motion._open_entry_width = motion.rb.finger_opening()
            motion._open_entry_q = motion.rb.q()
            motion._open_entry_pose = motion.rb.eef_pose()
        try:
            result = run(motion, candidate, *args, **kwargs)
            if motion.rb.steps > start:
                if intended == "close" and result[0] and result[1] == "stable_gap":
                    if machine.pending and motion.rb.finger_opening() > .002:
                        machine.attach()
                    elif machine.state == "CLOSING" and motion.rb.finger_opening() <= .002:
                        machine.uncertain(motion.rb.steps)
                elif intended == "open" and result[0] and machine.state in ("CLOSING", "UNCERTAIN"):
                    if (getattr(getattr(motion.h, "checker", None), "attached", None) is None
                            and machine.measured_load is None):
                        machine.reset()
            return result
        finally:
            if intended == "open":
                if motion.rb.steps > start:
                    machine.finish_open()
                    motion._payload_evidence("open_end")
                motion._open_entry_pose = None
    return command
