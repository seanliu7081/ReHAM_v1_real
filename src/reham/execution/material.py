"""Observation-driven material tracking, per-candidate binding and interception."""
from __future__ import annotations

from dataclasses import replace
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from reham.geometry import mat_to_quat_wxyz
from reham.perception.frames import exposure
from reham.world.dynamics import MotionEvidence, requires_prediction
from reham.world.tracker import AnchorTracker
from .control import execute_segment, retry_entry, retry_valid
from .finger import encoder_slides
from .motion import guarded_points, observed_surface, supplemental_surfaces
from .payload import PayloadReleaseMachine
from .intercept import InterceptScheduler
from .handoff import Handoff


def material_transform(runtime, anchor, reference, t, predicted=None):
    """Keep the full measured and predicted material orientation."""
    at = anchor.transform_at(t) if predicted is None else predicted
    return at @ np.linalg.inv(reference)


class MaterialRuntime:
    """Time, evidence and state of the objects referenced by one episode."""
    def __init__(self, harness, *, dt_s, views, camera_pair):
        self.h = harness
        self.dt_s = dt_s
        self.views, self.camera_pair = tuple(views), tuple(camera_pair)
        self.signals = {}
        self._probe_due = {}
        self._keyframes = 0
        self._keyframe_s = 0.
        self._last_observation_time = None
        self._max_observation_gap_s = 0.
        self._track_epoch = 0
        self.frame = None
        self.following = []
        self.last_jump = None
        self.last_jump_by_id = {}
        self.tracker = None
        self.directional_candidates = set()
        self.current_directional = False
        self.reference = {}
        self.active_anchor_ids = None
        self.grasped = set()
        self.carried_ids = set()
        self.opening_load = None
        from .grasp_pose import GraspPoseTracker
        from .grasp_map import GraspMapEvidence
        self.release_machine = PayloadReleaseMachine()
        self.last_observed_release = None
        self.last_head = None
        self.last_wrist = None
        self.last_payload_views = ()
        self.measure_result = None
        self.request_open = False
        self.clock_observing = False
        self._in_sync = False
        self.near_clock_anchor = None
        self.request_tracks = {}
        self.relocated = {}
        self.aliases = {}
        self.lost = {}
        self.lost_states = {}
        self.material_patches = {}
        self.departures = {}
        self.payload_local = None
        self.grip_template = None
        self.grip_colors = None
        self.grip_source_colors = None
        self.close_samples = {}
        self.close_step = None
        self.source_grip = {}
        self.secured_grip = None
        self.grip_capture_end = None
        self.grip_material = None
        self.grasp_pose = GraspPoseTracker()
        self.grasp_map = GraspMapEvidence()
        self._map_material = None
        self._grasp_observation_key = None
        self.registered_grasp = None
        self.grip_partial = set()
        self.optical_payload = None
        self.observed_shell_local = None
        self.hand_driven_id = None
        self.passive_supports = {}
        self.handoff = None
        self.standoff = None
        self.catching_up = False
        self.binding = None

    @property
    def opening_active(self):
        return self.release_machine.pending

    @property
    def opened_unconfirmed(self):
        return self.release_machine.state == "RELEASE_UNCONFIRMED"

    @property
    def now(self):
        return self.h.rb.steps * self.dt_s

    @property
    def gate(self):
        return self.h.rb.step_gate

    @property
    def tracks(self):
        return self.tracker.anchors if self.tracker is not None else {}

    def _remove_track(self, ident):
        if self.tracker is not None and hasattr(self.tracker, "remove_track"):
            self.tracker.remove_track(ident)
        else:
            self.tracks.pop(ident, None)
        self._forget_lost(ident)
        self.signals.pop(ident, None)

    @property
    def entities(self):
        # A mask association can leave an entire wall unique to one track.
        # Preserve every active forecast and let contact checks resolve only
        # the individual samples also measured on the authorized target.
        bodies = [a for a in self.tracks.values() if requires_prediction(a)
                  and a.state != "UNTRACKED" and a.anchor_id not in self.grasped
                  and a.anchor_id != self.hand_driven_id and a.anchor_id not in self.passive_supports]
        frame = self.frame
        if (frame is not None and frame.state != "UNTRACKED" and not requires_prediction(frame)
                and frame.anchor_id not in self.grasped and frame.anchor_id != self.hand_driven_id
                and frame.anchor_id not in self.passive_supports):
            key = self.aliases.get(frame.anchor_id, frame.anchor_id)
            if any(self.aliases.get(a.anchor_id, a.anchor_id) == key for a in bodies):
                bodies.append(frame)
        return bodies + [patch for key, patch in self.material_patches.items()
            if key in self.lost and self.now - patch.current_time < .2]

    def connect(self, motion):
        self.tracker = AnchorTracker(self.h.seg)
        self.motion = motion
        self.release_machine = motion.release_machine
        motion.runtime = self
        self.scheduler = InterceptScheduler(self)
        rb = self.h.rb
        rb.step_pre, rb.step_post = self.step_pre, self.step_post
        rb.after_step, rb.clock_hold = self.after_step, self.clock_hold
        rb.keyframe_interval_s = self.h.policy.observation_interval_s

    def _update_activity(self):
        """Multiple synchronized cameras contribute one observation per physical instant."""
        for ident, a in self.tracks.items():
            signal = self.signals.setdefault(ident, MotionEvidence())
            previous = signal.state
            driven = ident in self.grasped or ident in self.carried_ids or ident == self.hand_driven_id
            if a.state == "UNTRACKED":
                signal.missing(self.now)
            else:
                if signal.t is None and len(getattr(a, "_history", ())) > 1:
                    for t, pose in list(a._history)[:-1]:
                        signal.sample(t, pose, a._origin)
                signal.sample(a.current_time, a.measured_transform, getattr(a, "_origin", None),
                              sigma=getattr(a, "position_sigma", 0.), contact=driven)
                if signal.state == "stationary":
                    a.linear_velocity = np.zeros(3)
                    a.angular_velocity = np.zeros(3)
                if signal.state in ("suspect", "moving") and not driven:
                    a.ever_moved = True
                if signal.state in ("suspect", "moving") or (
                        signal.state == "unknown" and getattr(a, "ever_moved", False)):
                    # One observation after occlusion cannot reinstate a
                    # previously moving body's entire prediction window.
                    a.prediction_horizon_s = signal.horizon_s
                else:
                    a.prediction_horizon_s = None
            if signal.state != previous:
                self._track_epoch += 1
                self.h.log("motion_evidence", anchor=ident, previous=previous, t_phys_s=self.now,
                           **signal.snapshot())
        self.signals = {k: v for k, v in self.signals.items() if k in self.tracks}
        unsettled = self._unsettled_bodies()
        for ident, a in self.tracks.items():
            if self.aliases.get(ident, ident) in unsettled and getattr(a, "settled_map_step", None) is not None:
                a.settled_map_step = None
                self._track_epoch += 1

    def diagnostics(self):
        return dict(keyframes=self._keyframes, keyframe_wall_s=round(self._keyframe_s, 5),
                    max_observation_gap_s=self._max_observation_gap_s,
                    tracks={k: v.snapshot() for k, v in self.signals.items()})

    def _unsettled_bodies(self):
        """A conflicting alias must keep its whole body under the timed guard."""
        return {self.aliases.get(ident, ident) for ident, a in self.tracks.items()
                if a.state == "UNTRACKED" or ident == self.hand_driven_id or ident in self.grasped
                or ident in self.carried_ids or getattr(self.signals.get(ident), "state", None) != "stationary"}

    def stationary_tracks(self, step):
        """Offer only a fresh, observed stop for reintegration into the static map."""
        unsettled = self._unsettled_bodies()
        return {ident for ident, a in self.tracks.items()
                if getattr(a, "ever_moved", False) and self.aliases.get(ident, ident) not in unsettled
                and getattr(getattr(a, "_frame", None), "step", None) == step}

    def confirm_stationary_map(self, candidates, step):
        """Drop a timed guard only after the entire guarded surface has fresh map witnesses."""
        if not candidates or step != self.h.rb.steps:
            return
        from reham.world.scene import OCC
        scene = self.h.scene
        scene.merge_cloud()
        rows = np.flatnonzero(scene.cloud_last_step == step)
        if not len(rows):
            return
        idx = tuple(scene.index(scene.cloud[rows]).T)
        rows = rows[(scene.state[idx] == OCC) & (scene.label[idx] == 0)]
        samples = scene.surface_samples(rows)
        latest = samples.step == step
        current = scene.cloud[rows]
        owners = samples.row[latest]
        positions = samples.xyz[latest]
        observed = cKDTree(positions)
        for ident in sorted(candidates & self.stationary_tracks(step)):
            a = self.tracks[ident]
            pts = a.collision_points
            if len(pts) < 3:
                continue
            distances, indices = observed.query(pts, distance_upper_bound=.006)
            if not np.all(distances < .006):
                continue
            # A new return in a 3 mm cell refreshes that cell, not the
            # coordinates of an older point retained for collision checks.
            # Require both the actual return and the map to cover each sample.
            indices = owners[indices]
            # An even closer measurement can have a distant representative.
            # Search the original radius for another valid pair in that case.
            missed = np.flatnonzero(np.linalg.norm(current[indices] - pts, axis=1) >= .006)
            for i in missed:
                choices = np.asarray(observed.query_ball_point(pts[i], .006), dtype=int)
                valid = np.linalg.norm(current[owners[choices]] - pts[i], axis=1) < .006
                distance = np.linalg.norm(positions[choices] - pts[i], axis=1)
                valid &= distance < .006
                if not valid.any():
                    indices[i] = -1
                    break
                indices[i] = owners[choices[np.argmin(np.where(valid, distance, np.inf))]]
            if (indices < 0).any() or len(np.unique(indices)) < 3:
                continue
            if a.settled_map_step is None:
                # The next movement may withdraw only returns owned since this stop.
                a.settled_map_step = a.object_arrival_step = step
                a._static_scrubbed = False
                self._track_epoch += 1
                self.h.log("stationary_surface", anchor=ident, observation_step=step,
                           surface_samples=len(pts), t_phys_s=self.now)
            a.pre_motion_pts = current[np.unique(indices)]
            a.object_depart_step = step

    def remember_handoff(self, result):
        """Keep the certified endpoint and original transit goal in the observed material frame."""
        frame = self.frame
        if (frame is None or "standoff_rotation" not in result or "standoff_target_m" not in result
                or result.get("anchor_id", frame.anchor_id) != frame.anchor_id):
            return False
        motion = getattr(self, "motion", None)
        prior = getattr(motion, "_last_handoff", None)
        until = prior.valid_until_s if prior is not None and prior.step == self.h.rb.steps else np.inf
        record = Handoff.capture(motion, result, runtime=self, until=until)
        self.handoff = self.standoff = record
        if motion is not None:
            motion._last_handoff = record
            motion._standoff_relay = record if record.standoff_m > 0. else None
        return True

    def interrupt_handoff(self, ident):
        # A stopped flight has no achieved endpoint. Its next approach needs
        # a fresh transit on this material.
        self.standoff = None
        self.handoff = Handoff.stopped(ident, self.h.rb.steps)
        if getattr(self, "motion", None) is not None:
            self.motion._standoff_relay = self.motion._last_handoff = None

    def record_segment(self, motion, segment, result):
        candidates = segment["candidates"]
        index = result.get("candidate")
        if getattr(self.h.rb, "latched_terminal", False) or result.get("reason") == "no_feasible_brake":
            return
        if not result.get("ok"):
            if result.get("reason") in ("grip_lost", "gap_rise", "dropped"):
                self.standoff = self.handoff = None
                if motion is not None:
                    motion._standoff_relay = motion._last_handoff = None
            attempted = candidates if index is None else [candidates[index]]
            if (result.get("actions", 0) > 0 and self.frame is not None
                    and all(c["profile"] == "transit" for c in attempted)):
                self.interrupt_handoff(self.frame.anchor_id)
            if (motion is not None and not result.get("unsafe_to_wait")
                    and (self.entities or (self.frame is not None and requires_prediction(self.frame)))
                    and not self.is_safe_to_wait_world()):
                for attempt in range(2):
                    R, p = self.h.rb.eef_pose()
                    motion._moving_frame_segment = None
                    trial = motion.stationary_contact({"skill": "move_to_pose", "_step_phase": "retreat"}, R,
                                              p + np.array([0., 0., .055]), segment.get("object"))
                    self.h.log("dyna_post_interrupt_retreat", attempt=attempt + 1,
                               step=self.h.rb.steps, ok=trial[0], reason=trial[1])
                    if self.is_safe_to_wait_world() or not trial[0]:
                        break
            if self.tracker is not None:
                self.record_interruption(result)
            return
        if index is None:
            return
        c = candidates[index]
        if segment.get("checkpoint", "none") != "none":
            self.standoff = self.handoff = None
            if motion is not None:
                motion._standoff_relay = motion._last_handoff = None
        elif c["profile"] == "transit":
            if not self.remember_handoff(result):
                self.standoff = self.handoff = None
        elif c["profile"] == "contact":
            self.handoff = None
        if c["skill"] != "set_gripper":
            return
        if c["gripper"] == "open":
            if self.opening_active:
                # Native width/OSC convergence can precede the second independent
                # image. Stop excluding source material from all new observations
                # while retaining its conservative collision envelope until proven.
                self.release_machine.finish_open()
                carried = self.payload_local
                self.clear_grasp_material()
                self.payload_local = carried
                motion._refresh()
            else:
                self.clear_grasp_material()
        elif self.frame is not None and motion.holds_object():
            R, p = self.h.rb.eef_pose()
            # The grasp must establish its own template before any other
            # observation can be compared with it.
            self.grip_template = (self.frame.collision_points - p) @ R
            self.grip_colors = self.frame._appearance
            from reham.world.tracker import _chroma
            colors = getattr(self.frame, "_colors", None)
            self.grip_source_colors = _chroma(colors) if colors is not None and len(colors) else None
            if (self.source_grip and self.hand_driven_id == self.frame.anchor_id
                    and result["reason"] == "stable_gap" and motion.gap_floor is not None):
                self.confirm_static_grip()
            self.close_samples = {
                ident: (a.measured_transform.copy(), R.copy(), p.copy())
                for ident, a in self.tracks.items()
                if ident not in self.reference and a.state != "UNTRACKED" and a.ever_moved
                and a._capture is not None
                and self.close_step is not None and exposure(a._capture, self.dt_s) >= self.close_step*self.dt_s - .2 - 1.e-8
            }

    def clear_grasp_material(self):
        if self.opening_active:
            self.grasped.difference_update(self.carried_ids)
        self.carried_ids.clear()
        self.hand_driven_id = None
        self.source_grip.clear()
        self.secured_grip = None
        self.grip_capture_end = None
        self.grip_material = None
        if not self.opening_active:
            self.grasp_map.reset()
            self.observed_shell_local = None
            self._map_material = None
            self.grasp_pose.reset()
            self.registered_grasp = self._grasp_observation_key = None
        self.grip_partial.clear()
        self.optical_payload = None
        self.grip_template = self.payload_local = None
        self.grip_colors = None
        self.grip_source_colors = None
        self.close_samples.clear()

    def confirm_static_grip(self):
        from .grip import secure_static_material
        R, p = self.h.rb.eef_pose()
        secured = secure_static_material(self, R, p)
        if secured is None and self.grip_material is not None and self.grip_material.surface.n:
            rb = self.h.rb
            pose = self.grasp_pose.confirm_close(self, rb.capture(self.camera_pair[0]), rb.capture(self.camera_pair[1]))
            if pose is not None:
                source = np.vstack(list(self.source_grip.values()))
                # The rigid correction is referenced to the hand pose at closure.
                Rc, pc = self.motion.close_pose
                local = (source - pc) @ Rc
                measured = local @ pose.world_from_material[:3, :3].T + pose.world_from_material[:3, 3]
                secured = (rb.finger_opening(), measured,
                           dict(evidence_view=self.camera_pair[1], closure_step=self.close_step,
                                observation_step=pose.step, registered_support=pose.visible_support))
        if secured is not None:
            gap, source, evidence = secured
            self.secured_grip = frozenset(self.source_grip), gap
            self.grip_capture_end = self.h.rb.steps
            self.grip_template = np.vstack((self.grip_template, (source-p) @ R))
            self.payload_local = self.grip_template
            self.h.log("dyna_static_grip", anchors=sorted(self.source_grip), gap_m=gap, **evidence)
            if self.release_machine.secure_material((source-p) @ R, self.payload_local, self.grip_capture_end):
                acquired = getattr(self.grip_material, "original_surface", None)
                if acquired is not None and acquired.n:
                    self.release_machine.grasp_surface = self.close_step, acquired
                    self.release_machine.grasp_edges = tuple(getattr(self.grip_material, "reobserved_edges", ()))
                self.motion._payload_evidence("secured_material")
            self.prune_payload_tracks()

    def record_interruption(self, result):
        arrays = {}
        for fr in [self.h.capture(self.camera_pair[0]), self.h.capture(self.camera_pair[1])]:
            arrays.update({fr.name + "_" + key: getattr(fr, key)
                           for key in ("rgb", "depth", "robot_mask", "K", "T_wc")})
        records = []
        for i, (ident, a) in enumerate(self.tracks.items()):
            if not len(a.points):
                continue
            arrays[f"points_{i}"] = a.points
            arrays[f"mask_{i}"] = a.mask
            records.append(dict(index=i, anchor=ident, state=a.state, camera=a._frame.name,
                                step_seen=a._frame.step, measured_time=a.current_time, velocity=a.linear_velocity,
                                omega=a.angular_velocity, pose=a.measured_transform,
                                lo=a.points.min(0), hi=a.points.max(0)))
        path = self.h.run_dir / f"interrupt_{self.h.rb.steps:05d}.npz"
        np.savez_compressed(path, **arrays)
        self.h.log("dyna_visual_interruption", reason=result["reason"], file=path.name, tracks=records)

    def payload_points(self):
        attached = self.h.checker.attached
        if attached is None and self.payload_local is None:
            return None
        R, p = self.h.rb.eef_pose()
        local = attached.pts_site if attached is not None else self.payload_local
        return p + local @ R.T

    def observed_payload_points(self):
        attached = self.h.checker.attached
        if attached is None:
            attached = self.release_machine.measured_load
        if attached is None:
            return self.payload_points()
        rotation, site = self.h.rb.eef_pose()
        return site + observed_surface(attached) @ rotation.T

    def guarded_world_points(self, checker, Q, finger):
        """Include the visually measured load during the lift before native transit attachment."""
        body, payload = guarded_points(checker, Q, finger)
        extras = supplemental_surfaces(self, getattr(checker, "attached", None), native=payload is not None)
        surfaces = [points for points in extras if points is not None and len(points)]
        if surfaces:
            rotation, pos = checker.rm.site_pose(checker.rm.full_q(np.atleast_2d(Q)[:, :7], finger))
            local = np.concatenate(surfaces)
            extra = pos[:, None, :] + np.einsum("nij,kj->nki", rotation, local)
            payload = extra if payload is None else np.concatenate((payload, extra), axis=1)
        return body, payload

    def tag_payload(self, frame):
        if self.opening_active:
            return frame
        points = self.observed_payload_points()
        if points is not None and "held_mask" not in frame.meta:
            # Project only the measured grasped surface. RGB-D rejects nearer surfaces
            # so a distinct object in front of the hand can still become an obstacle.
            from .payload import held_surface_mask
            frame.meta["held_surface_exact"] = True
            frame.meta["held_mask"] = held_surface_mask(frame, points)
        return frame

    def observe_grasp_pose(self, head, fallback):
        """Register synchronized exposures once per grasp, including the final request frames."""
        self.grasp_map.held.remember(self, head)
        if (self.grip_material is None or self.opening_active or fallback is None
                or getattr(self.motion, "close_pose", None) is None):
            return
        key = (self.grip_material, self.close_step, head.step, self.secured_grip)
        if self._grasp_observation_key == key:
            return self.registered_grasp
        wrist = fallback() if callable(fallback) else fallback
        if wrist is None or wrist.step != head.step:
            return
        self._grasp_observation_key = key
        self.registered_grasp = self.grasp_pose.observe(self, head, wrist)
        source = getattr(self.release_machine, "grasp_surface", None)
        if (source is not None and self.secured_grip and self.motion.gripper_command == "close"
                and head.step == self.h.rb.steps and (head.name, wrist.name) == self.camera_pair):
            count = self.h.checker.near.reconcile_grasp_source(source, head, wrist, self.dt_s)
            if count:
                self.h.log("grasp_origin_observed_clear", acquired_through=source[0], samples=count)
        if self.h.checker.attached is not None:
            self.grasp_map.remember_transfer(self, head, wrist)
        return self.registered_grasp

    def _measured_lift(self, motion, head, wrist):
        """Both the independently registered material and the hand must have risen."""
        if (self.opening_active or not self.secured_grip or self.grip_material is None
                or motion.close_pose is None or motion.gripper_command != "close"
                or head.step != wrist.step or head.step != self.h.rb.steps):
            return None
        grasp = self.observe_grasp_pose(head, wrist)
        if grasp is None:
            return None
        rise = np.median(grasp.surface.data[:, 2] - self.grip_material.surface.data[:, 2])
        _, site = self.h.rb.eef_pose()
        lift = min(rise, site[2] - motion.close_pose[1][2])
        return (grasp, float(rise)) if np.isfinite(lift) and lift >= .012 else None

    def register_attached_lift(self, motion, head, wrist):
        """Use the same verified origin for queued transits and model-request attachments."""
        if self.h.checker.attached is None or self._map_material is self.grip_material:
            return
        measured = self._measured_lift(motion, head, wrist)
        if measured is None:
            return
        grasp, rise = measured
        if self.grasp_map.begin_grasp(head, wrist, grasp):
            self._map_material = self.grip_material
            self.h.log("dyna_lift_attachment", material_lift_m=rise, wrist_support=grasp.visible_support,
                       observation_step=head.step)

    def attach_after_measured_lift(self, motion, head, wrist):
        """Allow a verified lift to bind native geometry even before the next transit."""
        if self.h.held is not None or self._measured_lift(motion, head, wrist) is None:
            return False
        # The load may have slipped relative to the closing hand. Its current SAM
        # model alone has no per-point match to the closing exposure.
        if not motion._attach(motion.grasp_name, frames=(head, wrist), close_surface=()):
            return False
        self.register_attached_lift(motion, head, wrist)
        return self.h.checker.attached is not None

    def mask_registered_grasp(self, frames, native_world):
        if self.opening_active:
            return False
        views = {frame.name: frame for frame in frames}
        if not all(name in views for name in self.camera_pair):
            return False
        head, wrist = (views[name] for name in self.camera_pair)
        pose = self.observe_grasp_pose(head, wrist)
        transferred = self.grasp_map.transfer_mask(self, head, wrist)
        attached = self.h.checker.attached
        if transferred is not None:
            # Additional measured material moves into the collision guard. It
            # never becomes a future exemption or a free-space carving model.
            points, rc = head.backproject(transferred)
            if len(native_world):
                new = cKDTree(native_world).query(points, distance_upper_bound=.003)[0] >= .003
                transferred[tuple(rc[~new].T)] = False
                points = points[new]
        if transferred is not None and transferred.any():
            existing = head.meta.get("dynamic_mask")
            head.meta["dynamic_mask"] = transferred if existing is None else existing | transferred
            rotation, site = self.h.rb.eef_pose()
            self._guard_measured_shell(attached, (points - site) @ rotation)
            self.h.log("carried_surface", observation_step=head.step, samples=len(points))
        if (self._map_material is None or self._map_material is not self.grip_material
                or not self.grasp_map.can_compare(head, wrist)):
            return False
        model = self.h.objects[self.h.held]
        rotation, site = self.h.rb.eef_pose()
        shell = site + attached.pts_site @ rotation.T
        measured = model.register_grasp_shell(pose.surface.data if pose is not None else (), shell)
        if len(measured):
            self._guard_measured_shell(attached, (measured - site) @ rotation)
        expanded = shell
        if self.grasp_pose.conservative_local is not None:
            expanded = np.vstack((shell, site + self.grasp_pose.conservative_local @ rotation.T))
        for frame, other in ((head, wrist), (wrist, head)):
            owned = self.grasp_map.calibrated_mask(frame, other, pose, native_world, expanded)
            existing = frame.meta.get("dynamic_mask")
            frame.meta["dynamic_mask"] = owned if existing is None else existing | owned
            frame.meta.pop("held_mask", None)
            frame.meta.pop("held_box", None)
        return True

    def _guard_measured_shell(self, attached, local):
        from reham.world.scene import voxel_down

        previous = self.observed_shell_local
        self.observed_shell_local = local if previous is None else voxel_down(np.vstack((previous, local)), .002)
        attached.guard_extra_site = self.observed_shell_local

    def registered_collision_surface(self):
        if self.opening_active or self.grasp_pose.material is self.grip_material:
            return self.grasp_pose.conservative_local
        return None

    def prune_payload_tracks(self):
        if self.opening_active or self.grip_material is None or not self.secured_grip:
            return
        cloud = self.payload_points()
        if cloud is None or not len(cloud):
            return
        for ident, a in list(self.tracks.items()):
            if getattr(a, "independent_release", False) or a.state == "UNTRACKED":
                continue
            if ident not in self.reference:
                from reham.world.scene import voxel_down
                if (not len(a.points) or a._capture is None or self.grip_capture_end is None
                        or not self.close_step*self.dt_s - .2 - 1.e-8 <= exposure(a._capture, self.dt_s)
                        <= self.grip_capture_end*self.dt_s + 1.e-8):
                    continue
                take = self.grip_material.membership(a, a.points)
                if take.mean() < .75 and ident not in self.grip_partial:
                    continue
                live_take = self.grip_material.membership(a, a.live_points)
                if not take.any() and not live_take.any():
                    continue
                R, p = self.h.rb.eef_pose()
                held = np.concatenate((a.points[take], a.live_points[live_take]))
                local = (held-p) @ R
                self.retain_grip_points(local)
                self.payload_local = voxel_down(np.vstack((self.payload_local, local)), .002)
                self.grip_template = self.payload_local
                a.live_points = a.live_points[~live_take]
                a.points = voxel_down(np.vstack((a.points[~take], a.live_points)), .0015)
                self.h.log("dyna_grip_material", anchor=ident, transferred=len(held), retained=len(a.points))
                if len(a.points):
                    self.grip_partial.add(ident)
                else:
                    self._remove_track(ident)

    def retain_grip_points(self, local):
        from reham.world.scene import voxel_down
        self.optical_payload = voxel_down(local if self.optical_payload is None else
                                          np.vstack((self.optical_payload,local)),.002)
        if self.h.checker.attached is not None:
            self.motion._include_optical_payload(self.h.checker.attached)

    def new_carried_patch(self, part, frame, fallback=None):
        """Test a newly visible surface against the captured material and measured hand motion."""
        from reham.world.tracker import _color_index
        from reham.world.scene import voxel_down
        # During release a support or neighboring object can travel in lockstep
        # with the hand. Keep new surfaces as independently guarded tracks.
        if (self.opening_active or self.payload_local is None or self.hand_driven_id is None or self.grip_colors is None
                or not len(part.points) or part._capture.step >= frame.step):
            return False
        origin = part._capture
        R, p = self.h.rm.site_pose(np.stack([origin.q, frame.q]))
        travel = np.linalg.norm(p[1]-p[0])
        if part._frame.name != frame.name:
            return False
        colors = _color_index(frame.rgb[part.mask])
        if not len(colors):
            return False
        local = (part.points - p[1]) @ R[1]
        delta = part._poses[origin.step] @ np.linalg.inv(part.measured_transform)
        old = (part.points @ delta[:3,:3].T + delta[:3,3] - p[0]) @ R[0]
        residual = np.quantile(np.linalg.norm(old-local,axis=1),.90)
        color_fraction = float(np.mean(self.grip_colors[colors]))
        overhang = max(float(np.max(self.grip_template.min(0)-local.min(0))),
                       float(np.max(local.max(0)-self.grip_template.max(0))))
        seam = float(np.quantile(cKDTree(self.payload_local).query(local)[0],.10))
        follows_hand = travel >= .003 and residual <= min(.004, .55*travel)
        supported = None
        similar = color_fraction >= .85 and overhang <= .010 and seam <= .012
        if similar and not follows_hand and self.secured_grip:
            from .visual_payload import held_surface_observation
            gap = self.h.rb.measured_opening(frame.q)
            # A thin wall can settle deeper between still-closing fingers. A
            # narrower nonempty gap permits visual verification of the grasp.
            if (.002 < gap <= self.secured_grip[1] + .0025
                    and self.motion.gripper_command == "close"):
                views = [frame]
                if fallback is not None:
                    other = fallback() if callable(fallback) else fallback
                    if other is not None and other.step == frame.step and other.name != frame.name:
                        views.append(other)
                supported = held_surface_observation(self, part, views, R[1], p[1], gap)
                if (supported is None and self.last_payload_views
                        and self.last_payload_views[0].step == origin.step):
                    from .payload_fit import fit_held_surface
                    supported = fit_held_surface(self, part, self.last_payload_views, views, R[1], p[1], gap)
        if not similar or (not follows_hand and supported is None):
            self.h.log("dyna_distinct_patch", anchor=part.anchor_id, color_fraction=color_fraction,
                       relative_motion_p90_m=float(residual), hand_travel_m=float(travel),
                       overhang_m=overhang, seam_m=seam)
            return False
        self.payload_local = voxel_down(np.vstack((self.payload_local,local)),.002)
        self.retain_grip_points(local)
        if supported:
            self.h.log("dyna_gripped_surface_observed", anchor=part.anchor_id, **supported)
        self.h.log("dyna_carried_patch", anchor=part.anchor_id, samples=len(local),
                   relative_motion_p90_m=float(residual))
        return True

    def _carried_duplicate(self, source, part, measured):
        """Retire a second view only when the full observation is on the lifted load."""
        from .intercept import _Surface
        if (measured is None or source is None or source.state == "UNTRACKED"
                or part.state == "UNTRACKED" or not len(part.points) or not len(source.points)
                or abs(source.current_time - self.now) > 1.e-7
                or abs(part.current_time - self.now) > 1.e-7):
            return False
        primary, duplicate = _Surface(source, self.aliases), _Surface(part, self.aliases)
        if not duplicate.alias_of(primary):
            return False
        shared = duplicate._shared_material(primary, self.now)
        if shared is None or not shared.all():
            return False
        # The tracker may have retained additional unsampled depth returns.
        # Require these too, even if every downsampled collision point matches.
        live = duplicate.observed_tree.data
        return (np.all(primary.observed_tree.query(live)[0] <= .003)
                and np.all(primary.tree.query(live)[0] <= .003)
                and np.all(measured.query(live)[0] <= .003)
                and np.all(measured.query(duplicate.tree.data)[0] <= .003))

    def release_grasp_anchor(self, ident):
        self.payload_local = self.grip_template
        body = self.aliases.get(ident, ident)
        if ident == self.hand_driven_id and self.payload_local is not None and len(self.payload_local) >= 8:
            # A newly revealed side can be visibly distinct from the original grip
            # pixel. Transfer it to the payload only after its observed motion
            # matches the hand during an actual lift from a stationary source.
            R, p = self.h.rb.eef_pose()
            tree = cKDTree(self.payload_local)
            for key, (T0, R0, p0) in self.close_samples.items():
                part = self.tracks.get(key)
                if (part is None or key in self.grip_partial or part.state == "UNTRACKED" or not len(part.points)
                        or getattr(part, "independent_release", False) or self.aliases.get(key, key) == body):
                    continue
                local = (part.points - p) @ R
                inverse_delta = T0 @ np.linalg.inv(part.measured_transform)
                start_local = (part.points @ inverse_delta[:3,:3].T + inverse_delta[:3,3] - p0) @ R0
                motion_error = np.linalg.norm(local - start_local, axis=1)
                # The entire observed patch must ride with the fingers and stay
                # inside the carried shape, with a visible seam linking the surfaces.
                if (np.linalg.norm(p - p0) >= .012 and np.all(motion_error <= .009)
                        and np.all(local.min(0) >= self.grip_template.min(0) - .010)
                        and np.all(local.max(0) <= self.grip_template.max(0) + .010)
                        and np.quantile(tree.query(local)[0],.10) <= .012):
                    self.payload_local = np.vstack((self.payload_local, local))
                    self.retain_grip_points(local)
                    self.h.log("dyna_carried_patch", anchor=key, samples=len(local),
                               relative_motion_p90_m=float(np.quantile(motion_error,.90)))
                    self._remove_track(key)
        self.close_samples.clear()
        self.prune_payload_tracks()
        self.source_grip.clear()
        source = self.tracks.get(ident)
        measured = None
        for key, part in list(self.tracks.items()):
            if key != ident:
                if self.aliases.get(key, key) != body or key in self.grip_partial:
                    continue
                if measured is None:
                    cloud = self.observed_payload_points()
                    measured = cKDTree(cloud) if cloud is not None and len(cloud) else None
                if not self._carried_duplicate(source, part, measured):
                    continue
            self.grasped.add(key)
            self.carried_ids.add(key)
            self._remove_track(key)
        self.frame = None
        self.h.log("dyna_unbind", anchor=ident, reason="lift_clear")

    @property
    def has_unseen(self):
        return bool(self.lost)

    def missing_anchor_reason(self, ident):
        from .window import passed_window
        evidence = getattr(self, "departures", {}).get(ident)
        if evidence and passed_window(evidence, self.now):
            return "target_passed_window"
        return "anchor_tracking_lost"

    def _forget_lost(self, ident):
        self.lost.pop(ident, None)
        self.lost_states.pop(ident, None)

    def _reach_state(self, ident, patch):
        state = self.lost_states.get(ident)
        if state is None or state.track is not patch:
            from reham.world.spatial_validity import LostReachableState
            self.lost_states[ident] = state = LostReachableState(patch)
        return state

    def _observe_lost(self, ident, patch):
        state = self._reach_state(ident, patch)
        scene = getattr(self.h, "scene", None)
        bounds = (scene.lo, scene.hi) if hasattr(scene, "hi") and hasattr(scene, "lo") else None
        frames = sorted((f for f in (self.last_head, self.last_wrist) if f is not None),
                        key=lambda f:f.step)
        for frame in frames:
            state.observe(frame, bounds)
        return state

    def unseen_hit(self, checker, Q, finger, t0, t1, *, extra_points=None, swept_fingers=None,
                   sample_times=None):
        """Compare body, load and finger sweeps with the remaining reach at each physical time."""
        hazards = []
        for ident, patch in list(self.lost.items()):
            live = self.tracks.get(ident)
            if live is patch and live.state != "UNTRACKED":
                self._forget_lost(ident)
                continue
            if self.secured_grip and ident in self.secured_grip[0] and ident in self.source_grip:
                gap = self.h.rb.finger_opening()
                if self.payload_local is not None and gap > .002 and abs(gap-self.secured_grip[1]) < .0025:
                    continue
            observed = self.material_patches.get(ident)
            if observed is not None and self.now - observed.current_time < .2:
                # Checked as a measured, transported entity in the regular guard.
                continue
            state = self._observe_lost(ident, patch)
            if state.empty:
                self._forget_lost(ident)
            else:
                hazards.append((ident, state))
        if not hazards:
            return None
        if Q is not None:
            Q = np.atleast_2d(Q)
            stamps = (np.linspace(t0, t1, len(Q)) if sample_times is None
                      else np.asarray(sample_times, dtype=float))
        else:
            stamps = np.array([t0,t1])
        # Keep the original path knots. Densify in joint space at the same
        # cadence as the nine-point tick certificate, including single-pose holds.
        knots = np.unique(np.r_[t0, stamps, t1])
        times = [knots[0]]
        for start, end in zip(knots, knots[1:]):
            n = max(1, int(np.ceil((end-start)/(self.dt_s/8)-1.e-9)))
            times.extend(np.linspace(start, end, n+1)[1:])
        for start in range(0, len(times), 32):
            batch = np.asarray(times[start:start+32])
            points, radii = [], []
            if Q is not None:
                path = np.stack([np.interp(batch, stamps, q) for q in Q.T], axis=1)
                if np.ndim(finger) == 2:
                    slides = np.broadcast_to(finger, (len(stamps), 2))
                    aperture = np.column_stack([np.interp(batch, stamps, side) for side in slides.T])
                else:
                    aperture = np.interp(batch, stamps, finger) if np.ndim(finger) else finger
                body, payload = self.guarded_world_points(checker, path, aperture)
                points.append(body)
                radii.extend(checker.pr + .010)
                if payload is not None:
                    points.append(payload)
                    radii.extend(np.full(payload.shape[1], .010))
            for group in (swept_fingers, None if extra_points is None else (extra_points, 0.)):
                if group is not None:
                    pts = np.asarray(group[0]).reshape(-1,3)
                    points.append(np.broadcast_to(pts,(len(batch),len(pts),3)))
                    radii.extend(np.broadcast_to(group[1], len(pts)) + .010)
            if not points:
                continue
            probes = np.concatenate(points, axis=1)
            for t, xyz in zip(batch, probes):
                for ident, state in hazards:
                    hits = state.distance(xyz, t) <= radii if len(state.pts_last) else np.ones(len(xyz), bool)
                    if hits.any():
                        result = dict(reason="dynamic_obstacle_untracked", anchor=ident,
                                      time_s=float(t), age_s=max(0., float(t-state.t_last)))
                        # Emit one guard witness if a live body also occupies this
                        # sample. This observation never transfers material identity.
                        for entity in self.entities:
                            if entity.state == "UNTRACKED" or not len(entity.points):
                                continue
                            delta = entity.transform_at(t) @ np.linalg.inv(entity.measured_transform)
                            local = (xyz[hits] - delta[:3,3]) @ delta[:3,:3]
                            if np.any(cKDTree(entity.points).query(local)[0] <= np.asarray(radii)[hits]):
                                result["overlapping_live_anchor"] = entity.anchor_id
                                break
                        if self.missing_anchor_reason(ident) == "target_passed_window":
                            result.update(reason="target_passed_window", evidence=self.departures[ident])
                        return result
        return None

    def check_dynamic_q(self, q_arm, finger, t, *, contact_target=None):
        if not self.entities and not self.has_unseen:
            return None
        return self.scheduler.check_dynamic_q(q_arm, finger, t, contact_target=contact_target)

    def is_safe_to_wait_world(self):
        """Check whether holding the current world pose is clear of moving surfaces and lost hazards."""
        from .levels import ZONE

        if not hasattr(self.h, "rb") or getattr(self.h, "checker", None) is None:
            return False
        q = self.h.rb.q()
        finger = encoder_slides(q)
        for dt in (0., .25, .60):
            if self.check_dynamic_q(q[:7], finger, self.now + dt) is not None:
                return False
        rm = getattr(getattr(self, "motion", None), "_contact_model", None) or getattr(self.h.checker, "rm", None)
        if rm is None:
            return True
        fingers = rm.points_world(q, groups=(1, 2))[0]
        radii = rm.points.radius[np.isin(rm.points.group, (1, 2))]
        payload = self.payload_points()
        if payload is not None and len(payload):
            fingers = np.vstack((fingers, payload))
            radii = np.r_[radii, np.full(len(payload), .004)]
        surfaces = list(self.entities)
        if self.frame is not None and requires_prediction(self.frame) and self.frame not in surfaces:
            surfaces.append(self.frame)
        for s in surfaces:
            pts = getattr(s, "collision_points", getattr(s, "points", ()))
            if s.state == "UNTRACKED" or not len(pts):
                continue
            inv_m = np.linalg.inv(s.measured_transform)
            for dt in (0., .40, 1.0):
                T = s.transform_at(self.now + dt) @ inv_m
                world_s = pts @ T[:3, :3].T + T[:3, 3]
                if np.any(cKDTree(world_s).query(fingers)[0] - radii <= ZONE):
                    return False
        return True

    def observation_interval(self):
        policy = getattr(self.h, "policy", None)
        normal = getattr(policy, "observation_interval_s", .2)
        # Shorten the interval when the next admissible response window is small.
        if self.lost or any(v.state in ("lost", "suspect") for v in self.signals.values()):
            return max(self.dt_s, normal/2)
        if self.tracks or self.opening_active or self.catching_up or self.request_open:
            return normal
        return getattr(policy, "quiet_interval_s", .4)

    def observation_due(self, *, before_next=False):
        if self.last_head is None:
            return True
        age = self.now - exposure(self.last_head, self.dt_s)
        advance = self.dt_s if before_next else 0.
        return age + advance > self.observation_interval() + (1.e-8 if before_next else -1.e-8)

    def fresh_for_tick(self):
        """A fresh sample must cover the end of a proposed tick."""
        if self.tracker is None:
            return None
        if self.observation_due(before_next=True) and not self._in_sync:
            self.sync()
        if self.observation_due(before_next=True):
            age = self.now + self.dt_s - exposure(self.last_head, self.dt_s) if self.last_head else None
            return "stale_obstacle_observation", {"age_s": age, "max_age_s": self.observation_interval()}

    def _tick_target(self, phase):
        segment = getattr(self.motion, "_moving_frame_segment", None)
        rim = getattr(segment, "rim", None)
        if rim is not None and rim.contact_ended:
            # Transport may continue above an already detached carrier.
            # Its body and palm checks must use ordinary margins by now.
            return None
        if phase == "clock_wait":
            return self.near_clock_anchor
        if phase in ("contact", "gripper", "retreat"):
            if segment is not None and segment.frame is not None:
                return segment.frame.anchor_id
        if phase in ("trajectory", "settle"):
            step, target = getattr(self.scheduler, "measured_target", (None, None))
            if step == self.h.rb.steps:
                return target
        return None

    def step_pre(self, phase, cmd, q_pred):
        if issue := self.fresh_for_tick():
            return issue
        # InterceptScheduler owns safe waits and the timed executor's launch
        # and in-flight checks. Every remaining command includes the full arm
        # and load sweep, including a world-frame retreat after contact loss.
        if phase in ("safe_wait", "trajectory", "settle") or not (self.entities or self.has_unseen):
            return None
        target = self._tick_target(phase)
        framed = (phase in ("contact", "gripper", "retreat", "clock_wait", "escape")
                  and getattr(self.motion, "_moving_frame_segment", None) is not None)
        if framed:
            hit = self.scheduler.check_body_sweep(self.h.rb.q(), q_pred, target=target)
        else:
            hit = self.scheduler.check_tick(self.h.rb.q(), q_pred, cmd.grip, target=target)
        if hit:
            return "dynamic_obstacle_clearance", hit

    def step_post(self, phase, cmd):
        # The contact callback checks the measured state before releasing
        # any grip or support latch. A retreat without a frame has no such
        # callback and must never inherit the old target's exemption.
        if phase == "safe_wait" or not (self.entities or self.has_unseen):
            return None
        if (phase in ("contact", "gripper", "retreat")
                and getattr(self.motion, "_moving_frame_segment", None) is not None):
            return None
        q = self.h.rb.q()
        hit = self.scheduler.check_dynamic_q(q[:7], encoder_slides(q), self.now,
                                             contact_target=self._tick_target(phase))
        if hit:
            return "dynamic_obstacle_clearance", hit

    def _world_hold(self):
        tick = self.gate.hold_one("clock_wait")
        return tick.ok, tick.reason, tick.detail

    def clock_hold(self, phase):
        """Use measured moving contact geometry to choose how to spend this clock tick."""
        from reham.geometry import inv_T, transform_points
        from .levels import ZONE

        if getattr(self, "awaiting_handoff", False):
            # At staging, proximity is not permission to follow a moving
            # object. Maintain the world pose subject to the live tick guard.
            self.near_clock_anchor = None
            self.clock_observing = True
            return self._world_hold()
        a = self.frame
        if (a is None
                or a.anchor_id == self.hand_driven_id or a.anchor_id in self.passive_supports
                or a.anchor_id in self.grasped or not requires_prediction(a)):
            self.near_clock_anchor = None
            self.clock_observing = False
            return self._world_hold()
        if (self.handoff is not None and self.handoff[0] == a.anchor_id and self.handoff[2] is None
                and getattr(getattr(self, "motion", None), "_dyna_release", None) is None):
            # An interrupted transit never established contact with `a`; hold world pose if clear.
            self.near_clock_anchor = None
            self.clock_observing = False
            return self._world_hold()
        self.clock_observing = True
        carrier = self.motion.contact_carrier()
        anchor = carrier if carrier is not None else a
        unavailable = (anchor.state == "UNTRACKED" or not len(anchor.collision_points)
                       or (getattr(self.motion, "_carrier_binding", None) and carrier is None))
        if unavailable and self.near_clock_anchor == a.anchor_id:
            return False, "anchor_tracking_lost", {"anchor": a.anchor_id}

        robot = self.h.rb
        rm = self.motion._contact_model
        fingers = rm.points_world(robot.q(), groups=(2,))[0]
        radii = rm.points.radius[rm.points.group == 2]
        payload = self.payload_points()
        if payload is not None and len(payload):
            fingers = np.vstack((fingers, payload))
            radii = np.r_[radii, np.full(len(payload), .004)]
        # Query each measured material surface at this physical tick. During a
        # grasp the two relevant surfaces are the target and its independent support.
        near = False
        for surface in ((a, carrier) if carrier is not None else (a,)):
            if not len(surface.collision_points):
                continue
            to_measurement = (np.eye(4) if surface.state == "UNTRACKED" else
                              surface.measured_transform @ inv_T(surface.transform_at(self.now)))
            distances = cKDTree(surface.collision_points).query(transform_points(to_measurement, fingers))[0]
            if np.any(distances - radii <= ZONE):
                near = True
                break
        if not near:
            self.near_clock_anchor = None
            return self._world_hold()
        if unavailable:
            return False, "anchor_tracking_lost", {"anchor": a.anchor_id}
        if self.near_clock_anchor != a.anchor_id:
            self.h.log("dyna_clock_contact", anchor=a.anchor_id, phase=phase)
        self.near_clock_anchor = a.anchor_id
        return self.motion.clock_wait_tick(*robot.eef_pose())

    def observe_opening(self):
        probe, rb = self.opening_load, self.h.rb
        if probe is None or rb.steps <= probe.last_step:
            return
        # Rate-limit dedicated camera reads. A tracker sync may already have
        # exposed the calibrated pair at a distinct physical instant.
        frames = self.last_payload_views
        if len(frames) != 2 or any(f.step != rb.steps for f in frames):
            frames = None
            if probe.last_step >= 0 and (rb.steps - probe.last_step) * self.dt_s < .2 - 1.e-8:
                return
        state = self.release_machine
        if not state.can_observe_opening(rb.steps, start_step=probe.start_step):
            probe.previous = None
            return
        if probe.previous is not None and probe.previous.step <= state.last_committed_step:
            # Do not combine observations straddling a new opening command.
            probe.previous = None
        q = rb.q()
        width = rb.measured_opening(q, conservative=True)
        if not np.isfinite(width) or width < probe.opening + .012:
            probe.previous = None
            return
        source = None
        if probe.palettes is None:
            source = probe.remeasured_source(self.tracks, rb.steps)
            if source is None:
                probe.previous = None
                return
        # OpeningLoad checks the same two calibrated views it recorded at
        # entry. An extra camera must not disable two-view confirmation.
        if frames is None:
            frames = [rb.capture(cam) for cam in self.camera_pair]
        probe.last_step = rb.steps
        if not probe.matches_capture(frames, q, rb.steps, self.dt_s):
            probe.previous = None
            return
        rotation, site = rb.eef_pose()
        ref = probe.search_pose(rb.steps) if self.opened_unconfirmed else None
        obs = probe.measure(frames, rotation, site, width, reference_pose=ref, source=source,
                            tip_z=self.h.gripper_geom.get("tip_z"))
        if obs is None:
            # A load can land before the jaws stop opening. The descent fit
            # still needs fresh support, vacated source and two-view evidence.
            search = probe.search_pose(rb.steps) if ref is None else ref
            obs = probe.measure_descent(frames, rotation, site, width, reference_pose=search,
                                        tip_z=self.h.gripper_geom.get("tip_z"))
        velocity = probe.confirm(obs)
        if velocity is not None and probe.install(self, obs, frames[0], velocity):
            self.opening_load = None
            self.release_machine.confirm()
            motion = getattr(self, "motion", None)
            if motion is not None:
                motion._detach()
                if hasattr(motion, "_payload_evidence"):
                    motion._payload_evidence("observed_separation")
            else:
                self.release_machine.reset()

    def after_step(self):
        if self.tracker is not None and self.observation_due():
            self.sync()
        elif self.tracker is not None:
            self.grasp_map.sample_transfer(self)
        if self.opening_load is not None:
            self.observe_opening()

    def _scrub_dynamic_from_static_map(self):
        """Remove stale pre-motion static ghosts and edge leakage of confirmed moving bodies from SceneMap."""
        scene = getattr(self.h, "scene", None)
        if scene is None or not getattr(scene, "_chunks", None):
            return
        moving = [a for a in self.tracks.values() if requires_prediction(a) and a.state != "UNTRACKED"]
        if not moving:
            return
        scene.merge_cloud()
        if not len(scene.cloud):
            return
        cur = self.h.rb.steps
        fresh = (scene.cloud_first_step == cur) & (scene.cloud_last_step == cur)
        # A current dynamic mask cannot own an independent wall that was already present.
        gone = np.zeros(len(scene.cloud), bool)
        def mark(surface, eligible):
            if surface is not None and len(surface) and eligible.any():
                samples = scene.surface_samples(np.flatnonzero(eligible))
                d = cKDTree(surface).query(samples.xyz, distance_upper_bound=.005)[0]
                gone[eligible] |= samples.all(d <= .005)

        for a in moving:
            if a.anchor_id in self.grasped or a.anchor_id == self.hand_driven_id or a.anchor_id in self.passive_supports:
                continue
            arrival, depart = getattr(a, "object_arrival_step", None), getattr(a, "object_depart_step", None)
            if not getattr(a, "_static_scrubbed", False) and arrival is not None and depart is not None:
                owned = (scene.cloud_first_step >= arrival) & (scene.cloud_last_step <= depart)
                mark(a.pre_motion_pts, owned)
                a._static_scrubbed = True
            mark(getattr(a, "collision_points", a.points), fresh)
        checker = getattr(self.h, "checker", None)
        if (not self.opening_active and checker is not None
                and (checker.attached is not None or self.payload_local is not None)
                and getattr(getattr(self, "motion", None), "gripper_command", None) == "close"):
            mark(self.observed_payload_points(), fresh)
            rm = getattr(self.h, "rm", None)
            if rm is not None:
                fingertips = rm.points_world(self.h.rb.q(), groups=(2,))[0]
                if getattr(self.h, "table_z", None) is not None:
                    fingertips = fingertips[fingertips[:, 2] > self.h.table_z + .035]
                mark(fingertips, fresh)
        if gone.any():
            mask = scene.withdraw_surface(gone)
            if getattr(self.h, "free_mem", None) is not None:
                self.h.free_mem[mask] = False

    def refresh_staging_map(self):
        """Fuse live observations into the existing map after a phase wait."""
        frames = [self.tag_payload(self.h.capture(cam)) for cam in self.views]
        sensors = {f.name: f for f in frames}
        head, wrist = (sensors[name] for name in self.camera_pair)
        if self.tracker is not None and (self.last_head is None or self.last_head.step < head.step):
            self.update(head, lambda: wrist, discover=False)
        for frame in frames:
            frame.meta["confirm_free_rays"] = True
        # Normal perception also carves the current robot and excludes the
        # measured, attached load. Bypassing it put the held block in the static
        # map at the fingers' current coordinates while waiting above the box.
        self.motion.observe(*frames)
        self.h.log("dyna_staging_map", observation_step=self.h.rb.steps)

    def sync(self, force=False):
        """Refresh the head measurement; an occluded surface also gets a wrist observation."""
        if self._in_sync or self.tracker is None:
            return
        if self.last_head is not None and self.last_head.step == self.h.rb.steps:
            return
        self._in_sync = True
        begin = monotonic()
        try:
            self._sync_frame()
        finally:
            self._keyframes += 1
            self._keyframe_s += monotonic() - begin
            self._in_sync = False

    def _sync_frame(self):
        head = self.h.capture(self.camera_pair[0])
        wrist = None

        def fallback():
            nonlocal wrist
            if wrist is None:
                wrist = self.tag_payload(self.h.capture(self.camera_pair[1]))
                self.last_wrist = wrist
            return wrist

        self.update(self.tag_payload(head), fallback, discover=True)

    def _capture_lift_surface(self, part, frame):
        """Keep a verified, newly exposed face in the checked load, even before transit."""
        from .lift import co_moving_surface
        from reham.world.scene import voxel_down
        if (not self.hand_driven_id or self.opening_active or self.grip_template is None
                or getattr(self.motion, "gripper_command", None) != "close"
                or self.motion.gap_floor is None or self.close_step is None):
            return False
        source = self.tracks.get(self.hand_driven_id)
        origin = part._capture
        if (source is None or origin is None or origin.step < self.close_step
                or frame.step != self.h.rb.steps or not self.motion.holds_object()):
            return False
        gap = self.h.rb.finger_opening()
        if abs(gap - self.motion.gap_floor) > .003:
            return False
        poses = self.h.rm.site_pose(np.stack((origin.q, frame.q)))
        local, reason, detail = co_moving_surface(source, part, poses, origin.step, frame.step, gap)
        self.h.log("lift_surface", source=source.anchor_id, patch=part.anchor_id,
                   reason=reason, origin_step=origin.step, **detail)
        if local is None:
            return False
        self.grip_template = voxel_down(np.vstack((self.grip_template, local)), .002)
        self.payload_local = self.grip_template
        self.retain_grip_points(local)
        return True

    def _is_attached_hand_surface(self, part, frame):
        """Detect a newly visible side of an already-attached payload carried in flight."""
        if self.opening_active or not len(part.points) or part._capture is None or part._capture.step >= frame.step:
            return False
        checker = getattr(self.h, "checker", None)
        rm = getattr(self.h, "rm", None)
        if checker is None or rm is None or (checker.attached is None and self.payload_local is None):
            return False
        origin = part._capture
        R_pair, p_pair = rm.site_pose(np.stack([origin.q, frame.q]))
        travel = float(np.linalg.norm(p_pair[1] - p_pair[0]))
        if travel < .004:
            return False
        clouds = []
        held = self.payload_points()
        if held is not None and len(held):
            clouds.append(held)
        fingers = rm.points_world(frame.q, groups=(2,))[0]
        if len(fingers):
            clouds.append(fingers)
        if not clouds:
            return False
        dists = cKDTree(np.vstack(clouds)).query(part.points)[0]
        if float(np.quantile(dists, .50)) > .028 or float(np.max(dists)) > .055:
            return False
        local_now = (part.points - p_pair[1]) @ R_pair[1]
        delta = part._poses[origin.step] @ np.linalg.inv(part.measured_transform)
        local_old = (part.points @ delta[:3, :3].T + delta[:3, 3] - p_pair[0]) @ R_pair[0]
        residual = float(np.quantile(np.linalg.norm(local_old - local_now, axis=1), .90))
        if residual > min(.010, .55 * travel):
            return False
        self.grasp_map.remember_patch(self, origin, frame, R_pair, p_pair, local_old, local_now)
        self.retain_grip_points(local_now)
        self.h.log("dyna_attached_flight_patch", anchor=part.anchor_id, samples=len(local_now),
                   relative_motion_p90_m=residual)
        return True

    def update(self, head, fallback=None, *, discover, force_reacquire=False):
        from reham.geometry import rot_err
        if self.last_head is not None and head.step < self.last_head.step:
            return
        self.observe_grasp_pose(head, fallback)
        protected_refs = self.reference if self.active_anchor_ids is None else self.active_anchor_ids
        for ident, track in list(self.tracks.items()):
            if ident in self.grasped:
                continue
            if getattr(self.h, "held", None) is not None and (ident == self.hand_driven_id or ident in self.carried_ids):
                self.grasped.add(ident)
                self._forget_lost(ident)
                continue
            if track.state == "UNTRACKED":
                # A declared destination or active anchor has a verified RGB-D template
                # even if it has not yet entered the missing moving-obstacle guard.
                obstacle = ident in self.lost
                named_goal = ident in protected_refs or (ident in self.reference and not track.ever_moved)
                age_u = exposure(head, self.dt_s) - track.current_time
                cadence = .4 if age_u <= 3.0 else 1.2
                t = exposure(head, self.dt_s)
                if (force_reacquire or t >= self._probe_due.get(ident, 0.) - 1.e-8) and (obstacle or named_goal):
                    self._probe_due[ident] = t + cadence
                    track = self.tracker.reacquire(ident, head, fallback=fallback)
                    if track.state != "UNTRACKED":
                        self._forget_lost(ident)
                        self.h.log("dyna_obstacle_reacquired" if obstacle else "dyna_anchor_reacquired",
                                   anchor=ident, step_seen=head.step)
                continue
            if track.current_time >= exposure(head, self.dt_s) - 1e-8:
                continue
            pred = track.transform_at(exposure(head, self.dt_s))
            # Compare a material point at the object, including the pivot of a rotation.
            ref_center = np.linalg.solve(track.measured_transform, np.r_[track.center, 1.])
            was_fixed = not track.ever_moved
            before = track.measured_transform.copy()
            track = self.tracker.update(ident, head, fallback=fallback)
            if track.state != "UNTRACKED" and ident in self.passive_supports:
                old_T, material = self.passive_supports[ident]
                if (np.linalg.norm(((track.measured_transform-old_T) @ material)[:3]) > .008
                        or np.linalg.norm(rot_err(track.measured_transform[:3, :3], old_T[:3, :3])) > np.deg2rad(5)):
                    self.passive_supports.pop(ident)
            if (was_fixed and track.ever_moved and self.frame is not None and self.frame.anchor_id == ident
                    and track.state != "UNTRACKED" and self.h.held is not None
                    and getattr(self.motion, "_moving_frame_segment", None) is not None):
                # A previously fixed support can tip slightly under an arriving load.
                # Retain native force-controlled settling only with observed load/support contact.
                payload = self.payload_points()
                if payload is not None and len(track.points):
                    near = cKDTree(track.points).query(payload)[0]
                    close_below = (near < .006) & (payload[:, 2] < np.quantile(payload[:, 2], .3))
                    if (close_below.sum() >= 3 and np.linalg.norm(((track.measured_transform-before) @ ref_center)[:3]) <= .008
                            and np.linalg.norm(rot_err(track.measured_transform[:3,:3], before[:3,:3])) <= np.deg2rad(5)):
                        self.passive_supports[ident] = before, ref_center
                        self.h.log("dyna_support_contact", anchor=ident, close_samples=int(close_below.sum()))
            if track.state == "UNTRACKED" and track.ever_moved and ident != self.hand_driven_id:
                self.lost[ident] = track
                self._reach_state(ident, track)
            if self.frame is not None and ident == self.frame.anchor_id:
                self.frame = track
                if track.state == "UNTRACKED":
                    self.h.log("dyna_tracking_lost", anchor=ident, reason=track.reason)
                    continue
                error = np.linalg.norm(((pred - track.measured_transform) @ ref_center)[:3])
                angle = np.linalg.norm(rot_err(pred[:3, :3], track.measured_transform[:3, :3]))
                if error > .020 or angle > np.deg2rad(8):
                    self.last_jump = dict(ident=ident, position_m=float(error), rotation_rad=float(angle),
                                          step=head.step)
                    self.last_jump_by_id[ident] = self.last_jump
                    self.h.log("dyna_anchor_jump", **self.last_jump)
        if discover and self.last_head is not None and self.last_head.step < head.step:
            poses = self.grasp_pose.discovery_pair(self.last_head, head) if (
                self.grip_material is not None and not self.opening_active and self.secured_grip
                and self.grasp_pose.material is self.grip_material) else None
            options = {"grasp_poses": poses} if poses is not None else {}
            for body in self.tracker.discover(self.last_head, head, table_z=self.h.table_z, **options):
                if (self.new_carried_patch(body, head, fallback) or self._capture_lift_surface(body, head)
                        or self._is_attached_hand_surface(body, head)):
                    self._remove_track(body.anchor_id)
                    continue
                self.h.log("dyna_discovery", anchor=body.anchor_id, step_seen=head.step, n=len(body.points),
                           lo=body.points.min(0), hi=body.points.max(0), v=body.linear_velocity)
        self.last_head = head
        t = exposure(head, self.dt_s)
        if self._last_observation_time is not None:
            self._max_observation_gap_s = max(self._max_observation_gap_s, t-self._last_observation_time)
        self._last_observation_time = t
        self._update_activity()
        self.last_payload_views = ()
        if fallback is not None and not callable(fallback):
            self.last_wrist = fallback
        if self.secured_grip and self.payload_local is not None and fallback is not None:
            wrist = fallback() if callable(fallback) else fallback
            if wrist is not None and wrist.step == head.step:
                self.last_wrist = wrist
                self.last_payload_views = (head, wrist)
        self.associate_materials()
        self.prune_payload_tracks()
        self.material_patches = {}
        if self.lost:
            from .patch import reobserve_material
            for ident, patch in list(self.lost.items()):
                live = self.tracks.get(ident)
                if live is patch and live.state != "UNTRACKED":
                    self._forget_lost(ident)
                    continue
                state = self._observe_lost(ident, patch)
                if state.empty:
                    self._forget_lost(ident)
                    self.h.log("dyna_lost_retired", anchor=ident, reason="entire_reachable_region_seen_free")
                    continue
                if ident in protected_refs or patch is self.frame or getattr(patch, "independent_release", False):
                    continue
                found = reobserve_material(patch, self.entities, head, fallback)
                if found is not None:
                    measured, detail = found
                    support = self.tracks[detail["support"]]
                    if len(support.points) and np.all(cKDTree(support.points).query(measured.points)[0] <= .003):
                        # Independent motion history + current material appearance
                        # and coverage of every retained collision sample.
                        self.aliases[ident] = self.aliases.get(support.anchor_id, support.anchor_id)
                        self._forget_lost(ident)
                        self.h.log("dyna_lost_retired", anchor=ident, reason="verified_same_material", **detail)
                    else:
                        self.material_patches[ident] = measured
                    self.h.log("dyna_material_observation", anchor=ident, observation_step=head.step, **detail)

    def associate_materials(self):
        """Identify independently named pixels on the same measured moving surface."""
        protected_refs = self.reference if self.active_anchor_ids is None else self.active_anchor_ids
        roots = []
        if self.frame is not None and self.frame.state != "UNTRACKED" and len(self.frame.points):
            roots.append(self.frame)
        for ident, cand in self.tracks.items():
            if (ident in protected_refs and cand is not self.frame
                    and cand.state != "UNTRACKED" and len(cand.points)):
                roots.append(cand)
        for a in roots:
            key = self.aliases.get(a.anchor_id, a.anchor_id)
            tree = None
            for ident, b in self.tracks.items():
                if (getattr(a, "independent_release", False) or getattr(b, "independent_release", False)
                        or b is a or b.state == "UNTRACKED" or not len(b.points)
                        or self.aliases.get(ident, ident) == key or abs(b.current_time-a.current_time) > 1.e-7):
                    continue
                # Supports beneath a block and container walls remain separate. Require
                # agreement of both visible masks or both directions of surface coverage.
                if np.max(np.abs(b.center-a.center)) > .075:
                    continue
                same = False
                if b._frame.name == a._frame.name and b.mask.shape == a.mask.shape:
                    iou = np.count_nonzero(a.mask & b.mask) / max(1, np.count_nonzero(a.mask | b.mask))
                    same = iou > .70
                if not same:
                    if tree is None:
                        tree = cKDTree(a.points)
                    close = tree.query(b.points, distance_upper_bound=.008)[0]
                    if np.mean(np.isfinite(close)) >= .80:
                        reverse = cKDTree(b.points).query(a.points, distance_upper_bound=.008)[0]
                        same = np.mean(np.isfinite(reverse)) >= .70
                if same:
                    old = self.aliases.get(ident, ident)
                    for member in list(self.aliases):
                        if self.aliases[member] == old:
                            self.aliases[member] = key
                    self.aliases[ident] = key
                    self.h.log("dyna_same_material", anchor=ident, target=a.anchor_id)

    def prepare_request(self, protocol, motion, head, wrist):
        # Describe persistent anchors at the time of this image. Each already resolved
        # offset/quaternion is frozen in that same coordinate frame for this request.
        if self.tracker is not None:
            if self.grip_material is None and getattr(self.h, "held", None) is None and not self.opening_active:
                self.grasp_map.remember_background(head, wrist)
            self.last_wrist = wrist
            self.update(head, lambda: wrist, discover=False)
            self.attach_after_measured_lift(motion, head, wrist)
            self.request_tracks = {}
            for ident in self.reference:
                a = self.tracks.get(ident)
                if a is not None and a.state != "UNTRACKED" and ident not in self.grasped and len(a.live_points):
                    self.request_tracks[ident] = a, a.measured_transform.copy(), a.live_points.copy()
            for ident, item in list(protocol.active_anchors.items()):
                a = self.tracks.get(ident)
                if a is None or a.state == "UNTRACKED" or ident in self.grasped:
                    protocol.active_anchors.pop(ident, None)
                    continue
                pending = item.get("needs_reverify", False)
                if pending and a.current_time + 1.e-8 < item["interaction_step"] * self.dt_s:
                    continue
                old_T, old_p = self.reference[ident]
                T = a.measured_transform.copy()
                point = (T @ np.linalg.solve(old_T, np.r_[old_p, 1.]))[:3]
                self.reference[ident] = T, point
                item.update(xyz_m=point.tolist(), frame_id=head.step, t_phys_s=a.current_time)
                item.pop("needs_reverify", None)
            self.active_anchor_ids = set(protocol.active_anchors)
        else:
            motion.observe(head, wrist)

    def bind_and_update(self, chain, answer, protocol):
        from reham.world.tracker import UNTRACKED
        self.relocated.clear()
        fresh = set()
        for item in (self.measure_result or {}).get("results", ()):
            ident = item["id"]
            if ident not in protocol.active_anchors:
                continue
            previous = self.tracks.get(ident)
            entry = protocol.active_anchors[ident]
            point = np.asarray(entry["xyz_m"], float)
            snapshot = self.request_tracks.get(ident)
            # The DSL may remeasure a different point on the currently gripped
            # surface. Interpret that point in the request image coordinates.
            if (snapshot is not None and snapshot[0] is previous and previous.state != UNTRACKED
                    and cKDTree(snapshot[2]).query(point)[0] <= .004):
                self.reference[ident] = snapshot[1], point
                self.h.log("dyna_anchor_refresh", anchor=ident, frame_id=chain.first[0].step)
                continue
            name = entry.get("query") or None
            original = chain.initial(entry["view"])
            stashed_old = None
            if previous is not None and hasattr(self.tracker, "rename_track"):
                stashed_old = f"__prior_{ident}_{original.step}"
                self.tracker.rename_track(ident, stashed_old)
            self.signals.pop(ident, None)
            a = self.tracker.bind(ident, entry["pixel"], [original], object_name=name, table_z=self.h.table_z)
            self.h.log("dyna_bind", anchor=ident, state=a.state, reason=a.reason, moved=a.ever_moved,
                       dT=a.measured_transform, velocity=a.linear_velocity, omega=a.angular_velocity)
            if a.state == UNTRACKED:
                item.update(status="unavailable", reason=a.reason or "anchor_tracking_lost")
                del protocol.active_anchors[ident]
                if stashed_old is not None:
                    self.tracker.remove_track(ident)
                    self.tracker.rename_track(stashed_old, ident)
                elif previous is not None:
                    self.tracks[ident] = previous
                continue
            if getattr(a, "capture_mask", None) is not None:
                from .grip import companion_returns
                a.companion_samples = companion_returns(original, a.capture_mask, chain.first, self.dt_s)
            fresh.add(ident)
            if previous is not None and (previous is self.frame or previous.ever_moved):
                # Keep the physical material under a distinct name. The DSL may
                # reuse an id while the fingers still need the old contact frame.
                old = stashed_old or f"__prior_{ident}_{original.step}"
                previous.anchor_id = old
                self.tracks[old] = previous
                if ident in self.lost:
                    self.lost[old] = self.lost.pop(ident)
                    if ident in self.lost_states:
                        self.lost_states[old] = self.lost_states.pop(ident)
                if ident in self.passive_supports:
                    self.passive_supports[old] = self.passive_supports.pop(ident)
                if ident in self.grasped:
                    self.grasped.add(old)
                if self.hand_driven_id == ident:
                    self.hand_driven_id = old
                if self.near_clock_anchor == ident:
                    self.near_clock_anchor = old
                for key, value in list(self.aliases.items()):
                    if value == ident:
                        self.aliases[key] = old
                if self.frame is previous:
                    for key in ("handoff", "standoff"):
                        saved = getattr(self, key)
                        if saved and saved[0] == ident:
                            setattr(self, key, replace(Handoff.from_record(saved), anchor_id=old))
                    self.motion._clock_hold = None
                    latch = getattr(self.motion, "_dyna_release", None)
                    if latch and latch["id"] == ident:
                        latch["id"] = old
                carrier = getattr(getattr(self, "motion", None), "_carrier_binding", None)
                if carrier:
                    self.motion._carrier_binding = tuple(old if member == ident else member for member in carrier)
            else:
                if stashed_old is not None:
                    self._remove_track(stashed_old)
                self._forget_lost(ident)
            self.grasped.discard(ident)
            self.passive_supports.pop(ident, None)
            self.reference[ident] = np.eye(4), point
            self.aliases.pop(ident, None)
            for other_id, other in self.tracks.items():
                if (ident == other_id or other.state == UNTRACKED or other.mask is None
                        or other._frame.step != original.step or other._frame.name != original.name
                        or other.mask.shape != a.mask.shape):
                    continue
                overlap = np.count_nonzero(a.mask & other.mask) / max(1, np.count_nonzero(a.mask | other.mask))
                if overlap >= .75:
                    self.aliases[ident] = self.aliases.get(other_id, other_id)
                    break
        # Existing anchors traverse the request gap with native initial 3-frame motion seeding,
        # bounded sparse bridge sampling, and an exact 7-frame (>=1.2 s) native tail so
        # move-then-stop twists flush to zero while co-moving carriers accumulate pose history.
        self.active_anchor_ids = set(protocol.active_anchors)
        pairs = list(zip(*(chain.sensor_frames(view) for view in self.camera_pair)))
        if len(pairs) > 16:
            head_seq, mid_seq, tail_seq = pairs[:3], pairs[3:-7], pairs[-7:]
            span_steps = max(1, mid_seq[-1][0].step - mid_seq[0][0].step)
            n_mid = min(len(mid_seq), max(6, min(10, int(np.ceil(span_steps * self.dt_s / 1.6)) + 1)))
            idx = np.unique(np.linspace(0, len(mid_seq) - 1, n_mid, dtype=int))
            pairs = head_seq + [mid_seq[i] for i in idx] + tail_seq
        allow_discover = True
        directional_replay = {c["anchor_id"] for s in answer["segments"] for i, c in enumerate(s["candidates"])
                              if c.get("anchor_id") in fresh and (s["id"], i) in self.directional_candidates}
        for pair_idx, (hfr, wfr) in enumerate(pairs):
            is_final = pair_idx == len(pairs) - 1
            if self.last_head is None or self.last_head.step < hfr.step:
                self.last_wrist = wfr
                run_discover = allow_discover and (pair_idx <= 2 or pair_idx >= len(pairs) - 2)
                self.update(hfr, lambda w=wfr: w, discover=run_discover, force_reacquire=is_final)
            else:
                # A near-field request has already used these images to control
                # the robot. Only anchors first named in its reply need replay.
                for ident in fresh:
                    a = self.tracks[ident]
                    if a.state == UNTRACKED and is_final:
                        self.tracker.reacquire(ident, hfr, fallback=lambda w=wfr: w)
                    elif a.state != UNTRACKED and a.current_time < exposure(hfr, self.dt_s) - 1e-8:
                        self.tracker.update(ident, hfr, fallback=lambda w=wfr: w)
            # A later noisy frame need not reproduce a previously measured arc.
            # Other live tracks can be ahead of this request's retrospective replay.
            for ident in directional_replay:
                self.tracker.rotation_evidence(ident, own_history_only=True)
        self._update_activity()
        if pairs:
            self.last_wrist = pairs[-1][1]
        for item in (self.measure_result or {}).get("results", ()):
            a = self.tracks.get(item["id"])
            if a is not None:
                self.departures.pop(a.anchor_id, None)
                if a.state == UNTRACKED and a.ever_moved and getattr(a, "_frame", None) is not None:
                    from .window import departure_evidence
                    evidence = departure_evidence(a, chain.sensor_frames(self.camera_pair[0]),
                                                  (self.h.scene.lo, self.h.scene.hi))
                    if evidence:
                        self.departures[a.anchor_id] = evidence
                        self.h.log("dyna_visible_exit", anchor=a.anchor_id, evidence=evidence)
                self.h.log("dyna_request_track", anchor=a.anchor_id, state=a.state, reason=a.reason,
                           moved=a.ever_moved, dT=a.measured_transform,
                           velocity=a.linear_velocity, omega=a.angular_velocity)
                if a.state == UNTRACKED:
                    item.update(status="unavailable", reason=a.reason or "anchor_tracking_lost")
                    protocol.active_anchors.pop(a.anchor_id, None)
                    if a.ever_moved and len(getattr(a, "points", ())) and a.anchor_id != self.hand_driven_id:
                        self.lost[a.anchor_id] = a
                        self._reach_state(a.anchor_id, a)
        self.active_anchor_ids = set(protocol.active_anchors)
        self.relocated = {ident: a.measured_transform.copy() for ident, a in self.tracks.items()
                          if a.state != UNTRACKED}
        if self.measure_result:
            items = self.measure_result["results"]
            n = sum(x["status"] == "ok" for x in items)
            self.measure_result["status"] = "ok" if n == len(items) else "partial" if n else "unavailable"

    def target_pose(self, t):
        """Material-frame pose of the requested waypoint at simulation time t."""
        a, (ref, xyz, orientation) = self.frame, self.binding
        T = material_transform(self, a, ref, t)
        return T[:3, :3] @ orientation, T[:3, :3] @ xyz + T[:3, 3]

    def standoff_world(self):
        if self.standoff is None or self.frame is None or self.frame.state == "UNTRACKED":
            return None
        record = Handoff.from_record(self.standoff)
        if (self.frame.anchor_id != record.anchor_id
                or not record.domain_valid(getattr(self, "motion", None), self, self.h, self.now)):
            return None
        R, p = record.R, record.standoff_p
        delta = self.frame.transform_at(self.now) @ np.linalg.inv(record.anchor_transform)
        return delta[:3, :3] @ R, delta[:3, :3] @ p + delta[:3, 3]

    def recheck_handoff(self, motion, segment, following):
        from .intercept import handoff_error
        latch = Handoff.from_record(self.handoff)
        if latch is None or self.frame is None or self.frame.anchor_id != latch.anchor_id:
            return None
        if self.tracker is not None:
            self.sync(force=True)
        ident, step, old = latch.anchor_id, latch.step, latch.anchor_transform
        R, p = latch.R, latch.standoff_p
        if (self.frame is None or self.frame.anchor_id != ident or self.frame.state == "UNTRACKED"
                or (self.tracker is not None and self.frame.current_time < self.now - 1.e-8)):
            return dict(ok=False, reason=self.missing_anchor_reason(ident), actions=0, require_reobserve=True)
        if old is None:
            return dict(ok=False, reason="handoff_reobserve", actions=0, require_reobserve=True,
                        anchor=ident, handoff_ok=False, interrupted_transit=True)
        if not latch.domain_valid(getattr(self, "motion", None), self, self.h, self.now):
            self.interrupt_handoff(ident)
            return dict(ok=False, reason="handoff_reobserve", actions=0, require_reobserve=True,
                        anchor=ident, handoff_ok=False, stale_certificate=True)
        delta = self.frame.transform_at(self.now) @ np.linalg.inv(old)
        gate = handoff_error(self.h.rb, delta[:3, :3] @ R, delta[:3, :3] @ p + delta[:3, 3])
        self.h.log("dyna_precontact_recheck", anchor=ident, elapsed_steps=self.h.rb.steps-step, **gate)
        if gate["handoff_ok"]:
            return None
        previous_binding, previous_following = self.binding, self.following
        # An explicit contact may use a different offset on the same material.
        # Recover the previous transit, then resolve the requested contact.
        self.binding = old, latch.nominal_p, R
        self.following = [segment, *following]
        start = self.h.rb.steps
        try:
            R_goal, p_goal = self.target_pose(self.now)
            ok, why, detail = motion._transit([(0, R_goal, p_goal)], segment["object"], next_segment=segment)
        finally:
            self.binding, self.following = previous_binding, previous_following
        if not ok:
            if self.h.rb.steps > start:
                self.interrupt_handoff(ident)
            return dict(detail, ok=False, reason=why, actions=self.h.rb.steps-start)
        entry = detail.get("next_entry")
        if entry and entry["status"] not in ("executable", "pending_contact"):
            return dict(detail, ok=False, reason="handoff_infeasible", actions=self.h.rb.steps-start,
                        require_reobserve=True)
        if not detail.get("handoff_ok") or not self.remember_handoff(detail):
            return dict(detail, ok=False, reason="handoff_reobserve", actions=self.h.rb.steps-start,
                        require_reobserve=True)
        return None

    def orientation_lost(self):
        """Report a rotating, yaw-unobservable material binding before issuing a command."""
        if self.current_directional and self.frame is not None and self.frame.state == "R3_POSITION":
            return self.tracker.rotation_evidence(self.frame.anchor_id) is not None
        return False

    def _prepare_candidate(self, motion, candidate, ident, directional):
        """Select the candidate's own material, or the measured world frame."""
        if ident is not None:
            anchor = self.tracks[ident]
            ref, point = self.reference[ident]
            quat = candidate["quaternion_wxyz"]
            orientation = self.h.rb.eef_pose()[0] if quat is None else motion.bridge.site_rotation(quat)
            self.frame, self.binding = anchor, (ref, point + candidate["offset_xyz_m"], orientation)
            self.current_directional = directional
            self.associate_materials()
            return self._resolved_contact_pose(motion, candidate)
        if candidate["profile"] == "transit" or candidate["skill"] == "move_to_pose":
            self.frame = self.binding = self.handoff = self.standoff = None
            self.current_directional = False
            for attr in ("_dyna_release", "_carrier_binding", "_support_motion", "_standoff_on_support", "_clock_hold"):
                if hasattr(motion, attr):
                    setattr(motion, attr, None)
        elif self.frame is not None:
            self.current_directional |= directional
        return candidate

    def _resolved_contact_pose(self, motion, candidate):
        rotation, position = self.target_pose(self.now)
        resolved = dict(candidate, xyz_m=position.tolist())
        if candidate["quaternion_wxyz"] is not None and not np.array_equal(rotation, self.binding[2]):
            resolved["quaternion_wxyz"] = mat_to_quat_wxyz(rotation @ motion.bridge.hand_to_site.T).tolist()
        return resolved

    def _prepare_grip(self):
        # Motion first caused by closing the fingers is not a carrier velocity.
        self.hand_driven_id = self.frame.anchor_id
        self.close_step = self.h.rb.steps
        self.secured_grip = self.grip_capture_end = self.optical_payload = None
        self.source_grip = {ident: a.points.copy() for ident, a in self.tracks.items()
                            if a is self.frame and not requires_prediction(a) and a.state != "UNTRACKED"
                            and exposure(a._frame, self.dt_s) >= self.close_step*self.dt_s - .2 - 1.e-8 and len(a.points)}
        from .grip import GraspMaterial
        self.grip_material = GraspMaterial([self.tracks[ident] for ident in self.source_grip])
        self.grip_partial = set()

    def _contact_refusal(self, motion, segment, following):
        candidate = segment["candidates"][0]
        latch = getattr(motion, "_dyna_release", None)
        locally_held = (self.frame is not None and self.frame.anchor_id == self.hand_driven_id
                        and latch is not None and latch["id"] == self.hand_driven_id
                        and latch["grip"] == "close" and motion.gap_floor is not None
                        and motion.holds_object() and candidate["skill"] == "move_relative"
                        and candidate["xyz_m"][2] > 0)
        if locally_held and self.source_grip and not self.secured_grip and self.grip_template is not None:
            self.confirm_static_grip()
        if (self.frame is not None and self.frame.state == "UNTRACKED" and not locally_held
                and (not hasattr(motion, "contact_carrier") or motion.contact_carrier() is None)):
            return dict(ok=False, reason="anchor_tracking_lost", require_reobserve=True, actions=0)
        return self.recheck_handoff(motion, segment, following)

    def _check_contact_alternative(self, motion, selected, following):
        a = self.frame
        index = selected["_candidate_indices"][0]
        required = selected.get("_pending_contact", {}).get(index)
        if required is not None and (a is None or a.anchor_id != required or self.tracks.get(required) is not a
                                     or self.handoff is None or self.handoff[0] != required):
            return dict(ok=False, reason="handoff_reobserve", require_reobserve=True)
        if required is None and (a is None or not requires_prediction(a)
                or a.anchor_id == self.hand_driven_id or a.anchor_id in self.passive_supports):
            return None
        for _ in range(3):
            window_start = self.h.rb.steps
            prior = getattr(self, "awaiting_handoff", False)
            observing = self.clock_observing
            try:
                if required is not None:
                    # Proximity does not grant contact while a branch still
                    # awaits certification. Hold the measured staging pose.
                    self.awaiting_handoff = True
                refusal = self.scheduler.check_contact_alternative(selected, following)
            finally:
                self.awaiting_handoff = prior
                self.clock_observing = observing
            ready_step = self.h.rb.steps
            if refusal:
                return refusal
            if required is not None and (self.frame is not a or self.handoff is None
                                         or self.handoff[0] != required):
                return dict(ok=False, reason="handoff_reobserve", require_reobserve=True)
            if ready_step == window_start or self.handoff is None:
                return None
            # Computing the new branch may advance physics beyond the 6D gate.
            # A corrective flight changes q and must be followed by a new window.
            evidence = self.scheduler._contact_evidence(measured_gate=True)
            refusal = self.recheck_handoff(motion, selected, following)
            if refusal:
                return refusal
            if (self.h.rb.steps == ready_step and self.scheduler.confirm_contact_evidence(evidence)
                    and self.h.rb.steps == ready_step):
                return None
        return dict(ok=False, reason="certificate_deadline", require_reobserve=True, actions=0)

    def execute(self, motion, segment, anchors, measurements, following):
        from .contact_brake import finish_contact_motion
        self.sync(force=True)
        self.following = following if segment.get("checkpoint", "none") == "none" else []
        candidates = segment["candidates"]
        allowed = segment.get("_eligible_indices", range(len(candidates)))
        start = self.h.rb.steps
        physical_entry = retry_entry(motion)
        unavailable = []
        result = None
        saved_stop = getattr(motion, "_obstacle_stop", None)
        first_stop = None
        index = 0
        while index < len(candidates):
            first = index
            candidate = candidates[first]
            ident = candidate.get("anchor_id")
            index += 1
            if first not in allowed:
                continue
            # Native TRACE considers adjacent world transit endpoints together.
            # Material transits each require their own space-time certificate.
            if candidate["profile"] == "transit" and ident is None:
                while (index < len(candidates) and index in allowed and candidates[index]["profile"] == "transit"
                       and candidates[index].get("anchor_id") is None):
                    index += 1
            indices = list(range(first, index))
            if self.opened_unconfirmed and candidate.get("gripper") == "close":
                unavailable.append(dict(candidate=first, reason="release_unobservable_reobserve"))
                continue
            if ident is not None:
                entry = anchors.get(ident, {})
                if entry.get("needs_reverify"):
                    self.sync(force=True)
                    track = self.tracks.get(ident)
                    if (track is None or track.state == "UNTRACKED" or ident not in self.reference
                            or track.current_time + 1.e-8 < entry["interaction_step"] * self.dt_s):
                        unavailable.append(dict(candidate=first, anchor_id=ident, reason="anchor_tracking_lost"))
                        continue
                    ref, old = self.reference[ident]
                    measured = track.measured_transform
                    point = (measured @ np.linalg.solve(ref, np.r_[old, 1.]))[:3]
                    # Retain the material orientation reference so the DSL's offset and attitude
                    # undergo the same rotation as its measured attachment.
                    entry.update(xyz_m=point.tolist(), frame_id=round(track.current_time / self.dt_s))
                    entry.pop("needs_reverify", None)
                    self.relocated[ident] = measured.copy()
                a = self.tracks.get(ident)
                if (ident not in anchors or a is None or a.state == "UNTRACKED" or ident in self.grasped
                        or ident not in self.reference or entry.get("stale") or entry.get("invalid_reason")):
                    failed = next((row for row in measurements if row.get("id") == ident
                                   and row.get("status") != "ok"), {})
                    reason = (failed.get("reason") or entry.get("invalid_reason") or
                              (self.missing_anchor_reason(ident) if a is not None and a.state == "UNTRACKED"
                               else getattr(a, "reason", None) or "anchor_tracking_lost"))
                    unavailable.append(dict(candidate=first, anchor_id=ident, reason=reason))
                    continue
            directional = (segment.get("id"), first) in self.directional_candidates
            inherited = ident is None and candidate["profile"] == "contact" and candidate["skill"] != "move_to_pose"
            frame = self.tracks[ident] if ident is not None else self.frame if inherited else None
            if (frame is not None and frame.state == "R3_POSITION"
                    and (directional or (inherited and self.current_directional))):
                evidence = self.tracker.rotation_evidence(frame.anchor_id)
                if evidence:
                    unavailable.append(dict(candidate=first, anchor_id=frame.anchor_id,
                                            reason="yaw_unobservable_reobserve", evidence=evidence))
                    continue
            # A zero-step rejection may try the next alternative from the same
            # entry pose. Its chosen binding and gripper intent must not leak.
            sample = self._candidate_latches(motion)
            resolved = self._prepare_candidate(motion, candidate, ident, directional)
            refusal = None
            if candidate["profile"] == "transit" and ident is not None:
                signal = self.signals.get(ident)
                if signal is not None and signal.confirmation_due_s is not None:
                    self.h.rb.step_candidate_index = first
                    refusal = self.scheduler.observe_plateau(frame, signal)
                    if refusal is None:
                        resolved = self._resolved_contact_pose(motion, candidate)
            active = dict(segment, candidates=[resolved, *candidates[first+1:index]], _candidate_indices=indices)
            if candidate["profile"] == "contact":
                needs_pose = candidate["skill"] not in ("set_gripper", "wait")
                can_recheck_handoff = (
                    needs_pose
                    and isinstance(self.handoff, (Handoff, tuple))
                    and self.frame is not None
                    and self.handoff[0] == self.frame.anchor_id
                    and self.handoff[2] is not None
                    and self.frame.state != "UNTRACKED"
                )
                envelope_ok = True
                if needs_pose and motion.candidate_pose(resolved, *self.h.rb.eef_pose()) is None:
                    envelope_ok = False
                    if can_recheck_handoff:
                        prior = Handoff.from_record(self.handoff)
                        old_h, R_h0, p_h0 = prior.anchor_transform, prior.R, prior.standoff_p
                        delta_h = self.frame.transform_at(self.now) @ np.linalg.inv(old_h)
                        R_h = delta_h[:3, :3] @ R_h0
                        p_h = delta_h[:3, :3] @ p_h0 + delta_h[:3, 3]
                        envelope_ok = motion.candidate_pose(resolved, R_h, p_h) is not None
                        if not envelope_ok:
                            p_nom = delta_h[:3, :3] @ prior.nominal_p + delta_h[:3, 3]
                            envelope_ok = motion.candidate_pose(resolved, R_h, p_nom) is not None
                if not envelope_ok:
                    refusal = dict(ok=False, reason="target_exceeds_profile_envelope", actions=0)
                else:
                    # Simulation previews consume the request-frame DSL. The native
                    # contact consumes the resolved world pose exactly once.
                    selected = dict(segment, candidates=[candidate], _candidate_indices=indices)
                    deferred = segment.get("_pending_contact", {}).get(first)
                    prior = self.handoff
                    self.h.rb.step_candidate_index = first
                    if deferred is not None and (self.frame is None or self.frame.anchor_id != deferred
                            or prior is None or prior[0] != deferred):
                        refusal = dict(ok=False, reason="handoff_reobserve", require_reobserve=True)
                    else:
                        refusal = self._contact_refusal(motion, selected, following)
                    corrected = self.handoff is not None and self.handoff is not prior
                    if refusal is None and (first > 0 or deferred is not None or corrected):
                        if corrected and self.frame is not None and requires_prediction(self.frame):
                            selected["_pending_contact"] = {first: self.frame.anchor_id}
                        self.h.rb.step_candidate_index = first
                        refusal = self._check_contact_alternative(motion, selected, following)
                    if refusal is None and ident is not None and self.h.rb.steps != start:
                        if self.frame is not frame or frame.state == "UNTRACKED":
                            refusal = dict(ok=False, reason="anchor_tracking_lost", require_reobserve=True, actions=0)
                        else:
                            # The corrective standoff transit advanced the sensor clock.
                            resolved = self._resolved_contact_pose(motion, candidate)
                            active["candidates"][0] = resolved
                    if refusal is None and needs_pose and motion.candidate_pose(active["candidates"][0], *self.h.rb.eef_pose()) is None:
                        refusal = dict(ok=False, reason="target_exceeds_profile_envelope", actions=0)
                    relay = getattr(motion, "_standoff_relay", None)
                    if (refusal is None and first in selected.get("_pending_contact", {}) and relay is not None
                            and relay is self.handoff and relay.valid_for(motion)):
                        # Only the branch just certified may use the relay.
                        # Do not grant every pending candidate this allowance.
                        motion._standoff_relay = replace(relay, eligible=(first,))
            if refusal is None:
                if (candidate.get("gripper") == "close" and self.frame is not None
                        and not requires_prediction(self.frame)):
                    self._prepare_grip()
                motion_start = self.h.rb.steps
                if following and candidate["profile"] == "transit":
                    result = execute_segment(motion, active, next_segment=following[0])
                else:
                    result = execute_segment(motion, active)
                finish_contact_motion(motion, candidate, result, motion_start)
                if "candidate" in result:
                    result["candidate"] = indices[result["candidate"]]
            else:
                result = dict(refusal, candidate=first)
            result["actions"] = self.h.rb.steps - start
            if unavailable:
                result.update(unavailable_anchors=list(unavailable), eligible_candidate_indices=indices)
            if ident is not None:
                result["anchor_bindings"] = [dict(candidate=first, anchor_id=ident,
                                                 offset_xyz_m=candidate["offset_xyz_m"],
                                                 resolved_xyz_m=resolved["xyz_m"])]
            if getattr(self.h.rb, "latched_terminal", False):
                return dict(result, ok=False, reason="no_feasible_brake", latched_terminal=True)
            committed = result["ok"] or result["actions"] > 0
            if getattr(getattr(self.h.rb, "step_ledger", None), "pending", None) is not None:
                return dict(result, ok=False, reason="unreconciled_command", require_reobserve=True)
            if not committed:
                stop = getattr(motion, "_obstacle_stop", None)
                if stop is not None and first_stop is None:
                    first_stop = stop
                if hasattr(motion, "_obstacle_stop"):
                    # A rejected alternative never moved. Its backward direction
                    # cannot authorize a reversing command in the next candidate.
                    motion._obstacle_stop = saved_stop
                for obj, attrs in sample:
                    for name, value in attrs.items():
                        setattr(obj, name, value)
            if committed:
                from reham.world.spatial_validity import mark_interaction
                mark_interaction(motion, segment, result, anchors)
                return result
            if not retry_valid(motion, physical_entry, result["reason"], result):
                break
        if result is not None:
            if first_stop is not None:
                motion._obstacle_stop = first_stop
            return result
        reasons = {record["reason"] for record in unavailable}
        if "yaw_unobservable_reobserve" in reasons:
            reason = "yaw_unobservable_reobserve"
        elif reasons == {"release_unobservable_reobserve"}:
            reason = "release_unobservable_reobserve"
        elif reasons - {"release_unobservable_reobserve"} == {"target_passed_window"}:
            reason = "target_passed_window"
        else:
            reason = "anchor_tracking_lost"
        return dict(ok=False, reason=reason, require_reobserve=True, actions=0, unavailable_anchors=unavailable)

    def _candidate_latches(self, motion):
        # Keep the observations and physical clock live. Only candidate-specific
        # controller state is restored if no action was issued.
        runtime = {k: getattr(self, k) for k in (
            "frame", "binding", "current_directional", "handoff", "standoff", "hand_driven_id",
            "close_step", "secured_grip", "grip_capture_end", "optical_payload", "source_grip",
            "grip_material", "grip_partial", "opening_load")}
        runtime["aliases"] = self.aliases.copy()
        controller = {k: getattr(motion, k, None) for k in (
            "_dyna_release", "_carrier_binding", "_support_motion", "_standoff_on_support", "_clock_hold",
            "gripper_command", "close_pose", "grasp_name", "gap_floor",
            "_standoff_relay", "_last_handoff")}
        if hasattr(motion, "gaps"):
            controller["gaps"] = motion.gaps.copy()
        return ((self, runtime), (motion, controller))
