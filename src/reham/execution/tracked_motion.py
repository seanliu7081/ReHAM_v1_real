"""Connect observation, attachment and transit to a single material timeline."""
from .clock import planning_clock
from .contact import MovingFrameContactMixin
from .trace import unique_goals
from reham.perception.evidence import calibrated_pair, matches_capture


class MaterialMotion(MovingFrameContactMixin):
    def _attach(self, name, **observation):
        if self.release_machine.pending and self.h.checker.attached is None:
            # Do not launch a transit while its payload has no planning model.
            return False
        ok = super()._attach(name, **observation)
        if ok and self.h.checker.attached is not None:
            self._include_optical_payload(self.h.checker.attached)
            frames = observation.get("frames") or self.frames
            self._register_lift(frames)
            self.runtime.prune_payload_tracks()
        return ok

    def _register_lift(self, frames):
        world = self.runtime
        if self.h.checker.attached is None or world._map_material is world.grip_material:
            return
        sensors = {frame.name: frame for frame in frames}
        if all(name in sensors for name in world.camera_pair):
            world.register_attached_lift(self, *(sensors[name] for name in world.camera_pair))

    def _include_optical_payload(self, attached):
        from .grip import include_optical_payload
        added = include_optical_payload(attached, self.runtime.optical_payload)
        attached.guard_extra_site = self.runtime.observed_shell_local
        if added:
            self.h.log("attached_material", extra_surface_samples=added)

    def _detach(self):
        world = self.runtime
        if self.release_machine.state == "RELEASED":
            world.clear_grasp_material()
        if not self.release_machine.pending:
            world.grasp_map.reset()
            world._map_material = None
            world.grasp_pose.reset()
            world.registered_grasp = world._grasp_observation_key = None
            world.optical_payload = world.observed_shell_local = None
        return super()._detach()

    def observe(self, *frames):
        world = self.runtime
        sensors = {f.name: f for f in frames}
        head, wrist = (sensors[name] for name in world.camera_pair)
        if world.opening_active:
            # Opening can end between tracker samples. Fuse the actual rim
            # and released surfaces at this exposure, before the next command.
            if (not matches_capture(frames, self.rb.q(), self.rb.steps, world.dt_s)
                    or not calibrated_pair(world, head, wrist)
                    or (world.last_head is not None and world.last_head.step > head.step)):
                raise ValueError("opening map requires synchronized current observations")
            if world.last_head is None or world.last_head.step < head.step:
                world.update(head, wrist, discover=True)
        else:
            world.observe_grasp_pose(head, wrist)
        self._register_lift(frames)
        stationary = world.stationary_tracks(head.step)
        for frame in frames:
            frame.meta["dynamic_mask"] = world.tracker.dynamic_mask(frame, stationary=stationary)
            if self.h.checker.attached is None and self.release_machine.measured_load is not None:
                world.tag_payload(frame)
        result = super().observe(*frames)
        world.confirm_stationary_map(stationary, head.step)
        world._scrub_dynamic_from_static_map()
        return result

    def _native_transit(self, goals, name, **options):
        with planning_clock(self):
            return super()._transit(goals, name, **options)

    def _transit(self, goals, name, *, next_segment=None):
        return self.runtime.scheduler.transit(self._native_transit, unique_goals(goals), name,
                                              next_segment=next_segment)
