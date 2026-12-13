"""The policy factory used by every environment. Its inputs contain no task identifiers or scores."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from time import monotonic

from reham.execution.batch import ActionBatch
from reham.execution.clock import RequestFrames, UnsafeClockWait
from reham.execution.material import MaterialRuntime
from reham.perception.frames import FrameSet
from .budget import EpisodeBudget
from .calibration import session_geometry
from .finish import held_view, position_changes, relative_positions, release_view
from .llm import AstraError
from .policy import DEFAULT_POLICY, fingerprint, source_digest
from .protocol import AgentProtocol


def create_session(harness, calibration, driver):
    camera_pair = calibration.tracking_sensors()
    policy = harness.policy = getattr(harness, "policy", DEFAULT_POLICY)
    protocol = AgentProtocol(harness, calibration)
    motion = driver(harness, protocol)
    harness.rb.step_ledger.bind(harness.rb.step_gate)
    sensors = tuple(calibration.views.values())
    world = MaterialRuntime(harness, dt_s=calibration.dt_s, views=sensors, camera_pair=camera_pair)
    world.connect(motion)
    return ReHAMSession(harness, protocol, motion, world, policy)


class ReHAMSession:
    def __init__(self, h, protocol, motion, world, policy):
        self.h, self.protocol, self.motion, self.world, self.policy = h, protocol, motion, world, policy
        self.views = world.views
        self.budget = EpisodeBudget(h, world.dt_s)
        h.rb.step_gate.budget = self.budget
        h.rb.terminal_observation_steps = getattr(h, "terminal_observation_steps", 0)
        self._transport = h.astra.call
        if hasattr(h.rb, "clocked_model_call"):
            self._transport = h.rb.clocked_model_call(self._transport)
        h.model_call = self._call
        if getattr(h.rb, "episode_id", None) is None:
            h.rb.episode_id = Path(h.run_dir).name

    def _call(self, *args, **kwargs):
        if reason := self.budget.stop(request=True):
            raise AstraError("request would exceed the episode budget", code=reason)
        start = monotonic()
        step = self.h.rb.steps
        try:
            return self._transport(*args, **kwargs)
        finally:
            elapsed = monotonic() - start
            self.budget.expected_wait_s = max(elapsed, .75 * self.budget.expected_wait_s)
            self.h.timing["model"] = self.h.timing.get("model", 0.) + elapsed
            self.h.log("model_return", start_step=step, t_phys_s=self.world.now, wall_s=elapsed,
                       budget=self.budget.snapshot())

    def capture(self):
        return FrameSet.from_sensors(self.views, [self.h.capture(name) for name in self.views], dt_s=self.world.dt_s)

    def _manifest(self, frames):
        import inspect
        h = self.h
        geometry = session_geometry(self, frames)
        # The same snapshot freezes shared code and options. Driver source, camera
        # mounts and the effective episode limits have independent fingerprints.
        driver_dir = Path(inspect.getfile(type(self.motion))).resolve().parent
        h.policy_manifest = dict(self.policy.manifest(), calibration_sha256=fingerprint(geometry),
                                 adapter_sha256=getattr(h, "adapter_sha256", None),
                                 driver_sha256=source_digest(driver_dir), session=type(self).__name__)
        h.log("session", **h.policy_manifest, dt_s=self.world.dt_s, step_owner=getattr(h, "step_owner", "policy"),
              wait_rate=getattr(h.rb, "realtime_factor", 0.), budget=self.budget.snapshot(),
              client_call_cap=getattr(h.astra, "max_calls", None), evaluator_call_cap=getattr(h, "cap_calls", None),
              max_wall_s=h.max_wall_s, geometry=geometry)

    def observe(self, frames):
        h, world = self.h, self.world
        for camera, frame in frames.items():
            h.save_img(camera, frame.rgb)
        head, wrist = (frames[name] for name in world.camera_pair)
        world.prepare_request(self.protocol, self.motion, head, wrist)
        self.motion.observe(*frames.values())

    def decide(self, frames, context, captured):
        """Keep each measurement bound to the exposure sent to the model, including during long waits."""
        h, world = self.h, self.world
        rb = h.rb
        aliases = self.protocol.calibration.views
        if hasattr(rb, "request_frames"):
            window = rb.request_frames(*frames.values(), aliases=aliases)
        else:
            window = closing(RequestFrames(*frames.values(), aliases=aliases))
        context["budget"] = self.budget.snapshot()
        context["timing"].update(self.protocol.execution_timing(frames.step),
                                 calls_remaining=self.budget.calls_left)
        context["motion_evidence"] = world.diagnostics()["tracks"]
        before = relative_positions(world)
        self.request_release = release_view(world, frames)
        self.request_held = held_view(self, frames)
        self.return_frames = None
        self.return_release = None
        self.return_changes = ()
        world.request_open = True
        try:
            with window as chain:
                answer = self.protocol.request(frames, context)
                batch = ActionBatch.parse(answer, frames.step, self.protocol.directional_candidates)
                world.directional_candidates = batch.directional
                start = monotonic()
                measured = None
                if batch.measurements:
                    measured = self.protocol.measure(frames, list(batch.measurements), captured)
                world.measure_result = measured
                if batch.status not in ("blocked", "finish"):
                    world.bind_and_update(chain, answer, self.protocol)
                    if chain.latest is not chain.first:
                        self.motion.observe(*chain.latest)
                elif batch.status == "finish" and chain.latest is not chain.first:
                    # The model saw the request exposure. A moving host may have
                    # changed the scene before the reply became available.
                    latest = FrameSet.from_sensors(self.views, chain.latest, dt_s=world.dt_s)
                    self.observe(latest)
                    self.return_frames = latest
                    self.return_release = release_view(world, latest)
                    self.return_changes = tuple(position_changes(before, world))
                h.log("observation_window", start=frames.step, end=chain.latest[0].step,
                      exposure_s=frames.t_phys_s, at_return_s=world.now, intermediate_bytes=chain.stored_bytes)
        finally:
            world.request_open = world.clock_observing = False
            world.request_tracks.clear()
        if batch.status not in ("blocked", "finish"):
            duration = monotonic() - start
            world.catching_up = True
            try:
                ticks = rb.compensate(duration, "perception") if hasattr(rb, "compensate") else 0
                if ticks:
                    world.sync(force=True)
            finally:
                world.catching_up = world.clock_observing = False
            h.log("perception_return", wall_s=duration, extra_steps=ticks, t_phys_s=world.now)
        return answer, batch, measured

    def run(self, initial):
        from .loop import run_episode
        h = self.h
        frames = FrameSet.from_sensors(self.views, initial, dt_s=self.world.dt_s)
        self._manifest(frames)
        device = h.tm.svc_cfg["device"]
        if str(device).startswith("cuda"):
            from reham.execution.trace import warm_trace
            warm_trace(device, h.log, h.tm.svc_cfg, controller=h.cm)
        try:
            status = run_episode(self, frames)
        except UnsafeClockWait as exc:
            h.log("clock_safety_stop", phase=exc.phase, reason=exc.reason, detail=exc.detail)
            if getattr(h.rb, "latched_terminal", False):
                status = "no_feasible_brake"
            elif exc.reason in ("timeout", "step_budget"):
                status = exc.reason
            else:
                status = "unsafe_to_wait"
        h.log("policy_end", status=status, finished=h.finished, t_phys_s=self.world.now,
              detector_assets=getattr(getattr(h, "seg", None), "assets", None),
              gate_timing_ms=h.rb.step_ledger.gate_timing_ms(),
              budget=self.budget.snapshot(), perception=self.world.diagnostics())
        return status
