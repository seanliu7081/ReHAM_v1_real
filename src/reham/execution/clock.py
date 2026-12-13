"""Physical time accounting and bounded RGB-D history for model waits."""
from __future__ import annotations

import math
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from functools import wraps

import numpy as np

from reham.perception.frames import Frame, FrameSet, exposure
from reham.perception.evidence import center_sampled


class UnsafeClockWait(RuntimeError):
    """A model/perception wait could not advance safely in the contact frame."""

    def __init__(self, phase, reason, detail):
        super().__init__(f"{phase} wait: {reason}")
        self.phase, self.reason, self.detail = phase, reason, detail


class RequestFrames:
    """Full resolution endpoints and a rewindable, bounded-memory RGB-D stream per view.

    Preserve each intermediate frame's optical calibration, measured masks and
    sampling mode. A shared spool spills to disk after 12 MiB even for incompressible
    imagery. Retaining both cameras permits a wrist or head point chosen after inference.
    """

    def __init__(self, *frames, aliases=None):
        names = [fr.name for fr in frames]
        bundle = FrameSet(names, frames)
        self.first = self.latest = tuple(bundle.values())
        self._spool = tempfile.SpooledTemporaryFile(max_size=12 << 20)
        self._entries = {name: [] for name in names}
        self._views = {**{name: name for name in names}, **(aliases or {})}
        self._index = {name: i for i, name in enumerate(names)}

    def initial(self, view):
        return self.first[self._index[self._views[view]]]

    def append(self, fr):
        # All arrays originate from our own numeric Frame. Store the arrays directly on
        # a local temporary stream (no pickle), avoiding compression cost during inference.
        offset = self._spool.seek(0, 2)
        rgb = np.ascontiguousarray(fr.rgb, dtype=np.uint8)
        depth = np.ascontiguousarray(fr.depth, dtype=np.float32)
        mask = np.packbits(fr.robot_mask)
        edge = fr.meta.get("edge_mask")
        meta = {k: fr.meta[k] for k in ("downsample_2x", "native_shape") if k in fr.meta}
        meta["metric_center"] = center_sampled(fr)
        for array in (rgb, depth, mask):
            self._spool.write(memoryview(array))
        if edge is not None:
            self._spool.write(memoryview(np.packbits(edge)))
        self._entries[fr.name].append((fr.step, offset, depth.shape, fr.K.copy(), fr.T_wc.copy(), fr.q.copy(),
                                       exposure(fr), fr.dt_s, fr.require_center_depth, meta, edge is not None))

    @property
    def stored_bytes(self):
        return self._spool.seek(0, 2)

    def frames(self, view):
        """Replay a model view using the very same mapping as initial()."""
        return self.sensor_frames(self._views[view])

    def sensor_frames(self, name):
        """Replay an adapter's physical sensor, independent of public view names."""
        cam = self._index[name]
        yield self.first[cam]
        for step, offset, shape, K, T_wc, q, t, dt, center, meta, has_edge in self._entries[name]:
            if step >= self.latest[cam].step:
                break
            count = math.prod(shape)
            self._spool.seek(offset)
            rgb = np.frombuffer(self._spool.read(count * 3), np.uint8).reshape(*shape, 3)
            depth = np.frombuffer(self._spool.read(count * 4), np.float32).reshape(shape)
            packed = np.frombuffer(self._spool.read((count + 7) // 8), np.uint8)
            mask = np.unpackbits(packed, count=count).reshape(shape).view(bool)
            meta = meta.copy()
            if has_edge:
                edge = np.frombuffer(self._spool.read((count + 7) // 8), np.uint8)
                meta["edge_mask"] = np.unpackbits(edge, count=count).reshape(shape).view(bool)
            yield Frame(name, rgb, depth, K, T_wc, mask, step, q, meta=meta, t_phys_s=t, dt_s=dt,
                        require_center_depth=center)
        if self.latest[cam].step != self.first[cam].step:
            yield self.latest[cam]

    def close(self):
        self._spool.close()
        self._entries.clear()


class CheckedWaitClock:
    """Every extra tick uses normal hold/step and therefore the runner's native monitor."""

    def __init__(self, *args, realtime_factor=1., sim_model_latency=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not math.isfinite(realtime_factor) or realtime_factor < 0:
            raise ValueError("realtime_factor must be finite and nonnegative")
        if sim_model_latency is not None and (not math.isfinite(sim_model_latency) or sim_model_latency < 0):
            raise ValueError("sim_model_latency must be finite and nonnegative")
        self.realtime_factor = float(realtime_factor)
        self.sim_model_latency = sim_model_latency
        self._fraction = 0.
        self._request = None
        self._extra = Counter()
        self.control_wall_s = 0.

    def step(self, *args, **kwargs):
        start = time.monotonic()
        try:
            return super().step(*args, **kwargs)
        finally:
            self.control_wall_s += time.monotonic() - start

    @property
    def sim_time(self):
        return self.steps * self.dt_s

    def clock_summary(self):
        return {"realtime_factor": self.realtime_factor, "sim_model_latency": self.sim_model_latency,
                "extra_steps": dict(self._extra), "control_dt_s": self.dt_s, "fractional_sim_s": self._fraction}

    @contextmanager
    def request_frames(self, *frames, aliases=None):
        if self._request is not None or frames[0].step != self.steps:
            raise ValueError("start a frame chain at the current control step")
        self._request = chain = RequestFrames(*frames, aliases=aliases or self.view_aliases)
        try:
            yield chain
        finally:
            self._request = None
            chain.close()

    def _keyframe_due(self, chain):
        elapsed = (self.steps - chain.first[0].step) * self.dt_s
        interval = getattr(self, "keyframe_interval_s", .2)
        return (math.floor((elapsed + 1.e-9) / interval) >
                math.floor((elapsed - self.dt_s + 1.e-9) / interval))

    def _hold_tick(self, reason):
        if getattr(self, "_clock_reason", None) is not None:
            raise RuntimeError("clock waits cannot recursively submit a control step")
        before = self.steps
        guard = getattr(self, "clock_hold", None)
        self._clock_reason = reason
        try:
            if guard is None:
                tick = self.step_gate.hold_one("clock_wait")
                result = tick.ok, tick.reason, tick.detail
            else:
                result = guard(reason)
        finally:
            self._clock_reason = None
            advanced = self.steps - before
            if advanced:
                self._extra[reason] += advanced
        if advanced not in (0, 1) or (not advanced and result[0]):
            raise RuntimeError("clock hold must execute exactly one native step on success")
        chain = self._request
        if advanced and chain is not None and self._keyframe_due(chain):
            size = self.size
            try:
                self.size = max(1, size // 2)
                for cam in chain._entries:
                    chain.append(self.capture(cam))
            finally:
                self.size = size
        if not result[0]:
            raise UnsafeClockWait(reason, result[1], result[2])

    def compensate(self, seconds, reason="planning"):
        """Advance wall seconds x factor, retaining sub-tick residue across waits."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("delay must be finite and nonnegative")
        total = self._fraction + self.realtime_factor * seconds
        ticks = math.floor(total / self.dt_s + 1e-10)
        self._fraction = max(0., total - ticks * self.dt_s)
        for _ in range(ticks):
            self._hold_tick(reason)
        return ticks

    @contextmanager
    def planning_time(self):
        before = time.monotonic()
        try:
            yield
        finally:
            self.compensate(time.monotonic() - before)

    def clocked_model_call(self, call):
        """Wrap the model transport only. All renderer and simulator calls stay on the main thread."""
        @wraps(call)
        def clocked(*args, **kwargs):
            if self.realtime_factor == 0:
                return call(*args, **kwargs)
            try:
                if self.sim_model_latency is not None:
                    try:
                        return call(*args, **kwargs)
                    finally:
                        self.compensate(self.sim_model_latency, "model")

                start = time.monotonic()
                result = Future()
                ready = threading.Event()
                stopped = []

                def inference():
                    try:
                        value = call(*args, **kwargs)
                    except BaseException as exc:
                        result.set_exception(exc)
                    else:
                        result.set_result(value)
                    finally:
                        stopped.append(time.monotonic())
                        ready.set()

                threading.Thread(target=inference, daemon=True, name="reham-inference").start()
                accounted = start
                while not ready.wait((self.dt_s - self._fraction) / self.realtime_factor):
                    now = time.monotonic()
                    if ready.is_set():
                        break
                    # An update can take longer than 50 ms. Catch up to the reply
                    # timestamp without adding the processing time after that reply.
                    self.compensate(now - accounted, "model")
                    accounted = now
                self.compensate(max(0., stopped[0] - accounted), "model")
                return result.result()
            finally:
                chain = self._request
                if chain is not None and chain.first[0].step != self.steps:
                    chain.latest = tuple(self.capture(name) for name in chain._entries)

        return clocked


@contextmanager
def planning_clock(motion):
    """Charge each planning interval once, immediately before launch or on rejection."""
    rb, tm = motion.rb, motion.h.tm
    if not getattr(rb, "realtime_factor", 0.):
        yield
        return

    def planning_wall():
        # Settling ticks and their synchronous sensor updates were already paid.
        return time.monotonic() - rb.control_wall_s

    started = planning_wall()

    def pending_wall_s():
        return 0. if started is None else max(0., planning_wall() - started)

    def account():
        nonlocal started
        if started is not None:
            delay = pending_wall_s()
            started = None
            before = time.monotonic()
            # The calculation was already charged. Pause only for actual
            # guarded replay, including the final account on a rejected plan.
            search = getattr(tm, "current_search", None)
            with search.execution(rb) if search is not None else nullcontext():
                rb.compensate(delay, "planning")
            replay = time.monotonic() - before
            motion.h.log("planning_clock", wall_s=delay, sim_time=rb.sim_time, replay_wall_s=replay)

    def resume():
        nonlocal started
        started = planning_wall()

    with tm.flight(account=account, resume=resume, pending_wall_s=pending_wall_s):
        try:
            yield
        finally:
            account()
