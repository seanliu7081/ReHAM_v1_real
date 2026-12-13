"""Observation, decision, execution and confirmation for a single policy session."""
from __future__ import annotations

from collections import deque
from time import monotonic

from reham.execution.engine import ExecutionEngine
from .actions import ProtocolRepairError
from .finish import Finish
from .llm import AstraError


def run_episode(session, initial):
    h, rb = session.h, session.h.rb
    engine = ExecutionEngine(session, Finish())
    history = deque(maxlen=session.policy.history_size)
    tools = deque(maxlen=session.policy.tool_history_size)
    feedback = dict(kind="initial", reason="initial_observation")
    prior_error, frames = None, initial
    while True:
        if reason := session.budget.stop(request=True):
            if engine.finish.reviewed:
                return engine.finish._end(h, reason)[0]
            return reason
        rb.step_queue, rb.step_segment_id, rb.step_candidate_index = len(h.astra.calls) + 1, None, None
        rb.step_phase = "clock_wait"
        if h.astra.calls:
            frames = session.capture()
        captured = monotonic()
        session.observe(frames)
        timing = dict(wall_s=h.elapsed(), model_s=h.timing.get("model", 0.), tool_s=h.timing.get("measure", 0.))
        for item in tools:
            item["age_at_model_request_s"] = round(captured - item["captured_at_s"], 3)
        context = dict(feedback=feedback, current_segment=None, queue_remaining=engine.pending,
                       segment_history=list(history), gripper_command=session.motion.gripper_command,
                       obstacle_map=engine.obstacles.snapshot(), tool_results=list(tools), timing=timing)
        try:
            answer, batch, measured = session.decide(frames, context, captured)
        except ProtocolRepairError as exc:
            feedback = dict(kind="protocol_error", reason=str(exc), repair=exc.evidence)
            h.repairs = getattr(h, "repairs", 0) + 1
            h.log("v3_protocol_repair", feedback=feedback)
            if prior_error == str(exc):
                return "blocked"
            prior_error = str(exc)
            continue
        except AstraError as exc:
            h.model_error = exc
            h.log("v3_model_error", reason=str(exc), code=exc.code)
            status = {"budget": "call_budget", "call_budget": "call_budget", "step_budget": "step_budget",
                      "timeout": "timeout", "cap_model_calls": "cap_model_calls"}.get(exc.code, "model_error")
            if engine.finish.reviewed:
                return engine.finish._end(h, status)[0]
            return status
        prior_error = None
        queue = len(h.astra.calls)
        h.program = answer
        h.log("v3_contract", queue=queue, answer=answer)
        if batch.status == "blocked":
            h.finished = False
            return "blocked"
        if batch.status == "finish":
            status, feedback = engine.finish.decide(session, frames, engine.grasp)
            if status:
                return status
            h.log("v3_finish_settle_review", queue=queue, feedback=feedback)
            continue
        measurements = []
        if measured is not None:
            measurements = measured["results"]
            tools.append(measured)
            h.timing["measure"] = h.timing.get("measure", 0.) + measured["elapsed_s"]
            h.log("v3_measure", queue=queue, result=measured, inline=batch.status == "execute")
            if batch.status == "measure":
                feedback = dict(kind="measurement_result", reason="requested_measurements_returned",
                                frame_id=frames.step, status=measured["status"],
                                request_ids=[m["id"] for m in measurements])
                continue
        status, feedback = engine.execute(batch, queue, measurements, history)
        if status:
            return status
