"""Policy defaults shared by every process. Importing them needs only the standard library."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import math


MAX_TRACE_BUDGET_MS = 10_000.


def _trace_budget_ms(value):
    ms = float(value)
    if not 0. < ms <= MAX_TRACE_BUDGET_MS:
        raise ValueError(f"TRACE budget must be finite and in (0, {MAX_TRACE_BUDGET_MS:g}] ms")
    return ms


def trace_budget_arg(value):
    try:
        return _trace_budget_ms(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_digest(*sources):
    digest = sha256()
    for source in sources:
        root = Path(source)
        if not root.exists():
            raise FileNotFoundError(root)
        paths = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in paths:
            digest.update(path.relative_to(root.parent).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def core_digest():
    src = Path(__file__).resolve().parents[2]
    shared = ("agent", "perception", "world", "execution", "geometry.py")
    return source_digest(*(src / "reham" / part for part in shared), src / "traceplan")


@dataclass(frozen=True)
class Policy:
    """One immutable set of decision parameters. Physical calibration and episode caps live outside it."""
    model: str = "gpt-6.2-astra"
    effort: str = "high"
    service_tier: str = "default"
    trace_budget_ms: float = MAX_TRACE_BUDGET_MS
    observation_interval_s: float = .20
    quiet_interval_s: float = .40
    review_settle_s: float = 2.
    history_size: int = 6
    tool_history_size: int = 2
    anchor_memory_size: int = 16

    def __post_init__(self):
        # Normalize before hashing so an integer cap and the same CLI float agree.
        object.__setattr__(self, "trace_budget_ms", _trace_budget_ms(self.trace_budget_ms))
        for seconds in (self.observation_interval_s, self.quiet_interval_s, self.review_settle_s):
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("positive finite policy durations required")

    def manifest(self):
        from .wire import protocol_hash
        spec = dict(parameters=asdict(self), protocol_sha256=protocol_hash(), core_sha256=core_digest())
        return dict(spec, policy_sha256=fingerprint(spec))


DEFAULT_POLICY = Policy()


def policy_options(parser):
    parser.add_argument("--model", default=DEFAULT_POLICY.model)
    parser.add_argument("--effort", default=DEFAULT_POLICY.effort, choices=("high",))
    parser.add_argument("--service-tier", choices=("default", "fast"), default=DEFAULT_POLICY.service_tier)
    parser.add_argument("--trace-budget-ms", type=trace_budget_arg, default=DEFAULT_POLICY.trace_budget_ms,
                        help=f"TRACE budget in milliseconds, greater than zero and at most {MAX_TRACE_BUDGET_MS:g}")
    parser.add_argument("--replay-responses", type=Path, help="ordered JSON array or JSONL of ReHAM wire replies")


def effective_policy(args):
    return replace(DEFAULT_POLICY, **{k: getattr(args, k) for k in ("model", "effort", "service_tier",
                                                                 "trace_budget_ms") if hasattr(args, k)})
