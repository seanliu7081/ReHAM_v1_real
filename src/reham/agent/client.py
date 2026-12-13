"""The episode selects one live or replay transport before making any requests."""
import base64
import hashlib
import os
import tempfile
import json
from pathlib import Path
import threading

from .llm import AstraClient, AstraError


class FrozenReplies:
    """Replay ordered wire replies. The real protocol validates them on the current observations."""

    def __init__(self, path, max_calls=0, *, effort="high", log_dir=None):
        path = Path(path)
        wire = path.read_bytes()
        self.replay_sha256 = hashlib.sha256(wire).hexdigest()
        if path.suffix == ".jsonl":
            self.answers = [json.loads(line) for line in wire.splitlines() if line.strip()]
        else:
            self.answers = json.loads(wire)
        fields = {"s", "why", "meas", "ops", "boxes"}
        if (not isinstance(self.answers, list) or not self.answers
                or not all(isinstance(a, dict) and fields == a.keys() for a in self.answers)):
            raise ValueError("expected compact action replies, use the offline converter for historical recordings")
        self.calls = []
        self.max_calls = min(max_calls or len(self.answers), len(self.answers))
        self.model = "frozen_action_replies"
        self.effort = effort
        self._lock = threading.Lock()
        self.log_dir = None if log_dir is None else Path(log_dir)
        if self.log_dir is not None:
            self.log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _save(self, name, data):
        """Write private files atomically, including when an experiment is repeated."""
        with tempfile.NamedTemporaryFile(dir=self.log_dir, delete=False) as stream:
            try:
                stream.write(data)
                stream.close()
                os.replace(stream.name, self.log_dir / name)
            finally:
                Path(stream.name).unlink(missing_ok=True)

    def _record(self, record, instructions, content, schema, effort, history, reply):
        # Persist only model-visible fields. There is no HTTP or credential object on this path.
        tag = f'{record["n"]:02d}_reham_action_batch'
        parts = []
        for part in content:
            if part["type"] == "input_image":
                prefix, comma, value = part["image_url"].partition(",")
                if not comma or prefix != "data:image/png;base64":
                    raise ValueError("expected an inline PNG observation")
                blob = base64.b64decode(value, validate=True)
                digest = hashlib.sha256(blob).hexdigest()
                name = f"{tag}_img{len(parts)}_{digest[:12]}.png"
                self._save(name, blob)
                parts.append(dict(type="input_image", file=name, sha256=digest, detail=part.get("detail")))
            elif part["type"] == "input_text":
                parts.append(dict(type="input_text", text=part["text"]))
            else:
                raise ValueError("unexpected replay input")
        request = dict(model=self.model, instructions=instructions, reasoning={"effort": effort or self.effort},
                       input=[*history, {"role": "user", "content": parts}],
                       text={"format": {"type": "json_schema", "schema": schema}})
        for suffix, value in (("request", request), ("response", {"output": reply, "record": record})):
            # The raw reply is recorded before validation. Preserve even an
            # unpaired JSON surrogate for diagnosis without breaking repair.
            self._save(f"{tag}.{suffix}.json", json.dumps(value, indent=1).encode("utf-8"))

    def call(self, kind, instructions, content, schema, effort=None, *, history=()):
        with self._lock:
            idx = len(self.calls)
            if idx >= min(len(self.answers), self.max_calls):
                raise AstraError("frozen reply stream exhausted", code="budget")
            record = {"n": idx + 1, "kind": kind, "status": "replayed"}
            self.calls.append(record)
            if self.log_dir is not None:
                self._record(record, instructions, content, schema, effort, history, self.answers[idx])
            return self.answers[idx], record

    def stats(self):
        return {"calls": len(self.calls), "replayed": len(self.calls), "live_model_calls": 0,
                "replay_sha256": self.replay_sha256}


def episode_client(args, run_dir):
    replay = getattr(args, "replay_responses", None)
    if replay is not None:
        return FrozenReplies(replay, args.max_calls, effort=args.effort, log_dir=Path(run_dir) / "model")
    return AstraClient(Path(run_dir) / "model", effort=args.effort, max_calls=args.max_calls,
                       service_tier=getattr(args, "service_tier", "default"), model=args.model)
