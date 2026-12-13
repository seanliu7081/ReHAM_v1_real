"""Resolve the optional Responses service tier once per account, model and endpoint."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


def unsupported_tier(status, error):
    if status != 400 or not isinstance(error, dict):
        return False
    param = str(error.get("param") or "").lower()
    code = str(error.get("code") or "").lower()
    message = str(error.get("message") or "").lower()
    return (param == "service_tier" or "service_tier" in code or
            "service_tier" in message or "service tier" in message)


class TierCache:
    def __init__(self, identity, cache_dir=None):
        location = Path(cache_dir or os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        folder = location / "reham" / "service_tiers"
        folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(identity.encode()).hexdigest()
        self.path = folder / (key + ".json")
        self.lock = folder / (key + ".lock")
        self.resolved = None

    def _read(self):
        try:
            record = json.loads(self.path.read_text())
            if time.time() - record["timestamp"] < 86400 and record["tier"] in ("priority", "fast", "default"):
                return record["tier"]
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass
        return None

    @contextmanager
    def candidates(self):
        # Only an unprobed account/model holds a lock during the first request.
        tier = self.resolved or self._read()
        if tier is not None:
            yield (tier,)
            return
        with self.lock.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            tier = self._read()
            yield (tier,) if tier else ("priority", "fast", "default")

    def save(self, tier):
        if tier not in ("priority", "fast", "default"):
            return
        if self.resolved == tier:
            return
        self.resolved = tier
        # Unique temporary names also cover concurrent successful client calls.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile("w", dir=self.path.parent, delete=False) as f:
            json.dump({"tier": tier, "timestamp": time.time()}, f)
        os.replace(f.name, self.path)

    def invalidate(self):
        self.resolved = None
        self.path.unlink(missing_ok=True)
