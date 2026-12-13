"""OpenAI Responses API client supporting OPENAI_API_KEY or ChatGPT OAuth.

One streaming Responses request per call, strict JSON-schema output, bounded
retries on transient transport errors (HTTP 429/5xx / network), full request
and response logging with images stored as files instead of base64.
"""
from __future__ import annotations

import base64
from contextlib import nullcontext
from .service_tier import TierCache, unsupported_tier
import concurrent.futures as cf
import hashlib
from http.client import HTTPException
import json
import os
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import cv2
import numpy as np

from .chatgpt_auth import AuthError, SubscriptionCredentials

ENDPOINT = "https://api.openai.com/v1/responses"
MODEL = "gpt-6.2-astra"


class AstraError(RuntimeError):
    def __init__(self, msg, status=None, code=None, retryable=False, usage=None):
        super().__init__(msg)
        self.status, self.code, self.retryable = status, code, retryable
        self.usage = usage

    @property
    def infrastructure(self):
        return (self.status in (401, 403, 408, 409, 429) or (self.status is not None and 500 <= self.status < 600)
                or self.code in {"network", "stream_incomplete", "stream_truncated", "server_error",
                                 "rate_limit_exceeded", "overloaded", "auth"})


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AstraError("endpoint redirected; stopped", code="redirect")


def text_part(s):
    return {"type": "input_text", "text": s}


def image_part(rgb, detail="high"):
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(rgb[:, :, ::-1]))
    assert ok
    return {"type": "input_image", "detail": detail,
            "image_url": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()}


def _sse_events(resp):
    name, data = None, []
    for raw in resp:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield name, "\n".join(data)
            name, data = None, []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
    if data:
        raise AstraError("stream ended inside an event", code="stream_truncated", retryable=True)


def _read_stream(resp, *, started=None):
    done_items = {}
    first_out = None
    t0 = time.time() if started is None else started
    for _name, raw in _sse_events(resp):
        if raw == "[DONE]":
            break
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AstraError("invalid JSON in SSE envelope", code="stream_truncated", retryable=True) from exc
        kind = ev.get("type", "")
        if kind in ("response.failed", "response.incomplete", "error", "response.error"):
            r = ev.get("response") or {}
            err = r.get("error") if isinstance(r, dict) else None
            err = err or ev.get("error") or {}
            code = err.get("code") if isinstance(err, dict) else None
            raise AstraError(f"stream {kind}: {code}", code=code, retryable=kind != "response.incomplete",
                             usage=r.get("usage") if isinstance(r, dict) else None)
        if kind == "response.output_text.delta" and first_out is None:
            first_out = time.time() - t0
        if kind == "response.output_item.done":
            done_items[int(ev.get("output_index", len(done_items)))] = ev.get("item")
        if kind == "response.completed":
            r = ev["response"]
            out = r.get("output") or [done_items[k] for k in sorted(done_items)]
            r["output"] = out
            r["_first_text_s"] = first_out
            return r
    raise AstraError("stream ended without response.completed", code="stream_incomplete", retryable=True)


def _extract_text(response):
    texts = []
    for item in response.get("output", []):
        if isinstance(item, dict) and item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    texts.append(part["text"])
                elif part.get("type") == "refusal":
                    raise AstraError("model refusal", code="refusal")
    if not texts:
        raise AstraError("no output text", code="empty_output", retryable=True)
    return "".join(texts)


def _accumulate_usage(rec, usage):
    if usage:
        for name in ("input_tokens", "output_tokens"):
            rec[name] = rec.get(name, 0) + (usage.get(name) or 0)
        reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
        if reasoning is not None:
            rec["reasoning_tokens"] = rec.get("reasoning_tokens", 0) + reasoning


class _ApiKeyCredentials:
    """Static Bearer token credential backed by OPENAI_API_KEY."""

    def __init__(self, api_key: str):
        key = api_key.strip()
        if not key:
            raise AuthError("OPENAI_API_KEY is empty.")
        self._api_key = key

    def access_token(self) -> str:
        return self._api_key


class AstraClient:
    def __init__(self, log_dir, store_dir=None, effort="medium", max_calls=None, timeout_s=300,
                 model=MODEL, retries=2, api_key=None, service_tier="default"):
        resolved_key = api_key if api_key is not None else (
            os.environ.get("OPENAI_API_KEY") if store_dir is None else None
        )
        if resolved_key:
            self.creds = _ApiKeyCredentials(resolved_key)
            self.auth_mode = "api_key"
        else:
            self.creds = SubscriptionCredentials(store_dir)
            self.auth_mode = "chatgpt_oauth"
        if service_tier not in ("default", "fast"):
            raise ValueError(f"unknown service tier: {service_tier}")
        self.service_tier = service_tier
        self.tier_cache = None
        if service_tier == "fast":
            selected = self.creds.status()["selected_profile"] if self.auth_mode == "chatgpt_oauth" else "key"
            self.tier_cache = TierCache(f"{ENDPOINT}|{model}|{selected}")
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.effort = effort
        self.max_calls = max_calls if max_calls is not None and max_calls > 0 else None
        self.timeout_s = timeout_s
        self.model = model
        self.retries = retries
        self.calls = []
        self._lock = threading.Lock()
        self._pool = cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="astra")

    # ------------------------------------------------------------------ logging
    def _strip_images(self, content, tag):
        out = []
        for i, part in enumerate(content):
            if part.get("type") == "input_image":
                url = part["image_url"]
                raw = base64.b64decode(url.split(",", 1)[1])
                h = hashlib.sha1(raw).hexdigest()[:12]
                path = self.log_dir / f"{tag}_img{i}_{h}.png"
                path.write_bytes(raw)
                out.append({"type": "input_image", "file": path.name, "detail": part.get("detail")})
            else:
                out.append(part)
        return out

    # --------------------------------------------------------------------- call
    def call(self, kind, instructions, content, schema, effort=None, *, history=()):
        with self._lock:
            n = len(self.calls) + 1
            if self.max_calls is not None and self.max_calls > 0 and n > self.max_calls:
                raise AstraError("model call budget exhausted", code="budget")
            rec = {"n": n, "kind": kind, "effort": effort or self.effort, "t_start": time.time()}
            self.calls.append(rec)
        tag = f"{n:02d}_{kind}"
        payload = {"model": self.model, "service_tier": "default", "store": False, "stream": True,
                   "instructions": instructions,
                   "input": [*history, {"role": "user", "content": content}],
                   "text": {"format": {"type": "json_schema", "name": kind, "strict": True, "schema": schema}},
                   "reasoning": {"effort": effort or self.effort}}
        payload["include"] = ["reasoning.encrypted_content"]
        logged = {**payload, "input": [*history, {"role": "user", "content": self._strip_images(content, tag)}]}
        log_path = self.log_dir / f"{tag}.request.json"
        log_path.write_text(json.dumps(logged, indent=1))
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        rec["requested_service_tier"] = self.service_tier
        attempt = 0
        while True:
            attempt += 1
            rec["attempts"] = attempt
            t0 = time.time()
            try:
                try:
                    token = self.creds.access_token()
                except AuthError as exc:
                    raise AstraError(str(exc), code="auth", retryable=exc.retryable) from None
                tiers = self.tier_cache.candidates() if self.tier_cache else nullcontext(("default",))
                with tiers as candidates:
                    for tier in candidates:
                        if tier != payload["service_tier"]:
                            payload["service_tier"] = logged["service_tier"] = tier
                            log_path.write_text(json.dumps(logged, indent=1))
                            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
                        req = Request(ENDPOINT, data=body, method="POST", headers={
                            "Authorization": f"Bearer {token}", "Content-Type": "application/json",
                            "Accept": "text/event-stream"})
                        try:
                            resp = build_opener(_NoRedirect()).open(req, timeout=self.timeout_s)
                        except HTTPError as exc:
                            try:
                                error = (json.loads(exc.read().decode()).get("error") or {})
                            except (ValueError, UnicodeError):
                                error = {}
                            if tier != "default" and unsupported_tier(exc.code, error):
                                rec.setdefault("tier_rejections", []).append({"tier": tier, "http_status": exc.code})
                                continue
                            code = error.get("code") if isinstance(error, dict) else None
                            raise AstraError(f"HTTP {exc.code} {code}", status=exc.code, code=code,
                                             retryable=exc.code in (408, 409, 429, 500, 502, 503, 504)) from None
                        except (HTTPException, URLError, TimeoutError, OSError) as exc:
                            raise AstraError(f"network {type(exc).__name__}", code="network", retryable=True) from None
                        try:
                            with resp:
                                response = _read_stream(resp, started=t0)
                        except (HTTPException, URLError, TimeoutError, OSError) as exc:
                            raise AstraError(f"stream {type(exc).__name__}", code="network", retryable=True) from None
                        reported = response.get("service_tier")
                        effective = reported if reported in ("default", "priority", "fast", "flex", "scale") else tier
                        rec.update(sent_service_tier=tier, effective_service_tier=effective,
                                   response_service_tier=reported)
                        if self.tier_cache:
                            self.tier_cache.save(effective)
                        break
                    else:
                        # The previously accepted tier may have become unavailable.
                        self.tier_cache.invalidate()
                        continue
                # A completed response has billable usage even if its policy JSON
                # needs another attempt. Accumulate all usage the API reports.
                usage = response.get("usage") or {}
                _accumulate_usage(rec, usage)
                if response.get("_first_text_s") is not None:
                    rec["request_ttft_s"] = (t0 - rec["t_start"]) + response["_first_text_s"]
                text = _extract_text(response)
                data = json.loads(text)
                rec["request_latency_s"] = time.time() - rec["t_start"]
                rec.update({"status": "ok", "attempts": attempt, "latency_s": round(time.time() - t0, 2),
                            "first_text_s": response.get("_first_text_s")})
                (self.log_dir / f"{tag}.response.json").write_text(json.dumps(
                    {"output": data, "usage": usage, "model": response.get("model"), "record": rec}, indent=1))
                return data, rec
            except AstraError as e:
                _accumulate_usage(rec, e.usage)
                rec.setdefault("errors", []).append({"attempt": attempt, "error": str(e), "code": e.code, "status": e.status,
                                                     "t": round(time.time() - t0, 2)})
                if e.retryable and attempt <= self.retries:
                    time.sleep(4.0 * attempt)
                    continue
                rec["status"] = "error"
                (self.log_dir / f"{tag}.response.json").write_text(json.dumps({"record": rec}, indent=1))
                raise
            except json.JSONDecodeError:
                rec.setdefault("errors", []).append({"attempt": attempt, "error": "invalid json output"})
                if attempt <= self.retries:
                    continue
                rec["status"] = "error"
                (self.log_dir / f"{tag}.response.json").write_text(json.dumps({"record": rec}, indent=1))
                raise AstraError("invalid JSON output", code="json")

    def submit(self, kind, instructions, content, schema, effort=None):
        return self._pool.submit(self.call, kind, instructions, content, schema, effort)

    def stats(self):
        ok = [c for c in self.calls if c.get("status") == "ok"]
        inputs = sum((c.get("input_tokens") or 0) for c in self.calls)
        outputs = sum((c.get("output_tokens") or 0) for c in self.calls)
        return {"calls": len(self.calls), "max_calls": self.max_calls, "ok": len(ok), "effort": self.effort,
                "attempts": sum(c.get("attempts", 0) for c in self.calls),
                "latency_s": [c.get("latency_s") for c in self.calls],
                "kinds": [c["kind"] for c in self.calls],
                "input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs,
                "reasoning_tokens": sum((c.get("reasoning_tokens") or 0) for c in self.calls)}
