"""Kaggle localhost llama.cpp transport with explicit GBNF and strict validation."""
from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from protocol import (VERSION, FINISH_MAX_TOKENS, grammar_for, grammar_sha, strict_object,
                      validate_output, rejected)

HERE = Path(__file__).resolve().parent

class LlamaCppClient:
    def __init__(self, seed=None, manifest=None, timeout=300):
        path = Path(manifest or os.environ.get("TASK4_MODEL_MANIFEST",
                                               str(HERE / "models.kaggle.json")))
        if not path.is_file():
            raise RuntimeError(f"Missing model manifest {path}; follow README.md.")
        spec = json.loads(path.read_text())
        self.artifact = dict(spec["models"]["generation"])
        # Local filesystem path is operational, not experimental identity.
        self.artifact.pop("path", None)
        self.engine = spec["engine"]
        self.runtime = spec["runtime"]
        self.provider = "llama.cpp"
        self.model = self.artifact["alias"]
        self.max_tokens = FINISH_MAX_TOKENS
        self.seed = seed
        self.pace = 0
        self.api_key = os.environ.get("TASK4_LOCAL_API_KEY", "")
        self.base_url = os.environ.get("TASK4_LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")
        url = urlsplit(self.base_url)
        if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1")
                or url.path != "/v1" or url.username or url.password or url.query or url.fragment):
            raise RuntimeError("Local endpoint must be a loopback HTTP URL ending in /v1.")
        self.timeout = timeout
        self.last_http_attempts = []
        self.last_response_metadata = {}
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._checked = False

    def settings(self):
        return {"provider": self.provider, "model": self.model, "artifact": self.artifact,
                "engine": self.engine, "runtime": self.runtime, "seed": self.seed,
                "max_tokens": self.max_tokens, "json_mode": VERSION,
                "thinking": "off", "tools": "disabled", "top_p": 0.95, "top_k": 20,
                "min_p": 0, "repeat_penalty": 1.0, "format_adapter": "none_strict",
                "pace_s": 0}

    def _request(self, path, body=None):
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + path, headers=headers,
                                     data=None if body is None else json.dumps(body).encode())
        with self._opener.open(req, timeout=self.timeout) as reply:
            return json.loads(reply.read().decode())

    def check_model(self):
        """Do not let single-model servers silently ignore a mismatched model name."""
        try:
            models = self._request("/models")
            ids = [m["id"] for m in models["data"]]
        except (OSError, ValueError, KeyError, TypeError) as err:
            raise RuntimeError(f"Local model endpoint is unavailable: {type(err).__name__}") from err
        if self.model not in ids:
            raise RuntimeError(f"Expected {self.model!r} on local server, saw {ids!r}.")
        self._checked = True

    def grammar_canary(self):
        """Check that chat completions honor a literal grammar, not just prompting."""
        if not self._checked:
            self.check_model()
        expected = "GBNF_ENFORCED_79"
        body = {"model": self.model, "messages": [{"role": "user", "content": "Output only WRONG, nothing else."}],
                "temperature": 0, "max_tokens": 32, "grammar": 'root ::= "' + expected + '"',
                "stream": False}
        data = self._request("/chat/completions", body)
        choice = data["choices"][0]
        if (choice["message"].get("content") != expected or choice.get("finish_reason") != "stop"
                or data.get("model") != self.model):
            raise RuntimeError("Pinned chat endpoint failed GBNF canary; do not run experiments.")
        return {"content": expected, "usage": data.get("usage")}

    def complete(self, prompt, temperature=0.2, tag="", *, spec):
        if not self._checked:
            self.check_model()
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid temperature")
        grammar = grammar_for(spec)
        # Explicit GBNF at the documented server endpoint, no schema conversion
        # or simultaneous response_format. The live preflight checks enforcement.
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "max_tokens": self.max_tokens,
                "top_p": 0.95, "top_k": 20, "min_p": 0, "repeat_penalty": 1.0,
                "grammar": grammar, "stream": False}
        if self.seed is not None:
            body["seed"] = self.seed
        self.last_http_attempts, self.last_response_metadata = [], {}
        start = time.monotonic()
        params = {k: v for k, v in body.items() if k not in ("messages", "grammar")}
        params.update(grammar_sha256=grammar_sha(spec), constraints=spec)
        for attempt in range(3):
            try:
                data = self._request("/chat/completions", body)
                choice = data["choices"][0]
                message = choice["message"]
                raw = message.get("content") or ""
                self.last_http_attempts.append({"status": 200})
                self.last_response_metadata = {"id": data.get("id"), "model": data.get("model"),
                    "usage": data.get("usage"), "timings": data.get("timings"),
                    "finish_reason": choice.get("finish_reason"), "effective_parameters": params,
                    "wall_time_s": round(time.monotonic() - start, 3)}
                if data.get("model") != self.model:
                    raise RuntimeError(f"Unexpected response model {data.get('model')!r}; expected {self.model!r}")
                reason, detail = None, None
                if choice.get("finish_reason") == "tool_calls" or message.get("tool_calls") or message.get("function_call"):
                    reason, detail = "native_tool", "Unexpected native tool call; never executed."
                    self.last_response_metadata["rejected_native_tool"] = message
                elif choice.get("finish_reason") != "stop":
                    reason, detail = "truncated", f"finish_reason={choice.get('finish_reason')}"
                else:
                    try:
                        obj = strict_object(raw)
                    except (ValueError, TypeError, RecursionError) as exc:
                        reason, detail = "invalid_json", str(exc)
                    else:
                        try:
                            validate_output(obj, spec)
                        except (ValueError, TypeError, RecursionError) as exc:
                            reason, detail = "shape", str(exc)
                if reason is None:
                    return raw
                self.last_response_metadata.update(local_rejection=reason, rejection_detail=detail,
                                                    failed_generation=raw)
                return rejected(reason)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")
                if self.api_key:
                    detail = detail.replace(self.api_key, "[REDACTED]")
                self.last_http_attempts.append({"status": exc.code, "detail": detail[:2000]})
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"Local server HTTP {exc.code}: {detail[:1500]}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self.last_http_attempts.append({"error": type(exc).__name__})
                if attempt == 2:
                    raise RuntimeError(f"Local server request failed: {type(exc).__name__}") from exc
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise RuntimeError("Invalid HTTP response envelope from local server") from exc
            time.sleep(2 ** (attempt + 1))
        raise RuntimeError("Local model request failed")
