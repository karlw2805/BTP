"""Atomic checkpointing and auditable response caching."""
from __future__ import annotations
import hashlib, json, os, time
from protocol import grammar_sha

def atomic_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class LoggingCachedClient:
    """Logs logical request/response and HTTP-attempt metadata; cache keys include settings, run, tag and prompt.

    The run index is part of the key: re-executing run r is reproducible and free, while runs 1..3 are
    independent samples, so variability across repeated runs is actually measured.
    """

    def __init__(self, inner, log_path: str, cache_path: str, run: int):
        self.inner, self.log_path, self.cache_path, self.run = inner, log_path, cache_path, run
        self.model = getattr(inner, "model", "unknown")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    def complete(self, prompt: str, temperature: float = 0.2, tag: str = "", *, spec) -> str:
        seed = getattr(self.inner, "seed", None)
        settings = {k: v for k, v in (self.inner.settings() if hasattr(self.inner, "settings") else {"model": self.model, "seed": seed}).items() if k not in ("params_dropped_by_provider", "pace_s")}
        key = hashlib.sha256(json.dumps([settings, self.run, tag, temperature, prompt, spec, grammar_sha(spec)], sort_keys=True).encode()).hexdigest()
        self.last_key = key
        t0, cached = time.time(), key in self.cache
        if not cached:
            try:
                self.cache[key] = self.inner.complete(prompt, temperature=temperature, tag=tag, spec=spec)
            except Exception as exc:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps({"ts": time.time(), "run": self.run, "tag": tag, "cached": False, "cache_key": key,
                                        "request": {"model": self.model, "temperature": temperature, "seed": seed, "prompt": prompt, "constraints": spec, "grammar_sha256": grammar_sha(spec)},
                                        "error": str(exc).replace(getattr(self.inner, "api_key", "") or "EMPTY", "[REDACTED]"),
                                        "http_attempts": getattr(self.inner, "last_http_attempts", [])}) + "\n")
                raise
            atomic_json(self.cache_path, self.cache)
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"ts": time.time(), "run": self.run, "tag": tag, "cached": cached, "cache_key": key,
                                "latency_s": round(time.time() - t0, 3), "pace_s": getattr(self.inner, "pace", None),
                                "request": {"model": self.model, "temperature": temperature, "seed": seed,
                                            "prompt": prompt},
                                "response": self.cache[key], "response_metadata": None if cached else getattr(self.inner, "last_response_metadata", None),
                                "http_attempts": [] if cached else getattr(self.inner, "last_http_attempts", [])}, ensure_ascii=False) + "\n")
        return self.cache[key]

