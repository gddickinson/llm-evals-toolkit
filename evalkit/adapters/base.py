"""Adapter interface for collecting model responses into the JSONL format the tools read.

Network access is OFF unless the environment variable EVALKIT_ALLOW_NETWORK=1 is set, and HTTPJSONAdapter also needs
its API key in an environment variable (never in code or files). Nothing in the tests, demos or web app calls it.

    from evalkit.adapters import EchoAdapter, collect, write_jsonl
    recs = collect([{"item_id": "q1", "prompt": "Convert 2.5 µM to nM."}], EchoAdapter("2500 nM"), "echo")
    write_jsonl(recs, "responses.jsonl")
"""
from __future__ import annotations

import json
import os
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path


class NetworkDisabled(RuntimeError):
    """Raised when an adapter that needs the network is used without EVALKIT_ALLOW_NETWORK=1."""


class Adapter(ABC):
    """Something that turns a prompt into a response string."""
    name = "adapter"

    @abstractmethod
    def complete(self, prompt: str, **kw) -> str: ...


class EchoAdapter(Adapter):
    """Offline adapter returning a fixed answer (or prompt-dependent answer from a dict): for testing pipelines."""
    name = "echo"

    def __init__(self, answer="", answers: dict | None = None):
        self.answer, self.answers = answer, answers or {}

    def complete(self, prompt: str, **kw) -> str:
        return self.answers.get(prompt, self.answer)


def _dig(obj, path: str):
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


class HTTPJSONAdapter(Adapter):
    """Generic JSON-over-HTTPS adapter. `body_template` is a JSON-serialisable dict in which the string "{prompt}"
    is replaced by the prompt; `response_path` is a dotted path to the text in the reply (e.g. "content.0.text").
    The API key is read from the environment variable named by `key_env` and sent in header `key_header`."""
    name = "http-json"

    def __init__(self, url: str, body_template: dict, response_path: str, key_env: str,
                 key_header: str = "Authorization", key_prefix: str = "Bearer ", extra_headers: dict | None = None,
                 timeout: float = 60.0):
        if not url.startswith("https://"):
            raise ValueError("only https:// endpoints are allowed")
        self.url, self.body, self.path = url, body_template, response_path
        self.key_env, self.key_header, self.key_prefix = key_env, key_header, key_prefix
        self.extra, self.timeout = dict(extra_headers or {}), timeout

    def _check(self) -> str:
        if os.environ.get("EVALKIT_ALLOW_NETWORK") != "1":
            raise NetworkDisabled("network adapters are disabled; set EVALKIT_ALLOW_NETWORK=1 to enable")
        key = os.environ.get(self.key_env, "")
        if not key:
            raise NetworkDisabled(f"environment variable {self.key_env} (API key) is not set")
        return key

    def complete(self, prompt: str, **kw) -> str:
        key = self._check()
        body = json.loads(json.dumps(self.body).replace("{prompt}", json.dumps(prompt)[1:-1]))
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST", headers={
            "Content-Type": "application/json", self.key_header: self.key_prefix + key, **self.extra})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 (https only, checked above)
            return str(_dig(json.loads(r.read()), self.path))


def collect(items, adapter: Adapter, model: str, n_samples: int = 1, prompt_key: str = "prompt") -> list[dict]:
    """Ask `adapter` every item's prompt `n_samples` times; returns records item_id, model, sample, response
    (plus `reference` when the item has one), ready for write_jsonl and the scoring tools."""
    out = []
    for it in items:
        for s in range(n_samples):
            rec = {"item_id": it["item_id"], "model": model, "sample": s,
                   "response": adapter.complete(it[prompt_key])}
            if "reference" in it:
                rec["reference"] = it["reference"]
            out.append(rec)
    return out


def write_jsonl(records, path) -> Path:
    p = Path(path)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return p
