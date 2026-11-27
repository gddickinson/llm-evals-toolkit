"""Optional response collection from a model API (disabled by default; never used by tests or demos).

- base.py  Adapter interface, EchoAdapter (offline, for testing the loop), HTTPJSONAdapter (generic JSON-over-HTTPS,
           needs EVALKIT_ALLOW_NETWORK=1 and an API key in an environment variable), collect() -> JSONL records

Every evaluation tool in this package works offline on response files; this module only helps produce such a file.
No provider SDK is a dependency: HTTPJSONAdapter uses the standard library and a request template you supply.
"""
from .base import Adapter, EchoAdapter, HTTPJSONAdapter, NetworkDisabled, collect, write_jsonl

__all__ = ["Adapter", "EchoAdapter", "HTTPJSONAdapter", "NetworkDisabled", "collect", "write_jsonl"]
