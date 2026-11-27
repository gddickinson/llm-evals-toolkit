"""Input loader for JSONL / JSON / CSV responses, and the offline parts of the optional adapters module."""
import pytest

from evalkit import io, registry
from evalkit.adapters import EchoAdapter, HTTPJSONAdapter, NetworkDisabled, collect, write_jsonl


def test_load_jsonl_variants():
    df = io.load("jsonl", b'{"item_id": "q1", "model": "m", "response": "x"}\n\n# comment\n{"item_id": "q2", '
                          b'"model": "m", "response": "y"}\n', "r.jsonl")
    assert list(df["item_id"]) == ["q1", "q2"]
    assert len(io.load("jsonl", b'[{"a": 1}, {"a": 2}]', "r.json")) == 2
    assert list(io.load("jsonl", b"item_id,model\nq1,m\n", "r.csv").columns) == ["item_id", "model"]
    with pytest.raises(ValueError):
        io.load("jsonl", b'{"a": 1}\n{oops\n', "r.jsonl")
    with pytest.raises(ValueError):
        io.load("jsonl", b"", "r.jsonl")


def test_adapter_roundtrip(tmp_path):
    items = [{"item_id": "q1", "prompt": "Convert 2.5 µM to nM.", "reference": "2500 nM"}]
    recs = collect(items, EchoAdapter("2500 nM"), "echo", n_samples=2)
    p = write_jsonl(recs, tmp_path / "r.jsonl")
    df = io.load_path("jsonl", p)
    assert len(df) == 2
    res = registry.get("numeric_match").execute(df)
    assert res.metrics[0]["value"] == 1.0


def test_http_adapter_disabled_by_default(monkeypatch):
    monkeypatch.delenv("EVALKIT_ALLOW_NETWORK", raising=False)
    a = HTTPJSONAdapter("https://example.invalid/v1", {"input": "{prompt}"}, "output", "SOME_KEY_ENV")
    with pytest.raises(NetworkDisabled):
        a.complete("hello")
    monkeypatch.setenv("EVALKIT_ALLOW_NETWORK", "1")
    monkeypatch.delenv("SOME_KEY_ENV", raising=False)
    with pytest.raises(NetworkDisabled):
        a.complete("hello")
    with pytest.raises(ValueError):
        HTTPJSONAdapter("http://example.invalid", {}, "x", "K")
