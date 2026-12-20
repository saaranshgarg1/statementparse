"""Tests for the LLM layer: JSON extraction, retry/switch policy, chunking.

Uses a fake requests.post backend — no network needed.
"""

import json
import types

import pandas as pd
import pytest

from app.llm import (
    CHUNK_ROWS,
    LLMConfigError,
    LLMExhaustedError,
    VSLLMClient,
    _extract_json_object,
    _parse_retry_delay,
)


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def _ok_response(text):
    return _FakeResponse(
        200,
        {"choices": [{"message": {"content": text}}]},
    )


def _install_fake_post(monkeypatch, handler):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return handler(json)

    monkeypatch.setattr("app.llm.requests.post", fake_post)
    return calls


# ══════════════════════════════════════════════════════════════════
#  JSON extraction
# ══════════════════════════════════════════════════════════════════

class TestExtractJson:
    def test_plain_json(self):
        assert _extract_json_object('{"rows": []}') == {"rows": []}

    def test_fenced_json(self):
        raw = "```json\n{\"rows\": [{\"a\": 1}]}\n```"
        assert _extract_json_object(raw) == {"rows": [{"a": 1}]}

    def test_json_with_prose_around(self):
        raw = 'Here is the result:\n{"rows": [{"a": 1}]}\nHope that helps!'
        assert _extract_json_object(raw) == {"rows": [{"a": 1}]}

    def test_no_json_raises(self):
        with pytest.raises(ValueError):
            _extract_json_object("no json here")


# ══════════════════════════════════════════════════════════════════
#  Retry-delay parsing
# ══════════════════════════════════════════════════════════════════

class TestParseRetryDelay:
    def _err(self, delay):
        return _FakeResponse(429, {
            "error": {
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": delay,
                }]
            }
        })

    def test_parses_seconds(self):
        assert _parse_retry_delay(self._err("53s")) == 53.0

    def test_parses_fractional(self):
        assert _parse_retry_delay(self._err("1.5s")) == 1.5

    def test_retry_after_header(self):
        assert _parse_retry_delay(_FakeResponse(429, headers={"Retry-After": "7"})) == 7.0

    def test_missing_returns_none(self):
        assert _parse_retry_delay(_FakeResponse(429, {"error": {}})) is None
        assert _parse_retry_delay(_FakeResponse(429)) is None


# ══════════════════════════════════════════════════════════════════
#  Retry / switch policy
# ══════════════════════════════════════════════════════════════════

def _make_client(logs=None):
    logs = logs if logs is not None else []
    return VSLLMClient("test-key", log=logs.append), logs


class TestGeneratePolicy:
    def test_success_first_try(self, monkeypatch):
        calls = _install_fake_post(monkeypatch, lambda payload: _ok_response("hello"))
        client, logs = _make_client()
        assert client.generate("prompt") == "hello"
        assert client.current_model == "gemini-3.8-flash"
        assert calls[0]["url"] == "https://vsllm.cc/v1/chat/completions"
        assert calls[0]["json"]["model"] == "gemini-3.8-flash"
        assert calls[0]["headers"]["Authorization"] == "Bearer test-key"

    def test_transient_429_retries_and_stays(self, monkeypatch):
        state = {"n": 0}

        def handler(payload):
            state["n"] += 1
            if state["n"] == 1:
                return _FakeResponse(429, {
                    "error": {"details": [{
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "1s",
                    }]}
                })
            return _ok_response("ok")

        _install_fake_post(monkeypatch, handler)
        client, logs = _make_client()
        monkeypatch.setattr("time.sleep", lambda s: None)
        assert client.generate("p") == "ok"
        assert state["n"] == 2
        assert client.current_model == "gemini-3.8-flash"   # no switch
        assert any("rate limit" in l for l in logs)

    def test_long_retry_delay_switches_model(self, monkeypatch):
        state = {"n": 0}

        def handler(payload):
            state["n"] += 1
            if state["n"] == 1:
                return _FakeResponse(429, {
                    "error": {"details": [{
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "3600s",
                    }]}
                })
            return _ok_response("ok")

        _install_fake_post(monkeypatch, handler)
        client, logs = _make_client()
        assert client.generate("p") == "ok"
        assert client.current_model == "gemini-3.8-flash-api"   # switched
        assert any("switching" in l for l in logs)

    def test_quota_wording_without_retry_delay_switches(self, monkeypatch):
        state = {"n": 0}

        def handler(payload):
            state["n"] += 1
            if state["n"] == 1:
                return _FakeResponse(
                    429,
                    {"error": {"message": "You exceeded your quota. Requests per day limit reached."}},
                )
            return _ok_response("ok")

        _install_fake_post(monkeypatch, handler)
        client, _ = _make_client()
        assert client.generate("p") == "ok"
        assert client.current_model == "gemini-3.8-flash-api"

    def test_exhausted_all_models_raises(self, monkeypatch):
        def handler(payload):
            return _FakeResponse(
                429,
                {"error": {"message": "Quota exceeded for the day"}},
            )

        _install_fake_post(monkeypatch, handler)
        client, _ = _make_client()
        with pytest.raises(LLMExhaustedError):
            client.generate("p")

    def test_bad_key_raises_config_error(self, monkeypatch):
        def handler(payload):
            return _FakeResponse(403, {"error": {"message": "API key not valid"}})

        _install_fake_post(monkeypatch, handler)
        client, _ = _make_client()
        with pytest.raises(LLMConfigError):
            client.generate("p")

    def test_server_error_backoff_then_success(self, monkeypatch):
        state = {"n": 0}

        def handler(payload):
            state["n"] += 1
            if state["n"] <= 2:
                return _FakeResponse(503, {"error": {"message": "unavailable"}})
            return _ok_response("ok")

        _install_fake_post(monkeypatch, handler)
        client, logs = _make_client()
        monkeypatch.setattr("time.sleep", lambda s: None)
        assert client.generate("p") == "ok"
        assert any("server error" in l for l in logs)

    def test_missing_key_raises_config_error(self):
        client = VSLLMClient(None)
        with pytest.raises(LLMConfigError):
            client.generate("p")


# ══════════════════════════════════════════════════════════════════
#  fix_table: chunking + DISCARD
# ══════════════════════════════════════════════════════════════════

CANON = ["Date", "Description", "Amount"]


class TestFixTable:
    def test_discard(self, monkeypatch):
        _install_fake_post(monkeypatch, lambda payload: _ok_response("DISCARD"))
        client, _ = _make_client()
        df = pd.DataFrame({"a": ["1"]})
        assert client.fix_table(df, CANON, 1) is None

    def test_single_chunk(self, monkeypatch):
        rows = {"rows": [
            {"Date": "01/01/2024", "Description": "x", "Amount": "10.00"},
        ]}
        _install_fake_post(
            monkeypatch, lambda payload: _ok_response(json.dumps(rows))
        )
        client, _ = _make_client()
        df = pd.DataFrame({"a": ["01/01/2024 x 10.00"]})
        fixed = client.fix_table(df, CANON, 1)
        assert list(fixed.columns) == CANON
        assert fixed.loc[0, "Amount"] == "10.00"

    def test_multi_chunk_no_rows_dropped(self, monkeypatch):
        # Table bigger than two chunks must be split into multiple requests
        n = CHUNK_ROWS * 2 + 25
        seen_prompts = []

        def handler(payload):
            prompt = payload["messages"][0]["content"]
            seen_prompts.append(prompt)
            start = len(seen_prompts) - 1
            rows = {"rows": [
                {"Date": f"2024-01-{(start * CHUNK_ROWS + i) % 28 + 1:02d}",
                 "Description": f"row {start * CHUNK_ROWS + i}",
                 "Amount": "1.00"}
                for i in range(min(CHUNK_ROWS, n - start * CHUNK_ROWS))
            ]}
            return _ok_response(json.dumps(rows))

        _install_fake_post(monkeypatch, handler)
        client, _ = _make_client()

        df = pd.DataFrame({"raw": [f"r{i}" for i in range(n)]})
        fixed = client.fix_table(df, CANON, 1)
        assert len(fixed) == n                     # nothing dropped
        assert len(seen_prompts) == 4              # 20 + 20 + 20 + 5
        assert fixed.iloc[-1]["Description"] == f"row {n - 1}"

    def test_parse_failure_falls_back_to_padding(self, monkeypatch):
        _install_fake_post(
            monkeypatch, lambda payload: _ok_response("not json at all")
        )
        client, logs = _make_client()
        df = pd.DataFrame({"raw": ["a", "b"]})
        fixed = client.fix_table(df, CANON, 1)
        # Fallback keeps original rows padded to the schema
        assert list(fixed.columns) == CANON
        assert len(fixed) == 2
