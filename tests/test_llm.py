"""Tests for the LLM layer: JSON extraction, retry/switch policy, chunking.

Uses a fake generate_content backend — no network, no google-genai needed
for the policy tests (the real SDK is imported lazily inside GemmaClient).
A stub google.genai module is injected so _generate_once's imports work.
"""

import json
import sys
import types

import pandas as pd
import pytest

from app.llm import (
    CHUNK_ROWS,
    LLMConfigError,
    LLMExhaustedError,
    GemmaClient,
    _extract_json_object,
    _parse_retry_delay,
)


# ══════════════════════════════════════════════════════════════════
#  Stub google.genai so GemmaClient imports succeed without the SDK
# ══════════════════════════════════════════════════════════════════

class _FakeAPIError(Exception):
    def __init__(self, code, details=None, message=""):
        super().__init__(message or f"fake {code}")
        self.code = code
        self.details = details
        self.message = message


def _install_fake_genai(monkeypatch, raises=None, response_text=""):
    """Install a fake google.genai with controllable behaviour."""
    fake_errors = types.ModuleType("google.genai.errors")
    fake_errors.APIError = _FakeAPIError

    fake_types = types.ModuleType("google.genai.types")

    class _Cfg:
        def __init__(self, **kw):
            pass

    fake_types.GenerateContentConfig = _Cfg
    fake_types.HttpOptions = _Cfg
    fake_types.HttpRetryOptions = _Cfg

    class _Models:
        def generate_content(self, model, contents, config=None):
            if raises:
                err = raises(model)
                if err:
                    raise err
            resp = types.SimpleNamespace(text=response_text)
            return resp

    class _Chat:
        def __init__(self, response_text):
            self._response_text = response_text

        def send_message(self, prompt, config=None):
            if raises:
                err = raises("")
                if err:
                    raise err
            return types.SimpleNamespace(text=self._response_text)

    class _Chats:
        def __init__(self, response_text):
            self._response_text = response_text

        def create(self, model):
            return _Chat(self._response_text)

    class _Client:
        def __init__(self, api_key=None, http_options=None):
            self.models = _Models()
            self.chats = _Chats(response_text)

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _Client
    fake_genai.types = fake_types
    fake_genai.errors = fake_errors

    pkg = types.ModuleType("google")
    pkg.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", pkg)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setitem(sys.modules, "google.genai.errors", fake_errors)
    return fake_genai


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
        return _FakeAPIError(429, details={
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

    def test_missing_returns_none(self):
        assert _parse_retry_delay(_FakeAPIError(429, details={"error": {}})) is None
        assert _parse_retry_delay(_FakeAPIError(429)) is None


# ══════════════════════════════════════════════════════════════════
#  Retry / switch policy
# ══════════════════════════════════════════════════════════════════

def _make_client(logs=None):
    logs = logs if logs is not None else []
    return GemmaClient("test-key", log=logs.append), logs


class TestGeneratePolicy:
    def test_success_first_try(self, monkeypatch):
        _install_fake_genai(monkeypatch, response_text="hello")
        client, logs = _make_client()
        assert client.generate("prompt") == "hello"
        assert client.current_model == "gemma-4-31b-it"

    def test_transient_429_retries_and_stays(self, monkeypatch):
        calls = {"n": 0}

        def raises(model):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeAPIError(429, details={
                    "error": {"details": [{
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "1s",
                    }]}
                })
            return None

        _install_fake_genai(monkeypatch, raises=raises, response_text="ok")
        client, logs = _make_client()
        monkeypatch.setattr("time.sleep", lambda s: None)
        assert client.generate("p") == "ok"
        assert calls["n"] == 2
        assert client.current_model == "gemma-4-31b-it"   # no switch
        assert any("rate limit" in l for l in logs)

    def test_long_retry_delay_switches_model(self, monkeypatch):
        calls = {"n": 0}

        def raises(model):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeAPIError(429, details={
                    "error": {"details": [{
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "3600s",
                    }]}
                })
            return None

        _install_fake_genai(monkeypatch, raises=raises, response_text="ok")
        client, logs = _make_client()
        assert client.generate("p") == "ok"
        assert client.current_model == "gemma-4-26b-a4b-it"   # switched
        assert any("switching" in l for l in logs)

    def test_quota_wording_without_retry_delay_switches(self, monkeypatch):
        calls = {"n": 0}

        def raises(model):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeAPIError(
                    429,
                    details={"error": {}},
                    message="You exceeded your quota. Requests per day limit reached.",
                )
            return None

        _install_fake_genai(monkeypatch, raises=raises, response_text="ok")
        client, _ = _make_client()
        assert client.generate("p") == "ok"
        assert client.current_model == "gemma-4-26b-a4b-it"

    def test_exhausted_all_models_raises(self, monkeypatch):
        def raises(model):
            return _FakeAPIError(
                429,
                details={"error": {}},
                message="Quota exceeded for the day",
            )

        _install_fake_genai(monkeypatch, raises=raises)
        client, _ = _make_client()
        with pytest.raises(LLMExhaustedError):
            client.generate("p")

    def test_bad_key_raises_config_error(self, monkeypatch):
        def raises(model):
            return _FakeAPIError(403, message="API key not valid")

        _install_fake_genai(monkeypatch, raises=raises)
        client, _ = _make_client()
        with pytest.raises(LLMConfigError):
            client.generate("p")

    def test_server_error_backoff_then_success(self, monkeypatch):
        calls = {"n": 0}

        def raises(model):
            calls["n"] += 1
            if calls["n"] <= 2:
                return _FakeAPIError(503, message="unavailable")
            return None

        _install_fake_genai(monkeypatch, raises=raises, response_text="ok")
        client, logs = _make_client()
        monkeypatch.setattr("time.sleep", lambda s: None)
        assert client.generate("p") == "ok"
        assert any("server error" in l for l in logs)


# ══════════════════════════════════════════════════════════════════
#  fix_table: chunking + DISCARD
# ══════════════════════════════════════════════════════════════════

CANON = ["Date", "Description", "Amount"]


class TestFixTable:
    def test_discard(self, monkeypatch):
        _install_fake_genai(monkeypatch, response_text="DISCARD")
        client, _ = _make_client()
        df = pd.DataFrame({"a": ["1"]})
        assert client.fix_table(df, CANON, 1) is None

    def test_single_chunk(self, monkeypatch):
        rows = {"rows": [
            {"Date": "01/01/2024", "Description": "x", "Amount": "10.00"},
        ]}
        _install_fake_genai(monkeypatch, response_text=json.dumps(rows))
        client, _ = _make_client()
        df = pd.DataFrame({"a": ["01/01/2024 x 10.00"]})
        fixed = client.fix_table(df, CANON, 1)
        assert list(fixed.columns) == CANON
        assert fixed.loc[0, "Amount"] == "10.00"

    def test_multi_chunk_no_rows_dropped(self, monkeypatch):
        # Table bigger than two chunks must be split into multiple requests
        n = CHUNK_ROWS * 2 + 25
        seen_prompts = []

        class _Chat:
            def __init__(self):
                pass

            def send_message(self, prompt, config=None):
                seen_prompts.append(prompt)
                # Echo back CHUNK_ROWS rows per call in the right order
                start = len(seen_prompts) - 1
                rows = {"rows": [
                    {"Date": f"2024-01-{(start * CHUNK_ROWS + i) % 28 + 1:02d}",
                     "Description": f"row {start * CHUNK_ROWS + i}",
                     "Amount": "1.00"}
                    for i in range(min(CHUNK_ROWS, n - start * CHUNK_ROWS))
                ]}
                return types.SimpleNamespace(text=json.dumps(rows))

        class _Chats:
            def create(self, model):
                return _Chat()

        class _Client:
            def __init__(self, api_key=None, http_options=None):
                self.chats = _Chats()

        # Manually install a fake google.genai with custom Chat behavior
        fake_types = types.ModuleType("google.genai.types")
        class _Cfg:
            def __init__(self, **kw):
                pass
        fake_types.GenerateContentConfig = _Cfg
        fake_types.HttpOptions = _Cfg
        fake_types.HttpRetryOptions = _Cfg

        fake_errors = types.ModuleType("google.genai.errors")
        fake_errors.APIError = _FakeAPIError

        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = _Client
        fake_genai.types = fake_types
        fake_genai.errors = fake_errors

        pkg = types.ModuleType("google")
        pkg.genai = fake_genai
        monkeypatch.setitem(sys.modules, "google", pkg)
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
        monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
        monkeypatch.setitem(sys.modules, "google.genai.errors", fake_errors)

        client, _ = _make_client()
        # client._client is None initially; _get_client() will create using our fake

        df = pd.DataFrame({"raw": [f"r{i}" for i in range(n)]})
        fixed = client.fix_table(df, CANON, 1)
        assert len(fixed) == n                     # nothing dropped
        assert len(seen_prompts) == 4              # 20 + 20 + 20 + 5
        assert fixed.iloc[-1]["Description"] == f"row {n - 1}"

    def test_parse_failure_falls_back_to_padding(self, monkeypatch):
        _install_fake_genai(monkeypatch, response_text="not json at all")
        client, logs = _make_client()
        df = pd.DataFrame({"raw": ["a", "b"]})
        fixed = client.fix_table(df, CANON, 1)
        # Fallback keeps original rows padded to the schema
        assert list(fixed.columns) == CANON
        assert len(fixed) == 2
