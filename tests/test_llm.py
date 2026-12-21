"""Offline contract checks for optional external alignment; never call a service."""

import json

import pandas as pd
import pytest

from app.llm import LLMError, MODELS, VSLLMClient, _validate_rows, refine_table


def test_sparse_numeric_cell_can_fill_only_unambiguous_empty_amount():
    source = pd.DataFrame([["01/01/2024", "", "123.45"]], columns=["Date", "Amount", "Unnamed"])
    fixed = _validate_rows(source, [{"row_id": 0, "cells": ["01/01/2024", "123.45", ""]}], 0)
    assert fixed.loc[0, "Amount"] == "123.45"


@pytest.mark.parametrize("cells", [
    ["01/01/2024", "20.00", "10.00", "001234567890123456789"],
    ["01/01/2024", "11.00", "20.00", "001234567890123456789"],
    ["01/01/2024", "10.00", "20.00", "1234567890123456789"],
])
def test_existing_money_and_identifiers_cannot_change_or_swap(cells):
    source = pd.DataFrame([["01/01/2024", "10.00", "20.00", "001234567890123456789"]],
                          columns=["Date", "Debit", "Credit", "Account"])
    with pytest.raises(ValueError):
        _validate_rows(source, [{"row_id": 0, "cells": cells}], 0)


def test_ambiguous_debit_credit_move_rejected():
    source = pd.DataFrame([["", "", "10.00"]], columns=["Debit", "Credit", "Unnamed"])
    with pytest.raises(ValueError, match="ambiguous"):
        _validate_rows(source, [{"row_id": 0, "cells": ["10.00", "", ""]}], 0)


def test_rows_cannot_be_discarded_or_reordered():
    source = pd.DataFrame({"Amount": ["10.00", "20.00"]})
    with pytest.raises(ValueError, match="count"):
        _validate_rows(source, [], 0)
    with pytest.raises(ValueError, match="identity"):
        _validate_rows(source, [{"row_id": 1, "cells": ["20.00"]},
                                {"row_id": 0, "cells": ["10.00"]}], 0)


def test_follow_up_pass_uses_accepted_alignment_then_stops_on_no_change():
    source = pd.DataFrame([["", "123.45"]], columns=["Amount", "Unnamed"])
    source.attrs["llm_suspect_rows"] = [0]
    calls = []

    class Client:
        current_model = MODELS[0]

        def generate(self, prompt):
            payload = json.loads(prompt.splitlines()[-1])
            calls.append(payload)
            return json.dumps({"rows": [{"row_id": 0, "cells": ["123.45", ""]}]})

    fixed = refine_table(source, Client(), "fast", 3, lambda message: None, lambda event: None)
    assert fixed.loc[0, "Amount"] == "123.45"
    assert len(calls) == 2
    assert calls[1]["rows"][0]["cells"] == ["123.45", ""]


def test_fast_clean_rows_send_nothing():
    class Client:
        def generate(self, prompt):
            pytest.fail("Clean Fast table should never be sent")

    source = pd.DataFrame({"Amount": ["10.00"]})
    pd.testing.assert_frame_equal(refine_table(source, Client(), "fast", 1, lambda message: None,
                                             lambda event: None), source.astype(object))


def test_unsafe_chunk_retains_all_rows_and_records_rejection_reason():
    source = pd.DataFrame({"Amount": ["10.00", "20.00"]})
    notes = []
    class Client:
        current_model = MODELS[0]
        def generate(self, prompt):
            return '{"rows": []}'
    result = refine_table(source, Client(), "thorough", 1, notes.append, lambda event: None)
    pd.testing.assert_frame_equal(result, source.astype(object))
    assert any("Row count changed" in note for note in notes)
    assert all("10.00" not in note and "20.00" not in note for note in notes)


def test_quota_switch_preserves_original_routing_without_custom_endpoint(monkeypatch):
    calls = []

    class Response:
        headers = {}
        def __init__(self, code):
            self.status_code = code
            self.text = "daily quota" if code == 429 else ""
        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return Response(429 if len(calls) == 1 else 200)

    monkeypatch.setenv("VSLLM_BASE_URL", "https://untrusted.invalid")
    monkeypatch.setattr("app.llm.requests.post", post)
    client = VSLLMClient("private-key")
    assert client.generate("fixed task") == "ok"
    assert [call[1]["json"]["model"] for call in calls] == list(MODELS)
    assert all(call[0] == "https://vsllm.cc/v1/chat/completions" for call in calls)
    assert all(call[1]["allow_redirects"] is False for call in calls)


def test_api_error_does_not_echo_provider_body_or_key(monkeypatch):
    class Response:
        status_code = 401
        text = "private-key and statement contents"
        headers = {}
    monkeypatch.setattr("app.llm.requests.post", lambda *args, **kwargs: Response())
    with pytest.raises(LLMError) as exc:
        VSLLMClient("private-key").generate("fixed task")
    assert "private-key" not in str(exc.value)
    assert "statement contents" not in str(exc.value)
