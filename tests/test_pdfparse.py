"""Unit tests for PaddleOCR-VL result parsing helpers (no paddleocr needed)."""

import pandas as pd
import pytest

from app import pdfparse
from app.pdfparse import _block_value, _html_to_df, _result_payload


def test_html_to_df():
    html = (
        "<table>"
        "<tr><th>Date</th><th>Description</th><th>Amount</th></tr>"
        "<tr><td>01/01/2024</td><td>Salary</td><td>100.00</td></tr>"
        "</table>"
    )
    df = _html_to_df(html)
    assert df is not None
    assert list(df.columns) == ["Date", "Description", "Amount"]
    assert df.loc[0, "Description"] == "Salary"


def test_html_to_df_empty():
    assert _html_to_df("") is None
    assert _html_to_df(None) is None


def test_result_payload_from_json_wrapper():
    res = {
        "res": {
            "page_index": 0,
            "parsing_res_list": [
                {"block_label": "table", "block_content": "<table></table>"}
            ],
        }
    }
    payload = _result_payload(res)
    assert payload["page_index"] == 0
    assert payload["parsing_res_list"][0]["block_label"] == "table"


def test_result_payload_direct_dict():
    res = {"page_index": 2, "parsing_res_list": []}
    assert _result_payload(res)["page_index"] == 2


def test_block_value_dict_and_object():
    block = {"block_label": "table", "block_content": "x"}
    assert _block_value(block, "block_label", "label") == "table"
    assert _block_value(block, "block_content", "content") == "x"

    class Obj:
        label = "table"
        content = "y"

    obj = Obj()
    assert _block_value(obj, "block_label", "label") == "table"
    assert _block_value(obj, "block_content", "content") == "y"


class _FakePipeline:
    def __init__(self, pages, restructure_fails=False):
        self._pages = pages
        self._restructure_fails = restructure_fails
        self.restructured = False

    def predict(self, _path):
        return list(self._pages)

    def restructure_pages(self, res_list, merge_tables=True, relevel_titles=True,
                          concatenate_pages=False):
        self.restructured = True
        if self._restructure_fails:
            raise RuntimeError("boom")
        return res_list


def _page(page_index, html):
    return {"res": {
        "page_index": page_index,
        "parsing_res_list": [
            {"block_label": "table", "block_content": html}
        ],
    }}


def test_extract_tables_keeps_page_provenance_without_restructuring(monkeypatch):
    html = "<table><tr><th>Date</th><th>Amount</th></tr><tr><td>01/01/2024</td><td>10</td></tr></table>"
    fake = _FakePipeline([_page(0, html), _page(1, html)])
    monkeypatch.setattr(pdfparse, "_get_pipeline", lambda **kwargs: fake)
    tables = pdfparse.extract_tables(pdfparse.Path("x.pdf"), log=lambda _m: None)
    assert not fake.restructured
    assert [t.page_no for t in tables] == [1, 2]
    assert len(tables) == 2


def test_extract_tables_does_not_require_restructure_api(monkeypatch):
    html = "<table><tr><th>Date</th><th>Amount</th></tr><tr><td>01/01/2024</td><td>10</td></tr></table>"
    fake = _FakePipeline([_page(0, html), _page(1, html)], restructure_fails=True)
    monkeypatch.setattr(pdfparse, "_get_pipeline", lambda **kwargs: fake)
    tables = pdfparse.extract_tables(pdfparse.Path("x.pdf"), log=lambda _m: None)
    assert len(tables) == 2


def test_extract_tables_single_page_skips_restructure(monkeypatch):
    html = "<table><tr><th>Date</th><th>Amount</th></tr><tr><td>01/01/2024</td><td>10</td></tr></table>"
    fake = _FakePipeline([_page(0, html)])
    monkeypatch.setattr(pdfparse, "_get_pipeline", lambda **kwargs: fake)
    tables = pdfparse.extract_tables(pdfparse.Path("x.pdf"), log=lambda _m: None)
    assert not fake.restructured
    assert len(tables) == 1


def test_html_preserves_financial_strings_and_multiline():
    df = _html_to_df(
        '<table><tr><th>Reference</th><th>Description</th><th>Debit</th><th>Credit</th></tr>'
        '<tr><td>000012345678901234</td><td>UPI<br/>merchant</td><td>1,234.50</td><td></td></tr>'
        '<tr><td>NA</td><td>Fee</td><td>0.00</td><td></td></tr></table>'
    )
    assert df.loc[0, 'Reference'] == '000012345678901234'
    assert df.loc[0, 'Description'] == 'UPI\nmerchant'
    assert df.loc[0, 'Debit'] == '1,234.50'
    assert df.loc[1, 'Debit'] == '0.00'
    assert df.loc[1, 'Reference'] == 'NA'
    assert 'Credit' in df.columns


def test_multiple_html_tables_and_mislabelled_block():
    html = '<table><tr><td>01/01/2024</td><td>10.00</td></tr></table>'
    payload = {'parsing_res_list': [{'block_label': 'text', 'block_content': html + html}]}
    tables = pdfparse._parse_page(payload, 7)
    assert len(tables) == 2
    assert all(t.page_no == 7 for t in tables)
    assert tables[0].df.iloc[0, 1] == '10.00'


def test_html_spans_preserve_expanded_column_values():
    df = _html_to_df('<table><tr><th rowspan="2">Date</th><th colspan="2">Amounts</th></tr>'
                     '<tr><th>Debit</th><th>Credit</th></tr>'
                     '<tr><td>01/01/2024</td><td>001.00</td><td>100.00</td></tr></table>')
    assert df.shape == (1, 3)
    assert df.iloc[0].tolist() == ['01/01/2024', '001.00', '100.00']


def test_markdown_borderless_table():
    df = pdfparse._text_table('| Date | Description | Amount |\n|---|---|---|\n|01/01/2024|UPI merchant|10.00|')
    assert df is not None
    assert df.iloc[1].tolist() == ['01/01/2024', 'UPI merchant', '10.00']


def test_tab_separated_sparse_cells_keep_column_positions():
    df = pdfparse._text_table('Date\tDescription\tDebit\tCredit\n01/01/2024\tSalary\t\t100.00\n\tcontinued\t\t')
    assert df.iloc[1].tolist() == ['01/01/2024', 'Salary', '', '100.00']
    assert df.iloc[2].tolist() == ['', 'continued', '', '']


def test_unparsed_page_is_reported(monkeypatch):
    fake = _FakePipeline([{'page_index': 0, 'parsing_res_list': []}])
    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: fake)
    monkeypatch.setattr(pdfparse, '_recover_page', lambda *args: [])
    messages = []
    assert pdfparse.extract_tables(pdfparse.Path('x.pdf'), messages.append) == []
    assert any('WARNING' in msg and 'page 1' in msg for msg in messages)


def test_missing_layout_table_uses_same_model_recovery(monkeypatch):
    fake = _FakePipeline([{'page_index': 0, 'parsing_res_list': []}])
    recovered = pdfparse.ExtractedTable(1, pd.DataFrame([['01/01/2024', '10.00']]), recovered=True)
    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: fake)
    monkeypatch.setattr(pdfparse, '_recover_page', lambda *args: [recovered])
    assert pdfparse.extract_tables(pdfparse.Path('x.pdf'), lambda msg: None) == [recovered]


def test_single_space_rows_with_explicit_amount_balance_schema():
    df = pdfparse._text_table('Date Description Amount Balance\n01/01/2024 Coffee shop 10.00 990.00\n02/01/2024 Salary payment 100.00 1,090.00')
    assert list(df.columns) == ['Date', 'Description', 'Amount', 'Balance']
    assert df.iloc[0].tolist() == ['01/01/2024', 'Coffee shop', '10.00', '990.00']
    assert df.iloc[1, 3] == '1,090.00'


def test_single_space_sparse_debit_credit_never_guessed():
    content = 'Date Description Debit Credit Balance\n01/01/2024 Salary 100.00 1,100.00'
    assert pdfparse._text_table(content) is None
    tables = pdfparse._parse_page({'parsing_res_list': [{'block_label': 'text', 'block_content': content}]}, 2)
    assert len(tables) == 1 and tables[0].unstructured
    assert tables[0].df['Source text'].tolist() == content.splitlines()


def test_fullpage_comparison_runs_even_when_layout_found_table(monkeypatch):
    html = '<table><tr><td>01/01/2024</td><td>10.00</td></tr></table>'
    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: _FakePipeline([_page(0, html)]))
    calls = []
    monkeypatch.setattr(pdfparse, '_recover_page', lambda pipeline, path, page: calls.append(page) or [])
    pdfparse.extract_tables(pdfparse.Path('x.pdf'), lambda msg: None)
    assert calls == [1]


def test_recovery_speed_toggle_keeps_missing_page_retries(monkeypatch):
    html = '<table><tr><td>01/01/2024</td><td>10.00</td></tr></table>'
    fake = _FakePipeline([_page(0, html), {'page_index': 1, 'parsing_res_list': []}])
    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: fake)
    monkeypatch.setattr(pdfparse, '_pdf_page_count', lambda path: 2)
    calls = []
    monkeypatch.setattr(pdfparse, '_recover_page', lambda pipeline, path, page: calls.append(page) or [])
    events = []
    tables = pdfparse.extract_tables(pdfparse.Path('x.pdf'), lambda msg: None,
                                     full_page_recovery=False, progress=events.append)
    assert calls == [2]
    assert len(tables) == 1
    assert events[-1]['missing_pages'] == [2]
    assert events[-1]['failed_pages'] == [2]
    assert events[-1]['processed_pages'] == 2
    assert events[-1]['covered_pages'] == 1
    assert events[-1]['recovery_attempts'] == 1


def test_midstream_failure_keeps_first_page_and_recovers_remaining(monkeypatch):
    html = '<table><tr><td>01/01/2024</td><td>10.00</td></tr></table>'

    class Interrupted:
        def predict(self, path):
            yield _page(0, html)
            raise RuntimeError('page renderer stopped')

    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: Interrupted())
    monkeypatch.setattr(pdfparse, '_pdf_page_count', lambda path: 3)
    calls = []

    def recover(pipeline, path, page):
        calls.append(page)
        return [pdfparse.ExtractedTable(page, pd.DataFrame([[f'0{page}/01/2024', '20.00']]), recovered=True)]

    monkeypatch.setattr(pdfparse, '_recover_page', recover)
    events, messages = [], []
    tables = pdfparse.extract_tables(pdfparse.Path('x.pdf'), messages.append,
                                     full_page_recovery=False, progress=events.append)
    assert calls == [2, 3]
    assert [table.page_no for table in tables] == [1, 2, 3]
    assert events[-1]['covered_pages'] == 3
    assert events[-1]['processed_pages'] == 3
    assert events[-1]['missing_pages'] == []
    assert any('interrupted' in message for message in messages)


def test_layout_refinement_flag_reaches_model_configuration(monkeypatch):
    configurations = []
    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: configurations.append(kwargs) or _FakePipeline([]))
    pdfparse.extract_tables(pdfparse.Path('x.pdf'), lambda msg: None, use_layout_deform=False)
    assert configurations == [{'use_layout_deform': False}]


def test_native_pdf_evidence_retained_and_missing_dates_flagged(monkeypatch, tmp_path):
    path = tmp_path / 'native.pdf'
    path.write_bytes(b'fixture')
    html = '<table><tr><td>01/01/2024</td><td>10.00</td></tr></table>'
    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: _FakePipeline([_page(0, html)]))
    monkeypatch.setattr(pdfparse, '_pdf_page_count', lambda path: 1)
    monkeypatch.setattr(pdfparse, '_native_page_text', lambda path: {1: '01/01/2024 Paid 10.00\n02/01/2024 Missing 20.00'})
    messages = []
    tables = pdfparse.extract_tables(path, messages.append, full_page_recovery=False)
    assert any(table.unstructured and table.df['Region'].iloc[0] == 'native PDF text' for table in tables)
    assert any('absent from structured extraction' in message for message in messages)


@pytest.mark.parametrize('torch_installed', [True, False])
def test_model_initialization_never_inserts_or_replaces_torch(monkeypatch, torch_installed):
    import sys
    from types import ModuleType

    torch = ModuleType('torch')
    if torch_installed:
        monkeypatch.setitem(sys.modules, 'torch', torch)
    else:
        monkeypatch.delitem(sys.modules, 'torch', raising=False)
    paddle = ModuleType('paddle')
    paddle.Tensor = type('Tensor', (), {})
    paddleocr = ModuleType('paddleocr')
    expected = object()
    paddleocr.PaddleOCRVL = lambda **kwargs: expected
    monkeypatch.setitem(sys.modules, 'paddle', paddle)
    monkeypatch.setitem(sys.modules, 'paddleocr', paddleocr)
    monkeypatch.setattr(pdfparse, '_pipeline', None)
    monkeypatch.setattr(pdfparse, '_pipeline_layout_deform', None)
    monkeypatch.setattr(pdfparse, '_make_paddlex_init_idempotent', lambda: None)
    monkeypatch.setattr(pdfparse, '_patch_doc_vlm_fp16', lambda: None)
    assert pdfparse._get_pipeline() is expected
    if torch_installed:
        assert sys.modules['torch'] is torch
    else:
        assert 'torch' not in sys.modules


def test_initialization_error_retains_cause_and_full_traceback(monkeypatch):
    failure = AttributeError("'NoneType' object has no attribute 'Tensor'")

    def broken_dependency(**kwargs):
        raise failure

    monkeypatch.setattr(pdfparse, '_get_pipeline', broken_dependency)
    monkeypatch.setattr(pdfparse, '_pdf_page_count', lambda path: 11)
    messages, events = [], []
    with pytest.raises(pdfparse.PaddleInitializationError) as raised:
        pdfparse.extract_tables(pdfparse.Path('x.pdf'), messages.append, progress=events.append)
    assert raised.value.__cause__ is failure
    assert any('Traceback (most recent call last)' in message and 'broken_dependency' in message for message in messages)
    assert events[-1]['stage'] == 'error'
    assert events[-1]['error_origin'] == 'model_initialization'
    assert events[-1]['processed_pages'] == 0


def test_lazy_dependency_failure_at_zero_pages_does_not_retry_document(monkeypatch):
    failure = AttributeError("'NoneType' object has no attribute 'Tensor'")

    class BrokenRuntime:
        def predict(self, path):
            raise failure

    monkeypatch.setattr(pdfparse, '_get_pipeline', lambda **kwargs: BrokenRuntime())
    monkeypatch.setattr(pdfparse, '_pdf_page_count', lambda path: 11)
    retries = []
    monkeypatch.setattr(pdfparse, '_recover_page', lambda *args: retries.append(args))
    messages, events = [], []
    with pytest.raises(pdfparse.PaddleInitializationError) as raised:
        pdfparse.extract_tables(pdfparse.Path('x.pdf'), messages.append, progress=events.append)
    assert raised.value.__cause__ is failure
    assert retries == []
    assert events[-1]['processed_pages'] == 0
    assert events[-1]['error_origin'] == 'model_initialization'
    assert any('layout/OCR failure traceback' in message for message in messages)
