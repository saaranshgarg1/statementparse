"""Unit tests for PaddleOCR-VL result parsing helpers (no paddleocr needed)."""

import pandas as pd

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


def test_extract_tables_restructures_multipage(monkeypatch):
    html = "<table><tr><th>Date</th><th>Amount</th></tr><tr><td>01/01/2024</td><td>10</td></tr></table>"
    fake = _FakePipeline([_page(0, html), _page(1, html)])
    monkeypatch.setattr(pdfparse, "_get_pipeline", lambda: fake)
    tables = pdfparse.extract_tables(pdfparse.Path("x.pdf"), log=lambda _m: None)
    assert fake.restructured
    assert [t.page_no for t in tables] == [1, 2]
    assert len(tables) == 2


def test_extract_tables_restructure_failure_falls_back(monkeypatch):
    html = "<table><tr><th>Date</th><th>Amount</th></tr><tr><td>01/01/2024</td><td>10</td></tr></table>"
    fake = _FakePipeline([_page(0, html), _page(1, html)], restructure_fails=True)
    monkeypatch.setattr(pdfparse, "_get_pipeline", lambda: fake)
    tables = pdfparse.extract_tables(pdfparse.Path("x.pdf"), log=lambda _m: None)
    assert len(tables) == 2


def test_extract_tables_single_page_skips_restructure(monkeypatch):
    html = "<table><tr><th>Date</th><th>Amount</th></tr><tr><td>01/01/2024</td><td>10</td></tr></table>"
    fake = _FakePipeline([_page(0, html)])
    monkeypatch.setattr(pdfparse, "_get_pipeline", lambda: fake)
    tables = pdfparse.extract_tables(pdfparse.Path("x.pdf"), log=lambda _m: None)
    assert not fake.restructured
    assert len(tables) == 1
