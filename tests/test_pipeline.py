"""Unit tests for the deterministic pipeline (no network, no paddleocr)."""

import numpy as np
import pandas as pd
import pytest

from app.pipeline import (
    _clean_raw_df,
    _try_split_merged_columns,
    align_columns_to_schema,
    dedup_columns,
    extract_canonical_headers,
    pad_to_schema,
    score_row_as_header,
    table_matches_schema,
)

CANONICAL = ["Date", "Description", "Debit", "Credit", "Balance"]


# ── score_row_as_header ──────────────────────────────────────────

class TestScoreRowAsHeader:
    def test_real_header(self):
        row = pd.Series(["Date", "Narration", "Cheque No", "Withdrawal", "Deposit", "Balance"])
        assert score_row_as_header(row) > 0.55

    def test_data_row(self):
        row = pd.Series(["01/01/2024", "SALARY CREDIT ABC CORP", "5000.00", "UTR1234567890"])
        assert score_row_as_header(row) < 0.40

    def test_empty_row(self):
        assert score_row_as_header(pd.Series(["", None, "nan"])) == 0.0

    def test_amounts_push_against_header(self):
        row = pd.Series(["Date", "123.45", "Description", "9,999.00"])
        assert score_row_as_header(row) < 0.5


# ── align_columns_to_schema ──────────────────────────────────────

class TestAlignColumns:
    def test_exact_match(self):
        df = pd.DataFrame({
            "Date": ["01/01/2024"], "Description": ["x"],
            "Debit": ["10.00"], "Credit": ["20.00"], "Balance": ["30.00"],
        })
        aligned, ok = align_columns_to_schema(df, CANONICAL)
        assert ok
        assert list(aligned.columns) == CANONICAL
        assert aligned.loc[0, "Date"] == "01/01/2024"

    def test_fuzzy_match(self):
        df = pd.DataFrame({
            "Txn Date": ["01/01/2024"], "Narration": ["x"],
            "Withdrawal Amt": ["10.00"], "Deposit Amt": ["20.00"], "Closing Bal": ["30.00"],
        })
        aligned, ok = align_columns_to_schema(df, CANONICAL)
        assert ok
        assert aligned.loc[0, "Description"] == "x"

    def test_positional_when_counts_match(self):
        # Unrecognisable names but same count → positional fallback
        df = pd.DataFrame({
            "c1": ["01/01/2024"], "c2": ["x"],
            "c3": ["10.00"], "c4": ["20.00"], "c5": ["30.00"],
        })
        aligned, ok = align_columns_to_schema(df, CANONICAL)
        assert ok
        assert list(aligned.columns) == CANONICAL

    def test_missing_columns_padded_nan(self):
        # 3 of 5 canonical columns match → 0.6 coverage ≥ 0.5 → ok
        df = pd.DataFrame({
            "Date": ["01/01/2024"], "Description": ["x"], "Balance": ["30.00"],
        })
        aligned, ok = align_columns_to_schema(df, CANONICAL)
        assert ok
        assert pd.isna(aligned.loc[0, "Debit"])

    def test_low_coverage_fails(self):
        df = pd.DataFrame({"zzz": ["1"], "qqq": ["2"]})
        _, ok = align_columns_to_schema(df, CANONICAL)
        assert not ok

    def test_merged_amount_dr_cr_split(self):
        # 4 raw cols, 5 canonical → merged-split path
        df = pd.DataFrame({
            "Tran Date": ["01/01/2024", "02/01/2024"],
            "Description": ["Salary", "ATM"],
            "Amount": ["1500.00 CR", "200.00 DR"],
            "Balance": ["3000.00", "2800.00"],
        })
        aligned, ok = align_columns_to_schema(df, CANONICAL)
        assert ok
        # Type column was created by the split
        assert "Credit" in aligned.columns or "Type" in aligned.columns

    def test_merged_date_description_split(self):
        canonical = ["Date", "Description", "Amount", "Balance"]
        df = pd.DataFrame({
            "Info": ["01/01/2024 Salary credit", "02/01/2024 ATM withdrawal"],
            "Amount": ["100.00", "50.00"],
            "Balance": ["1000.00", "950.00"],
        })
        aligned, ok = align_columns_to_schema(df, canonical)
        assert ok
        assert aligned.loc[0, "Date"] == "01/01/2024"
        assert aligned.loc[0, "Description"] == "Salary credit"


# ── _clean_raw_df ────────────────────────────────────────────────

class TestCleanRawDf:
    def test_drops_empty_rows_and_cols(self):
        df = pd.DataFrame({"a": [1, None], "b": [None, None], "c": [3, 4]})
        cleaned = _clean_raw_df(df)
        assert list(cleaned.columns) == ["a", "c"]
        assert len(cleaned) == 2

    def test_dedups_columns(self):
        df = pd.DataFrame([["x", "y"]], columns=["A", "A"])
        cleaned = _clean_raw_df(df)
        assert list(cleaned.columns) == ["A", "A_1"]

    def test_blanks_named_unnamed(self):
        df = pd.DataFrame([["x"]], columns=[""])
        cleaned = _clean_raw_df(df)
        assert list(cleaned.columns) == ["Unnamed"]


# ── table_matches_schema ─────────────────────────────────────────

class TestTableMatchesSchema:
    def test_overlapping_columns_match(self):
        df = pd.DataFrame({"DATE": [], "DESCRIPTION": [], "BALANCE": []})
        assert table_matches_schema(df, CANONICAL)

    def test_garbage_table_no_match(self):
        df = pd.DataFrame({"foo": ["abc"], "bar": ["def"]})
        assert not table_matches_schema(df, CANONICAL)


# ── misc helpers ─────────────────────────────────────────────────

def test_extract_canonical_headers_from_row0():
    # Extractor used a data row as header; real header sits in row 0
    df = pd.DataFrame(
        [["Date", "Narration", "Debit", "Credit", "Balance"],
         ["01/01/2024", "x", "1", "2", "3"]],
        columns=["01/01/2024", "x", "1", "2", "3"],
    )
    headers = extract_canonical_headers(df)
    assert headers == ["Date", "Narration", "Debit", "Credit", "Balance"]


def test_dedup_columns():
    assert dedup_columns(["A", "B", "A", "A"]) == ["A", "B", "A_1", "A_2"]


def test_pad_to_schema():
    df = pd.DataFrame({"A": [1]})
    padded = pad_to_schema(df, ["A", "B"])
    assert list(padded.columns) == ["A", "B"]
    assert pd.isna(padded.loc[0, "B"])
