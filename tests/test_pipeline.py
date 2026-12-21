"""Unit tests for the deterministic pipeline (no network, no paddleocr)."""

import numpy as np
import pandas as pd
import pytest

from app.pipeline import (
    _clean_raw_df,
    _try_split_merged_columns,
    align_columns_to_schema,
    compile_tables,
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
    def test_retains_empty_columns_for_sparse_statement_alignment(self):
        df = pd.DataFrame({"a": [1, None], "b": [None, None], "c": [3, 4]})
        cleaned = _clean_raw_df(df)
        assert list(cleaned.columns) == ["a", "b", "c"]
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


def test_fast_marks_unmatched_sparse_rows_without_changing_deterministic_values():
    from app.pdfparse import ExtractedTable
    source = pd.DataFrame([["01/01/2024", "Salary", "100.00", "900.00"]],
                          columns=["Date", "Description", "Amount", "Balance"])
    sparse = pd.DataFrame([["02/01/2024", "850.00", "50.00"]],
                          columns=["Date", "Balance", "Unknown"])
    result = compile_tables([ExtractedTable(1, source), ExtractedTable(2, sparse)])
    assert result.attrs["llm_suspect_rows"] == [1]
    assert result.loc[1, "Unknown"] == "50.00"
    assert pd.isna(result.loc[1, "Amount"])


def test_alias_alignment_never_overwrites_credit_with_debit():
    df = pd.DataFrame([['900.00', '01/01/2024', '20.00', 'x', '100.00']],
                      columns=['Closing Bal', 'Txn Date', 'Deposit Amt', 'Narration', 'Withdrawal Amt'])
    aligned, ok = align_columns_to_schema(df, CANONICAL)
    assert ok
    assert aligned.loc[0, 'Debit'] == '100.00'
    assert aligned.loc[0, 'Credit'] == '20.00'
    assert aligned.loc[0, 'Balance'] == '900.00'


def test_merged_column_split_keeps_exact_signed_amount_and_all_rows():
    df = pd.DataFrame({'Date': ['01/01/2024', '02/01/2024'],
                       'Description': ['salary', 'ATM'],
                       'Amount': ['1,500.00 CR', '200.00 DR'],
                       'Balance': ['3,000.00', '2,800.00']})
    aligned, ok = align_columns_to_schema(df, CANONICAL)
    assert ok and len(aligned) == 2
    assert aligned['Credit'].fillna('').tolist() == ['1,500.00', '']
    assert aligned['Debit'].fillna('').tolist() == ['', '200.00']
    assert aligned['Balance'].tolist() == ['3,000.00', '2,800.00']


def test_multipage_sparse_rows_continuation_and_recovery_overlap():
    from app.pdfparse import ExtractedTable
    first = pd.DataFrame([
        ['01/01/2024', 'Transfer', '10.00', '', '990.00'],
        ['01/01/2024', 'Transfer', '10.00', '', '990.00'],
    ], columns=CANONICAL)
    second = pd.DataFrame([
        ['', 'continued narration', '', '', ''],
        ['02/01/2024', 'Salary', '', '100.00', '1,090.00'],
        ['', 'undated charge', '2.50', '', '1,087.50'],
        ['Date', 'Description', 'Debit', 'Credit', 'Balance'],
    ])
    recovery = pd.DataFrame([
        ['02/01/2024', 'Salary', '', '100.00', '1,090.00'],
        ['03/01/2024', 'Missed by layout', '0.50', '', '1,087.00'],
    ], columns=CANONICAL)
    result = compile_tables([ExtractedTable(1, first), ExtractedTable(2, second),
                             ExtractedTable(2, recovery, recovered=True)])
    assert list(result.columns) == CANONICAL
    assert len(result) == 5
    assert result['Debit'].fillna('').tolist() == ['10.00', '10.00', '', '2.50', '0.50']
    assert result['Credit'].fillna('').tolist() == ['', '', '100.00', '', '']
    assert result.loc[1, 'Description'] == 'Transfer\ncontinued narration'
    assert result.loc[4, 'Balance'] == '1,087.00'


def test_sparse_named_credit_column_keeps_debit_position():
    from app.pdfparse import ExtractedTable
    df = pd.DataFrame([['01/01/2024', 'Cash', '', '100.00', '900.00']], columns=CANONICAL)
    result = compile_tables([ExtractedTable(1, df)])
    assert len(result) == 1
    assert pd.isna(result.loc[0, 'Debit'])
    assert result.loc[0, 'Credit'] == '100.00'


def test_unmatched_source_columns_are_preserved():
    df = pd.DataFrame({'Date': ['01/01/2024'], 'Description': ['x'],
                       'Debit': ['1.00'], 'Balance': ['9.00'], 'Audit ref': ['00001']})
    aligned, ok = align_columns_to_schema(df, CANONICAL)
    assert ok
    assert aligned.loc[0, 'Audit ref'] == '00001'


def test_recovery_preserves_excess_identical_transactions():
    from app.pdfparse import ExtractedTable
    row = ['01/01/2024', 'Cash', '10.00', '', '90.00']
    result = compile_tables([ExtractedTable(1, pd.DataFrame([row], columns=CANONICAL)),
                             ExtractedTable(1, pd.DataFrame([row, row], columns=CANONICAL), recovered=True)])
    assert len(result) == 2
    assert result['Debit'].tolist() == ['10.00', '10.00']


def test_recovery_restores_missing_transaction_in_page_order():
    from app.pdfparse import ExtractedTable
    rows = [['01/01/2024', 'First', '10.00', '', '90.00'],
            ['02/01/2024', 'Missing', '20.00', '', '70.00'],
            ['03/01/2024', 'Last', '30.00', '', '40.00']]
    result = compile_tables([ExtractedTable(1, pd.DataFrame([rows[0], rows[2]], columns=CANONICAL)),
                             ExtractedTable(1, pd.DataFrame(rows, columns=CANONICAL), recovered=True)])
    assert result['Description'].tolist() == ['First', 'Missing', 'Last']


def test_recovery_conflicting_amount_is_reviewed_without_double_counting():
    from app.pdfparse import ExtractedTable
    row = ['01/01/2024', 'Cash', '10.00', '', '90.00']
    conflict = ['01/01/2024', 'Cash', '70.00', '', '90.00']
    messages = []
    result = compile_tables([ExtractedTable(1, pd.DataFrame([row], columns=CANONICAL)),
                             ExtractedTable(1, pd.DataFrame([row, conflict], columns=CANONICAL), recovered=True)],
                            log=messages.append)
    assert len(result) == 1
    assert result.loc[0, 'Debit'] == '10.00'
    assert any('conflicting' in msg and '70.00' in msg for msg in messages)


def test_unaligned_financial_text_is_preserved_for_review():
    from app.pdfparse import ExtractedTable
    messages = []
    result = compile_tables([ExtractedTable(1, pd.DataFrame({'Source text': ['01/01/2024 Salary 100.00']}),
                                           unstructured=True)], log=messages.append)
    assert result.empty
    assert any('no aligned financial table' in msg for msg in messages)


def test_parentheses_and_indian_grouping_survive_dr_cr_split():
    df = pd.DataFrame({'Date': ['01/01/2024', '02/01/2024'],
                       'Description': ['Salary', 'Charge'],
                       'Amount': ['INR 1,23,456.00 CR', '(1,234.50) DR'],
                       'Balance': ['1,23,456.00', '1,22,221.50']})
    result, ok = align_columns_to_schema(df, CANONICAL)
    assert ok and len(result) == 2
    assert result.loc[0, 'Credit'] == 'INR 1,23,456.00'
    assert result.loc[1, 'Debit'] == '(1,234.50)'
    assert result['Balance'].tolist() == ['1,23,456.00', '1,22,221.50']


def test_equal_width_mixed_schema_never_moves_reference_into_credit():
    df = pd.DataFrame([['01/01/2024', 'Cash', '10.00', '90.00', '00001234']],
                      columns=['Date', 'Description', 'Debit', 'Balance', 'Audit reference'])
    result, ok = align_columns_to_schema(df, CANONICAL)
    assert ok
    assert pd.isna(result.loc[0, 'Credit'])
    assert result.loc[0, 'Audit reference'] == '00001234'
    assert result.loc[0, 'Balance'] == '90.00'
