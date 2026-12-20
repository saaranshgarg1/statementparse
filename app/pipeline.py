"""Deterministic statement-table fixing pipeline.

Ported from the legacy v3 script in dump.py: header detection, column
alignment (exact → fuzzy → positional → merged-split), repeated-header
stripping, and schema sanity checks. All logging goes through an injected
callable so the layer stays UI-agnostic.
"""

from __future__ import annotations

import re
from typing import Callable

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process as fuzz_process

LogFn = Callable[[str], None]


def _noop_log(_msg: str) -> None:
    pass


# ══════════════════════════════════════════════════════════════════
#  Known financial column vocabulary & data regexes
# ══════════════════════════════════════════════════════════════════

FINANCIAL_HEADER_VOCAB = {
    # date/time
    "date", "dt", "value date", "posting date", "txn date", "trans date",
    "transaction date", "entry date",
    # reference / serial
    "sno", "s.no", "sr no", "sr. no", "serial", "serial no", "ref", "ref no",
    "ref.", "reference", "chq no", "cheque no", "cheque number", "utr",
    "transaction id", "txn id", "trans id", "instrument no", "voucher",
    # narrative / description
    "description", "desc", "narration", "particulars", "details",
    "remarks", "transaction details", "narrative",
    # money columns
    "debit", "dr", "dr.", "credit", "cr", "cr.", "withdrawal", "deposit",
    "amount", "amt", "transaction amount", "txn amount",
    "debit amount", "credit amount", "withdrawal amount", "deposit amount",
    # type flag
    "type", "dr/cr", "cr/dr", "transaction type", "txn type",
    # balance
    "balance", "bal", "closing balance", "running balance", "available balance",
    # misc
    "branch", "bank", "mode", "channel",
}

_RE_DATE = re.compile(
    r"""\b(
        \d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}
      | \d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2}
      | \d{1,2}[\s\-]?[A-Za-z]{3,9}[\s\-]?\d{2,4}
      | [A-Za-z]{3,9}[\s\-]\d{1,2}[\s,]\d{2,4}
    )\b""",
    re.VERBOSE,
)
_RE_AMOUNT = re.compile(
    r"""(?<!\w)(
        [\-\+]?\s*[\$£€₹₦₱]?\s*\d{1,3}(?:[,\s]\d{3})*(?:\.\d{1,4})?
      | \d+\.\d{1,4}
      | \d{4,}
    )(?!\w)""",
    re.VERBOSE,
)
_RE_DR_CR_FLAG = re.compile(r"\b(DR|CR|Cr|Dr|debit|credit|D|C)\b", re.IGNORECASE)
_RE_UTR = re.compile(r"\b[A-Z0-9]{10,25}\b")


# ══════════════════════════════════════════════════════════════════
#  Row classification
# ══════════════════════════════════════════════════════════════════

def _cell_score(cell: str) -> dict:
    c = str(cell).strip()
    return {
        "empty": c == "" or c.lower() in ("nan", "none", "-", "–"),
        "is_date": bool(_RE_DATE.search(c)),
        "is_amount": bool(_RE_AMOUNT.search(c)),
        "is_dr_cr": bool(_RE_DR_CR_FLAG.fullmatch(c.strip())),
        "is_utr": bool(_RE_UTR.fullmatch(c.strip())),
        "is_vocab": c.lower() in FINANCIAL_HEADER_VOCAB,
        "is_numeric": c.replace(",", "").replace(".", "").replace("-", "").strip().isdigit(),
        "char_count": len(c),
    }


def score_row_as_header(row: pd.Series, debug: bool = False) -> float:
    """Return [0, 1] probability that this row is a header. > 0.55 = header."""
    cells = [str(v) for v in row if str(v).strip() not in ("", "nan", "None")]
    if not cells:
        return 0.0
    ev_for = 0.0
    ev_against = 0.0
    for c in cells:
        s = _cell_score(c)
        if s["is_vocab"]:
            ev_for += 2.0
        if s["is_date"]:
            ev_against += 2.5
        if s["is_amount"]:
            ev_against += 2.0
        if s["is_numeric"]:
            ev_against += 1.5
        if s["is_dr_cr"] and len(cells) > 2:
            ev_against += 1.0
        if s["is_utr"]:
            ev_against += 1.5
        if (not s["is_date"] and not s["is_amount"] and not s["is_numeric"]
                and 2 <= s["char_count"] <= 25
                and re.match(r"^[A-Za-z\s\.\(\)/]+$", c)):
            ev_for += 0.5
    total = ev_for + ev_against
    if total == 0:
        return 0.5
    score = ev_for / total
    if debug:
        print(f"  hdr_score={score:.2f} for={ev_for:.1f} against={ev_against:.1f} cells={cells}")
    return score


def table_matches_schema(df: pd.DataFrame, canonical_cols: list[str],
                         min_vocab_overlap: float = 0.3) -> bool:
    """Rough sanity check: does this table look like a bank statement table?"""
    norm_can = {_normalise_col(c) for c in canonical_cols}
    norm_df = {_normalise_col(c) for c in df.columns}
    col_overlap = len(norm_df & norm_can) / max(len(norm_can), 1)
    if col_overlap >= min_vocab_overlap:
        return True

    sample_cells: list[str] = []
    for i in range(min(3, len(df))):
        sample_cells += [str(v).lower().strip() for v in df.iloc[i]]
    vocab_hits = sum(1 for c in sample_cells if c in FINANCIAL_HEADER_VOCAB)
    if vocab_hits / max(len(sample_cells), 1) >= 0.15:
        return True

    all_cells: list[str] = []
    for i in range(min(5, len(df))):
        all_cells += [str(v) for v in df.iloc[i]]
    data_hits = sum(
        1 for c in all_cells
        if _RE_DATE.search(c) or _RE_AMOUNT.search(c) or _RE_DR_CR_FLAG.search(c)
    )
    return data_hits / max(len(all_cells), 1) >= 0.20


# ══════════════════════════════════════════════════════════════════
#  Column alignment
# ══════════════════════════════════════════════════════════════════

def _normalise_col(name: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).strip()


def align_columns_to_schema(
    df: pd.DataFrame,
    canonical_cols: list[str],
    min_fuzzy_score: int = 72,
) -> tuple[pd.DataFrame, bool]:
    """Map df columns → canonical_cols. Returns (aligned_df, success_bool)."""
    norm_canonical = [_normalise_col(c) for c in canonical_cols]
    norm_df_cols = [_normalise_col(c) for c in df.columns]

    mapping: dict[str, str] = {}
    used_canonical: set[int] = set()

    # Pass 1: exact
    for i, dc in enumerate(norm_df_cols):
        for j, cc in enumerate(norm_canonical):
            if dc == cc and j not in used_canonical:
                mapping[df.columns[i]] = canonical_cols[j]
                used_canonical.add(j)
                break

    # Pass 2: fuzzy
    unresolved_df = [df.columns[i] for i, dc in enumerate(norm_df_cols)
                     if df.columns[i] not in mapping]
    unresolved_can = [canonical_cols[j] for j in range(len(canonical_cols))
                      if j not in used_canonical]

    for dc_orig in unresolved_df:
        dc = _normalise_col(dc_orig)
        best = fuzz_process.extractOne(
            dc,
            [_normalise_col(c) for c in unresolved_can],
            scorer=fuzz.token_set_ratio,
        )
        if best and best[1] >= min_fuzzy_score:
            matched_can = unresolved_can[best[2]]
            mapping[dc_orig] = matched_can
            used_canonical.add(canonical_cols.index(matched_can))
            unresolved_can.remove(matched_can)

    # Pass 3: positional
    if len(df.columns) == len(canonical_cols):
        for i, col in enumerate(df.columns):
            if col not in mapping:
                mapping[col] = canonical_cols[i]

    # Pass 4: try to split merged columns
    if len(df.columns) < len(canonical_cols):
        split_df = _try_split_merged_columns(df, canonical_cols)
        if split_df is not None:
            return split_df, True

    coverage = len(mapping) / max(len(canonical_cols), 1)
    if coverage < 0.5:
        return df, False

    result = pd.DataFrame(columns=canonical_cols)
    for df_col, can_col in mapping.items():
        result[can_col] = df[df_col].values
    for cc in canonical_cols:
        if cc not in result.columns:
            result[cc] = np.nan

    return result[canonical_cols], True


def _try_split_merged_columns(df: pd.DataFrame, canonical_cols: list[str]) -> pd.DataFrame | None:
    """Attempt to split merged columns (amount + DR/CR, date + description)."""
    new_df = df.copy()
    # Non-capturing variants for `str.contains` checks (captures warn in pandas)
    amount_dr_cr_probe = re.compile(
        r"(?:[\d,]+\.?\d*)\s*(?:DR|CR|Dr|Cr|debit|credit)", re.IGNORECASE
    )
    date_prefix_probe = re.compile(
        r"^(?:\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\s+.*"
    )
    amount_dr_cr_re = re.compile(
        r"([\d,]+\.?\d*)\s*(DR|CR|Dr|Cr|debit|credit)", re.IGNORECASE
    )
    date_prefix_re = re.compile(
        r"^(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\s+(.*)"
    )
    changed = False
    for col in list(new_df.columns):
        sample = new_df[col].dropna().astype(str).head(10)
        if sample.empty:
            continue
        if sample.str.contains(amount_dr_cr_probe, regex=True).mean() > 0.4:
            amt_col = _find_canonical_col(canonical_cols, ["amount", "debit", "credit"])
            typ_col = _find_canonical_col(canonical_cols, ["type", "dr/cr", "cr/dr"])
            if amt_col and typ_col:
                extracted = new_df[col].astype(str).str.extract(
                    r"([\d,]+\.?\d*)\s*(DR|CR|Dr|Cr|debit|credit)", flags=re.IGNORECASE
                )
                if extracted is not None and not extracted.empty:
                    new_df[amt_col] = extracted[0]
                    new_df[typ_col] = extracted[1]
                    new_df.drop(columns=[col], inplace=True)
                    changed = True
        elif sample.str.match(date_prefix_probe).mean() > 0.5:
            date_col = _find_canonical_col(canonical_cols, ["date", "dt", "value date"])
            desc_col = _find_canonical_col(canonical_cols, ["description", "narration", "particulars"])
            if date_col and desc_col:
                extracted = new_df[col].astype(str).str.extract(
                    r"^(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\s+(.*)"
                )
                if extracted is not None and not extracted.empty:
                    new_df[date_col] = extracted[0]
                    new_df[desc_col] = extracted[1]
                    new_df.drop(columns=[col], inplace=True)
                    changed = True
    return new_df if changed else None


def _find_canonical_col(canonical_cols: list[str], keywords: list[str]) -> str | None:
    for kw in keywords:
        for cc in canonical_cols:
            if kw in _normalise_col(cc):
                return cc
    return None


# ══════════════════════════════════════════════════════════════════
#  Raw table cleaning & canonical header extraction
# ══════════════════════════════════════════════════════════════════

def _clean_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Drop all-empty rows/cols, flatten MultiIndex columns, dedup col names."""
    df = df.copy()
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(map(str, c)).strip() for c in df.columns.values]
    df.columns = df.columns.astype(str)
    new_cols: list[str] = []
    seen: dict[str, int] = {}
    for col in df.columns:
        col = col.strip()
        if col == "" or col.lower() == "nan":
            col = "Unnamed"
        if col in seen:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            new_cols.append(col)
    df.columns = new_cols
    df.reset_index(drop=True, inplace=True)
    return df


def extract_canonical_headers(first_df: pd.DataFrame) -> list[str]:
    """Robustly extract canonical column names from the schema-source table."""
    col_row = pd.Series(first_df.columns.tolist())
    col_score = score_row_as_header(col_row)
    if col_score >= 0.50:
        return first_df.columns.tolist()
    if len(first_df) > 0:
        row0_score = score_row_as_header(first_df.iloc[0])
        if row0_score >= 0.55:
            return [h.strip() for h in first_df.iloc[0].astype(str).tolist()]
    return first_df.columns.tolist()


def dedup_columns(cols: list[str]) -> list[str]:
    """Strip + dedup column names, appending _1, _2… to repeats."""
    seen: dict[str, int] = {}
    deduped: list[str] = []
    for c in cols:
        c = str(c).strip()
        if c in seen:
            seen[c] += 1
            deduped.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            deduped.append(c)
    return deduped


# ══════════════════════════════════════════════════════════════════
#  Per-table processing
# ══════════════════════════════════════════════════════════════════

def pad_to_schema(df: pd.DataFrame, canonical_cols: list[str]) -> pd.DataFrame:
    """Add missing canonical columns as NaN; drop extra columns."""
    for cc in canonical_cols:
        if cc not in df.columns:
            df[cc] = np.nan
    return df[canonical_cols]


def process_table(
    raw_df: pd.DataFrame,
    canonical_cols: list[str],
    table_idx: int,
    is_first: bool,
    force_llm: bool,
    llm_client,               # VSLLMClient | None (duck-typed: .fix_table)
    last_compiled_row: dict | None,
    log: LogFn = _noop_log,
) -> pd.DataFrame | None:
    """Full pipeline for one table.

    Returns a DataFrame aligned to canonical_cols, or None when the table
    was discarded (schema mismatch or LLM DISCARD).
    """
    df = _clean_raw_df(raw_df)
    if df.empty:
        log(f"Table {table_idx}: empty, skipping.")
        return pd.DataFrame(columns=canonical_cols)

    # Sanity check — discard non-transaction tables
    if not is_first and not force_llm:
        if not table_matches_schema(df, canonical_cols):
            log(f"Table {table_idx}: schema mismatch — DISCARDED.")
            return None

    # Detect repeated headers / promote row-0 header on the first table
    rows_to_drop: list[int] = []
    for i in range(min(3, len(df))):
        score = score_row_as_header(df.iloc[i])
        if score >= 0.55 and not is_first:
            rows_to_drop.append(i)
            log(f"Table {table_idx}: row {i} is header, dropping.")
        elif is_first and i == 0:
            col_score = score_row_as_header(pd.Series(df.columns.tolist()))
            if col_score < 0.40 and score >= 0.55:
                df.columns = dedup_columns(df.iloc[0].astype(str).str.strip().tolist())
                rows_to_drop.append(0)
                log(f"Table {table_idx}: promoted row 0 to header.")

    if rows_to_drop:
        df.drop(index=rows_to_drop, inplace=True)
        df.reset_index(drop=True, inplace=True)

    if df.empty:
        return pd.DataFrame(columns=canonical_cols)

    # Thorough mode: everything through the LLM
    if force_llm:
        if llm_client is None:
            log(f"Table {table_idx}: LLM unavailable — padding to schema.")
            return pad_to_schema(df, canonical_cols)
        log(f"Table {table_idx}: thorough mode → LLM ({len(df)} rows)")
        return llm_client.fix_table(df, canonical_cols, table_idx, last_compiled_row, log)

    # Deterministic alignment first
    aligned, ok = align_columns_to_schema(df, canonical_cols)
    if ok:
        log(f"Table {table_idx}: deterministic alignment OK ({len(df)} rows).")
        return aligned

    # LLM fallback for stubborn tables
    if llm_client is None:
        log(f"Table {table_idx}: alignment failed and no API key set — "
            f"keeping best-effort column order.", level="warn")
        return pad_to_schema(_positional_best_effort(df, canonical_cols), canonical_cols)
    log(f"Table {table_idx}: deterministic alignment failed → LLM fallback ({len(df)} rows)")
    return llm_client.fix_table(df, canonical_cols, table_idx, last_compiled_row, log)


def _positional_best_effort(df: pd.DataFrame, canonical_cols: list[str]) -> pd.DataFrame:
    """No-API-key fallback: map columns positionally up to the shorter length."""
    out = df.iloc[:, :len(canonical_cols)].copy()
    out.columns = canonical_cols[:len(out.columns)]
    return out
