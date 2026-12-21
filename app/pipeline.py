"""Deterministic statement-table fixing pipeline.

Ported from the legacy v3 script in dump.py: header detection, column
alignment (exact → fuzzy → positional → merged-split), repeated-header
stripping, and schema sanity checks. All logging goes through an injected
callable so the layer stays UI-agnostic.
"""

from __future__ import annotations

import re
from collections import Counter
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
        print(f"  hdr_score={score:.2f} for={ev_for:.1f} against={ev_against:.1f} cells={len(cells)}")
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
    df = _clean_raw_df(df)
    if len(df.columns) < len(canonical_cols):
        split_df = _try_split_merged_columns(df, canonical_cols)
        if split_df is not None:
            return align_columns_to_schema(split_df, canonical_cols, min_fuzzy_score)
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

    # Financial synonyms must win before fuzzy matching (credit != debit).
    groups = [
        {"date", "txn date", "tran date", "transaction date", "posting date", "trans date"},
        {"description", "narration", "particulars", "details", "transaction details", "narrative"},
        {"debit", "withdrawal", "withdrawals", "withdrawal amt", "withdrawal amount", "debit amount", "dr"},
        {"credit", "deposit", "deposits", "deposit amt", "deposit amount", "credit amount", "cr"},
        {"balance", "closing balance", "closing bal", "running balance", "bal"},
    ]
    for i, dc in enumerate(norm_df_cols):
        if df.columns[i] in mapping:
            continue
        for j, cc in enumerate(norm_canonical):
            if j not in used_canonical and any(dc in g and cc in g for g in groups):
                mapping[df.columns[i]] = canonical_cols[j]
                used_canonical.add(j)
                break

    # Pass 2: fuzzy, only between columns outside known semantic groups.
    unresolved_df = [df.columns[i] for i, dc in enumerate(norm_df_cols)
                     if df.columns[i] not in mapping]
    unresolved_can = [canonical_cols[j] for j in range(len(canonical_cols))
                      if j not in used_canonical]

    for dc_orig in unresolved_df:
        dc = _normalise_col(dc_orig)
        if any(dc in g for g in groups):
            continue
        best = fuzz_process.extractOne(
            dc,
            [_normalise_col(c) for c in unresolved_can],
            scorer=fuzz.ratio,
        )
        if best and best[1] >= min_fuzzy_score:
            matched_can = unresolved_can[best[2]]
            mapping[dc_orig] = matched_can
            used_canonical.add(canonical_cols.index(matched_can))
            unresolved_can.remove(matched_can)

    # Pass 3: positional
    unresolved = [c for c in df.columns if c not in mapping]
    generic = all(str(c).isdigit() or str(c).lower().startswith("unnamed")
                  or re.fullmatch(r"(?:c|col|column)\s*\d+", str(c), re.I) for c in unresolved)
    if len(df.columns) == len(canonical_cols) and generic:
        remaining = [c for j, c in enumerate(canonical_cols) if j not in used_canonical]
        for col, target in zip(unresolved, remaining):
            mapping[col] = target

    coverage = len(mapping) / max(len(canonical_cols), 1)
    if coverage < 0.5:
        return df, False

    result = pd.DataFrame(columns=canonical_cols)
    for df_col, can_col in mapping.items():
        result[can_col] = df[df_col].values
    for cc in canonical_cols:
        if cc not in result.columns:
            result[cc] = np.nan
    for col in df.columns:
        if col not in mapping and col not in result.columns:
            result[col] = df[col].values
    return result, True


def _try_split_merged_columns(df: pd.DataFrame, canonical_cols: list[str]) -> pd.DataFrame | None:
    """Attempt to split merged columns (amount + DR/CR, date + description)."""
    new_df = df.copy()
    # Whole-cell matches prevent reference digits or narrative words becoming money.
    money = r"(?:[+-]?\s*(?:[$£€₹₦₱]|INR|USD|EUR|GBP|Rs\.?)?\s*[\d,]+(?:\.\d+)?|\(\s*(?:[$£€₹₦₱]|INR|USD|EUR|GBP|Rs\.?)?\s*[\d,]+(?:\.\d+)?\s*\))"
    amount_dr_cr_probe = re.compile(rf"^\s*{money}\s*\(?(?:DR|CR|debit|credit)\)?\s*$", re.IGNORECASE)
    date_prefix_probe = re.compile(
        r"^(?:\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\s+.*"
    )
    amount_dr_cr_re = re.compile(
        rf"^\s*({money})\s*\(?(DR|CR|debit|credit)\)?\s*$", re.IGNORECASE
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
                if any(target in new_df.columns and target != col for target in (amt_col, typ_col)):
                    continue
                extracted = new_df[col].astype(str).str.extract(amount_dr_cr_re)
                if extracted is not None and not extracted.empty:
                    if extracted.isna().any(axis=None):
                        continue
                    new_df.drop(columns=[col], inplace=True)
                    new_df[amt_col] = extracted[0]
                    new_df[typ_col] = extracted[1]
                    changed = True
            elif amt_col:
                debit = _find_canonical_col(canonical_cols, ["debit", "withdrawal"])
                credit = _find_canonical_col(canonical_cols, ["credit", "deposit"])
                if any(target in new_df.columns and target != col for target in (debit, credit) if target):
                    continue
                extracted = new_df[col].astype(str).str.extract(amount_dr_cr_re)
                if debit and credit and not extracted.isna().any(axis=None):
                    flag = extracted[1].str.lower()
                    new_df[debit] = extracted[0].where(flag.isin(["dr", "debit"]), "")
                    new_df[credit] = extracted[0].where(flag.isin(["cr", "credit"]), "")
                    new_df.drop(columns=[col], inplace=True)
                    changed = True
        elif sample.str.match(date_prefix_probe).mean() > 0.5:
            date_col = _find_canonical_col(canonical_cols, ["date", "dt", "value date"])
            desc_col = _find_canonical_col(canonical_cols, ["description", "narration", "particulars"])
            if date_col and desc_col:
                if any(target in new_df.columns and target != col for target in (date_col, desc_col)):
                    continue
                extracted = new_df[col].astype(str).str.extract(
                    r"^(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\s+(.*)"
                )
                if extracted is not None and not extracted.empty:
                    if extracted.isna().any(axis=None):
                        continue
                    new_df.drop(columns=[col], inplace=True)
                    new_df[date_col] = extracted[0]
                    new_df[desc_col] = extracted[1]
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
    """Drop empty rows, retain sparse schema columns, deduplicate names."""
    df = df.copy()
    df.replace(r"^\s*$", np.nan, regex=True, inplace=True)
    df.dropna(how="all", inplace=True)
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
        if _is_repeated_header(first_df.iloc[0], first_df.columns.tolist()):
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
    """Add missing canonical columns without deleting unmatched source data."""
    df = df.copy()
    for cc in canonical_cols:
        if cc not in df.columns:
            df[cc] = np.nan
    return df[canonical_cols + [c for c in df.columns if c not in canonical_cols]]


def process_table(
    raw_df: pd.DataFrame,
    canonical_cols: list[str],
    table_idx: int,
    is_first: bool,
    log: LogFn = _noop_log,
) -> pd.DataFrame | None:
    """Full pipeline for one table.

    Returns a DataFrame aligned to canonical_cols, or None when the table
    was discarded (schema mismatch).
    """
    df = _clean_raw_df(raw_df)
    if df.empty:
        log(f"Table {table_idx}: empty, skipping.")
        return pd.DataFrame(columns=canonical_cols)

    # Sanity check — discard non-transaction tables
    if not is_first:
        positional = len(df.columns) == len(canonical_cols) and all(
            str(c).isdigit() or str(c).lower().startswith("unnamed")
            or re.fullmatch(r"(?:c|col|column)\s*\d+", str(c), re.I) for c in df.columns
        )
        if not positional and not table_matches_schema(df, canonical_cols):
            log(f"Table {table_idx}: schema mismatch — DISCARDED.")
            return None

    # Detect repeated headers / promote row-0 header on the first table
    rows_to_drop: list[int] = []
    for i in range(min(3, len(df))):
        if _is_repeated_header(df.iloc[i], canonical_cols) and not is_first:
            rows_to_drop.append(i)
            log(f"Table {table_idx}: row {i} is header, dropping.")
        elif is_first and i == 0:
            col_score = score_row_as_header(pd.Series(df.columns.tolist()))
            if col_score < 0.40 and _is_repeated_header(df.iloc[0], canonical_cols):
                df.columns = dedup_columns(df.iloc[0].astype(str).str.strip().tolist())
                rows_to_drop.append(0)
                log(f"Table {table_idx}: promoted row 0 to header.")

    if rows_to_drop:
        df.drop(index=rows_to_drop, inplace=True)
        df.reset_index(drop=True, inplace=True)

    if df.empty:
        return pd.DataFrame(columns=canonical_cols)

    # Deterministic alignment first
    aligned, ok = align_columns_to_schema(df, canonical_cols)
    if ok:
        aligned.attrs["llm_suspect"] = any(c not in canonical_cols for c in aligned.columns) or any(
            re.fullmatch(r"(?:unnamed.*|(?:c|col|column)\s*\d+|\d+)", str(c), re.I) for c in df.columns
        ) or any(_normalise_col(c) not in FINANCIAL_HEADER_VOCAB for c in aligned.columns)
        log(f"Table {table_idx}: deterministic alignment OK ({len(df)} rows).")
        return aligned

    log(f"WARNING: Table {table_idx}: column alignment uncertain; source columns retained.")
    retained = pad_to_schema(df, canonical_cols)
    retained.attrs["llm_suspect"] = True
    return retained


def _is_repeated_header(row: pd.Series, columns: list[str]) -> bool:
    cells = [str(v).strip() for v in row if pd.notna(v) and str(v).strip()]
    if any(_RE_DATE.search(c) for c in cells):
        return False
    names = {_normalise_col(c) for c in columns} | FINANCIAL_HEADER_VOCAB
    return len(cells) >= 2 and sum(_normalise_col(c) in names for c in cells) >= max(2, len(cells) * .7)


def _row_key(record: dict, columns: list[str]) -> tuple:
    return tuple("" if pd.isna(record.get(c)) else re.sub(r"\s+", " ", str(record[c])).strip()
                 for c in columns)


def _reconcile_page(original: list[dict], recovered: list[dict], columns: list[str], page_no, log) -> list[dict]:
    if not original:
        return recovered
    if not recovered:
        return original
    counts = Counter(_row_key(r, columns) for r in original)
    recovery_counts = Counter(_row_key(r, columns) for r in recovered)
    date_cols = [c for c in columns if "date" in _normalise_col(c)]
    desc = _find_canonical_col(columns, ["description", "narration", "particulars", "details"])
    money_cols = [c for c in columns if any(w in _normalise_col(c).split()
                  for w in ("amount", "debit", "credit", "balance", "withdrawal", "deposit"))]

    def anchors(record):
        dates = _row_key(record, date_cols)
        if not any(dates):
            return set()
        result = set()
        if desc and any(_row_key(record, [desc])):
            result.add(("description", dates, _row_key(record, [desc])))
        if money_cols and any(_row_key(record, money_cols)):
            result.add(("money", dates, _row_key(record, money_cols)))
        return result

    original_anchors = set().union(*(anchors(r) for r in original))
    comparable = bool(date_cols and (desc or money_cols))
    conflicts = any(_row_key(row, columns) not in counts
                    and (not comparable or anchors(row) & original_anchors)
                    for row in recovered)
    if not conflicts and all(recovery_counts[key] >= count for key, count in counts.items()):
        # Full-page order restores transactions omitted between layout rows.
        extra_count = sum((recovery_counts - counts).values())
        if extra_count:
            log(f"WARNING: Page {page_no}: full-page view adds {extra_count} transaction row(s); "
                "verify additional rows against the source PDF and Raw sheets.")
        return recovered
    missing_count = sum((counts - recovery_counts).values())
    if missing_count:
        log(f"WARNING: Page {page_no}: full-page view omitted {missing_count} layout row(s); "
            "layout rows retained in Statement.")
    seen = Counter()
    extra = []
    for row in recovered:
        key = _row_key(row, columns)
        seen[key] += 1
        if seen[key] <= counts[key]:
            continue
        if key not in counts and (not comparable or anchors(row) & original_anchors):
            log(f"WARNING: Page {page_no}: conflicting layout/full-page transaction; "
                "kept layout values in Statement. Compare Raw sheets.")
            continue
        extra.append(row)
    if extra:
        log(f"WARNING: Page {page_no}: recovered {len(extra)} additional row(s), appended after layout rows; "
            "verify transaction order in Raw sheets.")
    return original + extra


def compile_tables(extracted, log: LogFn = _noop_log) -> pd.DataFrame:
    """Choose a financial schema, preserve sparse rows, join narrative continuations."""
    candidates = []
    for idx, table in enumerate(extracted):
        if getattr(table, "unstructured", False):
            continue
        df = _clean_raw_df(table.df)
        if df.empty:
            continue
        headers = extract_canonical_headers(df)
        hits = sum(_normalise_col(c) in FINANCIAL_HEADER_VOCAB for c in headers)
        candidates.append((hits, len(df.columns), len(df), idx, df))
    if not candidates:
        for table in extracted:
            log(f"WARNING: Page {table.page_no}: no aligned financial table; "
                "source text retained in Raw sheets. Review source PDF.")
        return pd.DataFrame()
    schema_idx, schema = max(candidates, key=lambda c: c[:3])[3:]
    canonical = dedup_columns(extract_canonical_headers(schema))
    log(f"Schema selected: {len(canonical)} columns.")
    if not any(_normalise_col(c) in FINANCIAL_HEADER_VOCAB for c in canonical):
        log("WARNING: No financial header recognized; review column alignment against the raw export.")
    pages = {}
    suspect_signatures = set()
    for idx, table in enumerate(extracted):
        if getattr(table, "unstructured", False):
            log(f"WARNING: Page {table.page_no}, table {idx + 1}: unaligned source regions retained in Raw sheets; "
                "check whether they contain additional transaction details.")
            continue
        df = process_table(table.df, canonical, idx + 1, idx == schema_idx, log=log)
        if df is None:
            log(f"WARNING: Table {idx + 1}: not compiled; preserved in raw export.")
            continue
        views = pages.setdefault(table.page_no, {False: [], True: []})
        for _, row in df.iterrows():
            if not _is_repeated_header(row, canonical):
                views[getattr(table, "recovered", False)].append(row.to_dict())
                if df.attrs.get("llm_suspect"):
                    suspect_signatures.add(frozenset((c, str(v)) for c, v in row.items() if pd.notna(v) and str(v)))
    compiled = []
    columns = list(dict.fromkeys(c for views in pages.values() for rows in views.values()
                                for row in rows for c in row))
    for page_no, views in pages.items():
        compiled.extend(_reconcile_page(views[False], views[True], columns, page_no, log))
    result = pd.DataFrame(compiled)
    if result.empty:
        return result
    suspect_flags = [frozenset((c, str(v)) for c, v in row.items() if pd.notna(v) and str(v)) in suspect_signatures
                     for _, row in result.iterrows()]
    desc = _find_canonical_col(canonical, ["description", "narration", "particulars", "details"])
    if desc:
        joined = []
        joined_suspect = []
        for record, suspect in zip(result.to_dict("records"), suspect_flags):
            occupied = [c for c, v in record.items() if pd.notna(v) and str(v).strip()]
            if occupied == [desc] and joined:
                prior = joined[-1].get(desc)
                joined[-1][desc] = ("" if pd.isna(prior) else str(prior)) + "\n" + str(record[desc])
                joined_suspect[-1] = joined_suspect[-1] or suspect
            else:
                joined.append(record)
                joined_suspect.append(suspect)
        result = pd.DataFrame(joined)
        suspect_flags = joined_suspect
    result = result.reset_index(drop=True)
    result.attrs["llm_suspect_rows"] = [idx for idx, suspect in enumerate(suspect_flags) if suspect]
    return result


def refine_financial_table(deterministic, client, mode, passes, log, progress):
    """Optional external alignment follows compilation; source evidence stays intact."""
    from .llm import refine_table

    return refine_table(deterministic, client, mode, passes, log, progress)
