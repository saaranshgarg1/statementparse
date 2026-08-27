# ============================================================
#  Bank Statement PDF → Excel Extractor
#  Pipeline: Docling → Deterministic header/schema fix (Approach 2)
#            → Qwen3-8B LLM fallback for hard cases
# ============================================================
#
# INSTALL (run this cell first in Colab):
#
#   !pip install -q docling pandas openpyxl rapidfuzz
#   !pip install -q transformers>=4.51.0 accelerate bitsandbytes
#   !huggingface-cli login          # only needed if model is gated
#
# GPU: T4 (free Colab) works fine with 4-bit Qwen3-8B.
#      If VRAM is very tight, MODEL_ID auto-falls back to Qwen3-4B.
# ============================================================

import re
import json
import os
import gc
import textwrap
from copy import deepcopy

import pandas as pd
import numpy as np
from rapidfuzz import fuzz, process as fuzz_process
from google.colab import files
from docling.document_converter import DocumentConverter

# ── optional: suppress HF progress bars in Colab output ────
os.environ["TOKENIZERS_PARALLELISM"] = "false"

TABLE_ID = 3

# ════════════════════════════════════════════════════════════
#  SECTION 1 — CONSTANTS & KNOWN FINANCIAL COLUMN VOCABULARY
# ════════════════════════════════════════════════════════════

# Common header tokens found in bank / financial statements.
# Used to score whether a row "looks like" a header.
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

# Regex patterns that strongly indicate DATA (not header) content
_RE_DATE = re.compile(
    r"""
    \b(
        \d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}   # 01/01/2024 or 01-01-24
      | \d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2}       # 2024/01/01
      | \d{1,2}[\s\-]?[A-Za-z]{3,9}[\s\-]?\d{2,4} # 01 Jan 2024
      | [A-Za-z]{3,9}[\s\-]\d{1,2}[\s,\s]\d{2,4}  # Jan 01, 2024
    )\b
    """,
    re.VERBOSE,
)
_RE_AMOUNT = re.compile(
    r"""
    (?<!\w)(
        [\-\+]?\s*[\$£€₹₦₱]?\s*\d{1,3}(?:[,\s]\d{3})*(?:\.\d{1,4})?  # currency amounts
      | \d+\.\d{1,4}                                                      # plain decimal
      | \d{4,}                                                            # large integer
    )(?!\w)
    """,
    re.VERBOSE,
)
_RE_DR_CR_FLAG = re.compile(r"\b(DR|CR|Cr|Dr|debit|credit|D|C)\b", re.IGNORECASE)
_RE_UTR        = re.compile(r"\b[A-Z0-9]{10,25}\b")   # UTR / ref codes


# ════════════════════════════════════════════════════════════
#  SECTION 2 — DETERMINISTIC ROW CLASSIFIER
# ════════════════════════════════════════════════════════════

def _cell_score(cell: str) -> dict:
    """Return evidence signals for a single cell string."""
    c = str(cell).strip()
    return {
        "empty":      c == "" or c.lower() in ("nan", "none", "-", "–"),
        "is_date":    bool(_RE_DATE.search(c)),
        "is_amount":  bool(_RE_AMOUNT.search(c)),
        "is_dr_cr":   bool(_RE_DR_CR_FLAG.fullmatch(c.strip())),
        "is_utr":     bool(_RE_UTR.fullmatch(c.strip())),
        "is_vocab":   c.lower() in FINANCIAL_HEADER_VOCAB,
        "is_numeric": c.replace(",", "").replace(".", "").replace("-", "").strip().isdigit(),
        "char_count": len(c),
    }


def score_row_as_header(row: pd.Series, debug: bool = False) -> float:
    """
    Return a float in [0, 1]: probability the row is a header row.
    > 0.55 → treat as header;  < 0.40 → definitely data.
    """
    cells = [str(v) for v in row if str(v).strip() not in ("", "nan", "None")]
    if not cells:
        return 0.0

    evidence_for    = 0.0
    evidence_against = 0.0

    for c in cells:
        s = _cell_score(c)
        if s["is_vocab"]:     evidence_for    += 2.0
        if s["is_date"]:      evidence_against += 2.5
        if s["is_amount"]:    evidence_against += 2.0
        if s["is_numeric"]:   evidence_against += 1.5
        if s["is_dr_cr"] and len(cells) > 2:
            # DR/CR alone in a multi-column row is more likely data than header
            evidence_against += 1.0
        if s["is_utr"]:       evidence_against += 1.5
        # Short all-alpha tokens (2-20 chars) that aren't vocab still lean header-ish
        if (not s["is_date"] and not s["is_amount"] and not s["is_numeric"]
                and 2 <= s["char_count"] <= 25
                and re.match(r"^[A-Za-z\s\.\(\)/]+$", c)):
            evidence_for += 0.5

    total = evidence_for + evidence_against
    if total == 0:
        return 0.5
    score = evidence_for / total
    if debug:
        print(f"  header_score={score:.2f}  for={evidence_for:.1f}  against={evidence_against:.1f}  cells={cells}")
    return score


# ════════════════════════════════════════════════════════════
#  SECTION 3 — COLUMN ALIGNMENT (fuzzy + positional)
# ════════════════════════════════════════════════════════════

def _normalise_col(name: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).strip()


def align_columns_to_schema(
    df: pd.DataFrame,
    canonical_cols: list[str],
    min_fuzzy_score: int = 72,
) -> tuple[pd.DataFrame, bool]:
    """
    Try to map df's columns onto canonical_cols.

    Strategy (in priority order):
      1. Exact match (case-insensitive, normalised)
      2. Fuzzy string match (RapidFuzz token_set_ratio)
      3. Positional assignment (when column counts match exactly)
      4. Attempt to SPLIT merged columns using known vocab tokens

    Returns (aligned_df, success_flag).
    success_flag=False means alignment confidence is too low → send to LLM.
    """
    norm_canonical = [_normalise_col(c) for c in canonical_cols]
    norm_df_cols   = [_normalise_col(c) for c in df.columns]

    mapping = {}          # df_col → canonical_col
    used_canonical = set()

    # ── Pass 1: exact match ─────────────────────────────────
    for i, dc in enumerate(norm_df_cols):
        for j, cc in enumerate(norm_canonical):
            if dc == cc and j not in used_canonical:
                mapping[df.columns[i]] = canonical_cols[j]
                used_canonical.add(j)
                break

    # ── Pass 2: fuzzy match for unresolved columns ──────────
    unresolved_df  = [df.columns[i] for i, dc in enumerate(norm_df_cols)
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

    # ── Pass 3: positional fallback when counts agree ───────
    if len(df.columns) == len(canonical_cols):
        for i, col in enumerate(df.columns):
            if col not in mapping:
                mapping[col] = canonical_cols[i]

    # ── Pass 4: check for merged columns (fewer df cols) ────
    # If df has FEWER columns than canonical, try to detect concatenated values
    merged_split_df = None
    if len(df.columns) < len(canonical_cols):
        merged_split_df = _try_split_merged_columns(df, canonical_cols)
        if merged_split_df is not None:
            return merged_split_df, True

    # ── Evaluate confidence ──────────────────────────────────
    mapped_count  = len(mapping)
    total_needed  = len(canonical_cols)
    coverage      = mapped_count / total_needed if total_needed else 1.0

    if coverage < 0.5:
        # Too low: hand to LLM
        return df, False

    # ── Build aligned df ────────────────────────────────────
    result = pd.DataFrame(columns=canonical_cols)
    for df_col, can_col in mapping.items():
        result[can_col] = df[df_col].values

    # Unmapped canonical cols → NaN column (preserves schema)
    for cc in canonical_cols:
        if cc not in result.columns:
            result[cc] = np.nan

    return result[canonical_cols], True


def _try_split_merged_columns(
    df: pd.DataFrame,
    canonical_cols: list[str],
) -> pd.DataFrame | None:
    """
    Heuristic: if a column appears to contain two concatenated fields
    (e.g. "12/01/2024 Salary Credit" in a single 'Date' column when
    canonical has separate Date and Description), try to split it.

    Currently handles the most common bank-statement merge patterns:
      • date + description merged
      • amount + DR/CR flag merged (e.g. "1,500.00 CR")
    Returns a fixed DataFrame or None if no confident split found.
    """
    new_df = df.copy()

    # Pattern: amount + DR/CR in same cell
    amount_dr_cr_re = re.compile(
        r"([\d,]+\.?\d*)\s*(DR|CR|Dr|Cr|debit|credit)", re.IGNORECASE
    )
    # Pattern: date at start of cell
    date_prefix_re = re.compile(
        r"^(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\s+(.*)"
    )

    changed = False
    for col in list(new_df.columns):
        sample = new_df[col].dropna().astype(str).head(10)

        # Check amount+DR/CR merge
        if sample.str.contains(amount_dr_cr_re, regex=True).mean() > 0.4:
            # Find or create amount and type columns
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

        # Check date+description merge
        elif sample.str.match(date_prefix_re).mean() > 0.5:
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


# ════════════════════════════════════════════════════════════
#  SECTION 4 — LLM FALLBACK (Qwen3-8B / 4B, 4-bit quantised)
# ════════════════════════════════════════════════════════════

_llm_model     = None
_llm_tokenizer = None
_llm_loaded    = False


def _load_llm(prefer_8b: bool = True):
    """Lazy-load Qwen3 model, caching the 4-bit version to Google Drive."""
    global _llm_model, _llm_tokenizer, _llm_loaded
    if _llm_loaded:
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    import os

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available! Please check your Colab Runtime settings.")

    # Define where to save the model in your Google Drive
    DRIVE_SAVE_PATH = "/content/drive/MyDrive/Qwen3-8B-4bit-Cached"

    # ── Path A: Load directly from Google Drive if it exists ──
    if os.path.exists(DRIVE_SAVE_PATH):
        print(f"  [LLM] Found cached 4-bit model in Google Drive. Loading directly...")
        try:
            _llm_tokenizer = AutoTokenizer.from_pretrained(DRIVE_SAVE_PATH)
            _llm_model = AutoModelForCausalLM.from_pretrained(
                DRIVE_SAVE_PATH,
                device_map={"": 0},
                trust_remote_code=True,
                # Note: No BitsAndBytesConfig needed here; the saved config remembers it's 4-bit
            )
            _llm_model.eval()
            print("  [LLM] Cached model ready.")
            _llm_loaded = True
            return
        except Exception as e:
            print(f"  [LLM] Failed to load from cache: {e}. Falling back to Hugging Face...")

    # ── Path B: Download, Quantize, and Save to Drive ──
    model_ids = ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B"] if prefer_8b else ["Qwen/Qwen3-4B"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    for model_id in model_ids:
        try:
            print(f"  [LLM] Downloading and quantizing {model_id} from Hugging Face (this will take ~10 mins)...")
            _llm_tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            _llm_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map={"": 0},
                trust_remote_code=True,
            )
            _llm_model.eval()

            # Save the quantized model and tokenizer to Google Drive
            print(f"  [LLM] Saving quantized model to Google Drive at {DRIVE_SAVE_PATH}...")
            _llm_tokenizer.save_pretrained(DRIVE_SAVE_PATH)
            _llm_model.save_pretrained(DRIVE_SAVE_PATH)

            print(f"  [LLM] {model_id} ready and cached for future runs.")
            _llm_loaded = True
            return
        except Exception as e:
            print(f"  [LLM] Could not load {model_id}: {e}")

    raise RuntimeError("Could not load any Qwen3 model. Check GPU availability.")

def _call_llm(prompt: str, max_new_tokens: int = 1024) -> str:
    """Run a prompt through the loaded Qwen3 model, return the response text."""
    import torch

    messages = [{"role": "user", "content": prompt}]
    text = _llm_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        # /no_think disables chain-of-thought → faster, more JSON-stable output
        enable_thinking=False,
    )
    inputs = _llm_tokenizer([text], return_tensors="pt").to(_llm_model.device)

    with torch.no_grad():
        output_ids = _llm_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy → deterministic
            temperature=None,
            top_p=None,
            pad_token_id=_llm_tokenizer.eos_token_id,
        )

    # Slice off the input tokens
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return _llm_tokenizer.decode(generated, skip_special_tokens=True).strip()


def _df_to_compact_text(df: pd.DataFrame, max_rows: int = 60) -> str:
    """Convert a DataFrame to a compact text representation for the LLM."""
    rows = df.fillna("").astype(str).values.tolist()
    header = list(df.columns)
    lines  = [" | ".join(header)]
    lines += [" | ".join(r) for r in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows)")
    return "\n".join(lines)


def llm_fix_table(
    df: pd.DataFrame,
    canonical_cols: list[str],
    table_index: int,
) -> pd.DataFrame:
    """
    Ask Qwen3 to re-map / re-split a table into the canonical schema.

    The LLM receives:
      - The canonical column names
      - The raw table as pipe-separated text (up to 60 rows)
      - Explicit instructions for JSON output

    Returns a corrected DataFrame matching canonical_cols.
    Falls back to the original df (with schema padding) on any failure.
    """
    _load_llm()

    compact = _df_to_compact_text(df)
    schema_str = json.dumps(canonical_cols)

    prompt = textwrap.dedent(f"""
    You are a financial data extraction assistant.
    Your task is to re-map the rows of a bank statement table into a fixed schema.

    TARGET SCHEMA (column names in order):
    {schema_str}

    RAW TABLE (columns may be misnamed, merged, or in wrong order):
    {compact}

    INSTRUCTIONS:
    1. Identify what each raw column actually contains (date, description, amount, DR/CR flag, balance, etc.).
    2. If two pieces of data are merged in one column (e.g. "1500.00 CR" or "01/01/2024 Salary"), split them.
    3. Map each piece of data to the correct target schema column.
    4. If the first row looks like a header (not real transaction data), skip it.
    5. if two rows look like they have been merged accidentally (e.g. "01/01/26 01/01/26" "000000000000000 0000600113058563") divide the row smartly; taking care if the numbers add up.
    5. Output ONLY a valid JSON object with this exact structure:
       {{
         "rows": [
           {{"ColumnName1": "value", "ColumnName2": "value", ...}},
           ...
         ]
       }}
       where ColumnName is always one of the target schema column names.
    6. Use null for missing values. Do NOT add extra columns.
    7. Do NOT include any explanation or markdown — pure JSON only.
    """).strip()

    print(f"    [LLM] Sending table {table_index} ({len(df)} rows) to Qwen3…")
    raw_response = _call_llm(prompt, max_new_tokens=2048)

    # ── Parse JSON ──────────────────────────────────────────
    try:
        # Strip any accidental markdown fences
        cleaned = re.sub(r"```(?:json)?", "", raw_response).strip().rstrip("`")
        # Find the outermost {...}
        start = cleaned.find("{")
        end   = cleaned.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON object found in LLM response.")
        parsed = json.loads(cleaned[start:end])
        rows   = parsed.get("rows", [])
        if not rows:
            raise ValueError("LLM returned empty rows list.")

        result = pd.DataFrame(rows, columns=canonical_cols)
        # Coerce columns that exist but have wrong types
        for cc in canonical_cols:
            if cc not in result.columns:
                result[cc] = np.nan
        print(f"    [LLM] ✓ Table {table_index} fixed → {len(result)} rows.")
        return result[canonical_cols]

    except Exception as e:
        print(f"    [LLM] ✗ JSON parse failed for table {table_index}: {e}")
        print(f"    [LLM] Raw response snippet: {raw_response[:300]}")
        # Graceful fallback: return df with canonical columns padded
        return _pad_to_schema(df, canonical_cols)


def _pad_to_schema(df: pd.DataFrame, canonical_cols: list[str]) -> pd.DataFrame:
    """Add missing canonical columns as NaN; drop extra columns."""
    for cc in canonical_cols:
        if cc not in df.columns:
            df[cc] = np.nan
    return df[canonical_cols]


# ════════════════════════════════════════════════════════════
#  SECTION 5 — TABLE NORMALISATION PIPELINE
# ════════════════════════════════════════════════════════════

def _clean_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop all-empty rows/cols, flatten MultiIndex, dedup cols."""
    df = df.copy()
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(map(str, c)).strip() for c in df.columns.values]

    df.columns = df.columns.astype(str)

    new_cols = []
    seen = {}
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
    """
    Robustly extract the canonical column names from the first table.

    Logic:
      • Row 0 is the Docling-assigned header.
      • If row 0 of the DATA has a high header_score, that row becomes
        the canonical header (Docling pushed a true header into row 0).
      • Otherwise use the existing df.columns.
    """
    # Score the existing column names as a pseudo-row
    col_row = pd.Series(first_df.columns.tolist())
    col_score = score_row_as_header(col_row)

    if col_score >= 0.50:
        # The existing column names look like real headers → use them
        return first_df.columns.tolist()

    # Docling may have accidentally used a data row as header.
    # Check if row 0 is actually a better header.
    if len(first_df) > 0:
        row0_score = score_row_as_header(first_df.iloc[0])
        if row0_score >= 0.55:
            headers = first_df.iloc[0].astype(str).tolist()
            return [h.strip() for h in headers]

    # Fall back to whatever Docling gave us
    return first_df.columns.tolist()


def process_table(
    raw_df: pd.DataFrame,
    canonical_cols: list[str],
    table_idx: int,
    is_first: bool,
) -> pd.DataFrame:
    """
    Full processing pipeline for a single extracted table:

      1. Clean raw df
      2. Detect & strip accidental header rows
      3. Try deterministic column alignment
      4. If alignment fails → LLM fallback
      5. Return df aligned to canonical_cols
    """
    df = _clean_raw_df(raw_df)

    if df.empty:
        print(f"  Table {table_idx}: empty after cleaning, skipping.")
        return pd.DataFrame(columns=canonical_cols)

    # ── Step 1: Strip repeated header rows ──────────────────
    rows_to_drop = []
    for i in range(min(3, len(df))):   # Only check first 3 rows for efficiency
        score = score_row_as_header(df.iloc[i], debug=False)
        if score >= 0.55 and not is_first:
            rows_to_drop.append(i)
            print(f"  Table {table_idx}: row {i} looks like a repeated header "
                  f"(score={score:.2f}), dropping.")
        elif is_first and i == 0:
            # For first table: if columns look like data, promote row 0 to header
            col_score = score_row_as_header(pd.Series(df.columns.tolist()))
            if col_score < 0.40 and score >= 0.55:
                # The actual header is sitting in row 0 as data
                new_cols = df.iloc[0].astype(str).str.strip().tolist()
                df.columns = new_cols
                rows_to_drop.append(0)
                # Recompute canonical_cols will happen outside; just clean here
                print(f"  Table {table_idx}: promoted row 0 to header row.")

    if rows_to_drop:
        df.drop(index=rows_to_drop, inplace=True)
        df.reset_index(drop=True, inplace=True)

    if df.empty:
        return pd.DataFrame(columns=canonical_cols)

    # ── Step 2: If this is the first table, return as-is ────
    #    (canonical_cols are derived from it upstream)
    if is_first:
        # Still align to canonical to normalise col names
        aligned, ok = align_columns_to_schema(df, canonical_cols)
        if ok:
            return aligned
        # Even first table can fail if something went wrong
        print(f"  Table {table_idx}: first table alignment failed — using LLM.")
        return llm_fix_table(df, canonical_cols, table_idx)

    # ── Step 3: Deterministic alignment ─────────────────────
    aligned, ok = align_columns_to_schema(df, canonical_cols)
    if ok:
        print(f"  Table {table_idx}: deterministic alignment succeeded "
              f"({len(df)} rows).")
        return aligned

    # ── Step 4: LLM fallback ─────────────────────────────────
    print(f"  Table {table_idx}: deterministic alignment failed "
          f"(cols={list(df.columns)}) → LLM fallback.")
    return llm_fix_table(df, canonical_cols, table_idx)


# ════════════════════════════════════════════════════════════
#  SECTION 6 — MAIN ORCHESTRATOR
# ════════════════════════════════════════════════════════════

def extract_and_merge_tables():
    print("Please upload your PDF file(s)…")
    uploaded = files.upload()

    if not uploaded:
        print("No file uploaded. Exiting.")
        return

    converter = DocumentConverter()

    for filename in uploaded.keys():
        pdf_filename = str(filename)
        print(f"\n{'='*60}")
        print(f"Processing: {pdf_filename}")
        print(f"{'='*60}")

        try:
            result   = converter.convert(pdf_filename)
            document = result.document

            if not document.tables:
                print(f"No tables detected in {pdf_filename}.")
                continue

            print(f"Docling detected {len(document.tables)} table(s).")

            # ── Extract all raw DataFrames ──────────────────
            raw_dfs = []
            for t in document.tables:
                try:
                    raw_dfs.append(t.export_to_dataframe())
                except Exception as e:
                    print(f"  Warning: could not export a table: {e}")

            if not raw_dfs:
                print("  No exportable tables found.")
                continue

            # ── Determine canonical schema from first table ─
            first_clean = _clean_raw_df(raw_dfs[TABLE_ID])
            canonical_cols = extract_canonical_headers(first_clean)
            # Deduplicate canonical cols just in case
            seen = {}
            deduped = []
            for c in canonical_cols:
                c = c.strip()
                if c in seen:
                    seen[c] += 1
                    deduped.append(f"{c}_{seen[c]}")
                else:
                    seen[c] = 0
                    deduped.append(c)
            canonical_cols = deduped

            print(f"\nCanonical schema ({len(canonical_cols)} columns):")
            print("  " + " | ".join(canonical_cols))
            print()

            # ── Process every table ─────────────────────────
            processed = []
            for i, raw_df in enumerate(raw_dfs):
                print(f"  Processing table {i+1}/{len(raw_dfs)}…")
                proc_df = process_table(
                    raw_df,
                    canonical_cols,
                    table_idx=i + 1,
                    is_first=(i == 0),
                )
                if not proc_df.empty:
                    processed.append(proc_df)

            if not processed:
                print("  All tables were empty after processing.")
                continue

            # ── Merge all tables ────────────────────────────
            merged = pd.concat(processed, ignore_index=True)

            # Final clean-up: drop rows that are still entirely empty
            merged.dropna(how="all", inplace=True)
            merged.reset_index(drop=True, inplace=True)

            # ── Save to Excel ───────────────────────────────
            clean_name      = re.sub(r"\.pdf$", "", pdf_filename, flags=re.IGNORECASE)
            output_filename = f"Extracted_{clean_name}.xlsx"

            merged.to_excel(output_filename, index=False)
            print(f"\n✓ Saved {len(merged)} rows × {len(canonical_cols)} cols → {output_filename}")

            files.download(output_filename)

        except Exception as e:
            import traceback
            print(f"\n✗ Error processing {pdf_filename}:")
            traceback.print_exc()

        finally:
            if os.path.exists(pdf_filename):
                os.remove(pdf_filename)
            # Free GPU memory after each file
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass

    print("\nAll files processed.")


# ════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    extract_and_merge_tables()


# ============================================================
#  Bank Statement PDF → Excel Extractor  v3
#  Wizard Mode + Google AI Studio + Local LLM Support
# ============================================================
#
# INSTALL (run in Colab):
#
#   !pip install -q docling pandas openpyxl rapidfuzz
#   !pip install -q "transformers>=4.51.0" accelerate bitsandbytes
#   !pip install -q google-generativeai
#
# ════════════════════════════════════════════════════════════

import re
import json
import os
import gc
import textwrap
import sys

import pandas as pd
import numpy as np
from rapidfuzz import fuzz, process as fuzz_process
from docling.document_converter import DocumentConverter

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ════════════════════════════════════════════════════════════
#  SECTION 0 — MODEL REGISTRY (LOCAL + GOOGLE AI STUDIO)
# ════════════════════════════════════════════════════════════

MODEL_REGISTRY = [
    # ── GOOGLE AI STUDIO (API-BASED) ─ TEXT MODELS (LATEST GENERATION) ──
    {
        "label": "🌐 Gemini 3.5 Flash (Google AI) - $1.50/M tokens - STATE OF THE ART FLASH",
        "model_id": "gemini-3.5-flash",
        "type": "google_ai",
        "needs_4bit": False,
        "api_key_required": True,
        "cost_per_million_input": 1.50,
        "cost_per_million_output": 9.00,
        "estimated_tokens_per_table": 2000,
    },
    {
        "label": "🌐 Gemini 3.1 Pro (Google AI) - $2.00/M tokens - ADVANCED REASONING PREVIEW",
        "model_id": "gemini-3.1-pro-preview",
        "type": "google_ai",
        "needs_4bit": False,
        "api_key_required": True,
        "cost_per_million_input": 2.00,  # Based on prompt length ≤200k tokens
        "cost_per_million_output": 12.00, # Based on prompt length ≤200k tokens
        "estimated_tokens_per_table": 2000,
    },
    {
        "label": "🌐 Gemini 3.1 Flash Lite (Google AI) - $0.25/M tokens - ULTRA EFFICIENCY",
        "model_id": "gemini-3.1-flash-lite",
        "type": "google_ai",
        "needs_4bit": False,
        "api_key_required": True,
        "cost_per_million_input": 0.25,
        "cost_per_million_output": 1.50,
        "estimated_tokens_per_table": 2000,
    },
    {
        "label": "🌐 Gemini 3 Flash (Google AI) - $0.50/M tokens - BALANCED PERFORMANCE",
        "model_id": "gemini-3-flash-preview",
        "type": "google_ai",
        "needs_4bit": False,
        "api_key_required": True,
        "cost_per_million_input": 0.50,
        "cost_per_million_output": 3.00,
        "estimated_tokens_per_table": 2000,
    },
    {
        "label": "🌐 Gemini 2.5 Pro (Google AI) - $1.25/M tokens - STABLE HEAVYWEIGHT",
        "model_id": "gemini-2.5-pro",
        "type": "google_ai",
        "needs_4bit": False,
        "api_key_required": True,
        "cost_per_million_input": 1.25,
        "cost_per_million_output": 10.00,
        "estimated_tokens_per_table": 2000,
    },
    {
        "label": "🌐 Gemini 2.5 Flash (Google AI) - $0.30/M tokens - EFFICIENCY BENCHMARK",
        "model_id": "gemini-2.5-flash",
        "type": "google_ai",
        "needs_4bit": False,
        "api_key_required": True,
        "cost_per_million_input": 0.30,
        "cost_per_million_output": 2.50,
        "estimated_tokens_per_table": 2000,
    },
    {
        "label": "🌐 Gemini 2.5 Flash Lite (Google AI) - $0.10/M tokens - HIGH VOLUME LOW COST",
        "model_id": "gemini-2.5-flash-lite",
        "type": "google_ai",
        "needs_4bit": False,
        "api_key_required": True,
        "cost_per_million_input": 0.10,
        "cost_per_million_output": 0.40,
        "estimated_tokens_per_table": 2000,
    },

    # ── LOCAL MODELS (NO API KEY) ────────────────────────────
    {
        "label": "💻 Qwen3-0.6B (Local) - NO COST · Very Fast",
        "model_id": "Qwen/Qwen3-0.6B",
        "type": "local",
        "needs_4bit": False,
        "drive_path": "/content/drive/MyDrive/LLM_Cache/Qwen3-0.6B-fp16",
        "chat_template_kwargs": {"enable_thinking": False},
    },
    {
        "label": "💻 Gemma-3-1B (Local) - NO COST · Very Fast",
        "model_id": "google/gemma-3-1b-it",
        "type": "local",
        "needs_4bit": False,
        "drive_path": "/content/drive/MyDrive/LLM_Cache/Gemma3-1B-fp16",
        "chat_template_kwargs": {},
    },
    {
        "label": "💻 SmolLM3-3B (Local) - NO COST · Good Quality",
        "model_id": "HuggingFaceTB/SmolLM3-3B",
        "type": "local",
        "needs_4bit": False,
        "drive_path": "/content/drive/MyDrive/LLM_Cache/SmolLM3-3B-fp16",
        "chat_template_kwargs": {},
    },
    {
        "label": "💻 Qwen3-4B (Local) - NO COST · Better Quality",
        "model_id": "Qwen/Qwen3-4B",
        "type": "local",
        "needs_4bit": True,
        "drive_path": "/content/drive/MyDrive/LLM_Cache/Qwen3-4B-4bit",
        "chat_template_kwargs": {"enable_thinking": False},
    },
    {
        "label": "💻 Qwen3-8B (Local) - NO COST · Excellent Quality",
        "model_id": "Qwen/Qwen3-8B",
        "type": "local",
        "needs_4bit": True,
        "drive_path": "/content/drive/MyDrive/LLM_Cache/Qwen3-8B-4bit",
        "chat_template_kwargs": {"enable_thinking": False},
    },
]

# ════════════════════════════════════════════════════════════
#  SECTION 1 — FINANCIAL COLUMN VOCABULARY & REGEXES
# ════════════════════════════════════════════════════════════

FINANCIAL_HEADER_VOCAB = {
    "date", "dt", "value date", "posting date", "txn date", "trans date",
    "transaction date", "entry date",
    "sno", "s.no", "sr no", "sr. no", "serial", "serial no", "ref", "ref no",
    "ref.", "reference", "chq no", "cheque no", "cheque number", "utr",
    "transaction id", "txn id", "trans id", "instrument no", "voucher",
    "description", "desc", "narration", "particulars", "details",
    "remarks", "transaction details", "narrative",
    "debit", "dr", "dr.", "credit", "cr", "cr.", "withdrawal", "deposit",
    "amount", "amt", "transaction amount", "txn amount",
    "debit amount", "credit amount", "withdrawal amount", "deposit amount",
    "type", "dr/cr", "cr/dr", "transaction type", "txn type",
    "balance", "bal", "closing balance", "running balance", "available balance",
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

# ════════════════════════════════════════════════════════════
#  SECTION 2 — WIZARD MODE
# ════════════════════════════════════════════════════════════

def print_header(text):
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)

def print_option(num, label):
    print(f"  {num}. {label}")

def wizard_select_model():
    """Guide user through model selection."""
    print_header("SELECT LLM MODEL")

    for i, m in enumerate(MODEL_REGISTRY, 1):
        print_option(i, m["label"])

    while True:
        try:
            choice = int(input("\nEnter model number (1-{}): ".format(len(MODEL_REGISTRY))))
            if 1 <= choice <= len(MODEL_REGISTRY):
                return MODEL_REGISTRY[choice - 1]
            print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")

def wizard_select_page():
    """Ask which page contains the table header."""
    print_header("SELECT HEADER PAGE")
    print("  Enter the page number where the first data table begins.")
    print("  (Page numbers are 1-indexed. Usually page 1.)")

    while True:
        try:
            page = int(input("\nPage number: "))
            if page > 0:
                return page
            print("Page must be > 0.")
        except ValueError:
            print("Please enter a valid number.")

def wizard_confirm_force_llm():
    """Ask whether to force all tables through LLM."""
    print_header("LLM PROCESSING MODE")
    print("  Option 1: FAST (deterministic matching first, LLM only if needed)")
    print("  Option 2: THOROUGH (send ALL tables to LLM for best quality)")

    while True:
        choice = input("\nChoose 1 or 2: ").strip()
        if choice in ("1", "2"):
            return choice == "2"
        print("Please enter 1 or 2.")

def wizard_get_google_api_key():
    """Prompt for Google AI API key."""
    print_header("GOOGLE AI STUDIO API KEY")
    print("  Get your free API key from: https://aistudio.google.com/apikey")
    print("  First 1M tokens/month are FREE (Gemini 1.5 Flash).")

    while True:
        key = input("\nPaste your API key (or press Enter to skip): ").strip()
        if key or not key:  # Allow empty input
            return key if key else None

def wizard_estimate_cost(model_cfg, num_tables_estimate):
    """Estimate API cost for Google AI models."""
    if model_cfg["type"] != "google_ai":
        print("\n💻 LOCAL MODEL - No API costs!")
        return

    cost_in = (model_cfg["estimated_tokens_per_table"] * num_tables_estimate
               * model_cfg["cost_per_million_input"] / 1_000_000)
    cost_out = (model_cfg["estimated_tokens_per_table"] * num_tables_estimate
                * model_cfg["cost_per_million_output"] / 1_000_000)
    total = cost_in + cost_out

    print_header("ESTIMATED API COST")
    print(f"  Model: {model_cfg['label']}")
    print(f"  Estimated tables: {num_tables_estimate}")
    print(f"  Input cost (~{model_cfg['estimated_tokens_per_table']} tok/tbl): ${cost_in:.4f}")
    print(f"  Output cost (~{model_cfg['estimated_tokens_per_table']} tok/tbl): ${cost_out:.4f}")
    print(f"  TOTAL ESTIMATE: ${total:.4f}")

    if total < 0.01 and model_cfg["model_id"].startswith("gemini-"):
        print("  ✓ Eligible for FREE tier ($0.00 due to free quota)")

# ════════════════════════════════════════════════════════════
#  SECTION 3 — DETERMINISTIC ROW CLASSIFIER
# ════════════════════════════════════════════════════════════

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
    """Return [0,1] probability that this row is a header. >0.55 = header."""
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
    """Rough sanity check: does this table look like a bank statement?"""
    norm_can = {_normalise_col(c) for c in canonical_cols}
    norm_df = {_normalise_col(c) for c in df.columns}
    col_overlap = len(norm_df & norm_can) / max(len(norm_can), 1)
    if col_overlap >= min_vocab_overlap:
        return True

    sample_cells = []
    for i in range(min(3, len(df))):
        sample_cells += [str(v).lower().strip() for v in df.iloc[i]]
    vocab_hits = sum(1 for c in sample_cells if c in FINANCIAL_HEADER_VOCAB)
    cell_vocab_ratio = vocab_hits / max(len(sample_cells), 1)
    if cell_vocab_ratio >= 0.15:
        return True

    all_cells = []
    for i in range(min(5, len(df))):
        all_cells += [str(v) for v in df.iloc[i]]
    data_hits = sum(
        1 for c in all_cells
        if _RE_DATE.search(c) or _RE_AMOUNT.search(c) or _RE_DR_CR_FLAG.search(c)
    )
    data_ratio = data_hits / max(len(all_cells), 1)
    return data_ratio >= 0.20

# ════════════════════════════════════════════════════════════
#  SECTION 4 — COLUMN ALIGNMENT
# ════════════════════════════════════════════════════════════

def _normalise_col(name: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).strip()

def align_columns_to_schema(
    df: pd.DataFrame,
    canonical_cols: list[str],
    min_fuzzy_score: int = 72,
) -> tuple:
    """Maps df columns → canonical_cols. Returns (aligned_df, success_bool)."""
    norm_canonical = [_normalise_col(c) for c in canonical_cols]
    norm_df_cols = [_normalise_col(c) for c in df.columns]

    mapping = {}
    used_canonical = set()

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

def _try_split_merged_columns(df: pd.DataFrame, canonical_cols: list[str]):
    """Attempt to split merged columns (amount+dr/cr, date+description)."""
    new_df = df.copy()
    amount_dr_cr_re = re.compile(
        r"([\d,]+\.?\d*)\s*(DR|CR|Dr|Cr|debit|credit)", re.IGNORECASE
    )
    date_prefix_re = re.compile(
        r"^(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})\s+(.*)"
    )
    changed = False
    for col in list(new_df.columns):
        sample = new_df[col].dropna().astype(str).head(10)
        if sample.str.contains(amount_dr_cr_re, regex=True).mean() > 0.4:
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
        elif sample.str.match(date_prefix_re).mean() > 0.5:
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

def _find_canonical_col(canonical_cols: list[str], keywords: list[str]):
    for kw in keywords:
        for cc in canonical_cols:
            if kw in _normalise_col(cc):
                return cc
    return None

# ════════════════════════════════════════════════════════════
#  SECTION 5 — SCHEMA TABLE SELECTOR
# ════════════════════════════════════════════════════════════

def select_schema_table(document, target_page: int) -> pd.DataFrame:
    """Return the largest table on target_page."""
    page_tables = []
    other_tables = []

    for table in document.tables:
        try:
            raw = table.export_to_dataframe()
        except Exception:
            continue

        prov = getattr(table, "prov", None) or []
        page_nums = []
        for p in prov:
            pg = getattr(p, "page_no", None)
            if pg is not None:
                page_nums.append(pg)

        cleaned = _clean_raw_df(raw)
        size = cleaned.shape[0] * cleaned.shape[1]

        if page_nums and min(page_nums) == target_page:
            page_tables.append((size, cleaned))
        else:
            other_tables.append((size, cleaned))

    if page_tables:
        page_tables.sort(key=lambda x: x[0], reverse=True)
        print(f"  Schema source: largest table on page {target_page} "
              f"({page_tables[0][1].shape[0]}r × {page_tables[0][1].shape[1]}c).")
        return page_tables[0][1]

    if other_tables:
        other_tables.sort(key=lambda x: x[0], reverse=True)
        print(f"  Schema source: largest table overall (page {target_page} not found).")
        return other_tables[0][1]

    raise ValueError("No exportable tables found.")

# ════════════════════════════════════════════════════════════
#  SECTION 6 — LLM LAYER (LOCAL + GOOGLE AI)
# ════════════════════════════════════════════════════════════

_llm_model = None
_llm_tokenizer = None
_llm_loaded = False
_llm_cfg = None
_google_client = None

def _load_google_ai(api_key: str):
    """Initialize Google AI client."""
    global _google_client
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        _google_client = genai
        print("  ✓ Google AI client initialized.")
        return True
    except Exception as e:
        print(f"  ✗ Failed to load Google AI: {e}")
        return False

def _load_local_llm(model_cfg: dict):
    """Load local LLM model."""
    global _llm_model, _llm_tokenizer, _llm_loaded, _llm_cfg

    if _llm_loaded and _llm_cfg and _llm_cfg["model_id"] != model_cfg["model_id"]:
        print(f"  [LLM] Switching model — unloading {_llm_cfg['model_id']}…")
        del _llm_model, _llm_tokenizer
        _llm_model = _llm_tokenizer = None
        _llm_loaded = False
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    if _llm_loaded:
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Check Runtime > Change runtime type > GPU.")

    drive_path = model_cfg["drive_path"]
    model_id = model_cfg["model_id"]
    needs_4bit = model_cfg["needs_4bit"]

    # Try loading from Drive cache
    if os.path.isdir(drive_path) and os.listdir(drive_path):
        print(f"  [LLM] Loading cached model from Drive…")
        try:
            _llm_tokenizer = AutoTokenizer.from_pretrained(drive_path, trust_remote_code=True)
            if needs_4bit:
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                _llm_model = AutoModelForCausalLM.from_pretrained(
                    drive_path, quantization_config=bnb,
                    device_map={"": 0}, trust_remote_code=True)
            else:
                _llm_model = AutoModelForCausalLM.from_pretrained(
                    drive_path, torch_dtype=torch.float16,
                    device_map={"": 0}, trust_remote_code=True)
            _llm_model.eval()
            _llm_loaded = True
            _llm_cfg = model_cfg
            print("  [LLM] Cached model ready.")
            return
        except Exception as e:
            print(f"  [LLM] Cache load failed, downloading from HF…")

    # Download from Hugging Face
    print(f"  [LLM] Downloading {model_id}…")
    _llm_tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    if needs_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        _llm_model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb,
            device_map={"": 0}, trust_remote_code=True)
        print(f"  [LLM] Saving 4-bit model to Drive…")
        os.makedirs(drive_path, exist_ok=True)
        _llm_tokenizer.save_pretrained(drive_path)
        _llm_model.save_pretrained(drive_path)
    else:
        _llm_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16,
            device_map={"": 0}, trust_remote_code=True)

    _llm_model.eval()
    _llm_loaded = True
    _llm_cfg = model_cfg
    print(f"  [LLM] {model_id} ready.")

def _call_local_llm(prompt: str, model_cfg: dict, max_new_tokens: int = 2048) -> str:
    """Invoke local LLM."""
    import torch

    messages = [{"role": "user", "content": prompt}]
    tpl_kwargs = model_cfg.get("chat_template_kwargs", {})

    try:
        text = _llm_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **tpl_kwargs
        )
    except TypeError:
        text = _llm_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    inputs = _llm_tokenizer([text], return_tensors="pt").to(_llm_model.device)

    with torch.no_grad():
        out_ids = _llm_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=_llm_tokenizer.eos_token_id,
        )

    generated = out_ids[0][inputs["input_ids"].shape[1]:]
    return _llm_tokenizer.decode(generated, skip_special_tokens=True).strip()

def _call_google_ai(prompt: str, model_cfg: dict) -> str:
    """Invoke Google AI API with cost optimization."""
    if not _google_client:
        raise RuntimeError("Google AI client not initialized.")

    model = _google_client.GenerativeModel(model_cfg["model_id"])

    # Use lower temperature for deterministic output
    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0.1,
            "top_p": 0.95,
            "max_output_tokens": 4096,
        },
    )

    return response.text.strip()

def _df_to_compact_text(df: pd.DataFrame, max_rows: int = 60) -> str:
    """Convert DataFrame to compact text for LLM. OPTIMIZED for token cost."""
    rows = df.fillna("").astype(str).values.tolist()
    header = list(df.columns)

    # Truncate long cell values to reduce tokens
    truncated_header = [h[:30] if isinstance(h, str) else h for h in header]
    truncated_rows = []
    for row in rows[:max_rows]:
        truncated = [str(v)[:40] if v else "" for v in row]
        truncated_rows.append(truncated)

    lines = [" | ".join(truncated_header)]
    lines += [" | ".join(r) for r in truncated_rows]
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows omitted)")
    return "\n".join(lines)

def llm_fix_table(
    df: pd.DataFrame,
    canonical_cols: list[str],
    table_index: int,
    model_cfg: dict,
    last_compiled_row: dict | None = None,
) -> pd.DataFrame | None:
    """Fix table using LLM (local or Google AI). Cost-optimized prompts."""

    if model_cfg["type"] == "google_ai":
        return _llm_fix_table_google(df, canonical_cols, table_index, model_cfg, last_compiled_row)
    else:
        return _llm_fix_table_local(df, canonical_cols, table_index, model_cfg, last_compiled_row)

def _llm_fix_table_local(df: pd.DataFrame, canonical_cols: list[str],
                          table_index: int, model_cfg: dict,
                          last_compiled_row: dict | None = None) -> pd.DataFrame | None:
    """Local LLM table fix."""
    _load_local_llm(model_cfg)

    compact = _df_to_compact_text(df, max_rows=40)  # Reduced for token cost
    schema_str = json.dumps(canonical_cols)

    last_row_context = ""
    if last_compiled_row:
        last_row_context = f"\nLast row context: {json.dumps(last_compiled_row, default=str)}"

    prompt = f"""Re-map this bank statement table to schema: {schema_str}

RAW TABLE:
{compact}
{last_row_context}

OUTPUT: JSON only, no explanation. Format: {{"rows": [{{"col": "val"}}, ...]}}
Or output: DISCARD"""

    print(f"    [LLM] Sending table {table_index} to local model…")
    raw = _call_local_llm(prompt, model_cfg, max_new_tokens=1500)

    if raw.strip().upper().startswith("DISCARD"):
        print(f"    [LLM] → Table {table_index} DISCARDED.")
        return None

    try:
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON found.")
        parsed = json.loads(cleaned[start:end])
        rows = parsed.get("rows", [])
        if not rows:
            raise ValueError("Empty rows.")
        result = pd.DataFrame(rows)
        for cc in canonical_cols:
            if cc not in result.columns:
                result[cc] = np.nan
        print(f"    [LLM] ✓ Table {table_index} → {len(result)} rows.")
        return result[canonical_cols]
    except Exception as e:
        print(f"    [LLM] ✗ Parse failed: {e}")
        return _pad_to_schema(df, canonical_cols)

def _llm_fix_table_google(df: pd.DataFrame, canonical_cols: list[str],
                           table_index: int, model_cfg: dict,
                           last_compiled_row: dict | None = None) -> pd.DataFrame | None:
    """Google AI table fix (cost-optimized)."""
    compact = _df_to_compact_text(df, max_rows=40)
    schema_str = json.dumps(canonical_cols)

    last_row_context = ""
    if last_compiled_row:
        last_row_context = f"\nPrevious row: {json.dumps(last_compiled_row, default=str)}"

    # Shorter, more efficient prompt to reduce API tokens
    prompt = f"""You are a bank statement data extractor. Re-map this table to match schema columns.

SCHEMA: {schema_str}
{last_row_context}

TABLE:
{compact}

RULES:
1. Map columns to schema by content (dates, amounts, descriptions, etc)
2. Split merged cells (e.g., "100 CR" → amount + type)
3. Skip header-looking rows (all text, no numbers)
4. If not a transaction table, output: DISCARD
5. Otherwise output ONLY this JSON (no markdown, no explanation):
{{"rows": [{{"col1": "val1", "col2": "val2"}}, ...]}}"""

    print(f"    [LLM] Sending table {table_index} to Google AI…")
    try:
        raw = _call_google_ai(prompt, model_cfg)
    except Exception as e:
        print(f"    [LLM] ✗ API call failed: {e}")
        return _pad_to_schema(df, canonical_cols)

    if raw.strip().upper().startswith("DISCARD"):
        print(f"    [LLM] → Table {table_index} DISCARDED.")
        return None

    try:
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON.")
        parsed = json.loads(cleaned[start:end])
        rows = parsed.get("rows", [])
        if not rows:
            raise ValueError("Empty rows.")
        result = pd.DataFrame(rows)
        for cc in canonical_cols:
            if cc not in result.columns:
                result[cc] = np.nan
        print(f"    [LLM] ✓ Table {table_index} → {len(result)} rows.")
        return result[canonical_cols]
    except Exception as e:
        print(f"    [LLM] ✗ Parse failed: {e}")
        return _pad_to_schema(df, canonical_cols)

def _pad_to_schema(df: pd.DataFrame, canonical_cols: list[str]) -> pd.DataFrame:
    for cc in canonical_cols:
        if cc not in df.columns:
            df[cc] = np.nan
    return df[canonical_cols]

# ════════════════════════════════════════════════════════════
#  SECTION 7 — TABLE CLEANING & HEADERS
# ════════════════════════════════════════════════════════════

def _clean_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(map(str, c)).strip() for c in df.columns.values]
    df.columns = df.columns.astype(str)
    new_cols, seen = [], {}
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
    col_row = pd.Series(first_df.columns.tolist())
    col_score = score_row_as_header(col_row)
    if col_score >= 0.50:
        return first_df.columns.tolist()
    if len(first_df) > 0:
        row0_score = score_row_as_header(first_df.iloc[0])
        if row0_score >= 0.55:
            return [h.strip() for h in first_df.iloc[0].astype(str).tolist()]
    return first_df.columns.tolist()

# ════════════════════════════════════════════════════════════
#  SECTION 8 — TABLE PROCESSING PIPELINE
# ════════════════════════════════════════════════════════════

def process_table(
    raw_df: pd.DataFrame,
    canonical_cols: list[str],
    table_idx: int,
    is_first: bool,
    force_llm: bool,
    model_cfg: dict,
    last_compiled_row: dict | None,
) -> pd.DataFrame | None:
    """Full pipeline for one table."""
    df = _clean_raw_df(raw_df)
    if df.empty:
        print(f"  Table {table_idx}: empty, skipping.")
        return pd.DataFrame(columns=canonical_cols)

    # Sanity check
    if not is_first and not force_llm:
        if not table_matches_schema(df, canonical_cols):
            print(f"  Table {table_idx}: schema mismatch — DISCARDED.")
            return None

    # Detect repeated headers
    rows_to_drop = []
    for i in range(min(3, len(df))):
        score = score_row_as_header(df.iloc[i])
        if score >= 0.55 and not is_first:
            rows_to_drop.append(i)
            print(f"  Table {table_idx}: row {i} is header, dropping.")
        elif is_first and i == 0:
            col_score = score_row_as_header(pd.Series(df.columns.tolist()))
            if col_score < 0.40 and score >= 0.55:
                df.columns = df.iloc[0].astype(str).str.strip().tolist()
                rows_to_drop.append(0)
                print(f"  Table {table_idx}: promoted row 0 to header.")

    if rows_to_drop:
        df.drop(index=rows_to_drop, inplace=True)
        df.reset_index(drop=True, inplace=True)

    if df.empty:
        return pd.DataFrame(columns=canonical_cols)

    # Force LLM
    if force_llm:
        return llm_fix_table(df, canonical_cols, table_idx, model_cfg, last_compiled_row)

    # First table
    if is_first:
        aligned, ok = align_columns_to_schema(df, canonical_cols)
        if ok:
            return aligned
        print(f"  Table {table_idx}: first-table alignment failed → LLM.")
        return llm_fix_table(df, canonical_cols, table_idx, model_cfg, last_compiled_row)

    # Deterministic alignment
    aligned, ok = align_columns_to_schema(df, canonical_cols)
    if ok:
        print(f"  Table {table_idx}: deterministic alignment OK ({len(df)} rows).")
        return aligned

    # LLM fallback
    print(f"  Table {table_idx}: alignment failed → LLM.")
    return llm_fix_table(df, canonical_cols, table_idx, model_cfg, last_compiled_row)

# ════════════════════════════════════════════════════════════
#  SECTION 9 — MAIN EXTRACTOR
# ════════════════════════════════════════════════════════════

def run_extractor(model_cfg: dict, force_llm: bool, target_page: int, google_api_key: str | None = None):
    """Main extraction pipeline."""
    print_header("UPLOAD PDF FILES")
    print("Upload your bank statement PDF(s). You'll be prompted to select files.")

    # File upload handling (Colab-specific)
    try:
        from google.colab import files
        print("Select PDF file(s) to upload...")
        uploaded = files.upload()
    except ImportError:
        print("ERROR: This script requires Google Colab. Please run in Colab environment.")
        return

    if not uploaded:
        print("No file uploaded.")
        return

    # Initialize LLM
    if model_cfg["type"] == "google_ai":
        if not google_api_key:
            print("ERROR: Google API key required for this model.")
            return
        if not _load_google_ai(google_api_key):
            return
    else:
        try:
            _load_local_llm(model_cfg)
        except Exception as e:
            print(f"ERROR loading local model: {e}")
            return

    # Process PDFs
    converter = DocumentConverter()
    total_cost_estimate = 0.0

    for filename in uploaded.keys():
        pdf_filename = str(filename)
        print_header(f"PROCESSING: {pdf_filename}")

        try:
            result = converter.convert(pdf_filename)
            document = result.document

            if not document.tables:
                print("No tables detected.")
                continue

            print(f"Docling detected {len(document.tables)} table(s).")

            # Extract schema
            schema_df = select_schema_table(document, target_page)
            canonical_cols = extract_canonical_headers(schema_df)

            # Deduplicate column names
            seen = {}
            deduped = []
            for c in canonical_cols:
                c = c.strip()
                if c in seen:
                    seen[c] += 1
                    deduped.append(f"{c}_{seen[c]}")
                else:
                    seen[c] = 0
                    deduped.append(c)
            canonical_cols = deduped

            print(f"\nCanonical schema ({len(canonical_cols)} cols):")
            print("  " + " | ".join(canonical_cols[:5]) + ("..." if len(canonical_cols) > 5 else ""))

            # Cost estimate
            if model_cfg["type"] == "google_ai":
                wizard_estimate_cost(model_cfg, len(document.tables))
                total_cost_estimate += (
                    len(document.tables)
                    * model_cfg["estimated_tokens_per_table"]
                    * (model_cfg["cost_per_million_input"] + model_cfg["cost_per_million_output"])
                    / 1_000_000
                )

            # Export tables
            raw_dfs = []
            for t in document.tables:
                try:
                    raw_dfs.append(t.export_to_dataframe())
                except Exception as e:
                    print(f"  Warning: could not export table: {e}")

            # Process tables
            processed = []
            last_row_dict = None

            for i, raw_df in enumerate(raw_dfs):
                print(f"  Processing table {i+1}/{len(raw_dfs)}…")

                proc = process_table(
                    raw_df=raw_df,
                    canonical_cols=canonical_cols,
                    table_idx=i + 1,
                    is_first=(i == 0),
                    force_llm=force_llm,
                    model_cfg=model_cfg,
                    last_compiled_row=last_row_dict,
                )

                if proc is None:
                    continue
                if not proc.empty:
                    processed.append(proc)
                    last_valid = proc.dropna(how="all")
                    if not last_valid.empty:
                        last_row_dict = last_valid.iloc[-1].to_dict()

            if not processed:
                print("  All tables were discarded.")
                continue

            # Merge and save
            merged = pd.concat(processed, ignore_index=True)
            merged.dropna(how="all", inplace=True)
            merged.reset_index(drop=True, inplace=True)

            clean_name = re.sub(r"\.pdf$", "", pdf_filename, flags=re.IGNORECASE)
            out_file = f"Extracted_{clean_name}.xlsx"
            merged.to_excel(out_file, index=False)
            print(f"\n✓ {len(merged)} rows × {len(canonical_cols)} cols → {out_file}")

            # Download
            try:
                files.download(out_file)
            except Exception:
                print(f"  (File saved to Colab filesystem: {out_file})")

        except Exception:
            import traceback
            print(f"\n✗ Error processing {pdf_filename}:")
            traceback.print_exc()

        finally:
            if os.path.exists(pdf_filename):
                os.remove(pdf_filename)
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass

    print_header("COMPLETE")
    if model_cfg["type"] == "google_ai":
        print(f"Total estimated API cost: ${total_cost_estimate:.4f}")
    print("All files processed.")

# ════════════════════════════════════════════════════════════
#  ENTRY POINT — WIZARD MODE
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  BANK STATEMENT PDF → EXCEL EXTRACTOR v3 (WIZARD MODE)")
    print("="*60)

    # Wizard flow
    model_cfg = wizard_select_model()
    target_page = wizard_select_page()
    force_llm = wizard_confirm_force_llm()

    google_api_key = None
    if model_cfg["type"] == "google_ai":
        google_api_key = wizard_get_google_api_key()
        if not google_api_key:
            print("\nERROR: Google API key is required for this model.")
            sys.exit(1)

    # Confirm settings
    print_header("SUMMARY")
    print(f"  Model: {model_cfg['label']}")
    print(f"  Header page: {target_page}")
    print(f"  Force LLM: {'Yes' if force_llm else 'No'}")
    if model_cfg["type"] == "google_ai":
        print(f"  API Key: {'***' + google_api_key[-8:] if google_api_key else 'Not set'}")

    confirm = input("\nProceed? (yes/no): ").lower().strip()
    if confirm not in ("yes", "y"):
        print("Cancelled.")
        sys.exit(0)

    # Run
    run_extractor(model_cfg, force_llm, target_page, google_api_key)