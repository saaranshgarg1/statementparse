"""VSLLM (OpenAI-compatible) client for stubborn-table post-processing.

Endpoint: https://vsllm.cc/v1
Model chain: gemini-3.8-flash (primary) -> gemini-3.8-flash-api (fallback).
Per-request retry policy with sticky model switch on quota exhaustion:

  429 + retryDelay <= 60s  -> transient rate limit: sleep + retry (max 3)
  429 otherwise            -> quota exhausted: switch model (sticky), or fail
  5xx / network            -> exponential backoff (1s, 2s, 4s), max 3
  other 4xx                -> config error (bad key / bad request): fail fast

JSON is parsed from the text (fence stripping + outermost braces). Tables
are processed in row-chunks so nothing beyond row 40 is ever dropped.
"""

from __future__ import annotations

import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

from .pipeline import LogFn, pad_to_schema, dedup_columns

VSLLM_BASE_URL = os.environ.get("VSLLM_BASE_URL", "https://vsllm.cc/v1")
MODELS = ["gemini-3.8-flash", "gemini-3.8-flash-api"]

CHUNK_ROWS = 20          # rows per LLM request (reduced from 40 to lower token load)
MAX_TRANSIENT_RETRIES = 3
MAX_SERVER_RETRIES = 3
TRANSIENT_RETRY_DELAY_MAX = 60.0   # seconds; above this treat 429 as exhausted
REQUEST_TIMEOUT = 120.0            # seconds per HTTP request


class LLMError(Exception):
    """Base error for LLM-layer failures."""


class LLMConfigError(LLMError):
    """Bad API key / bad request — user must fix settings."""


class LLMExhaustedError(LLMError):
    """All models in the chain are quota-exhausted."""


class _ModelSwitched(Exception):
    """Internal control-flow signal: model switched, retry the request."""

    def __init__(self, new_model: str):
        super().__init__(new_model)
        self.new_model = new_model


def _response_text(resp) -> str:
    text = getattr(resp, "text", "") or ""
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error", data)
            if isinstance(err, dict):
                text = f"{text} {err.get('message', '')}"
    except Exception:
        pass
    return text


def _parse_retry_delay(resp) -> float | None:
    """Extract retry delay (seconds) from a 429 response."""
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw:
        try:
            return float(str(raw).rstrip("s"))
        except ValueError:
            pass
    try:
        data = resp.json()
    except Exception:
        return None
    err = data.get("error", data) if isinstance(data, dict) else {}
    detail_list = err.get("details", []) if isinstance(err, dict) else []
    if not isinstance(detail_list, list):
        return None
    for d in detail_list:
        if not isinstance(d, dict):
            continue
        if d.get("@type", "").endswith("RetryInfo") and "retryDelay" in d:
            raw = str(d["retryDelay"]).rstrip("s")
            try:
                return float(raw)
            except ValueError:
                return None
    return None


def _looks_daily_exhausted(resp) -> bool:
    """Heuristic: quota message mentions daily/per-day exhaustion."""
    msg = _response_text(resp).lower()
    return any(t in msg for t in ("per day", "daily", "quota", "exceeded"))


class VSLLMClient:
    def __init__(self, api_key: str | None, log: LogFn | None = None,
                 base_url: str | None = None):
        self._api_key = api_key
        self._base_url = (base_url or os.environ.get("VSLLM_BASE_URL")
                          or VSLLM_BASE_URL).rstrip("/")
        self._model_idx = 0
        self._log = log or (lambda _m: None)

    @property
    def current_model(self) -> str:
        return MODELS[self._model_idx]

    # ── generation with retry / model-switch policy ────────────

    def generate(self, prompt: str, max_output_tokens: int = 4096) -> str:
        while True:
            try:
                return self._generate_once(prompt, max_output_tokens)
            except _ModelSwitched as sw:
                self._log(f"[LLM] retrying on {sw.new_model}")

    def _generate_once(self, prompt: str, max_output_tokens: int) -> str:
        if not self._api_key:
            raise LLMConfigError(
                "No VSLLM API key configured — add one in Settings."
            )

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.current_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": max_output_tokens,
        }

        transient_retries = 0
        server_retries = 0
        backoff = 1.0

        while True:
            try:
                resp = requests.post(
                    url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT
                )
            except requests.RequestException as e:
                if server_retries >= MAX_SERVER_RETRIES:
                    raise LLMError(f"Network/API failure after retries: {e}") from e
                server_retries += 1
                self._log(f"[LLM] network error — retrying in {backoff:.0f}s")
                time.sleep(backoff)
                backoff *= 2
                continue

            code = resp.status_code

            if 200 <= code < 300:
                try:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                except Exception as e:
                    raise LLMError(f"Malformed VSLLM response: {e}") from e
                return (content or "").strip()

            # 429: rate limit (transient) or quota exhaustion (switch)
            if code == 429:
                if transient_retries >= MAX_TRANSIENT_RETRIES:
                    return self._switch_or_fail(resp)
                delay = _parse_retry_delay(resp)
                if (delay is not None
                        and delay <= TRANSIENT_RETRY_DELAY_MAX
                        and not _looks_daily_exhausted(resp)):
                    transient_retries += 1
                    wait = min(delay if delay > 0 else 1.0,
                               TRANSIENT_RETRY_DELAY_MAX)
                    self._log(
                        f"[LLM] 429 rate limit — waiting {wait:.0f}s "
                        f"(retry {transient_retries}/{MAX_TRANSIENT_RETRIES})"
                    )
                    time.sleep(wait)
                    continue
                return self._switch_or_fail(resp)

            # 5xx: server-side, backoff and retry
            if 500 <= code < 600:
                if server_retries >= MAX_SERVER_RETRIES:
                    raise LLMError(
                        f"Server error {code} persisted after retries: "
                        f"{_response_text(resp)[:300]}"
                    )
                server_retries += 1
                self._log(f"[LLM] server error {code} — retrying in {backoff:.0f}s")
                time.sleep(backoff)
                backoff *= 2
                continue

            # Other 4xx (400 bad request, 403 bad key, 404 model id…)
            raise LLMConfigError(
                f"API error {code}: {_response_text(resp)[:500]}"
            )

    def _switch_or_fail(self, err):
        """Switch to the next model in the chain (sticky), or raise if exhausted."""
        if self._model_idx < len(MODELS) - 1:
            old = self.current_model
            self._model_idx += 1
            self._log(
                f"[LLM] quota exhausted on {old} → switching to {self.current_model}"
            )
            raise _ModelSwitched(self.current_model)
        raise LLMExhaustedError(
            f"Quota exhausted on all models ({', '.join(MODELS)}): "
            f"{_response_text(err)[:300]}"
        ) from None

    # ── table fixing (chunked) ─────────────────────────────────

    def fix_table(self, df: pd.DataFrame, canonical_cols: list[str],
                  table_idx: int, last_compiled_row: dict | None = None,
                  log: LogFn = lambda _m: None) -> pd.DataFrame | None:
        """Re-map a table into the canonical schema via the LLM.

        Processes the table in CHUNK_ROWS-row chunks (the legacy script
        capped at 40 rows and silently dropped the rest — this fixes that),
        carrying the last compiled row as context between chunks.

        Returns a DataFrame with canonical columns, or None if the LLM
        discards the table as non-transactional.
        """
        if len(df) == 0:
            return pd.DataFrame(columns=canonical_cols)

        fixed_chunks: list[pd.DataFrame] = []
        discarded = True
        last_row = last_compiled_row
        num_chunks = (len(df) + CHUNK_ROWS - 1) // CHUNK_ROWS

        for start in range(0, len(df), CHUNK_ROWS):
            chunk = df.iloc[start:start + CHUNK_ROWS]
            chunk_num = start // CHUNK_ROWS + 1
            log(f"[LLM] table {table_idx}: chunk {chunk_num}/{num_chunks} ({len(chunk)} rows) → {self.current_model}")
            fixed = self._fix_chunk(chunk, canonical_cols, table_idx, last_row, log)
            if fixed is None:
                # First chunk DISCARD → whole table is not transactional
                if start == 0:
                    log(f"[LLM] → Table {table_idx} DISCARDED.")
                    return None
                break
            discarded = False
            if not fixed.empty:
                fixed_chunks.append(fixed)
                last_valid = fixed.dropna(how="all")
                if not last_valid.empty:
                    last_row = last_valid.iloc[-1].to_dict()
                log(f"[LLM] table {table_idx}: chunk {chunk_num}/{num_chunks} → {len(fixed)} rows kept")

        if discarded or not fixed_chunks:
            return pd.DataFrame(columns=canonical_cols)

        result = pd.concat(fixed_chunks, ignore_index=True)
        # The LLM may emit duplicate column names across chunks
        if len(result.columns) != len(set(result.columns)):
            result.columns = dedup_columns(list(result.columns))
        log(f"[LLM] ✓ Table {table_idx} → {len(result)} rows ({num_chunks} chunks)")
        return result

    def _fix_chunk(self, chunk: pd.DataFrame, canonical_cols: list[str],
                   table_idx: int, last_compiled_row: dict | None,
                   log: LogFn) -> pd.DataFrame | None:
        """LLM-fix one ≤CHUNK_ROWS slice. Returns df, None (DISCARD), or a
        padded fallback df on unrecoverable parse failure."""
        compact = _df_to_compact_text(chunk, max_rows=CHUNK_ROWS)
        schema_str = json.dumps(canonical_cols)

        last_row_ctx = ""
        if last_compiled_row:
            last_row_ctx = f"\nPrevious row: {json.dumps(last_compiled_row, default=str)}"

        prompt = _build_prompt(compact, schema_str, last_row_ctx)

        log(f"[LLM] table {table_idx} chunk ({len(chunk)} rows) → {self.current_model}")
        raw = self.generate(prompt)

        if raw.strip().upper().startswith("DISCARD"):
            return None

        # Parse JSON; one re-prompt retry before falling back to padding
        for attempt in (1, 2):
            try:
                parsed = _extract_json_object(raw)
                rows = parsed.get("rows", [])
                if not rows:
                    raise ValueError("Empty rows.")
                result = pd.DataFrame(rows)
                for cc in canonical_cols:
                    if cc not in result.columns:
                        result[cc] = np.nan
                return result[canonical_cols]
            except Exception as e:
                if attempt == 2:
                    log(f"[LLM] ✗ JSON parse failed for table {table_idx}: {e}")
                    log(f"[LLM] Raw response snippet: {raw[:300]}")
                    return pad_to_schema(chunk, canonical_cols)
                log(f"[LLM] JSON parse failed once ({e}) — re-prompting.")
                raw = self.generate(
                    prompt + "\n\nIMPORTANT: Output ONLY the raw JSON object, nothing else."
                )
        return pad_to_schema(chunk, canonical_cols)  # unreachable, keeps type-checkers calm


# ══════════════════════════════════════════════════════════════════
#  Helpers (module-level for testability)
# ══════════════════════════════════════════════════════════════════

def _df_to_compact_text(df: pd.DataFrame, max_rows: int = 20) -> str:
    """Compact pipe-separated text of the table, cells truncated for tokens."""
    rows = df.fillna("").astype(str).values.tolist()
    header = list(df.columns)
    truncated_header = [h[:20] if isinstance(h, str) else h for h in header]
    truncated_rows = []
    for row in rows[:max_rows]:
        truncated_rows.append([str(v)[:30] if v else "" for v in row])
    lines = [" | ".join(truncated_header)]
    lines += [" | ".join(r) for r in truncated_rows]
    return "\n".join(lines)


def _extract_json_object(raw: str) -> dict:
    """Pull the outermost JSON object out of an LLM text response."""
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError("No JSON object found in LLM response.")
    return json.loads(cleaned[start:end])


def _build_prompt(compact: str, schema_str: str, last_row_ctx: str) -> str:
    return f"""Map table to schema columns. Output JSON only.

SCHEMA: {schema_str}
{last_row_ctx}

TABLE:
{compact}

RULES:
- Map by content (dates, amounts, descriptions)
- Split merged: "100 CR" → amount + type
- Skip header rows (no numbers)
- If not transactions: DISCARD
- Merge-split duplicated rows smartly

OUTPUT: {{"rows": [{{"col": "val"}}, ...]}}"""
