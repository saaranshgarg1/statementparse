"""Background job orchestration.

One job = one batch upload (one or more PDFs). Jobs run sequentially in a
worker thread (Docling is CPU-heavy). Every interesting event is appended
to a per-job log; the UI polls for log lines past a cursor.
"""

from __future__ import annotations

import re
import threading
import uuid
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from . import config as config_mod
from . import pdfparse
from .export import to_xlsx
from .llm import GemmaClient, LLMConfigError, LLMError, LLMExhaustedError
from .pipeline import (
    LogFn,
    _clean_raw_df,
    dedup_columns,
    extract_canonical_headers,
    process_table,
    score_row_as_header,
    table_matches_schema,
)


@dataclass
class FileResult:
    filename: str
    status: str = "pending"           # pending | running | done | error
    error: str | None = None
    row_count: int = 0
    table_count: int = 0
    columns: list[str] = field(default_factory=list)
    xlsx_path: Path | None = None


@dataclass
class Job:
    id: str
    file_paths: list[Path]
    original_names: list[str]
    password: str | None
    mode: str                          # "fast" | "thorough"
    status: str = "queued"             # queued | running | done | error
    log: list[dict] = field(default_factory=list)
    files: list[FileResult] = field(default_factory=list)
    error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_log(self, msg: str, level: str = "info") -> int:
        with self._lock:
            self.log.append({"i": len(self.log), "level": level, "msg": msg})
            return len(self.log)


class JobManager:
    """Owns jobs; runs them one at a time on a single worker thread."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._jobs_lock = threading.Lock()
        self._queue: list[str] = []
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._wakeup = threading.Event()
        self._worker.start()

    # ── public API (called from server threads) ───────────────

    def create_job(self, file_paths: list[Path], original_names: list[str],
                   password: str | None, mode: str) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            file_paths=file_paths,
            original_names=original_names,
            password=password,
            mode=mode,
        )
        job.files = [FileResult(filename=n) for n in original_names]
        with self._jobs_lock:
            self._jobs[job.id] = job
            self._queue.append(job.id)
        self._wakeup.set()
        return job

    def get_job(self, job_id: str) -> Job | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    # ── worker loop ────────────────────────────────────────────

    def _run_worker(self):
        while True:
            job_id = None
            with self._jobs_lock:
                if self._queue:
                    job_id = self._queue.pop(0)
            if job_id is None:
                self._wakeup.wait(timeout=1.0)
                self._wakeup.clear()
                continue
            job = self.get_job(job_id)
            if job is None:
                continue
            self._execute(job)

    def _execute(self, job: Job):
        job.status = "running"
        job.add_log(f"Job started — mode: {job.mode}, files: {len(job.file_paths)}")

        try:
            self._process_job(job)
            job.status = "done"
            job.add_log("Job complete.")
        except LLMConfigError as e:
            job.status = "error"
            job.error = str(e)
            job.add_log(f"API configuration error: {e}", level="error")
        except LLMExhaustedError as e:
            job.status = "error"
            job.error = str(e)
            job.add_log(f"All model quota exhausted: {e}", level="error")
        except LLMError as e:
            job.status = "error"
            job.error = str(e)
            job.add_log(f"LLM error: {e}", level="error")
        except Exception as e:
            job.status = "error"
            job.error = str(e)
            job.add_log(f"Unexpected error: {e}", level="error")
            job.add_log(traceback.format_exc(), level="debug")

    # ── per-job processing ─────────────────────────────────────

    def _process_job(self, job: Job):
        settings = config_mod.load_settings()
        api_key = settings["api_key"]
        mode = job.mode or settings["default_mode"]

        llm_client = GemmaClient(api_key, log=job.add_log)
        if not api_key:
            if mode == "thorough":
                raise LLMConfigError(
                    "Thorough mode requires a Google AI Studio API key — "
                    "add one in Settings."
                )
            # Fast mode without a key: deterministic only, warn on fallback need.
            llm_client = None
            job.add_log("No API key set — running in deterministic-only mode. "
                        "Stubborn tables will be kept best-effort.", level="warn")

        for idx, (path, result) in enumerate(zip(job.file_paths, job.files)):
            result.status = "running"
            job.add_log(f"── {result.filename} ──")
            try:
                self._process_one_file(job, path, result, mode, llm_client)
                result.status = "done"
            except pdfparse.PDFPasswordError as e:
                result.status = "error"
                result.error = str(e)
                job.add_log(str(e), level="error")
            except Exception as e:
                result.status = "error"
                result.error = str(e)
                job.add_log(f"Error on {result.filename}: {e}", level="error")
                job.add_log(traceback.format_exc(), level="debug")

    def _process_one_file(self, job: Job, path: Path, result: FileResult,
                          mode: str, llm_client: GemmaClient):
        log: LogFn = job.add_log
        import time
        file_start = time.time()

        # 1. Password handling
        workdir = self.workdir / job.id
        workdir.mkdir(parents=True, exist_ok=True)
        if pdfparse.is_encrypted(path):
            if not job.password:
                raise pdfparse.PDFPasswordError(
                    f"'{result.filename}' is password-protected — "
                    "provide the password and re-upload."
                )
            log(f"{result.filename}: encrypted — decrypting…")
            path = pdfparse.decrypt_pdf(path, job.password, workdir)

        # 2. Docling conversion
        # Fast mode: skip OCR for digital PDFs (much faster), but auto-enable
        # OCR when the PDF is a scan (no text layer) — otherwise nothing is
        # extractable. Thorough mode: always OCR.
        use_ocr = True
        log(f"{result.filename}: stage 1/4 — Docling conversion (OCR={'on' if use_ocr else 'off'})…")
        conv_start = time.time()
        document = pdfparse.convert_pdf(path, use_ocr=use_ocr, log=log)
        log(f"{result.filename}: Docling done in {time.time() - conv_start:.1f}s")

        if not document.tables:
            result.error = "No tables detected in this PDF."
            log(f"{result.filename}: no tables detected.", level="error")
            return

        log(f"{result.filename}: {len(document.tables)} table(s) detected.")
        result.table_count = len(document.tables)

        # 3. Export raw tables
        raw_dfs: list[pd.DataFrame] = []
        for t in document.tables:
            try:
                try:
                    raw_dfs.append(t.export_to_dataframe(doc=document))
                except TypeError:  # older docling without the doc kwarg
                    raw_dfs.append(t.export_to_dataframe())
            except Exception as e:
                log(f"Warning: could not export a table: {e}", level="warn")

        if not raw_dfs:
            result.error = "No exportable tables found."
            return

        # 4. Canonical schema from the best table
        schema_df = _select_schema_table(document, raw_dfs, log)
        canonical_cols = dedup_columns(extract_canonical_headers(schema_df))
        log(f"{result.filename}: stage 2/4 — schema extraction ({len(canonical_cols)} columns)")

        # 5. Process every table
        force_llm = (mode == "thorough")
        processed: list[pd.DataFrame] = []
        last_row_dict: dict | None = None

        for i, raw_df in enumerate(raw_dfs):
            table_start = time.time()
            log(f"{result.filename}: stage 3/4 — table {i + 1}/{len(raw_dfs)} ({len(raw_df)} rows, {len(raw_df.columns)} cols)")
            proc = process_table(
                raw_df=raw_df,
                canonical_cols=canonical_cols,
                table_idx=i + 1,
                is_first=(i == 0),
                force_llm=force_llm,
                llm_client=llm_client,
                last_compiled_row=last_row_dict,
                log=log,
            )
            if proc is None:
                log(f"  → table {i + 1} discarded (non-transactional) in {time.time() - table_start:.1f}s")
                continue
            if not proc.empty:
                processed.append(proc)
                last_valid = proc.dropna(how="all")
                if not last_valid.empty:
                    last_row_dict = last_valid.iloc[-1].to_dict()
                log(f"  → table {i + 1}: {len(proc)} rows kept in {time.time() - table_start:.1f}s")

        if not processed:
            result.error = "All tables were discarded or empty."
            log(f"{result.filename}: nothing extracted.", level="error")
            return

        # 6. Merge + export
        log(f"{result.filename}: stage 4/4 — merging {len(processed)} tables + Excel export")
        merge_start = time.time()
        merged = pd.concat(processed, ignore_index=True)
        merged.dropna(how="all", inplace=True)
        merged.reset_index(drop=True, inplace=True)

        clean_name = re.sub(r"\.pdf$", "", result.filename, flags=re.IGNORECASE)
        out_file = workdir / f"Extracted_{clean_name}.xlsx"
        to_xlsx(merged, out_file)

        result.row_count = len(merged)
        result.columns = [str(c) for c in merged.columns]
        result.xlsx_path = out_file
        total_time = time.time() - file_start
        log(f"✓ {result.filename}: {len(merged)} rows × {len(canonical_cols)} cols in {total_time:.1f}s total → {out_file.name}")

    # ── preview ────────────────────────────────────────────────

    def preview_rows(self, job: Job, file_idx: int, max_rows: int = 50) -> dict:
        result = job.files[file_idx]
        if result.xlsx_path is None or not result.xlsx_path.is_file():
            return {"columns": [], "rows": []}
        df = pd.read_excel(result.xlsx_path).head(max_rows)
        return {
            "columns": [str(c) for c in df.columns],
            "rows": df.fillna("").astype(str).values.tolist(),
        }


# ══════════════════════════════════════════════════════════════════
#  Schema table selection (ported from legacy v3, auto page pick)
# ══════════════════════════════════════════════════════════════════

def _table_page(table) -> int | None:
    prov = getattr(table, "prov", None) or []
    pages = [getattr(p, "page_no", None) for p in prov]
    pages = [p for p in pages if p is not None]
    return min(pages) if pages else None


def _select_schema_table(document, raw_dfs: list[pd.DataFrame], log: LogFn) -> pd.DataFrame:
    """Pick the schema source table: largest table on page 1 if any,
    otherwise the largest table overall."""
    page1: list[tuple[int, pd.DataFrame]] = []
    others: list[tuple[int, pd.DataFrame]] = []

    for table, raw in zip(document.tables, raw_dfs):
        try:
            cleaned = _clean_raw_df(raw)
        except Exception:
            continue
        size = cleaned.shape[0] * cleaned.shape[1]
        page = _table_page(table)
        if page == 1:
            page1.append((size, cleaned))
        else:
            others.append((size, cleaned))

    pool = page1 or others
    if not pool:
        raise ValueError("No exportable tables found.")
    pool.sort(key=lambda x: x[0], reverse=True)
    best = pool[0][1]
    log(f"Schema source: largest table "
        f"({best.shape[0]}r × {best.shape[1]}c, "
        f"{'page 1' if page1 else 'whole document'}).")
    return best
