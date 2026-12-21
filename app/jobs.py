"""Queued batches with bounded file workers sharing one Paddle GPU pipeline."""

from __future__ import annotations

import threading
import time
import uuid
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import pdfparse
from .export import to_xlsx
from .pipeline import compile_tables, refine_financial_table


@dataclass
class FileResult:
    filename: str
    status: str = "pending"
    error: str | None = None
    row_count: int = 0
    table_count: int = 0
    columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    xlsx_path: Path | None = None
    unstructured_count: int = 0
    raw_view_count: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    progress: dict = field(default_factory=lambda: {"stage": "queued"})


@dataclass
class Job:
    id: str
    file_paths: list[Path]
    original_names: list[str]
    password: str | None
    full_page_recovery: bool = True
    use_layout_deform: bool = True
    llm_mode: str = "off"
    llm_passes: int = 1
    llm_api_key: str | None = field(default=None, repr=False)
    status: str = "queued"
    log: list[dict] = field(default_factory=list)
    files: list[FileResult] = field(default_factory=list)
    error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_log(self, msg: str, level: str = "info") -> int:
        with self._lock:
            self.log.append({"i": len(self.log), "level": level, "msg": msg})
            return len(self.log)


class JobManager:
    """One queued batch, two file workers, one shared inference pipeline."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._jobs_lock = threading.Lock()
        self._queue: list[str] = []
        self._wakeup = threading.Event()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def create_job(self, file_paths: list[Path], original_names: list[str],
                   password: str | None, full_page_recovery: bool = True,
                   use_layout_deform: bool = True, llm_mode: str = "off",
                   llm_passes: int = 1, llm_api_key: str = "", llm_consent: bool = False) -> Job:
        if not file_paths or len(file_paths) != len(original_names):
            raise ValueError("Each PDF must have an original filename.")
        if llm_mode not in ("off", "fast", "thorough") or not 1 <= llm_passes <= 3:
            raise ValueError("Invalid LLM processing options.")
        if llm_mode != "off" and not llm_consent:
            raise ValueError("External table processing requires explicit consent.")
        job = Job(uuid.uuid4().hex, file_paths, original_names, password,
                  full_page_recovery=full_page_recovery, use_layout_deform=use_layout_deform,
                  llm_mode=llm_mode, llm_passes=llm_passes,
                  llm_api_key=(llm_api_key.strip() or os.environ.get("VSLLM_API_KEY", "").strip() or None)
                  if llm_mode != "off" else None)
        job.files = [FileResult(filename=name) for name in original_names]
        with self._jobs_lock:
            self._jobs[job.id] = job
            self._queue.append(job.id)
        self._wakeup.set()
        return job

    def get_job(self, job_id: str) -> Job | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def _run_worker(self):
        while True:
            with self._jobs_lock:
                job_id = self._queue.pop(0) if self._queue else None
            if job_id is None:
                self._wakeup.wait(timeout=1.0)
                self._wakeup.clear()
                continue
            job = self.get_job(job_id)
            if job is not None:
                self._execute(job)

    def _execute(self, job: Job):
        job.status = "running"
        job.add_log(f"Job started — LLM {job.llm_mode}, files: {len(job.file_paths)}")
        try:
            # CPU compilation/export overlaps the next file's GPU extraction.
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(self._process_file, job, idx, path, result)
                           for idx, (path, result) in enumerate(zip(job.file_paths, job.files))]
                for future in futures:
                    future.result()
            failures = sum(result.status == "error" for result in job.files)
            job.status = "error" if failures == len(job.files) else "done"
            if failures:
                job.error = f"{failures} of {len(job.files)} file(s) failed."
            job.add_log(job.error or "Job complete.", level="warn" if failures else "info")
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.add_log(f"Job failed: {exc}", level="error")
        finally:
            job.password = None
            job.llm_api_key = None

    def _process_file(self, job: Job, idx: int, path: Path, result: FileResult):
        result.status = "running"
        started = time.monotonic()
        result.started_at = started
        result.progress = {"stage": "opening", "detail": "Opening PDF and checking password"}
        workdir = self.workdir / job.id / str(idx)
        decrypted = None
        warnings = result.warnings

        def log(message, level="info"):
            if message.startswith("ERROR:"):
                level = "error"
            if level == "warn" or message.startswith("WARNING:"):
                warnings.append(message)
                level = "warn"
            if not message.startswith((f"{result.filename}:", f"✓ {result.filename}:")):
                message = f"{result.filename}: {message}"
            job.add_log(message, level=level)

        def progress(event):
            with job._lock:
                if "detail" in event and "reason" not in event:
                    result.progress["reason"] = ""
                result.progress.update(event)
                if "table_count" in event:
                    result.table_count = event["table_count"]

        try:
            workdir.mkdir(parents=True, exist_ok=True)
            if pdfparse.is_encrypted(path):
                if not job.password:
                    raise pdfparse.PDFPasswordError(
                        f"'{result.filename}' is password-protected — provide the password and re-upload."
                    )
                decrypted = pdfparse.decrypt_pdf(path, job.password, workdir)
                path = decrypted

            log(f"{result.filename}: stage 1/4 — Paddle extraction")
            if not job.full_page_recovery:
                log("WARNING: Every-page comparison is disabled for speed; partial row omissions may remain unchecked.")
            progress({"stage": "loading", "detail": "Preparing Paddle models; first use may download weights"})
            extracted = pdfparse.extract_tables(
                path, log=log, full_page_recovery=job.full_page_recovery,
                use_layout_deform=job.use_layout_deform, progress=progress,
            )
            if not extracted:
                raise ValueError("No tables detected in this PDF.")
            result.unstructured_count = sum(getattr(table, "unstructured", False) for table in extracted)
            result.table_count = len(extracted) - result.unstructured_count
            result.raw_view_count = len(extracted)
            progress({"stage": "compiling", "detail": "Aligning financial columns and joining transaction continuations"})
            log(f"{result.filename}: stage 2/4 — compiling {result.table_count} structured tables; "
                f"{result.unstructured_count} source-text views retained")
            compilation_error = None
            try:
                merged = compile_tables(extracted, log=log)
            except Exception as exc:
                compilation_error = str(exc)
                log(f"WARNING: Compilation failed: {exc}. Raw tables preserved.")
                merged = pd.DataFrame()
            deterministic = merged.copy(deep=True)
            if job.llm_mode != "off" and not merged.empty:
                if not job.llm_api_key:
                    log("WARNING: LLM processing skipped: no VSLLM key supplied; deterministic output retained.")
                else:
                    from .llm import VSLLMClient
                    client = VSLLMClient(job.llm_api_key, log=log, progress=progress)
                    try:
                        merged = refine_financial_table(deterministic, client, job.llm_mode, job.llm_passes, log, progress)
                    except Exception:
                        log("WARNING: Optional LLM processing failed; deterministic output retained.")
                        merged = deterministic
                    finally:
                        client._api_key = None
            log(f"{result.filename}: stage 3/4 — preparing review sheets")
            result.row_count = len(merged)
            result.columns = [str(col) for col in merged.columns]
            output = workdir / f"Extracted_{Path(result.filename).stem}.xlsx"
            log(f"{result.filename}: stage 4/4 — Excel export")
            progress({"stage": "exporting", "detail": "Writing Statement, Raw, Sources and Review sheets"})
            to_xlsx(merged, output, raw_tables=extracted, warnings=warnings,
                    deterministic=deterministic if job.llm_mode != "off" else None)
            result.xlsx_path = output
            if merged.empty:
                raise ValueError(compilation_error or "No reliable transaction table compiled. Review the raw sheets in the export.")
            result.status = "done"
            progress({"stage": "done", "detail": "Workbook ready; compare financial values with the source PDF"})
            log(f"✓ {result.filename}: {len(merged)} rows in {time.monotonic() - started:.1f}s")
        except Exception as exc:
            result.status = "error"
            result.error = str(exc)
            progress({"stage": "error", "detail": str(exc)})
            log(f"{result.filename}: {exc}", level="error")
        finally:
            result.finished_at = time.monotonic()
            if decrypted is not None:
                try:
                    decrypted.unlink(missing_ok=True)
                except OSError:
                    log(f"{result.filename}: could not remove decrypted temporary PDF.", level="warn")

    def preview_rows(self, job: Job, file_idx: int, max_rows: int = 50) -> dict:
        result = job.files[file_idx]
        if result.xlsx_path is None or not result.xlsx_path.is_file():
            return {"columns": [], "rows": []}
        df = pd.read_excel(result.xlsx_path, dtype=str, keep_default_na=False).head(max_rows)
        return {"columns": [str(col) for col in df.columns], "rows": df.values.tolist()}
