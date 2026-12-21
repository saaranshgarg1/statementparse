"""FastAPI UI with private, unguessable job links for previews and exports."""

from __future__ import annotations

import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .jobs import JobManager

app = FastAPI(title="StatementParse", docs_url=None, redoc_url=None)


@app.middleware("http")
async def keep_job_links_private(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def static_dir() -> Path:
    """Locate static assets — works both in dev and under PyInstaller."""
    if getattr(sys, "frozen", False):  # PyInstaller onedir
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        candidate = base / "static"
        if candidate.is_dir():
            return candidate
        return Path(sys.executable).parent / "static"
    return Path(__file__).parent / "static"


def data_dir() -> Path:
    """Writable scratch dir for uploads, results, decrypted PDFs."""
    if getattr(sys, "frozen", False):
        # Next to the exe — predictable for a portable onedir bundle.
        base = Path(sys.executable).parent / "statementparse_data"
    else:
        from platformdirs import user_data_dir
        base = Path(user_data_dir("statementparse"))
    base.mkdir(parents=True, exist_ok=True)
    return base


manager = JobManager(workdir=data_dir() / "work")


@app.get("/")
def index():
    return FileResponse(static_dir() / "index.html")


# ── health ────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "engine": "paddle"}


# ── jobs ──────────────────────────────────────────────────────

@app.post("/api/jobs")
async def create_job(
    files: list[UploadFile] = File(...),
    password: str = Form(default=""),
    full_page_recovery: bool = Form(default=True),
    use_layout_deform: bool = Form(default=True),
    llm_mode: Annotated[str, Form()] = "off",
    llm_passes: Annotated[int, Form(ge=1, le=3)] = 1,
    llm_api_key: Annotated[str, Form()] = "",
    llm_consent: Annotated[bool, Form()] = False,
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if llm_mode not in ("off", "fast", "thorough") or not 1 <= llm_passes <= 3:
        raise HTTPException(status_code=400, detail="Choose Off, Fast or Thorough and 1–3 LLM passes.")
    if llm_mode != "off" and not llm_consent:
        raise HTTPException(status_code=400, detail="External table processing requires explicit consent.")

    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    upload_dir = data_dir() / "uploads" / uuid.uuid4().hex[:12]
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    names: list[str] = []
    try:
        for idx, f in enumerate(files):
            name = Path(f.filename.replace("\\", "/")).name
            dest = upload_dir / f"{idx}.pdf"
            size = 0
            with dest.open("wb") as output:
                while chunk := await f.read(1024 * 1024):
                    size += len(chunk)
                    if size > 200 * 1024 * 1024:
                        raise HTTPException(status_code=413, detail="Each PDF must be at most 200 MB.")
                    output.write(chunk)
            if not size:
                raise HTTPException(status_code=400, detail=f"'{name}' is empty.")
            saved.append(dest)
            names.append(name)
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    finally:
        for f in files:
            await f.close()

    job = manager.create_job(
        file_paths=saved,
        original_names=names,
        password=password or None,
        full_page_recovery=full_page_recovery,
        use_layout_deform=use_layout_deform,
        llm_mode=llm_mode, llm_passes=llm_passes, llm_api_key=llm_api_key,
        llm_consent=llm_consent,
    )
    return {"job_id": job.id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, since: int = 0):
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    with job._lock:
        log_lines = [l for l in job.log if l["i"] >= since]
        files = [
            {
                "filename": fr.filename,
                "status": fr.status,
                "error": fr.error,
                "row_count": fr.row_count,
                "table_count": fr.table_count,
                "columns": fr.columns,
                "warning_count": len(fr.warnings),
                "warnings": list(fr.warnings),
                "unstructured_count": fr.unstructured_count,
                "raw_view_count": fr.raw_view_count,
                "needs_review": bool(fr.warnings or fr.error or fr.progress.get("missing_pages") or fr.progress.get("failed_pages")),
                "progress": dict(fr.progress),
                "elapsed_seconds": round((fr.finished_at or time.monotonic()) - fr.started_at, 1) if fr.started_at else 0,
                "has_xlsx": fr.xlsx_path is not None,
            }
            for fr in job.files
        ]
        return {
            "job_id": job.id,
            "status": job.status,
            "options": {"full_page_recovery": job.full_page_recovery,
                        "use_layout_deform": job.use_layout_deform,
                        "llm_mode": job.llm_mode, "llm_passes": job.llm_passes},
            "error": job.error,
            "files": files,
            "log": log_lines,
        }


@app.get("/api/jobs/{job_id}/preview/{file_idx}")
def job_preview(job_id: str, file_idx: int):
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if not (0 <= file_idx < len(job.files)):
        raise HTTPException(status_code=404, detail="File index out of range.")
    return JSONResponse(manager.preview_rows(job, file_idx))


@app.get("/api/jobs/{job_id}/download/{file_idx}")
def job_download(job_id: str, file_idx: int):
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if not (0 <= file_idx < len(job.files)):
        raise HTTPException(status_code=404, detail="File index out of range.")
    result = job.files[file_idx]
    if result.xlsx_path is None or not result.xlsx_path.is_file():
        raise HTTPException(status_code=404, detail="No export available for this file.")
    return FileResponse(
        result.xlsx_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=result.xlsx_path.name,
    )


# Static assets (if we later split css/js) — mounted last so /api wins.
app.mount("/static", StaticFiles(directory=str(static_dir())), name="static")
