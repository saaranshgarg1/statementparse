"""FastAPI server: static UI + JSON API for jobs and settings."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config as config_mod
from .jobs import JobManager

app = FastAPI(title="StatementParse", docs_url=None, redoc_url=None)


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


# ── settings ──────────────────────────────────────────────────

@app.get("/api/settings")
def get_settings():
    settings = config_mod.load_settings()
    return {
        "api_key_set": bool(settings["api_key"]),
        "api_key_masked": config_mod.mask_key(settings["api_key"]),
        "default_mode": settings["default_mode"],
    }


@app.post("/api/settings")
def update_settings(api_key: str = Form(default=""), default_mode: str = Form(default="")):
    # Empty api_key field = clear the stored key; omitted (None) = leave as-is.
    key: str | None = api_key if api_key != "" else ""
    mode: str | None = default_mode or None
    updated = config_mod.save_settings(api_key=key, default_mode=mode)
    return {
        "api_key_set": bool(updated["api_key"]),
        "api_key_masked": config_mod.mask_key(updated["api_key"]),
        "default_mode": updated["default_mode"],
    }


# ── health ────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    settings = config_mod.load_settings()
    return {"status": "ok", "api_key_set": bool(settings["api_key"])}


# ── jobs ──────────────────────────────────────────────────────

@app.post("/api/jobs")
async def create_job(
    files: list[UploadFile] = File(...),
    password: str = Form(default=""),
    mode: str = Form(default=""),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    valid_modes = ("fast", "thorough")
    settings = config_mod.load_settings()
    resolved_mode = mode if mode in valid_modes else settings["default_mode"]

    upload_dir = data_dir() / "uploads" / uuid.uuid4().hex[:12]
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    names: list[str] = []
    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400,
                                detail=f"'{f.filename}' is not a PDF file.")
        dest = upload_dir / Path(f.filename).name
        content = await f.read()
        dest.write_bytes(content)
        saved.append(dest)
        names.append(Path(f.filename).name)

    job = manager.create_job(
        file_paths=saved,
        original_names=names,
        password=password or None,
        mode=resolved_mode,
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
                "has_xlsx": fr.xlsx_path is not None,
            }
            for fr in job.files
        ]
        return {
            "job_id": job.id,
            "status": job.status,
            "mode": job.mode,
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
