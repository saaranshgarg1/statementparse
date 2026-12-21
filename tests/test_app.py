"""Application regressions; run in Colab without loading Paddle models."""

import asyncio
import re
import threading
from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException, UploadFile
from fastapi.responses import JSONResponse
from openpyxl import load_workbook

from app.export import to_xlsx
from app.jobs import FileResult, Job, JobManager
from app.pdfparse import ExtractedTable


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr("platformdirs.user_data_dir", lambda *args: str(tmp_path))
    from app import server
    monkeypatch.setattr(server, "data_dir", lambda: tmp_path)
    return server


def test_export_preserves_text_and_raw_page_sources(tmp_path):
    frame = pd.DataFrame({"Account": ["001234567890123456789"], "Narration": ["=1+1"]})
    output = to_xlsx(frame, tmp_path / "statement.xlsx", [ExtractedTable(7, frame)], ["Check uncertain alignment"])
    workbook = load_workbook(output)
    assert workbook["Statement"]["A2"].value == "001234567890123456789"
    assert workbook["Statement"]["B2"].value == "=1+1"
    assert workbook["Statement"]["B2"].data_type == "s"
    assert workbook["Raw_1"]["B2"].data_type == "s"
    assert workbook["Sources"]["B2"].value == 7
    assert workbook["Review"]["A3"].value == "Check uncertain alignment"


def test_duplicate_upload_names_remain_distinct(server, monkeypatch):
    captured = {}

    def create_job(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(id="test-job")

    monkeypatch.setattr(server.manager, "create_job", create_job)
    files = [UploadFile(filename="same.pdf", file=BytesIO(content))
             for content in (b"first pdf", b"second pdf")]
    response = asyncio.run(server.create_job(files=files, password="", full_page_recovery=False, use_layout_deform=False))
    assert response == {"job_id": "test-job"}
    assert captured["original_names"] == ["same.pdf", "same.pdf"]
    assert [path.read_bytes() for path in captured["file_paths"]] == [b"first pdf", b"second pdf"]
    assert captured["full_page_recovery"] is False
    assert captured["use_layout_deform"] is False


def test_empty_upload_removes_partial_batch(server, tmp_path):
    files = [UploadFile(filename="empty.pdf", file=BytesIO())]
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.create_job(files=files, password="", full_page_recovery=True, use_layout_deform=True))
    assert exc.value.status_code == 400
    assert not list((tmp_path / "uploads").iterdir())


def test_ui_response_is_login_free_and_does_not_cache_job_links(server):
    async def downstream(request):
        return JSONResponse({"ok": True})

    response = asyncio.run(server.keep_job_links_private(SimpleNamespace(headers={}), downstream))
    assert response.status_code == 200
    assert "www-authenticate" not in response.headers
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_no_global_job_listing_or_unknown_job_data(server, monkeypatch):
    assert not any(route.path == "/api/jobs" and "GET" in getattr(route, "methods", set())
                   for route in server.app.routes)
    monkeypatch.setattr(server.manager, "get_job", lambda job_id: None)
    for endpoint, args in ((server.job_status, ("unknown",)),
                           (server.job_preview, ("unknown", 0)),
                           (server.job_download, ("unknown", 0))):
        with pytest.raises(HTTPException) as exc:
            endpoint(*args)
        assert exc.value.status_code == 404


def test_job_identifiers_are_unique_full_random_uuid_links(tmp_path, monkeypatch):
    monkeypatch.setenv("VSLLM_API_KEY", "owner-private-key")
    manager = JobManager.__new__(JobManager)
    manager._jobs_lock = threading.Lock()
    manager._jobs = {}
    manager._queue = []
    manager._wakeup = threading.Event()
    first = manager.create_job([tmp_path / "first.pdf"], ["first.pdf"], None)
    second = manager.create_job([tmp_path / "second.pdf"], ["second.pdf"], None)
    assert first.id != second.id
    assert re.fullmatch(r"[0-9a-f]{32}", first.id)
    assert manager.get_job(first.id) is first
    assert manager.get_job(second.id) is second
    assert first.llm_mode == "off" and first.llm_api_key is None


def test_no_tables_is_a_failed_file(monkeypatch, tmp_path):
    manager = JobManager.__new__(JobManager)
    manager.workdir = tmp_path
    job = Job("test", [tmp_path / "input.pdf"], ["input.pdf"], None)
    result = FileResult("input.pdf")
    monkeypatch.setattr("app.jobs.pdfparse.is_encrypted", lambda path: False)
    monkeypatch.setattr("app.jobs.pdfparse.extract_tables", lambda path, log, **kwargs: [])
    manager._process_file(job, 0, job.file_paths[0], result)
    assert result.status == "error"
    assert result.error == "No tables detected in this PDF."


def test_raw_export_survives_empty_compilation(monkeypatch, tmp_path):
    manager = JobManager.__new__(JobManager)
    manager.workdir = tmp_path
    job = Job("test", [tmp_path / "input.pdf"], ["input.pdf"], None)
    result = FileResult("input.pdf")
    monkeypatch.setattr("app.jobs.pdfparse.is_encrypted", lambda path: False)
    monkeypatch.setattr("app.jobs.pdfparse.extract_tables", lambda path, log, **kwargs: [
        ExtractedTable(1, pd.DataFrame({"Unclear": ["raw text"]}), unstructured=True)
    ])
    monkeypatch.setattr("app.jobs.compile_tables", lambda extracted, log: pd.DataFrame())
    manager._process_file(job, 0, job.file_paths[0], result)
    assert result.status == "error"
    assert result.xlsx_path.is_file()
    assert load_workbook(result.xlsx_path)["Raw_1"]["A2"].value == "raw text"
    assert result.unstructured_count == 1
    assert load_workbook(result.xlsx_path)["Sources"]["C2"].value == "Unaligned source text"


def test_all_failed_batch_reports_failure_and_clears_password(monkeypatch, tmp_path):
    manager = JobManager.__new__(JobManager)
    job = Job("test", [tmp_path / "bad.pdf"], ["bad.pdf"], "temporary-password", llm_api_key="private-key")
    job.files = [FileResult("bad.pdf")]

    def fail(job, idx, path, result):
        result.status = "error"
        result.error = "Bad PDF"

    monkeypatch.setattr(manager, "_process_file", fail)
    manager._execute(job)
    assert job.status == "error"
    assert job.error == "1 of 1 file(s) failed."
    assert job.password is None
    assert job.llm_api_key is None


def test_parser_warnings_reach_log_result_and_workbook(monkeypatch, tmp_path):
    manager = JobManager.__new__(JobManager)
    manager.workdir = tmp_path
    job = Job("test", [tmp_path / "input.pdf"], ["input.pdf"], None)
    result = FileResult("input.pdf")
    frame = pd.DataFrame({"Date": ["01/01/2024"], "Amount": ["10.00"]})

    def extract(path, log, **kwargs):
        log("WARNING: Page 1 needs comparison with the source.")
        return [ExtractedTable(1, frame)]

    monkeypatch.setattr("app.jobs.pdfparse.is_encrypted", lambda path: False)
    monkeypatch.setattr("app.jobs.pdfparse.extract_tables", extract)
    monkeypatch.setattr("app.jobs.compile_tables", lambda extracted, log: frame)
    manager._process_file(job, 0, job.file_paths[0], result)
    assert result.status == "done"
    assert result.warnings == ["WARNING: Page 1 needs comparison with the source."]
    assert any(entry["level"] == "warn" for entry in job.log)
    assert load_workbook(result.xlsx_path)["Review"]["A3"].value == result.warnings[0]


def test_quality_options_and_real_progress_reach_file_status(monkeypatch, tmp_path, server):
    manager = JobManager.__new__(JobManager)
    manager.workdir = tmp_path
    job = Job("test", [tmp_path / "input.pdf"], ["input.pdf"], None,
              full_page_recovery=False, use_layout_deform=False)
    result = FileResult("input.pdf")
    job.files = [result]
    frame = pd.DataFrame({"Date": ["01/01/2024"], "Amount": ["10.00"]})

    def extract(path, log, *, full_page_recovery, use_layout_deform, progress):
        assert full_page_recovery is False and use_layout_deform is False
        progress({"stage": "recovery", "page_no": 2, "total_pages": 3,
                  "processed_pages": 2, "covered_pages": 1, "recovery_attempts": 1,
                  "row_count": 1, "table_count": 1, "missing_pages": [3]})
        assert result.progress["page_no"] == 2
        return [ExtractedTable(1, frame)]

    monkeypatch.setattr("app.jobs.pdfparse.is_encrypted", lambda path: False)
    monkeypatch.setattr("app.jobs.pdfparse.extract_tables", extract)
    monkeypatch.setattr("app.jobs.compile_tables", lambda extracted, log: frame)
    manager._process_file(job, 0, job.file_paths[0], result)
    monkeypatch.setattr(server.manager, "get_job", lambda job_id: job)
    status = server.job_status("test")
    file_status = status["files"][0]
    assert status["options"] == {"full_page_recovery": False, "use_layout_deform": False,
                                  "llm_mode": "off", "llm_passes": 1}
    assert file_status["progress"]["stage"] == "done"
    assert file_status["progress"]["missing_pages"] == [3]
    assert file_status["needs_review"] is True
    assert file_status["elapsed_seconds"] >= 0


def test_external_processing_requires_consent_before_saving_files(server, tmp_path):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.create_job(files=[UploadFile(filename="input.pdf", file=BytesIO(b"pdf"))],
                                     password="", full_page_recovery=True, use_layout_deform=True,
                                     llm_mode="fast", llm_consent=False))
    assert exc.value.status_code == 400
    assert not (tmp_path / "uploads").exists()


def test_llm_key_is_not_exposed_in_job_status(server, monkeypatch):
    job = Job("test", [], [], None, llm_mode="fast", llm_api_key="private-key")
    monkeypatch.setattr(server.manager, "get_job", lambda job_id: job)
    assert "private-key" not in repr(job)
    assert "private-key" not in repr(server.job_status("test"))


def test_export_preserves_deterministic_baseline(tmp_path):
    original = pd.DataFrame({"Description": [""], "Unnamed": ["Narration"]})
    refined = pd.DataFrame({"Description": ["Narration"], "Unnamed": [""]})
    output = to_xlsx(refined, tmp_path / "review.xlsx", deterministic=original)
    workbook = load_workbook(output)
    assert workbook["Statement"]["A2"].value == "Narration"
    assert workbook["Deterministic"]["B2"].value == "Narration"


def test_missing_optional_key_keeps_deterministic_export(monkeypatch, tmp_path):
    manager = JobManager.__new__(JobManager)
    manager.workdir = tmp_path
    job = Job("test", [tmp_path / "input.pdf"], ["input.pdf"], None, llm_mode="thorough")
    result = FileResult("input.pdf")
    frame = pd.DataFrame({"Date": ["01/01/2024"], "Amount": ["10.00"]})
    monkeypatch.setattr("app.jobs.pdfparse.is_encrypted", lambda path: False)
    monkeypatch.setattr("app.jobs.pdfparse.extract_tables", lambda *args, **kwargs: [ExtractedTable(1, frame)])
    monkeypatch.setattr("app.jobs.compile_tables", lambda *args, **kwargs: frame)
    manager._process_file(job, 0, job.file_paths[0], result)
    assert result.status == "done"
    assert any("no VSLLM key" in warning for warning in result.warnings)
    workbook = load_workbook(result.xlsx_path)
    assert workbook["Statement"]["B2"].value == "10.00"
    assert workbook["Deterministic"]["B2"].value == "10.00"
