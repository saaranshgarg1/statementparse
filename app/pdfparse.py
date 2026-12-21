"""PDF ingestion: password decryption + PaddleOCR-VL-1.8 table extraction.

PaddleOCR 3.8.0 runs the PaddleOCR-VL-1.8 pipeline by default:
PP-DocLayoutV4 layout analysis + a 0.9B VLM for region recognition.
It handles digital and scanned PDFs directly (no separate OCR toggle).
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import pandas as pd

# PaddleX eagerly initializes its global repo context on import and raises
# "PDX has already been initialized" if that import runs twice (e.g. after a
# reload or a second install). Disable eager init; inference does not need it.
os.environ.setdefault("PADDLE_PDX_EAGER_INIT", "False")

PIPELINE_VERSION = "v1.8"

_pipeline = None
_pipeline_lock = threading.Lock()


class PDFPasswordError(Exception):
    """Raised when a PDF is encrypted and the provided password fails."""


@dataclass
class ExtractedTable:
    page_no: int | None
    df: pd.DataFrame


def _use_fp16(device) -> bool:
    """True on CUDA GPUs that support fp16 but not bfloat16 (e.g. T4)."""
    try:
        import paddle
        from paddlex.utils.device import get_default_device, parse_device

        if device is None:
            device = get_default_device()
        device_type, _ = parse_device(device)
        if device_type != "gpu":
            return False
        if paddle.amp.is_bfloat16_supported():
            return False
        return bool(paddle.amp.is_float16_supported())
    except Exception:
        return False


def _patch_doc_vlm_fp16() -> None:
    """Make PaddleX's PaddleOCR-VL predictor use fp16 on T4-class GPUs.

    PaddleX hardcodes bfloat16-or-float32 for the local VLM; T4 has no
    bfloat16, so it falls back to slow fp32. Override the dtype to fp16
    when bfloat16 is unavailable and fp16 is supported.
    """
    try:
        from paddlex.inference.models.doc_vlm.predictor import DocVLMLocalPredictor
    except Exception:
        return
    if getattr(DocVLMLocalPredictor, "_fp16_patch_applied", False):
        return
    orig_build = DocVLMLocalPredictor._build

    def _build(self, **kwargs):
        if _use_fp16(self.device):
            self.dtype = "float16"
        return orig_build(self, **kwargs)

    DocVLMLocalPredictor._build = _build
    DocVLMLocalPredictor._fp16_patch_applied = True


def _block_torch_for_modelscope() -> None:
    """Keep ModelScope from importing a broken/absent torch.

    PaddleX imports modelscope unconditionally. modelscope's logger checks
    find_spec("torch") and then imports modelscope.utils.torch_utils, which
    does `import torch.multiprocessing`. On Colab a leftover/broken torch
    package makes that fail with "No module named 'torch.multiprocessing'"
    even though PaddleOCR-VL's native backend never uses torch.
    """
    sys.modules["torch"] = None


def _make_paddlex_init_idempotent() -> None:
    """Guard against PaddleX's one-shot global init raising on re-import."""
    try:
        from paddlex import repo_manager
    except Exception:
        return
    if getattr(repo_manager, "_idempotent_init_patched", False):
        return
    orig_initialize = repo_manager.initialize

    def _initialize(repo_names=None):
        if repo_manager.is_initialized():
            return
        return orig_initialize(repo_names)

    repo_manager.initialize = _initialize
    repo_manager._idempotent_init_patched = True


def _get_pipeline():
    """Build (once) the PaddleOCR-VL pipeline.

    Model loading is expensive, so the pipeline is cached module-level.
    The first call downloads the official PaddleOCR-VL-1.8 models.
    """
    global _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            _block_torch_for_modelscope()
            _make_paddlex_init_idempotent()
            _patch_doc_vlm_fp16()
            from paddleocr import PaddleOCRVL

            _pipeline = PaddleOCRVL(
                pipeline_version=PIPELINE_VERSION,
                use_layout_deform=True,
                use_chart_recognition=False,
                use_seal_recognition=False,
                format_block_content=False,
            )
    return _pipeline


def is_encrypted(path: Path) -> bool:
    """True if the PDF requires a password to open."""
    import pikepdf

    try:
        with pikepdf.open(path):
            return False
    except pikepdf.PasswordError:
        return True
    except pikepdf.PdfError:
        # Not a readable PDF at all — let PaddleOCR produce the real error.
        return False


def decrypt_pdf(path: Path, password: str, workdir: Path) -> Path:
    """Decrypt an encrypted PDF into a temp file. Returns the new path.

    Raises PDFPasswordError if the password is wrong/missing.
    """
    import pikepdf

    try:
        with pikepdf.open(path, password=password) as pdf:
            out = workdir / f"{path.stem}_decrypted.pdf"
            pdf.save(out)
            return out
    except pikepdf.PasswordError as e:
        raise PDFPasswordError(
            f"'{path.name}' is password-protected and the password did not work."
        ) from e


def _result_payload(res) -> dict:
    """Return the page result dict from a PaddleOCR-VL result object."""
    try:
        j = res.json
        if isinstance(j, dict):
            inner = j.get("res", j)
            if isinstance(inner, dict) and "parsing_res_list" in inner:
                return inner
    except Exception:
        pass
    if isinstance(res, dict):
        if "parsing_res_list" in res:
            return res
        inner = res.get("res")
        if isinstance(inner, dict):
            return inner
    return {}


def _block_value(block, *names):
    if isinstance(block, dict):
        for name in names:
            if name in block:
                return block[name]
    else:
        for name in names:
            if hasattr(block, name):
                return getattr(block, name)
    return None


def _html_to_df(html: str | None) -> pd.DataFrame | None:
    """Parse a PaddleOCR-VL table HTML block into a DataFrame."""
    if not html or not str(html).strip():
        return None
    try:
        tables = pd.read_html(StringIO(str(html)))
        if tables:
            return tables[0]
    except Exception:
        pass
    return None


def extract_tables(path: Path, log=print) -> list[ExtractedTable]:
    """Run PaddleOCR-VL-1.8 on a PDF and return extracted table DataFrames."""
    log(f"{path.name}: loading PaddleOCR-VL-{PIPELINE_VERSION} "
        f"(first run downloads models)…")
    pipeline = _get_pipeline()
    log(f"{path.name}: PaddleOCR-VL-{PIPELINE_VERSION} processing…")
    results = list(pipeline.predict(str(path)))

    # Merge tables split across pages and relevel titles. Keep per-page
    # results (concatenate_pages=False) so page numbers stay intact.
    if len(results) > 1:
        try:
            results = list(pipeline.restructure_pages(
                results,
                merge_tables=True,
                relevel_titles=True,
                concatenate_pages=False,
            ))
        except Exception as e:
            log(f"{path.name}: page restructuring failed ({e}); using raw pages.")

    tables: list[ExtractedTable] = []
    for idx, res in enumerate(results):
        payload = _result_payload(res)
        page_index = payload.get("page_index")
        page_no = (page_index + 1) if isinstance(page_index, int) else (idx + 1)
        for block in payload.get("parsing_res_list") or []:
            label = _block_value(block, "block_label", "label")
            if label != "table":
                continue
            html = _block_value(block, "block_content", "content")
            df = _html_to_df(html)
            if df is None or df.empty:
                log(f"{path.name}: page {page_no}: table block could not be parsed, skipping.")
                continue
            tables.append(ExtractedTable(page_no=page_no, df=df))
    return tables
