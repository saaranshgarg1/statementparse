"""PDF ingestion: password decryption + PaddleOCR-VL-1.8 table extraction.

PaddleOCR 3.8.0 runs the PaddleOCR-VL-1.8 pipeline by default:
PP-DocLayoutV4 layout analysis + a 0.9B VLM for region recognition.
It handles digital and scanned PDFs directly (no separate OCR toggle).
"""

from __future__ import annotations

import json
import gc
import inspect
import os
import re
import threading
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# PaddleX eagerly initializes its global repo context on import and raises
# "PDX has already been initialized" if that import runs twice (e.g. after a
# reload or a second install). Disable eager init; inference does not need it.
os.environ.setdefault("PADDLE_PDX_EAGER_INIT", "False")

PIPELINE_VERSION = "v1.8"

_pipeline = None
_pipeline_layout_deform = None
_pipeline_lock = threading.Lock()
_inference_lock = threading.Lock()


class PDFPasswordError(Exception):
    """Raised when a PDF is encrypted and the provided password fails."""


class PaddleInitializationError(RuntimeError):
    """The OCR runtime or model failed before document inference began."""


def _is_dependency_failure(exc: Exception) -> bool:
    while exc is not None:
        if isinstance(exc, ImportError):
            return True
        if isinstance(exc, AttributeError) and str(exc) == "'NoneType' object has no attribute 'Tensor'":
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@dataclass
class ExtractedTable:
    page_no: int | None
    df: pd.DataFrame
    recovered: bool = False
    unstructured: bool = False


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
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("paddlex"):
            return
        raise
    except ImportError as exc:
        if "cannot import name 'DocVLMLocalPredictor'" in str(exc):
            return
        raise
    if getattr(DocVLMLocalPredictor, "_fp16_patch_applied", False):
        return
    orig_build = DocVLMLocalPredictor._build

    def _build(self, **kwargs):
        if _use_fp16(self.device):
            self.dtype = "float16"
        return orig_build(self, **kwargs)

    DocVLMLocalPredictor._build = _build
    DocVLMLocalPredictor._fp16_patch_applied = True


def _make_paddlex_init_idempotent() -> None:
    """Guard against PaddleX's one-shot global init raising on re-import."""
    try:
        from paddlex import repo_manager
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("paddlex"):
            return
        raise
    except ImportError as exc:
        if "cannot import name 'repo_manager'" in str(exc):
            return
        raise
    if getattr(repo_manager, "_idempotent_init_patched", False):
        return
    orig_initialize = repo_manager.initialize

    def _initialize(repo_names=None):
        if repo_manager.is_initialized():
            return
        return orig_initialize(repo_names)

    repo_manager.initialize = _initialize
    repo_manager._idempotent_init_patched = True


def _get_pipeline(use_layout_deform: bool = True):
    """Build (once) the PaddleOCR-VL pipeline.

    Model loading is expensive, so the pipeline is cached module-level.
    The first call downloads the official PaddleOCR-VL-1.8 models.
    """
    global _pipeline, _pipeline_layout_deform
    with _pipeline_lock:
        if _pipeline is not None and _pipeline_layout_deform != use_layout_deform:
            # Keep only one VLM resident when a job changes the quality setting.
            _pipeline = None
            gc.collect()
        if _pipeline is None:
            import paddle

            if not hasattr(paddle, "Tensor"):
                raise ImportError("The installed Paddle runtime does not expose paddle.Tensor.")
            _make_paddlex_init_idempotent()
            _patch_doc_vlm_fp16()
            from paddleocr import PaddleOCRVL

            _pipeline = PaddleOCRVL(
                pipeline_version=PIPELINE_VERSION,
                use_layout_deform=use_layout_deform,
                use_chart_recognition=False,
                use_seal_recognition=False,
                format_block_content=False,
            )
            _pipeline_layout_deform = use_layout_deform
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
        if isinstance(j, str):
            j = json.loads(j)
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


def _html_to_dfs(html: str | None) -> list[pd.DataFrame]:
    """Keep IDs, currency precision, blank cells and embedded line breaks."""
    if not html or not str(html).strip():
        return []
    try:
        marker = "__STATEMENTPARSE_LINE_BREAK__"
        source = re.sub(r"<br\s*/?>", marker, str(html), flags=re.I)
        from lxml import html as html_parser

        root = html_parser.fromstring(source)
        tables = []
        for table in root.xpath("self::table | .//table"):
            if table.xpath("ancestor::table"):
                continue
            table_html = html_parser.tostring(table, encoding="unicode")
            # Let pandas expand row/column spans before sizing positional converters.
            width = len(pd.read_html(StringIO(table_html))[0].columns)
            if width:
                tables.extend(pd.read_html(
                    StringIO(table_html),
                    keep_default_na=False, thousands=None,
                    converters={i: str for i in range(width)},
                ))
        for df in tables:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = pd.MultiIndex.from_tuples([
                    tuple(str(v).replace(marker, " ") for v in col) for col in df.columns
                ])
            else:
                df.columns = [v.replace(marker, " ") if isinstance(v, str) else v for v in df.columns]
            for col in df.columns:
                df[col] = df[col].map(
                    lambda v: v.replace(marker, "\n") if isinstance(v, str) else v
                )
        return tables
    except Exception:
        return []


def _html_to_df(html: str | None) -> pd.DataFrame | None:
    tables = _html_to_dfs(html)
    return tables[0] if tables else None


def _text_table(content: str) -> pd.DataFrame | None:
    """Recover explicitly delimited tables emitted as text by the VLM."""
    rows = []
    for line in content.splitlines():
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r"[:\-\s]*", c) for c in cells):
                continue
        elif "\t" in line:
            cells = [c.strip() for c in line.split("\t")]
        else:
            continue
        if len(cells) >= 2:
            rows.append(cells)
    if not rows:
        return _single_space_table(content)
    # Require financial evidence before treating ordinary page text as a table.
    from .pipeline import FINANCIAL_HEADER_VOCAB, _RE_DATE
    if not (any(c.lower() in FINANCIAL_HEADER_VOCAB for c in rows[0])
            or any(_RE_DATE.search(c) for row in rows for c in row)):
        return None
    width = max(map(len, rows))
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows])


def _single_space_table(content: str) -> pd.DataFrame | None:
    """Split only a complete explicit Date/Description/Amount/Balance schema."""
    from .pipeline import _RE_DATE
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines or not re.fullmatch(
        r"date\s+(?:description|narration|particulars)\s+amount\s+balance", lines[0], re.I,
    ):
        return None
    money = r"(?:[+-]?(?:[$£€₹₦₱]|INR|USD|EUR|GBP|Rs\.?)?\s*[\d,]+\.\d{2,4}|\(\s*(?:[$£€₹₦₱]|INR|USD|EUR|GBP|Rs\.?)?\s*[\d,]+\.\d{2,4}\s*\))(?:\s?\(?(?:DR|CR)\)?)?"
    rows = []
    for line in lines[1:]:
        date = _RE_DATE.match(line)
        values = re.fullmatch(rf"(.+?)\s+({money})\s+({money})", line[date.end():].strip(), re.I) if date else None
        if not values:
            return None
        rows.append([date.group(), *values.groups()])
    return pd.DataFrame(rows, columns=["Date", "Description", "Amount", "Balance"]) if rows else None


def _parse_page(payload: dict, page_no: int) -> list[ExtractedTable]:
    tables = []
    unaligned = []
    for block in payload.get("parsing_res_list") or []:
        content = str(_block_value(block, "block_content", "content") or "")
        dfs = _html_to_dfs(content) if "<table" in content.lower() else []
        if not dfs:
            df = _text_table(content)
            dfs = [df] if df is not None else []
        tables.extend(ExtractedTable(page_no, df) for df in dfs if not df.empty)
        if not dfs and content.strip():
            label = _block_value(block, "block_label", "label") or "unknown"
            unaligned.extend({"Region": label, "Source text": line} for line in content.splitlines())
    if unaligned:
        tables.append(ExtractedTable(page_no, pd.DataFrame(unaligned), unstructured=True))
    return tables


def _recover_page(pipeline, path: Path, page_no: int) -> list[ExtractedTable]:
    """Ask the same Paddle model for the whole page, bypassing layout crops."""
    import pikepdf
    options = {"use_layout_detection": False, "prompt_label": "table"}
    # Paddle wrappers often expose their actual option contract on predict_iter.
    predictor = getattr(pipeline, "predict_iter", pipeline.predict)
    try:
        parameters = inspect.signature(predictor).parameters
    except (ValueError, TypeError):
        parameters = None
    if parameters is not None and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        missing = options.keys() - parameters.keys()
        if missing:
            raise RuntimeError(f"Installed Paddle full-page API lacks option(s): {', '.join(sorted(missing))}")
    with TemporaryDirectory(prefix="statementparse-page-") as workdir:
        page_path = Path(workdir) / "page.pdf"
        with pikepdf.open(path) as source, pikepdf.Pdf.new() as target:
            target.pages.append(source.pages[page_no - 1])
            target.save(page_path)
        recovered = []
        for result in pipeline.predict(str(page_path), **options):
            recovered.extend(_parse_page(_result_payload(result), page_no))
        for table in recovered:
            table.recovered = True
        return recovered


def _native_page_text(path: Path) -> dict[int, str]:
    """Use Paddle's optional PDF renderer for an independent digital-text view."""
    import pypdfium2

    document = pypdfium2.PdfDocument(str(path))
    texts = {}
    try:
        for idx in range(len(document)):
            page = document[idx]
            try:
                textpage = page.get_textpage()
                try:
                    texts[idx + 1] = textpage.get_text_range()
                finally:
                    textpage.close()
            finally:
                page.close()
    finally:
        document.close()
    return texts


def _pdf_page_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    import pikepdf
    with pikepdf.open(path) as document:
        return len(document.pages)


def extract_tables(path: Path, log=print, *, full_page_recovery: bool = True,
                   use_layout_deform: bool = True, progress=None) -> list[ExtractedTable]:
    """Keep complete raw evidence; overlap CPU parsing with one GPU owner.

    Progress counts describe raw extraction views, which can overlap. Disabling
    full-page recovery still retries every page without structured table output.
    """
    tables: list[ExtractedTable] = []
    workers = max(1, min(4, int(os.environ.get("STATEMENTPARSE_PAGE_WORKERS", "2"))))
    pending = deque()
    recovery_pages = {}
    seen_pages = set()
    processed_pages = set()
    covered_pages = set()
    failed_pages = set()
    recovery_attempts = 0
    page_count = _pdf_page_count(path)

    def emit(stage, page_no=None, reason="", **details):
        structured = [table for table in tables if not table.unstructured]
        event = {
            "stage": stage, "page_no": page_no, "total_pages": page_count,
            "processed_pages": len(processed_pages), "covered_pages": len(covered_pages),
            "table_count": len(structured), "row_count": sum(len(t.df) for t in structured),
            "recovery_attempts": recovery_attempts, "reason": reason,
            "missing_pages": sorted(set(range(1, page_count + 1)) - covered_pages) if page_count is not None and stage == "complete" else [],
            "failed_pages": sorted(failed_pages),
            **details,
        }
        if progress is not None:
            progress(event)

    def page_label(page_no):
        return f"page {page_no}/{page_count}" if page_count is not None else f"page {page_no}"

    def collect(item):
        page_no, payload, future = item
        try:
            parsed = future.result()
        except Exception as exc:
            failed_pages.add(page_no)
            content = [str(_block_value(block, "block_content", "content") or "")
                       for block in payload.get("parsing_res_list") or []]
            parsed = [ExtractedTable(page_no, pd.DataFrame({"Source text": content}), unstructured=True)] if content else []
            log(f"WARNING: {path.name}: {page_label(page_no)}: region parsing failed ({exc}); raw text retained, retrying.")
        tables.extend(parsed)
        processed_pages.add(page_no)
        structured = [table for table in parsed if not table.unstructured]
        if structured:
            covered_pages.add(page_no)
        if full_page_recovery or not structured:
            recovery_pages[page_no] = "accuracy comparison" if structured else "no structured layout table"
        rows = sum(len(t.df) for t in structured)
        log(f"{path.name}: {page_label(page_no)}: layout complete — {len(structured)} structured table(s), "
            f"{rows} raw row(s), {sum(t.unstructured for t in parsed)} unaligned view(s); "
            f"coverage {len(covered_pages)}/{page_count if page_count is not None else '?'} pages.")
        emit("extracting", page_no, "layout parsed")

    emit("loading", reason="waiting for shared Paddle worker")
    # Paddle predictors are not thread safe; CPU result parsing can overlap inference.
    with _inference_lock, ThreadPoolExecutor(max_workers=workers) as pool:
        log(f"{path.name}: loading PaddleOCR-VL-{PIPELINE_VERSION}; "
            f"layout deformation {'on' if use_layout_deform else 'off'}, "
            f"full-page comparison {'all pages' if full_page_recovery else 'missing tables only'}.")
        emit("loading", reason="loading shared Paddle model")
        try:
            pipeline = _get_pipeline(use_layout_deform=use_layout_deform)
        except Exception as exc:
            message = (f"Paddle dependency/model initialization failed before page inference "
                       f"({type(exc).__name__}: {exc}). No page inference has run.")
            traceback.print_exc()
            log(f"ERROR: {path.name}: {message}\n{traceback.format_exc()}")
            emit("error", reason=message, error_origin="model_initialization")
            raise PaddleInitializationError(message) from exc
        log(f"{path.name}: shared Paddle model ready; starting PDF coverage checks.")
        native_text = {}
        if path.is_file():
            try:
                native_text = _native_page_text(path)
                log(f"{path.name}: independent PDF text check: {sum(bool(t.strip()) for t in native_text.values())} "
                    f"of {page_count if page_count is not None else '?'} pages have native text.")
            except Exception as exc:
                log(f"{path.name}: independent native-text check unavailable ({exc}); Paddle remains responsible for page coverage.")
        log(f"{path.name}: layout/OCR stage starting; {page_count if page_count is not None else '?'} pages, {workers} CPU parse worker(s).")
        emit("extracting", reason="layout and OCR starting")
        try:
            for idx, res in enumerate(pipeline.predict(str(path))):
                payload = _result_payload(res)
                page_index = payload.get("page_index")
                page_no = int(page_index) + 1 if page_index is not None else idx + 1
                seen_pages.add(page_no)
                pending.append((page_no, payload, pool.submit(_parse_page, payload, page_no)))
                if len(pending) >= workers:
                    collect(pending.popleft())
        except Exception as exc:
            log(f"ERROR: {path.name}: layout/OCR failure traceback:\n{traceback.format_exc()}")
            if not seen_pages and _is_dependency_failure(exc):
                message = (f"Paddle dependency/model startup failed before any page result "
                           f"({type(exc).__name__}: {exc}); repair the runtime dependency shown in the traceback before retrying.")
                traceback.print_exc()
                emit("error", reason=message, error_origin="model_initialization")
                raise PaddleInitializationError(message) from exc
            log(f"WARNING: {path.name}: layout/OCR interrupted after {len(seen_pages)} page result(s) ({exc}); "
                "retaining completed pages and retrying uncovered pages.")
        while pending:
            collect(pending.popleft())
        if page_count is not None:
            for page_no in range(1, page_count + 1):
                if page_no not in seen_pages:
                    log(f"WARNING: {path.name}: page {page_no}: model returned no page result; retrying.")
                    recovery_pages[page_no] = "layout returned no page result"
        elif not seen_pages:
            log(f"WARNING: {path.name}: model returned no page results; review source PDF.")
        for page_no, reason in recovery_pages.items():
            recovery_attempts += 1
            log(f"{path.name}: {page_label(page_no)}: full-page OCR/table retry "
                f"{recovery_attempts}/{len(recovery_pages)} — {reason}.")
            emit("recovery", page_no, reason)
            try:
                recovered = _recover_page(pipeline, path, page_no)
                tables.extend(recovered)
                structured = [table for table in recovered if not table.unstructured]
                if structured:
                    covered_pages.add(page_no)
                    failed_pages.discard(page_no)
                    log(f"{path.name}: {page_label(page_no)}: full-page retry complete — "
                        f"{len(structured)} table(s), {sum(len(t.df) for t in structured)} raw row(s); "
                        "both extraction views retained for reconciliation.")
                else:
                    failed_pages.add(page_no)
                    log(f"WARNING: {path.name}: {page_label(page_no)}: full-page retry found no structured table; "
                        "review source page and retained text.")
            except Exception as exc:
                failed_pages.add(page_no)
                log(f"ERROR: {path.name}: {page_label(page_no)} recovery traceback:\n{traceback.format_exc()}")
                log(f"WARNING: {path.name}: {page_label(page_no)}: full-page recovery failed "
                    f"({exc}); review source page.")
            processed_pages.add(page_no)
            emit("recovery", page_no, "retry complete")
        from .pipeline import _RE_DATE
        for page_no, content in native_text.items():
            if not content.strip():
                continue
            tables.append(ExtractedTable(page_no, pd.DataFrame(
                {"Region": "native PDF text", "Source text": content.splitlines()}), unstructured=True))
            native_dates = {match.group() for match in _RE_DATE.finditer(content)}
            extracted_dates = {match.group() for table in tables if table.page_no == page_no and not table.unstructured
                               for value in table.df.to_numpy().flat for match in _RE_DATE.finditer(str(value))}
            missing_dates = native_dates - extracted_dates
            if missing_dates:
                log(f"WARNING: {path.name}: {page_label(page_no)}: {len(missing_dates)} native PDF date value(s) "
                    "absent from structured extraction; check Native PDF text in Raw sheets "
                    "(values can also belong to headings or statement periods).")
        missing = sorted(set(range(1, page_count + 1)) - covered_pages) if page_count is not None else []
        if missing:
            log(f"WARNING: {path.name}: no structured table coverage on page(s) {', '.join(map(str, missing))}; "
                "partial extraction retained for review.")
        log(f"{path.name}: extraction complete — {len(covered_pages)}/{page_count if page_count is not None else '?'} "
            f"pages with structured tables, {recovery_attempts} full-page retry/comparison attempt(s).")
        emit("complete", reason="raw views ready for reconciliation")
    tables.sort(key=lambda table: table.page_no or 0)
    return tables
