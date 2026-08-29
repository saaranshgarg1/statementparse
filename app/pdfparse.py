"""PDF ingestion: password decryption + Docling converter factory.

The converter runs the standard Docling pipeline with OCR optionally enabled
(fast mode skips OCR for speed; thorough mode uses CPU EasyOCR).
The converter is cached module-level because model loading is expensive.
"""

from __future__ import annotations

import threading
from pathlib import Path

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    PdfPipelineOptions,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

# Watchdog: pathological PDFs must not hang a job forever.
DOCUMENT_TIMEOUT_SECONDS = 3000       # digital PDFs — no OCR, fast path
DOCUMENT_TIMEOUT_OCR_SECONDS = 3000  # OCR adds seconds per page; give it room

# Below this many extractable text chars per page (averaged), treat the PDF
# as a scan and run OCR even in fast mode.
SCANNED_TEXT_CHARS_PER_PAGE = 25

_converter_cache: dict[str, DocumentConverter] = {}
_converter_lock = threading.Lock()


class PDFPasswordError(Exception):
    """Raised when a PDF is encrypted and the provided password fails."""


def make_converter(use_ocr: bool = True) -> DocumentConverter:
    """Build (once) the Docling converter.

    Args:
        use_ocr: If True, enables OCR (for scanned statements). If False,
                 skips OCR for ~3-5x speedup on digital PDFs.
    """
    cache_key = f"ocr_{use_ocr}"
    global _converter_cache
    with _converter_lock:
        if cache_key not in _converter_cache:
            opts = PdfPipelineOptions()
            opts.do_ocr = use_ocr
            opts.do_table_structure = True
            # Treat everything as parseable content — no picture
            # classification/description, no embedded picture rendering.
            # Scanned statement regions must go through OCR + table
            # structure, never be sidelined as "images".
            opts.do_picture_classification = False
            opts.do_picture_description = False
            opts.generate_picture_images = False
            opts.table_structure_options = TableStructureOptions(
                do_cell_matching=True
            )
            if use_ocr:
                opts.ocr_options = EasyOcrOptions(lang=["en"], use_gpu=False)
                opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
            opts.document_timeout = (
                DOCUMENT_TIMEOUT_OCR_SECONDS if use_ocr else DOCUMENT_TIMEOUT_SECONDS
            )
            _converter_cache[cache_key] = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=opts)
                }
            )
    return _converter_cache[cache_key]

def is_encrypted(path: Path) -> bool:
    """True if the PDF requires a password to open."""
    import pikepdf

    try:
        with pikepdf.open(path):
            return False
    except pikepdf.PasswordError:
        return True
    except pikepdf.PdfError:
        # Not a readable PDF at all — let Docling produce the real error.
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


def open_for_docling(path: Path, password: str | None, workdir: Path) -> Path:
    """Return a path Docling can consume: decrypt if needed, else passthrough."""
    if password and is_encrypted(path):
        return decrypt_pdf(path, password, workdir)
    return path


def convert_pdf(path: Path, use_ocr: bool = True, log=print):
    """Run Docling conversion; returns the DoclingDocument.

    Args:
        path: Path to the PDF file.
        use_ocr: If True, runs OCR pipeline (for scanned PDFs).
                 If False, skips OCR for speed on digital PDFs.
        log: Optional logging callback.
    """
    converter = make_converter(use_ocr=use_ocr)
    result = converter.convert(str(path))
    return result.document
