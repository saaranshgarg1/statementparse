"""PDF ingestion: password decryption + Docling converter factory.

The converter runs the standard Docling pipeline with OCR enabled (CPU
EasyOCR) so scanned statements work out of the box on consumer hardware.
The converter is cached module-level because model loading is expensive.
"""

from __future__ import annotations

import threading
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    PdfPipelineOptions,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

# Watchdog: pathological PDFs must not hang a job forever.
DOCUMENT_TIMEOUT_SECONDS = 300

_converter: DocumentConverter | None = None
_converter_lock = threading.Lock()


class PDFPasswordError(Exception):
    """Raised when a PDF is encrypted and the provided password fails."""


def make_converter() -> DocumentConverter:
    """Build (once) the Docling converter: OCR on, table structure on, CPU."""
    global _converter
    with _converter_lock:
        if _converter is None:
            opts = PdfPipelineOptions()
            opts.do_ocr = True                       # scanned statements
            opts.do_table_structure = True
            opts.table_structure_options = TableStructureOptions(
                do_cell_matching=True
            )
            opts.ocr_options = EasyOcrOptions(lang=["en"], use_gpu=False)
            opts.document_timeout = DOCUMENT_TIMEOUT_SECONDS
            _converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=opts)
                }
            )
    return _converter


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


def convert_pdf(path: Path, log=print):
    """Run Docling conversion; returns the DoclingDocument."""
    converter = make_converter()
    result = converter.convert(str(path))
    return result.document
