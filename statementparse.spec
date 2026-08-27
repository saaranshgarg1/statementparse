# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for StatementParse (onedir build).
#
# Build:  pyinstaller statementparse.spec
# Output: dist/StatementParse/  (folder with the executable + deps)
#
# Docling model artifacts: if a `models/` directory exists next to this
# spec (created by `docling-tools models download -o models`), it is
# bundled and the app uses it offline (DOCLING_ARTIFACTS_PATH is set in
# app/main.py at startup).

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

block_cipher = None

project_root = Path(SPECPATH)

datas = [
    (str(project_root / "app" / "static"), "static"),
]

# Pre-downloaded Docling models → bundle for offline first run
models_dir = project_root / "models"
if models_dir.is_dir():
    datas.append((str(models_dir), "models"))
else:
    print("NOTE: no models/ dir found — exe will download Docling models on first run.")

hiddenimports = [
    # docling: dynamic pipeline/back-end/plugin imports (factories load these
    # lazily by name, so PyInstaller's static analysis misses them)
    *collect_submodules("docling"),
    "docling_parse",
    # easyocr / torch bits that PyInstaller misses
    *collect_submodules("easyocr"),
    "torch",
    "torchvision",
    "torchvision.models",
    # misc
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "pikepdf",
]

# easyocr model/config data files + docling_parse pdf_resources
datas += collect_data_files("easyocr")
datas += collect_data_files("docling_parse")

# docling registers its model classes via setuptools entry points (pluggy);
# frozen apps need the dist-info metadata for entry-point discovery.
# The plugin entry point ("[docling] docling_defaults") lives in docling_slim.
datas += copy_metadata("docling")
datas += copy_metadata("docling_slim")

a = Analysis(
    ["run.py"],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "tkinter", "matplotlib", "IPython", "jupyter", "notebook",
        "PyQt5", "PyQt6", "PySide2", "PySide6",
    ],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StatementParse",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # keep console for logs; windowed users see nothing when it crashes
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="StatementParse",
)
