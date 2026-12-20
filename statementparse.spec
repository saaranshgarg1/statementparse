# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for StatementParse (onedir build).
#
# Build:  pyinstaller statementparse.spec
# Output: dist/StatementParse/  (folder with the executable + deps)
#
# PaddleOCR-VL models download to the PaddleX cache on first run.

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

block_cipher = None

project_root = Path(SPECPATH)

datas = [
    (str(project_root / "app" / "static"), "static"),
]

hiddenimports = [
    # paddleocr / paddlex: dynamic pipeline/back-end imports
    *collect_submodules("paddleocr"),
    *collect_submodules("paddlex"),
    "paddle",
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

# paddleocr / paddlex data files
datas += collect_data_files("paddleocr")
datas += collect_data_files("paddlex")

# paddlex registers its model classes via setuptools entry points (pluggy);
# frozen apps need the dist-info metadata for entry-point discovery.
datas += copy_metadata("paddleocr")
datas += copy_metadata("paddlex")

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
