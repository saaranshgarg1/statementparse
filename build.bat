@echo off
REM Build the StatementParse executable (onedir) on Windows.
REM
REM Usage:
REM   build.bat            REM build only
REM   build.bat --models   REM also prefetch Docling models for offline bundle
setlocal
cd /d "%~dp0"

if not exist .venv (
  uv venv .venv
)
uv pip install -r requirements.txt pyinstaller

if "%1"=="--models" (
  echo Prefetching Docling models...
  uv run --no-project docling-tools models download -o models
)

echo Building with PyInstaller...
uv run --no-project pyinstaller --noconfirm statementparse.spec

echo.
echo Done -^> dist\StatementParse\
echo Run: dist\StatementParse\StatementParse.exe
endlocal
