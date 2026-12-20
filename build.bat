@echo off
REM Build the StatementParse executable (onedir) on Windows.
REM
REM Usage:
REM   build.bat
setlocal
cd /d "%~dp0"

if not exist .venv (
  uv venv .venv
)
uv pip install -r requirements-cpu.txt
uv pip install -r requirements.txt pyinstaller

echo Building with PyInstaller...
uv run --no-project pyinstaller --noconfirm statementparse.spec

echo.
echo Done -^> dist\StatementParse\
echo Run: dist\StatementParse\StatementParse.exe
endlocal
