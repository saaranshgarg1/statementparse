#!/usr/bin/env bash
# Build the StatementParse executable (onedir) on Linux/macOS.
#
# Usage:
#   ./build.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  uv venv .venv
fi
uv pip install -r requirements-cpu.txt
uv pip install -r requirements.txt pyinstaller

echo "Building with PyInstaller…"
uv run --no-project pyinstaller --noconfirm statementparse.spec

echo
echo "Done → dist/StatementParse/"
echo "Run: ./dist/StatementParse/StatementParse"
