#!/usr/bin/env bash
# Build the StatementParse executable (onedir) on Linux/macOS.
#
# Usage:
#   ./build.sh            # build only
#   ./build.sh --models   # also prefetch Docling models for offline bundle
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  uv venv .venv
fi
uv pip install -r requirements.txt pyinstaller

if [ "${1:-}" = "--models" ]; then
  echo "Prefetching Docling models (bundled for offline use)…"
  uv run --no-project docling-tools models download -o models
fi

echo "Building with PyInstaller…"
uv run --no-project pyinstaller --noconfirm statementparse.spec

echo
echo "Done → dist/StatementParse/"
echo "Run: ./dist/StatementParse/StatementParse"
