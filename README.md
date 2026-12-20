# StatementParse

Turn messy bank-statement PDFs into clean Excel files — on your own machine.

- **Local first**: PDF parsing (OCR included) runs entirely on your computer via [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8). No statement data leaves your disk unless AI post-processing is needed.
- **Smart + AI hybrid**: deterministic rules fix most tables instantly (Fast mode); stubborn tables are re-mapped by `gemini-3.8-flash` on VSLLM (Thorough mode sends everything through AI).
- **Automatic model fallback**: `gemini-3.8-flash` → `gemini-3.8-flash-api` when quota runs out mid-run.
- **Handles hostile files**: scanned statements (OCR), password-protected PDFs, repeated per-page headers, merged columns, non-transaction junk tables.

## Run (dev)

```bash
uv venv .venv
uv pip install -r requirements-cpu.txt     # or requirements-gpu.txt on CUDA
uv pip install -r requirements.txt
uv run --no-project python -m app.main
```

For an NVIDIA GPU (e.g. Colab T4), install the CUDA build of PaddlePaddle instead:

```bash
pip install -r requirements-gpu.txt
pip install -r requirements.txt
```

Browser opens automatically at `http://127.0.0.1:<port>`.

## Usage

1. **Settings** (top right) → paste a VSLLM API key (`https://vsllm.cc/v1`). Needed for stubborn tables in Fast mode, and always in Thorough mode. Stored only on your machine.
2. Drop one or many statement PDFs into the upload box.
3. Optional: enter the PDF password if the file is encrypted.
4. Pick a mode:
   - **Fast** — deterministic header/column fixing first; AI only for tables the rules can't handle. Default.
   - **Thorough** — every table goes through the AI for maximum quality.
5. Watch the live log, preview the extracted table, download the `.xlsx`.

## Build the standalone executable

```bash
./build.sh        # Linux/macOS
build.bat         # Windows
```

Produces `dist/StatementParse/` — a portable folder. Run the executable inside
it and it starts the local web app and opens your browser.

- PaddleOCR-VL models download to the PaddleX cache on first run
  (`~/.paddlex` by default, or `PADDLE_PDX_CACHE_HOME`).

### CI builds

Push a `v*` tag (or trigger the workflow manually) and GitHub Actions builds
zip/tar bundles for Windows and Linux, attached to the GitHub release:

```bash
git tag v1.0.0 && git push --tags
```

## Notes

- App size is large due to the OCR/AI parsing stack — that's the price of fully local parsing.
- API key config lives in your user config dir (`~/.config/statementparse/config.json` on Linux, `%APPDATA%` on Windows); the `VSLLM_API_KEY` env var works too.
- Extraction scratch data lands next to the executable in `statementparse_data/` (portable builds) or your user data dir (dev mode).
