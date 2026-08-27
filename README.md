# StatementParse

Turn messy bank-statement PDFs into clean Excel files — on your own machine.

- **Local first**: PDF parsing (OCR included) runs entirely on your computer via [Docling](https://docling-project.github.io/docling/). No statement data leaves your disk unless AI post-processing is needed.
- **Smart + AI hybrid**: deterministic rules fix most tables instantly (Fast mode); stubborn tables are re-mapped by Gemma models on Google AI Studio (Thorough mode sends everything through AI).
- **Handles hostile files**: scanned statements (OCR), password-protected PDFs, repeated per-page headers, merged columns, non-transaction junk tables.
- **Automatic model fallback**: `gemma-4-31b-it` → `gemma-4-26b-a4b-it` when quota runs out mid-run.

## Run (dev)

```bash
uv venv .venv
uv pip install -r requirements.txt
uv run --no-project python -m app.main
```

Browser opens automatically at `http://127.0.0.1:<port>`.

## Usage

1. **Settings** (top right) → paste a [Google AI Studio API key](https://aistudio.google.com/apikey). Needed for stubborn tables in Fast mode, and always in Thorough mode. Stored only on your machine.
2. Drop one or many statement PDFs into the upload box.
3. Optional: enter the PDF password if the file is encrypted.
4. Pick a mode:
   - **Fast** — deterministic header/column fixing first; AI only for tables the rules can't handle. Default.
   - **Thorough** — every table goes through the AI for maximum quality.
5. Watch the live log, preview the extracted table, download the `.xlsx`.

## Build the standalone executable

```bash
./build.sh --models        # Linux/macOS
build.bat --models         # Windows
```

Produces `dist/StatementParse/` — a portable folder. Run the executable inside
it and it starts the local web app and opens your browser.

- `--models` pre-downloads Docling's layout/tableformer/OCR models and bundles
  them so the app works fully offline on first launch (recommended for
  distribution; adds a few hundred MB).
- Without `--models`, models download to the user cache on first run.

### CI builds

Push a `v*` tag (or trigger the workflow manually) and GitHub Actions builds
zip/tar bundles for Windows and Linux, attached to the GitHub release:

```bash
git tag v1.0.0 && git push --tags
```

## Notes

- App size is large (~1.5–2.5 GB unpacked) due to the OCR/AI parsing stack — that's the price of fully local parsing.
- API key config lives in your user config dir (`~/.config/statementparse/config.json` on Linux, `%APPDATA%` on Windows); `GEMINI_API_KEY`/`GOOGLE_API_KEY` env vars work too.
- Extraction scratch data lands next to the executable in `statementparse_data/` (portable builds) or your user data dir (dev mode).
