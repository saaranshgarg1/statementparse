# StatementParse

Turn bank-statement PDFs into Excel files with Paddle extraction and source sheets for review.

- **Paddle by default**: [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) extracts tables; deterministic rules compile transactions. Optional VSLLM cleanup is off by default.
- **Optional AI cleanup**: Fast mode sends chunks containing suspect compiled rows to Gemini through VSLLM; Thorough mode sends all compiled rows. Choose 1–3 passes, provide a key or use the server's key, and explicitly agree to send extracted table contents. Raw and deterministic output remain available for comparison.
- **Reviewable output**: the workbook includes the compiled statement, every raw extraction view, source page references, and warnings. OCR output requires comparison with the original PDF before financial use.
- **Scanned and digital PDFs**: supports password-protected files, repeated headers, sparse transaction rows and narrative continuations. Full-page recovery retries pages where layout extraction may omit tables or rows.
- **One GPU, bounded workers**: two file workers overlap CPU compilation/export with extraction; one shared Paddle pipeline serializes GPU inference. Batches run in order.

## Run (dev)

```bash
uv venv .venv
uv pip install -r requirements-cpu.txt     # or requirements-gpu.txt on CUDA
uv pip install -r requirements.txt
uv run --no-project python -m app.main
```

For an NVIDIA GPU (e.g. Colab T4), install the CUDA build of PaddlePaddle instead:

```bash
uv pip install -r requirements-gpu.txt
uv pip install -r requirements.txt
```

Browser opens automatically at `http://127.0.0.1:<port>`.

Paddle processing runs on the machine hosting the app. Local launches keep
statements on your computer; Colab launches process them in Google's runtime.
Optional AI cleanup sends extracted table contents to VSLLM only when selected
with consent. Initial model downloads require network access.

The UI opens without an app login. Each upload gets an unguessable job link;
there is no public list of jobs, filenames or results. Keep job links private:
anyone holding a job link can view that job's log, preview and workbook. The
encrypted PDF password field is separate and is needed only for protected PDFs.

## Google Colab T4

Open [StatementParse_T4.ipynb in Colab](https://colab.research.google.com/github/saaranshgarg1/statementparse/blob/main/notebooks/StatementParse_T4.ipynb),
select **Runtime → Change runtime type → T4 GPU**, and run the single cell.
It clones or updates the repository and bootstraps `uv`. The launcher installs
the app and `pyngrok` into an isolated Python 3.12 environment using `uv`,
prints dependency diagnostics, starts the existing UI on `127.0.0.1:8000`,
and displays its HTTPS ngrok URL. Colab's preinstalled Torch is left untouched.

Create a Colab Secret named `NGROK_AUTHTOKEN` and allow notebook access, or set
that environment variable. If neither supplies a token, one masked prompt asks
for it. No app password, ZIP upload, or proxy setup is required. The token is
not stored in source or passed to the app process.

To make optional AI cleanup available, set `VSLLM_API_KEY` in the environment
or as an authorized Colab Secret. The launcher reads it without prompting or
printing it, and passes it only to the app. You can instead enter a key for a
single upload in the UI. A key alone never enables AI cleanup.

Rerunning the cell updates the source and stops the previous app and tunnel
before relaunching. Interrupting startup also stops both. The first extraction
downloads Paddle model weights. Anyone with the ngrok URL can use the app;
anyone with a job link can access that job's files. Keep these links private,
especially when a server API key is configured. PDFs are processed on Google's
runtime, and browser traffic passes through ngrok.

Download Excel results before **Runtime → Disconnect and delete runtime** to
stop the app and tunnel and remove temporary data. No Drive mount is needed.

## Usage

1. Drop one or more statement PDFs into the upload box (up to 200 MB per PDF).
2. Enter the PDF password if protected. Files in one upload share that password.
3. Keep both quality checks enabled for the default comparison pass, or adjust
   them before submitting: **Check every full page for missed rows** compares
   all pages with an additional full-page extraction. Disabling it retries only
   pages without structured tables, which may leave partial omissions unchecked.
   **Refine detected layouts** enables additional Paddle layout processing;
   disabling it favors speed. Switching this option adds model startup time.
4. Leave **Optional AI cleanup** off for Paddle and deterministic processing.
   To enable it, select Fast or Thorough and 1–3 passes. Enter a VSLLM key for
   this upload or use the configured `VSLLM_API_KEY`, then agree to send the
   selected extracted table contents to `https://vsllm.cc/v1`. Additional passes
   increase API use and may incur charges. The key field clears after upload;
   the app does not save it to settings or browser storage.
   The configured routing is `gemini-3.8-flash` with
   `gemini-3.8-flash-api` as quota fallback. Network and temporary server errors
   use bounded retries; rejected or unavailable AI output keeps prior values.
5. Select **Extract → Excel**. Each file shows its current stage, page coverage,
   raw observations, compiled rows, recovery attempts, elapsed time and export
   status. AI cleanup also shows its actual pass, chunk, model and retry status.
   Counts come from extraction events; raw views can overlap.
6. Check the **Statement** sheet against the PDF. **Raw_1**, **Raw_2**, etc. retain
   all extracted tables, including overlapping recovery views. **Sources** maps
   each raw sheet to its PDF page and extraction view; **Review** lists warnings.
   When AI cleanup runs, **Deterministic** retains the compiled result from
   before AI changes. Compare it with Statement and the original PDF.

Missing or failed page extraction appears prominently and requires comparison
with the PDF. Unaligned source text is separately retained in Raw sheets; it can
include page headings as well as details that did not fit a reliable table.

Financial values and account identifiers extracted as text remain text in Excel.
When compilation fails but extraction succeeded, a file reports an error and
still offers its raw workbook for review. Other files in the batch continue.
No API key is needed when optional AI cleanup is off.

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

- The OCR stack and model cache require substantial disk space and memory.
- Uploads and workbooks remain in `statementparse_data/` next to the executable
  (portable builds) or the platform user data directory (development). Remove
  this data when finished. Jobs are held in memory and do not resume after restart.
- PDF passwords are cleared from job memory after the batch finishes; decrypted
  temporary PDFs are removed after processing. Uploads and workbook exports are
  retained until you remove the data directory or Colab runtime.
- Optional VSLLM credentials come from a per-upload key or `VSLLM_API_KEY`.
  Legacy API key settings files are not read or written; existing files from
  earlier versions are left untouched.
- GPU OCR, Colab browser access and standalone packaging need verification in
  their target environments. The repository's synthetic regression tests do not
  establish accuracy across banks or statement formats.
