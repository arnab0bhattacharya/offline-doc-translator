# Offline Document Translator Benchmark (`bench/run.py`)

Single cross-platform benchmark and localization QA harness for Linux and Windows.

## Quick Start

```bash
# Default: probes hardware & install size, picks real installed engine (or clearly labeled fake fallback)
python bench/run.py

# Run twice back-to-back to verify repeatability
python bench/run.py --repeats 2

# Fail immediately unless a real local model is installed (MADLAD-400 3B or Ollama)
python bench/run.py --require-real

# Test a specific pulled Ollama model on PowerPoint only
python bench/run.py --engine ollama --model gemma4:e2b-it-qat --formats pptx --repeats 2

# Force fake simulator (e.g. CI or structural/OOXML testing without model weights)
python bench/run.py --engine fake --repeats 2

# Compare two saved JSON result files
python bench/run.py --compare bench/results/run1.json bench/results/run2.json
```

## Corpus Split (`public/` vs. `heldout_do_not_edit/`)

- **`bench/corpus/public/`**: Open sample `.docx`, `.pptx`, and `.xlsx` Japanese business files covering `万`/`億`, Japanese era dates (`令和`/`平成`), full-width digits, mixed bold red warnings, 450+ char paragraphs, repeated spreadsheet rows, speaker notes, and DrawingML charts.
- **`bench/corpus/heldout_do_not_edit/`**: Sealed unseen `.docx`, `.pptx`, and `.xlsx` files for unbiased evaluation. Future bugfix or prompt-tuning tasks **must not read or modify** anything in this folder. `bench/run.py` verifies its SHA-256 checksums (`.sha256_manifest.json`) on every run and suppresses held-out text details from output logs. You can override its path with `OFFLINE_TRANSLATOR_HELDOUT_DIR`.

## What Is Measured

- **System & Hardware:** OS, Python version, CPU model/cores/threads, RAM total/free, disk free, GPU/CUDA VRAM.
- **Install Size:** App source size, built `dist/OfflineTranslator` bundle (if built), active virtualenv, MADLAD-400 3B weights on disk, and pulled Ollama models.
- **Speed & Latency:** Wall-clock seconds per document and time-to-first-result (preflight + cold model load + first chunk).
- **Peak Memory:** 25 ms RSS sampler + OS high-water mark + external Ollama server RSS when running LLM mode.
- **Model Calls:** Physical inference requests/batches sent to the backend vs. cache hits.
- **4 Error Counts:**
  1. `wrong_number_values` (`万`/`億` scaling errors, mangled `令和`/`平成` era years/dates, dropped full-width digits, corrupted Excel `<f>`/`<v>`)
  2. `untranslated_text` (any Japanese remaining in output, split into `skipped_part`, `reverted_logged`, and `silent`)
  3. `cut_off_output` (length collapse, missing tail clauses on long paragraphs, unclosed brackets, repetition loops)
  4. `lost_formatting` (collapsed multi-run bold/color emphasis, missing `xml:space="preserve"`, dropped Excel cell styles `s="..."`, altered `<a:fld>`, invalid zip/XML)
- **L10n QA Extras:** Negative/prohibition polarity mismatches, leaked `[[N0]]`/markdown wrappers, repeated-cell translation drift, and `.needs_review.log` privacy checks.
