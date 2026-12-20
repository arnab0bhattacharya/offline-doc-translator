# Offline Document Translator — Starting Benchmark Baseline (`bench/BASELINE.md`)

Recorded on `2026-11-29` (UTC `17:24–17:35Z`) on branch `feat/benchmark-suite` using `python bench/run.py`.

---

## 1. Test Machine & Install Footprint

| Field | Measured Value |
| :--- | :--- |
| **OS & Python** | Linux `7.3.6-3-cachyos` (`x86_64`) \| CPython `3.14.10` |
| **CPU** | AMD Ryzen 3 5300U with Radeon Graphics (`4` physical cores / `8` threads) |
| **RAM** | `14.45 GB` total (`9.48 GB` free before run) |
| **Disk** | `250.0 GB` total (`210.58 GB` free) |
| **GPU / Compute** | Integrated AMD Lucienne (`CPU-only`, CUDA unavailable) |
| **Repo Source Size** | `1.53 MB` (`102` files, excl. git/caches/results) |
| **Packaged App Bundle (`dist/`)** | `not built` locally (`pyinstaller` CI bundles are `130.95 MB` Linux `.tar.gz` / `83.30 MB` Windows `.zip` per workflow artifacts) |
| **MADLAD-400 3B Weights** | `0.0 MB` (`not installed` on this host; expected `2,960,113,496` bytes / `~2.76 GiB` when downloaded) |
| **Local Ollama Model Inventory** | `774.8 MB` (`ingu627/exaone4.0:1.2b`, `1.3B Q4_K_M`; pinned `gemma4:e2b-it-qat` not pulled on this host) |
| **Total Measured Footprint On Host** | `776.34 MB` |

---

## 2. REAL Model Repeatability Spot-Check (Ollama `ingu627/exaone4.0:1.2b` on Public `.pptx`)

Command run twice back-to-back in isolated temp encrypted caches:
```bash
python3 bench/run.py --engine ollama --model ingu627/exaone4.0:1.2b --require-real --suite public --formats pptx --repeats 2
```
> Note: This host had `ingu627/exaone4.0:1.2b` (a Korean/English 1.3B thinking model) pulled rather than the pinned `gemma4:e2b-it-qat` or `madlad400-3b-ct2-int8`. Full 6-doc runs take `> 60 min` on this CPU with a thinking model, so real-model repeatability was measured across 2 consecutive `.pptx` runs (`q4_executive_deck_ja.pptx`).

| Metric | Run #1 (`REAL`) | Run #2 (`REAL`) | Delta / Agreement |
| :--- | :---: | :---: | :---: |
| **Seconds per document** | `316.620 s` | `352.938 s` | `10.29%` diff (CPU thermal/thinking variance) |
| **Time to first result** | `13.890 s` | `36.449 s` | Model load + 1st/2nd attempt latency |
| **Peak memory (Python process)** | `61.4 MB` | `61.7 MB` | `+0.3 MB` |
| **Peak memory (Ollama `llama-server`)** | `1,543.17 MB` | `1,576.90 MB` | `+33.73 MB` |
| **Peak memory (Combined)** | `1,604.3 MB` | `1,638.5 MB` | **`2.09%` diff** |
| **Model calls / Dispatches / Cache hits** | `9` calls / `5` disp. / `0` hits | `9` calls / `5` disp. / `0` hits | **`0` delta** (exact match) |
| **`wrong_number_values`** | `0` *(4 chunks reverted)* | `0` *(4 chunks reverted)* | **`0` delta** |
| **`untranslated_text`** | `19` (`14` skipped part, `4` logged, **`1` silent**) | `19` (`14` skipped part, `4` logged, **`1` silent**) | **`0` delta** (exact match) |
| **`cut_off_output`** | `0` | `0` | **`0` delta** |
| **`lost_formatting`** | `0` *(bold slide warning reverted instead of mutating)* | `0` *(reverted)* | **`0` delta** |
| **L10n Privacy / Leaks** | `review_log_privacy_ok=True`, leaks=`0` | `review_log_privacy_ok=True`, leaks=`0` | Identical |

---

## 3. Full 6-Document Default Suite — `FAKE` Simulated Model Baseline

> [!WARNING]
> **FAKE SIMULATED MODEL (`is_real_model = false`):** The numbers below ran with `--engine auto` falling back to `FakeBenchmarkBackend` because neither `madlad400-3b-ct2-int8` nor `gemma4:e2b-it-qat` is installed on this PC. Speed and text accuracy are **synthetic simulator behavior only** — they verify **pipeline overhead, RAM, OOXML structural skips, caching bugs, and formatting losses**.

Command run twice back-to-back (`python3 bench/run.py --repeats 2`):

| Metric (All 6 Docs: `public` + `heldout_do_not_edit`) | Run #1 (`FAKE`) | Run #2 (`FAKE`) | Delta |
| :--- | :---: | :---: | :---: |
| **Mean seconds per document** | `0.190 s` (`1.14 s` total) | `0.189 s` (`1.13 s` total) | **`0.53%`** |
| **First-doc time to first result** | `0.044 s` | `0.038 s` | `-0.006 s` |
| **Peak memory (Python process / Combined)** | `61.4 MB` | `61.5 MB` | **`0.23%`** |
| **Model calls / Dispatches / Cache hits** | `202` / `202` / **`0` hits** | `202` / `202` / **`0` hits** | **`0` delta** |
| **`wrong_number_values`** *(fake simulator output)* | `24` | `24` | **`0` delta** |
| **`untranslated_text`** | `48` (`48` skipped parts) | `48` (`48` skipped parts) | **`0` delta** |
| **`cut_off_output`** *(fake short text)* | `4` | `4` | **`0` delta** |
| **`lost_formatting`** | `4` (`collapsed_mixed_run_formatting`) | `4` (`collapsed_mixed_run_formatting`) | **`0` delta** |
| **L10n QA Diagnostics** | `4` negation mismatches, `0` leaks, privacy=`True` | `4` negation mismatches, `0` leaks, privacy=`True` | **`0` delta** |

### Per-Document Breakdown (`public/` Suite Only, Run #1 `FAKE`)

| Public File | Format | Seconds | First Result | Calls | Cache Hits | Untranslated (`skipped_part`) | Lost Formatting |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sop_contract_ja.docx` | `.docx` | `0.0924 s` | `0.0436 s` | `10` | `0` | `1` (`word/comments.xml`) | `1` (mixed bold red warning collapsed) |
| `q4_executive_deck_ja.pptx` | `.pptx` | `0.0653 s` | `0.0401 s` | `5` | `0` | `14` (`2` notes + `12` chart strings) | `1` (mixed bold red warning collapsed) |
| `fy_financial_report_ja.xlsx` | `.xlsx` | `0.4140 s` | `0.0398 s` | `86` | **`0`** | `9` (`2` sheet tabs + `1` comment + `6` chart strings) | `0` *(formulas `<f>` & styles `s=` intact)* |

*(Aggregate counts for `heldout_do_not_edit/`: `0.189 s/doc`, `101` model calls, `0` cache hits, `24` skipped-part untranslated units, `2` collapsed bold-run formatting losses — identical across Run #1 and Run #2.)*

---

## 4. High-Value Baseline Bugs Exposed Immediately

1. **Zero cache hits across 36 repeated Excel rows (`0 / 72` repeated cells cached):**
   In `formats/xlsx_handler.py`, `row_context_str` includes row cell coordinates (`"B4: ... | D4: ..."` vs `"B7: ... | D7: ..."`). Because `_cache_fingerprint(context)` hashes the full context string, identical labels (`東京本社営業部`, `承認済み`) miss cache on every single row (`86` calls instead of `~14` unique calls!).
2. **Untranslated Office document parts (`24` skipped units per 3-doc suite):**
   `PPTXHandler` skips `notesSlides` and `charts/chart*.xml`; `XLSXHandler` skips sheet tab names (`workbook.xml`), `comments*.xml`, and `charts/chart*.xml`; `DOCXHandler` skips `word/comments.xml`.
3. **Inline mixed-bold safety emphasis lost (`lost_formatting`):**
   `formats/xml_utils.py` (`mutate_paragraph_text_nodes_lxml`) moves all text into `t_nodes[0]` and empties `t_nodes[1:]`, wiping bold/red highlight emphasis inside safety warnings.
4. **Silent partial-Kanji leak missed by `.needs_review.log`:**
   On the real Ollama run, `slide2.xml` title passed `verify_placeholders` (zero numbers -> marked `"translated": 1`), yet still left untranslated Japanese Kanji in the slide title (`silent=1`), invisible to users.
5. **External LLM RAM tracking (`1.6 GB` on 1.3B Q4 vs `~61 MB` Python process):**
   Ollama spawns `/usr/local/lib/ollama/llama-server`, pushing combined RSS above `1.6 GB` even for a 1.3B model. Larger models (`gemma4:e2b-it-qat`) will need explicit monitoring against the 8 GB office laptop floor in `GOALS.md`.

---

## 5. Next Step on a PC With Full Real Models (Linux + Windows)

Once `madlad400-3b-ct2-int8` and/or `gemma4:e2b-it-qat` are installed, capture the full 6-doc real baseline with:

```bash
python bench/run.py --require-real --repeats 2
```
