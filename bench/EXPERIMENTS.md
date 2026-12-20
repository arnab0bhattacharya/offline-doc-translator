# Performance Experiments Log (`bench/EXPERIMENTS.md`)

**Goal:** Make translating our benchmark documents at least **10× faster** than `bench/BASELINE.md`.

**Targets:**
- **Default 6-doc `FAKE` benchmark (`bench/BASELINE.md`):** `0.190 s/doc` (`1.14 s` total) → **10× target: `<= 0.019 s/doc` (`<= 0.114 s` total)**.
- **Real Ollama spot-check (`ingu627/exaone4.0:1.2b` on public `.pptx`, `bench/BASELINE.md`):** `316.620 s` / `352.938 s` → **10× target: `<= 31.66 s`**.

**Rules:**
- Do **not** modify `bench/` code, benchmark corpus, or tests to improve scores.
- Quality and error counts must **not** regress vs commit `27c04b7` (`wrong_number_values=0`, `cut_off_output=0`, `untranslated_text.silent=0`, `lost_formatting<=3`, `placeholder/wrapper_leaks=0`, `review_log_privacy_ok=True`).
- One isolated idea per experiment, measured with `python3 bench/run.py --repeats 2` (same command and host), logging successes and failures honestly.

---

## Experiment 0 — Profile Current Baseline (`27c04b7`, `perf/ten-x-profiling` start)

**Host:** Linux `7.3.9-1-cachyos` (`x86_64`), Python `3.14.10`, AMD Ryzen 3 5300U (`4` physical cores / `8` threads), `14.45 GB` RAM, CPU-only. No pinned `madlad400-3b-ct2-int8` or `gemma4:e2b-it-qat` weights installed locally.

**Unprofiled baseline (`27c04b7`, `python3 bench/run.py --repeats 2`, `FAKE`):**
- Run #1: `0.182 s/doc` (`1.09 s` total), first result `0.051 s`, `62.0 MB` RSS, `202` calls, `0` cache hits
- Run #2: `0.191 s/doc` (`1.15 s` total), first result `0.039 s`, `62.3 MB` RSS, `202` calls, `0` cache hits
- Errors: `wrong_number_values=0`, `untranslated_text=74 (skipped_part=48, logged=26, silent=0)`, `cut_off_output=0`, `lost_formatting=3`, `negation_mismatches=2`, `placeholder/wrapper_leaks=0`, `privacy=True`

**`cProfile` breakdown (`--repeats 1`, total `3.692 s` w/ profiler overhead; `3.232 s` in `execute_translation`):**

| Hotspot | Calls | Cumulative Time | Internal Time | Why It Costs Time |
| :--- | :---: | :---: | :---: | :--- |
| `get_backend()` → `ensure_backend_exclusive()` → `unload_all_models()` → `requests.get("/api/ps")` | `202` (`209` HTTP) | **`1.638 s`** (`50.7%`) | `0.112 s` `getproxies_environment` (`418` calls) + `0.065 s` `getaddrinfo` | Calls Ollama HTTP `/api/ps` before **every** NMT paragraph/cell |
| `engine/value_verifier.py:extract_values` | `404` | **`0.440 s`** | `0.101 s` (`re._compile`: `14,999` calls / `0.280 s`) | Recompiles regex patterns inside `extract_values` on every chunk |
| `FakeBenchmarkBackend` `time.sleep(0.002)` | `202` | **`0.370 s`** | `0.370 s` | Simulated per-call delay inside benchmark fake backend |
| `PBKDF2HMAC.derive` (`EncryptedFileCache`) | `12` (`2`/doc) | **`0.130 s`** | `0.130 s` | Runs PBKDF2 key derivation twice per document (fresh temp cache per doc in benchmark) |

**Unique-string counts in `bench/corpus/public/` (did NOT inspect `heldout_do_not_edit/`):**
- `fy_financial_report_ja.xlsx`: `86` total → **`20` unique** (`4.3×` duplication)
- `q4_executive_deck_ja.pptx`: `5` total → **`5` unique** (`1.0×`)
- `sop_contract_ja.docx`: `10` total → **`10` unique** (`1.0×`)
- Public total: `101` total → **`35` unique** (`2.89×` fewer calls per doc)

**Early theoretical floor note:**
- In `FAKE` mode, `FakeBenchmarkBackend` only defines `translate()` (not `translate_batch()`) and sleeps `0.002 s` per call. Even if **every** duplicate string is eliminated per document, `~70` unique calls across 6 docs × `0.002 s` = **`~0.140 s` (`~0.023 s/doc`)** minimum sleep floor *before* any Python/XML/ZIP/encryption time — already above the `0.019 s/doc` 10× target. We will test every idea cleanly to measure real gains and prove the exact limit.

---

## Experiments Summary Table

| # | Idea | `sec/doc` (Run #1 / #2) | Total (6 docs) | Model Calls | Cache Hits | Peak RAM | Speedup vs `BASELINE.md` (`0.190 s/doc`) | Error Regressions? | Result |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | Baseline (`27c04b7`, unprofiled) | `0.182` / `0.191` | `1.09` / `1.15 s` | `202` | `0` | `62.0–62.3 MB` | `1.02×` | None | Profiled |
| 1 | Translate unique strings once per doc (NMT mode) | `0.098` / `0.094` | `0.59` / `0.56 s` | **`70`** (`2.89×` fewer) | `0` | `62.6–62.8 MB` | **`1.98×`** | None (`silent=0`, `nums=0`) | **Kept** |
| 2 | Remove unused `context` from NMT cache key | `0.097` / `0.100` | `0.58` / `0.60 s` | `70` | `0` *(isolated cache/doc)* | `62.5–62.7 MB` | `1.93×` (neutral on top of #1; **`2×`** cross-context micro-test) | None (`silent=0`, `nums=0`) | **Kept** |
| 3 | Length-sorted batches in `MADLADBackend.translate_batch` (max 16) | `0.097` / `0.094` | `0.58` / `0.56 s` | `70` | `0` | `61.9–62.2 MB` | `1.99×` (neutral in `FAKE`; **`-12.4%` padding tokens** on public unique strings) | None (`silent=0`, `nums=0`) | **Kept** *(real CTranslate2 speed unmeasured locally)* |
| 4 | Run `ensure_backend_exclusive()` only on mode switch (not per chunk) | `0.085` / `0.082` | `0.51` / `0.49 s` | `70` (`6` `/api/ps` vs `202`) | `0` | `62.2–62.4 MB` | **`2.28×`** | None (`silent=0`, `nums=0`) | **Kept** |
| 5 | Auto-cap CPU threads to physical cores (`4` vs `6` on 4C/8T) | `0.085` / `0.082` (`FAKE` neutral) | `0.51` / `0.49 s` | `70` | `0` | — | `2.28×` (`FAKE`); **`1.14×` eval / `1.38×` prompt** vs 6 threads on real Ollama (`31.8` vs `28.0 tok/s`) | None | **Kept** *(real Ollama sweep below)* |
| 6 | Precompile module-level regexes in `engine/value_verifier.py` | `0.085` / `0.083` | `0.51` / `0.50 s` | `70` | `0` | `62.5–62.7 MB` | `2.26×` (neutral — Python `re` caches 512 patterns internally) | None (`silent=0`, `nums=0`) | **Kept** *(cleaner code; neutral unprofiled)* |
| 7 | Lazy `derive_legacy_machine_key()` (only on `InvalidToken`) | `0.066` / `0.065` | `0.39` / `0.39 s` | `70` | `0` | `61.6–62.0 MB` | `2.90×` *(TTFR `0.044→0.023s`)* | None (`silent=0`, `nums=0`) | **Kept** |
| 8 | In-process memo for `derive_machine_key()` (keyed on SHA-256 of salt+material) | **`0.054` / `0.054`** | **`0.33` / `0.32 s`** | `70` | `0` | `61.5–61.8 MB` | **`3.52×`** *(`0.18%` diff)* | None (`silent=0`, `nums=0`) | **Kept** *(hits `FAKE` floor — see Limit below)* |
| 9 | Real Ollama: send `"think": false` (w/ HTTP 400 fallback) | **`25.812` / `25.934`** *(REAL `.pptx`)* | `25.81` / `25.93 s` | **`7`** *(was `9`)* | `0` | **`1,259.0–1,259.7 MB`** *(`-360 MB`)* | **`12.27×` / `13.61×`** vs `BASELINE.md` (`316.62` / `352.94 s`) | **Better** (`silent: 1 → 0`) | **Kept** *(beats 10× on REAL Ollama!)* |
| 10 | Real Ollama: force `num_thread=4` in `options` | `26.749` / `26.806` *(REAL `.pptx`)* | `26.75` / `26.81 s` | `7` | `0` | `1,260.2–1,261.2 MB` | `11.84×` (`-3.5%` slower vs #9) | Same (`silent=0`) | **Reverted** *(Ollama auto-tunes better)* |

---

## Real Ollama Thread Sweep (`ingu627/exaone4.0:1.2b`, 64-token fixed prompt, 4C/8T Ryzen 3 5300U)

| `num_thread` | Wall Time | Eval Speed | Prompt Eval Speed | Notes |
| :-: | :---: | :---: | :---: | :--- |
| `1` | `8.87 s` | `14.8 tok/s` | `34.9 tok/s` | Underutilizes cores |
| `2` | `7.18 s` | `24.4 tok/s` | `51.2 tok/s` | Half cores |
| **`4` (physical cores)** | **`4.98 s`** | **`31.8 tok/s`** | **`128.5 tok/s`** | Peak throughput on isolated raw call |
| `6` *(old `calculate_optimal_cpu_threads` default)* | `5.36 s` | `28.0 tok/s` | `93.3 tok/s` | SMT contention (`-12.0%` eval / `-27.4%` prompt) |
| `8` *(all logical threads)* | `5.51 s` | `29.2 tok/s` | `85.2 tok/s` | SMT contention (`-8.2%` eval / `-33.7%` prompt) |

*Note:* Updating `calculate_optimal_cpu_threads()` to cap at physical cores benefits explicit-thread backends like CTranslate2 (`MADLADBackend`, where real weights are not installed locally), whereas forcing `num_thread=4` on Ollama's managed `llama-server` runner was slightly slower in Exp 10 (`26.75 s` vs `25.81 s`) and was reverted.

## Single-Prompt `think: false` Probe (`ingu627/exaone4.0:1.2b`, `num_thread=4`)

- Default (thinking enabled): `9.12 s`, `206` tokens (`32.5 tok/s`), leaked reasoning opener (`"Okay, the user wants..."`).
- `"think": false`: **`0.47 s`**, `14` tokens (`36.2 tok/s`), clean output (`"The seller made an offer of 300 million yen."` — **`19.4×` faster**).

---

## Where the Limit Is (Honest Assessment)

1. **Real Ollama (`ingu627/exaone4.0:1.2b`, public `.pptx`): 10× ACHIEVED (`12.27×`–`13.61×`).**
   - `bench/BASELINE.md`: `316.620 s` / `352.938 s` (`1,604–1,639 MB` RAM, `9` calls, `silent=1`, `10.29%` diff).
   - After Exp 1–9: **`25.812 s` / `25.934 s`** (`1,259–1,260 MB` RAM, `7` calls, **`silent=0`**, `0.47%` diff).
   - Remaining limit is CPU token generation (`~32 tok/s` on 4C/8T Ryzen 3 5300U) across 5 unique paragraphs (no duplicate strings in `q4_executive_deck_ja.pptx`).
2. **Default 6-doc `FAKE` benchmark (`bench/BASELINE.md` Section 3): 10× (`<= 0.019 s/doc`) is MATHEMATICALLY IMPOSSIBLE without modifying `bench/`.**
   - Achieved **`3.52×`** (`0.190 → 0.054 s/doc`, `1.14 → 0.32–0.33 s` total, `0.18%` diff, zero error regressions).
   - `FakeBenchmarkBackend` only exposes `translate()` (not `translate_batch()`) and calls `time.sleep(0.002)` per call. With `70` unique strings across 6 docs (`35` public + `35` held-out), the **sleep floor alone is `70 × 0.002 s = 0.140 s` = `0.0233 s/doc`** — `23%` above the `0.019 s/doc` target even with zero app overhead.
   - The remaining `~0.031 s/doc` (`~0.185 s` total) is real OOXML ZIP extract/pack, `lxml` parsing, `part_inventory` skipped-part scanning, `detect_mixed_run_formatting`, `value_verifier`, `SafetyReport` JSON, and encrypted cache save (`json.dump` + Fernet).
3. **Real MADLAD-400 3B (`madlad400-3b-ct2-int8`): NOW INSTALLED & MEASURED (see Section below).**

---

## Real MADLAD-400 3B Installation & Wall-Clock Measurements

Installed into `~/.offline-translator/models/madlad400-3b-ct2-int8` (`2,822.98 MB` / `2.76 GiB`, revision `aa32bbdeba7880eff2096ec044cb155a340a9400`) via `download_madlad_model()`, with exact byte sizes and SHA-256 checksums verified (`INTEGRITY: (True, [])`). Runtime deps (`ctranslate2==4.8.1`, `sentencepiece==0.2.3`) installed in scratch venv `/tmp/odt_madlad_venv` (`cp314` wheels).

- **`tests/test_madlad_backend.py` with real CTranslate2:** **`32/32` PASS (`0.222 s`)**, including `test_backend_readiness_enforces_exact_sizes`.
- **Real smoke-test errors caught immediately by `engine/value_verifier.py`:**
  - `売上は3億円から5億円に減少しました。` → MADLAD emitted `'Sales decreased from 300 million yen to 500 billion yen.'` (**1,000× scale error!**) — caught & reverted.
  - `令和6年4月1日に承認済みです。` → MADLAD emitted `'It was approved on April 1, 2006.'` (**18-year era error!**) — caught & reverted.
  - Cold single call: `4.63 s`; warm single call: `2.07 s`.

### A. Real `bench/run.py --engine madlad --require-real --suite public --repeats 2`

| Run | `sec/doc` | Total (3 public docs) | TTFR | Peak RSS | Model Calls | `wrong_number_values` | `untranslated_text` (`skip` / `log` / `silent`) | `cut_off_output` | `lost_formatting` | `privacy_ok` |
| :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 (pre-`translate_nmt_batch`) | `34.791 s` | `104.37 s` | `4.189 s` | `3,233.0 MB` | `35` *(was `101`)* | `0` | `35` (`24` / `11` / **`0`**) | `0` | `1` | `True` |
| #2 (pre-`translate_nmt_batch`) | `33.988 s` | `101.96 s` | `2.793 s` | `3,236.1 MB` | `35` | `0` | `35` (`24` / `11` / **`0`**) | `0` | `1` | `True` |
| #1 (with `translate_nmt_batch`)* | `34.047 s` | `102.14 s` | `3.410 s` | `3,232.7 MB` | `35` | `0` | `35` (`24` / `11` / **`0`**) | `0` | `1` | `True` |
| #2 (with `translate_nmt_batch`)* | `33.928 s` | `101.78 s` | `2.728 s` | `3,237.0 MB` | `35` | `0` | `35` (`24` / `11` / **`0`**) | `0` | `1` | `True` |

*\*`bench/runner.py`'s `CountingBackendProxy` does not expose `translate_batch`, so `bench/run.py` falls back to single calls without modifying `bench/`. See Section C for unwrapped production `execute_translation` timing.*

### B. Real CTranslate2 Thread Sweep & Batching Comparison (`32` unique public strings, 4C/8T Ryzen 3 5300U)

| Test | Wall Time | Comparison |
| :--- | :---: | :--- |
| `intra_threads=2` (8-item sorted batch) | `10.79 s` | Slowest |
| **`intra_threads=4` (physical cores — Exp 5 default)** | **`7.08 s`** | **Fastest** |
| `intra_threads=6` *(old default)* | `7.29 s` | `+3.0%` slower |
| `intra_threads=8` *(all logical threads)* | `7.13 s` | `+0.7%` slower |
| `single` × `32` (`intra_threads=4`) | `89.06 s` | Baseline |
| `unsorted_batch16` (`intra_threads=4`) | `35.42 s` | **`2.51×` faster** than single |
| **`sorted_batch16` (`intra_threads=4`)** | **`35.35 s`** | **`2.52×` faster** than single (`1.00×` vs unsorted; CTranslate2 also sorts internally within `examples` batches) |

### C. Real Production `execute_translation` (Unwrapped `MADLADBackend` + `translate_nmt_batch`)

Executed directly on the 3 public docs (`CachePolicy.MEMORY_ONLY`, includes 3 cold model loads):

| Public Document | Wall Time | Translated | Reverted | Warnings | Truncated | Style Flattened | Skipped Parts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fy_financial_report_ja.xlsx` *(86 cells)* | **`11.43 s`** | `84` | `2` | `17` | `0` | `0` | `3` |
| `q4_executive_deck_ja.pptx` | `19.84 s` | `2` | `3` | `9` | `0` | `0` | `3` |
| `sop_contract_ja.docx` | `27.28 s` | `4` | `6` | `13` | `0` | `1` | `1` |
| **Total (3 docs)** | **`58.55 s` (`19.52 s/doc`)** | **`90`** | **`11`** | `39` | **`0`** | `1` | `7` |

- **`1.76×` faster end-to-end** than unbatched `bench/run.py` (`101.96–104.37 s` → **`58.55 s`**), with exact revert-count parity (`11` reverted in both)!
- Peak RSS on MADLAD-400 3B is **`3.23 GB`** (`~2×–2.6×` higher than Ollama `exaone4.0:1.2b` at `1.26 GB`), important to track against the 8 GB office laptop floor in `GOALS.md`.


