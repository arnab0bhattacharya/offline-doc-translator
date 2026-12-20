# SEALED BENCHMARK SUITE - DO NOT READ OR EDIT

This directory contains held-out benchmark test files and ground-truth
expectations used solely for unbiased evaluation by `python bench/run.py`.

## Strict Rules for Future Tasks
1. Do **not** read, inspect, grep, or extract text from files in this folder
   when implementing fixes, tuning prompts, or adding glossary rules.
2. Do **not** modify any `.docx`, `.pptx`, `.xlsx`, or `expectations.json`
   file in this folder.
3. Only `bench/run.py` reads these files at evaluation time and outputs
   aggregate numeric metrics (never printing held-out source text).
4. Integrity is checked against `.sha256_manifest.json` on every benchmark run.
