# Empirical Evaluation of Concurrency Overhead in Python on Multi-Core Architecture

**Author:** Nijat Aliyev (Student ID: 77843)  
**Course:** Architecture of Computers (2026/27), Vistula University  

## Overview
This repository contains the source code, raw experimental measurements, aggregated summary statistics, and visualizations for the Student Research Challenge manuscript investigating the break-even workload threshold for Python `multiprocessing` (Warm Pool vs. Cold Spawn) compared to `threading` (under the Global Interpreter Lock) and single-threaded execution on a multi-core Windows 11 system.

## Repository Contents
- `benchmark.py` — Self-contained Python benchmarking script that executes 15 repeated trials across 7 workload sizes ($N = 1,000$ to $4,000,000$) and generates CSV tables and figures.
- `system_info.txt` — Hardware, OS, and Python runtime environment metadata recorded during execution.
- `raw_results.csv` — All 420 individual trial measurements (in milliseconds) across all configurations.
- `summary_results.csv` — Aggregated mean execution times, standard deviations, and parallel speedup factors relative to the single-threaded baseline.
- `execution_time_comparison.png` — Log-log plot comparing mean execution time across concurrency models.
- `speedup_breakeven.png` — Plot showing relative parallel speedup and break-even thresholds ($1.0\times$ baseline).

## Reproduction Instructions
1. Ensure **Python 3.10+** (tested on Python 3.13.14) is installed.
2. Install the plotting dependency:
   ```bash
   pip install matplotlib
   ```
3. Run the benchmark script:
   ```bash
   python benchmark.py
   ```
4. The script will output the summary table to the terminal and overwrite `system_info.txt`, `raw_results.csv`, `summary_results.csv`, `execution_time_comparison.png`, and `speedup_breakeven.png` in the working directory.
