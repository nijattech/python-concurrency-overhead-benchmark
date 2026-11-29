# Empirical Evaluation of Concurrency Overhead and Break-Even Thresholds in Python on Multi-Core Architecture

**Author:** Nijat Aliyev (Student ID: 77843)

**Course:** Architecture of Computers (2026/27), Vistula University

## Overview

This repository contains the benchmarking source code, raw measurements ($n = 30$ repetitions per condition), statistical summary tables, and visualizations for the Student Research Challenge manuscript investigating CPU-bound concurrency overhead in CPython 3.13.14 on Windows 11.

To avoid API-level confounding variables, all parallel configurations use a unified `concurrent.futures` `.map()` interface across four workers:

1. **Single-Threaded Baseline (`ST`)**

2. **Multi-Threaded (`ThreadPoolExecutor`, GIL-bound)**

3. **Multiprocessing Warm Pool (`ProcessPoolExecutor`, pre-initialized workers)**

4. **Multiprocessing Cold Spawn (`ProcessPoolExecutor`, full setup + teardown inside timed block)**

5. **Isolated Empty Pool Lifecycle** (measuring `spawn` + `noop` IPC + `teardown` overhead: `286.703 ± 46.073 ms`)

## Repository Contents

* `benchmark.py` — Complete reproducible benchmark script with Welch's $t$-test, 95% confidence intervals, isolated empty pool profiling, and automated plot generation.

* `system_info.txt` — Hardware, OS, CPython runtime configuration, and empty pool baseline metrics.

* `raw_results.csv` — All 210 raw execution time measurements ($7 \text{ workloads} \times 30 \text{ repeats}$).

* `summary_results.csv` — Aggregated means, standard deviations, 95% confidence intervals, speedup factors, and $p$-values.

* `execution_time_comparison.png` — Log-log plot of mean execution times ($\pm 95\%$ CI) vs. workload size.

* `speedup_breakeven.png` — Parallel speedup curves illustrating the statistically verified break-even thresholds ($N = 20{,}000$ for warm pool; $N = 4{,}000{,}000$ for cold spawn).

## Reproduction Instructions

1. Ensure **Python 3.10+** (tested on Python 3.13.14) and `matplotlib` are installed:

   ```
   pip install matplotlib
   
   ```

2. Run the benchmark script:

   ```
   python benchmark.py
   
   ```
