import os
import sys
import time
import csv
import math
import platform
import statistics
import concurrent.futures
import multiprocessing

# Конфигурация эксперимента
WORKLOAD_SIZES = [1_000, 5_000, 20_000, 100_000, 500_000, 1_500_000, 4_000_000]
NUM_WORKERS = 4
REPEATS = 15
WARMUP_RUNS = 2


def cpu_bound_task(n: int) -> float:
    """Чистая CPU-нагрузка (вычисления с плавающей точкой и целочисленные операции)."""
    acc = 0.0
    for i in range(1, n + 1):
        acc += math.sqrt(i) * math.sin(i % 360)
    return acc


def run_single_threaded(total_n: int, workers: int) -> float:
    chunk = total_n // workers
    t0 = time.perf_counter()
    results = [cpu_bound_task(chunk) for _ in range(workers)]
    _ = sum(results)
    return (time.perf_counter() - t0) * 1000.0  # в миллисекундах


def run_multithreaded(total_n: int, workers: int) -> float:
    chunk = total_n // workers
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(cpu_bound_task, chunk) for _ in range(workers)]
        results = [f.result() for f in futures]
    _ = sum(results)
    return (time.perf_counter() - t0) * 1000.0


def run_multiprocessing_pool(total_n: int, workers: int, pool) -> float:
    """Замер с учетом распределения задач по уже созданному пулу процессов (IPC overhead)."""
    chunk = total_n // workers
    t0 = time.perf_counter()
    results = pool.map(cpu_bound_task, [chunk] * workers)
    _ = sum(results)
    return (time.perf_counter() - t0) * 1000.0


def run_multiprocessing_spawn(total_n: int, workers: int) -> float:
    """Замер с учетом холодного старта процессов ОС (Process Creation + IPC overhead)."""
    chunk = total_n // workers
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(cpu_bound_task, chunk) for _ in range(workers)]
        results = [f.result() for f in futures]
    _ = sum(results)
    return (time.perf_counter() - t0) * 1000.0


def get_system_info() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "workers_used": NUM_WORKERS,
        "repeats_per_point": REPEATS,
    }


def generate_plots(summary_rows: list):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[INFO] matplotlib не установлен. Установи его (pip install matplotlib), чтобы сгенерировать графики.")
        return

    sizes = [r["total_n"] for r in summary_rows]
    st_mean = [r["st_mean_ms"] for r in summary_rows]
    mt_mean = [r["mt_mean_ms"] for r in summary_rows]
    mp_spawn_mean = [r["mp_spawn_mean_ms"] for r in summary_rows]
    mp_pool_mean = [r["mp_pool_mean_ms"] for r in summary_rows]

    # График 1: Время выполнения (Log-Log шкала)
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(sizes, st_mean, marker="o", linewidth=2, label="Single-Threaded (1 Worker)")
    plt.plot(sizes, mt_mean, marker="s", linestyle="--", linewidth=2, label=f"Multi-Threaded ({NUM_WORKERS} Threads, GIL)")
    plt.plot(sizes, mp_spawn_mean, marker="^", linewidth=2, label=f"Multiprocessing Spawn ({NUM_WORKERS} Procs)")
    plt.plot(sizes, mp_pool_mean, marker="d", linewidth=2, label=f"Multiprocessing Warm Pool ({NUM_WORKERS} Procs)")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Total Workload Size (N iterations, log scale)")
    plt.ylabel("Mean Execution Time (ms, log scale)")
    plt.title("Execution Time Across Concurrency Models vs. Workload Size")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("execution_time_comparison.png")
    plt.close()

    # График 2: Относительное ускорение (Speedup относительно Single-Threaded)
    mt_speedup = [st / mt for st, mt in zip(st_mean, mt_mean)]
    mp_spawn_speedup = [st / mp for st, mp in zip(st_mean, mp_spawn_mean)]
    mp_pool_speedup = [st / mp for st, mp in zip(st_mean, mp_pool_mean)]

    plt.figure(figsize=(8, 5), dpi=300)
    plt.axhline(1.0, color="black", linestyle=":", linewidth=1.2, label="Baseline (Single-Threaded = 1.0x)")
    plt.plot(sizes, mt_speedup, marker="s", linestyle="--", linewidth=2, label="Multi-Threaded Speedup")
    plt.plot(sizes, mp_spawn_speedup, marker="^", linewidth=2, label="Multiprocessing (Cold Spawn) Speedup")
    plt.plot(sizes, mp_pool_speedup, marker="d", linewidth=2, label="Multiprocessing (Warm Pool) Speedup")
    plt.xscale("log")
    plt.xlabel("Total Workload Size (N iterations, log scale)")
    plt.ylabel("Speedup Factor (T_single / T_parallel)")
    plt.title("Parallel Speedup and Break-Even Threshold")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("speedup_breakeven.png")
    plt.close()
    print("[OK] Графики сохранены: execution_time_comparison.png и speedup_breakeven.png")


def main():
    sys_info = get_system_info()
    print("=== SYSTEM & BENCHMARK CONFIGURATION ===")
    for k, v in sys_info.items():
        print(f"{k}: {v}")
    print("========================================\n")

    with open("system_info.txt", "w", encoding="utf-8") as f:
        for k, v in sys_info.items():
            f.write(f"{k}: {v}\n")

    raw_rows = []
    summary_rows = []

    with multiprocessing.Pool(processes=NUM_WORKERS) as warm_pool:
        # Прогрев пула
        warm_pool.map(cpu_bound_task, [100] * NUM_WORKERS)

        for n in WORKLOAD_SIZES:
            print(f"Running workload N = {n:,} ...")
            # Прогрев
            for _ in range(WARMUP_RUNS):
                run_single_threaded(n, NUM_WORKERS)
                run_multithreaded(n, NUM_WORKERS)
                run_multiprocessing_pool(n, NUM_WORKERS, warm_pool)

            st_times, mt_times, mp_spawn_times, mp_pool_times = [], [], [], []

            for run_idx in range(1, REPEATS + 1):
                t_st = run_single_threaded(n, NUM_WORKERS)
                t_mt = run_multithreaded(n, NUM_WORKERS)
                t_mp_pool = run_multiprocessing_pool(n, NUM_WORKERS, warm_pool)
                t_mp_spawn = run_multiprocessing_spawn(n, NUM_WORKERS)

                st_times.append(t_st)
                mt_times.append(t_mt)
                mp_pool_times.append(t_mp_pool)
                mp_spawn_times.append(t_mp_spawn)

                raw_rows.append({
                    "total_n": n,
                    "run": run_idx,
                    "single_thread_ms": round(t_st, 4),
                    "multi_thread_ms": round(t_mt, 4),
                    "mp_warm_pool_ms": round(t_mp_pool, 4),
                    "mp_cold_spawn_ms": round(t_mp_spawn, 4),
                })

            st_mean = statistics.mean(st_times)
            mt_mean = statistics.mean(mt_times)
            mp_pool_mean = statistics.mean(mp_pool_times)
            mp_spawn_mean = statistics.mean(mp_spawn_times)

            summary_rows.append({
                "total_n": n,
                "st_mean_ms": round(st_mean, 3),
                "st_sd_ms": round(statistics.stdev(st_times), 3),
                "mt_mean_ms": round(mt_mean, 3),
                "mt_sd_ms": round(statistics.stdev(mt_times), 3),
                "mp_pool_mean_ms": round(mp_pool_mean, 3),
                "mp_pool_sd_ms": round(statistics.stdev(mp_pool_times), 3),
                "mp_spawn_mean_ms": round(mp_spawn_mean, 3),
                "mp_spawn_sd_ms": round(statistics.stdev(mp_spawn_times), 3),
                "speedup_mt": round(st_mean / mt_mean, 3),
                "speedup_mp_pool": round(st_mean / mp_pool_mean, 3),
                "speedup_mp_spawn": round(st_mean / mp_spawn_mean, 3),
            })

    with open("raw_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=raw_rows[0].keys())
        writer.writeheader()
        writer.writerows(raw_rows)

    with open("summary_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== SUMMARY TABLE (COPY THIS OUTPUT TO CHAT) ===")
    header = f"{'N':>10} | {'ST (ms)':>10} | {'MT (ms)':>10} | {'MP Pool':>10} | {'MP Spawn':>10} | {'Spd MT':>7} | {'Spd Pool':>8} | {'Spd Spawn':>9}"
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['total_n']:>10,} | "
            f"{r['st_mean_ms']:>10.3f} | "
            f"{r['mt_mean_ms']:>10.3f} | "
            f"{r['mp_pool_mean_ms']:>10.3f} | "
            f"{r['mp_spawn_mean_ms']:>10.3f} | "
            f"{r['speedup_mt']:>6.2f}x | "
            f"{r['speedup_mp_pool']:>7.2f}x | "
            f"{r['speedup_mp_spawn']:>8.2f}x"
        )

    generate_plots(summary_rows)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()