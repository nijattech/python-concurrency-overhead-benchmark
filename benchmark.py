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
REPEATS = 30
WARMUP_RUNS = 3


def noop_task(x: int) -> int:
    """Пустая задача для изоляции накладных расходов создания процессов и IPC."""
    return x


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
    return (time.perf_counter() - t0) * 1000.0


def run_multithreaded(total_n: int, workers: int, executor) -> float:
    """Используем единый интерфейс executor.map на заранее прогретом пуле потоков."""
    chunk = total_n // workers
    t0 = time.perf_counter()
    results = list(executor.map(cpu_bound_task, [chunk] * workers))
    _ = sum(results)
    return (time.perf_counter() - t0) * 1000.0


def run_mp_warm_pool(total_n: int, workers: int, executor) -> float:
    """Тот же ProcessPoolExecutor.map на заранее созданном и прогретом пуле процессов."""
    chunk = total_n // workers
    t0 = time.perf_counter()
    results = list(executor.map(cpu_bound_task, [chunk] * workers))
    _ = sum(results)
    return (time.perf_counter() - t0) * 1000.0


def run_mp_cold_spawn(total_n: int, workers: int) -> float:
    """Тот же ProcessPoolExecutor.map, но с созданием и завершением пула внутри замера."""
    chunk = total_n // workers
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(cpu_bound_task, [chunk] * workers))
    _ = sum(results)
    return (time.perf_counter() - t0) * 1000.0


def measure_empty_pool_lifecycle(workers: int, repeats: int) -> list:
    """Изолированный замер чистого жизненного цикла пула (spawn + IPC + teardown) без вычислений."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            _ = list(executor.map(noop_task, [1] * workers))
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def welch_t_test_p_value(sample1: list, sample2: list) -> float:
    """Двусторонний t-тест Уэлча для проверки статистической значимости разницы средних."""
    n1, n2 = len(sample1), len(sample2)
    m1, m2 = statistics.mean(sample1), statistics.mean(sample2)
    v1, v2 = statistics.variance(sample1), statistics.variance(sample2)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return 1.0
    t_stat = abs(m1 - m2) / se
    # Аппроксимация p-value через нормальное распределение (для n=30, df ~ 40-58)
    p_val = math.erfc(t_stat / math.sqrt(2.0))
    return p_val


def ci95(sample: list) -> float:
    """Полуширина 95% доверительного интервала (1.96 * SE)."""
    return 1.96 * (statistics.stdev(sample) / math.sqrt(len(sample)))


def get_system_info() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "start_method": multiprocessing.get_start_method(),
        "workers_used": NUM_WORKERS,
        "repeats_per_point": REPEATS,
    }


def generate_plots(summary_rows: list, empty_pool_mean: float):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[INFO] matplotlib не установлен.")
        return

    sizes = [r["total_n"] for r in summary_rows]
    st_mean = [r["st_mean_ms"] for r in summary_rows]
    st_ci = [r["st_ci95_ms"] for r in summary_rows]
    mt_mean = [r["mt_mean_ms"] for r in summary_rows]
    mt_ci = [r["mt_ci95_ms"] for r in summary_rows]
    mp_spawn_mean = [r["mp_spawn_mean_ms"] for r in summary_rows]
    mp_spawn_ci = [r["mp_spawn_ci95_ms"] for r in summary_rows]
    mp_pool_mean = [r["mp_pool_mean_ms"] for r in summary_rows]
    mp_pool_ci = [r["mp_pool_ci95_ms"] for r in summary_rows]

    # График 1: Время выполнения с 95% доверительными интервалами и базовой линией пустого пула
    plt.figure(figsize=(8.5, 5.2), dpi=300)
    plt.errorbar(sizes, st_mean, yerr=st_ci, marker="o", capsize=3, linewidth=2, label="Single-Threaded (1 Worker)")
    plt.errorbar(sizes, mt_mean, yerr=mt_ci, marker="s", linestyle="--", capsize=3, linewidth=2, label=f"Multi-Threaded ({NUM_WORKERS} Threads, GIL)")
    plt.errorbar(sizes, mp_spawn_mean, yerr=mp_spawn_ci, marker="^", capsize=3, linewidth=2, label=f"ProcessPoolExecutor Cold Spawn ({NUM_WORKERS} Procs)")
    plt.errorbar(sizes, mp_pool_mean, yerr=mp_pool_ci, marker="d", capsize=3, linewidth=2, label=f"ProcessPoolExecutor Warm Pool ({NUM_WORKERS} Procs)")
    plt.axhline(empty_pool_mean, color="gray", linestyle="-.", linewidth=1.2, label=f"Empty Pool Lifecycle Overhead (~{empty_pool_mean:.1f} ms)")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Total Workload Size (N iterations, log scale)")
    plt.ylabel("Mean Execution Time (ms, log scale, ±95% CI)")
    plt.title("Execution Time Across Unified Executor Models vs. Workload Size")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("execution_time_comparison.png")
    plt.close()

    # График 2: Относительное ускорение (Speedup)
    mt_speedup = [st / mt for st, mt in zip(st_mean, mt_mean)]
    mp_spawn_speedup = [st / mp for st, mp in zip(st_mean, mp_spawn_mean)]
    mp_pool_speedup = [st / mp for st, mp in zip(st_mean, mp_pool_mean)]

    plt.figure(figsize=(8.5, 5.2), dpi=300)
    plt.axhline(1.0, color="black", linestyle=":", linewidth=1.3, label="Baseline (Single-Threaded = 1.0x)")
    plt.plot(sizes, mt_speedup, marker="s", linestyle="--", linewidth=2, label="Multi-Threaded Speedup")
    plt.plot(sizes, mp_spawn_speedup, marker="^", linewidth=2, label="ProcessPoolExecutor (Cold Spawn) Speedup")
    plt.plot(sizes, mp_pool_speedup, marker="d", linewidth=2, label="ProcessPoolExecutor (Warm Pool) Speedup")
    plt.xscale("log")
    plt.xlabel("Total Workload Size (N iterations, log scale)")
    plt.ylabel("Speedup Factor (T_single / T_parallel)")
    plt.title("Parallel Speedup and Statistically Verified Break-Even Threshold")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("speedup_breakeven.png")
    plt.close()
    print("[OK] Обновлённые графики сохранены.")


def main():
    sys_info = get_system_info()
    print("=== SYSTEM & BENCHMARK CONFIGURATION ===")
    for k, v in sys_info.items():
        print(f"{k}: {v}")
    print("========================================\n")

    print("Measuring isolated empty ProcessPoolExecutor lifecycle overhead...")
    empty_times = measure_empty_pool_lifecycle(NUM_WORKERS, REPEATS)
    empty_mean = statistics.mean(empty_times)
    empty_sd = statistics.stdev(empty_times)
    empty_ci = ci95(empty_times)
    print(f"Empty Pool Lifecycle (spawn + noop IPC + teardown): {empty_mean:.3f} ms (SD={empty_sd:.3f}, 95% CI=±{empty_ci:.3f})\n")

    with open("system_info.txt", "w", encoding="utf-8") as f:
        for k, v in sys_info.items():
            f.write(f"{k}: {v}\n")
        f.write(f"empty_pool_mean_ms: {empty_mean:.3f}\n")
        f.write(f"empty_pool_sd_ms: {empty_sd:.3f}\n")
        f.write(f"empty_pool_ci95_ms: {empty_ci:.3f}\n")

    raw_rows = []
    summary_rows = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as warm_threads, \
         concurrent.futures.ProcessPoolExecutor(max_workers=NUM_WORKERS) as warm_procs:

        # Прогрев обоих пулов
        list(warm_threads.map(noop_task, [1] * NUM_WORKERS))
        list(warm_procs.map(noop_task, [1] * NUM_WORKERS))

        for n in WORKLOAD_SIZES:
            print(f"Running workload N = {n:,} (30 repeats)...")
            for _ in range(WARMUP_RUNS):
                run_single_threaded(n, NUM_WORKERS)
                run_multithreaded(n, NUM_WORKERS, warm_threads)
                run_mp_warm_pool(n, NUM_WORKERS, warm_procs)

            st_times, mt_times, mp_pool_times, mp_spawn_times = [], [], [], []

            for run_idx in range(1, REPEATS + 1):
                t_st = run_single_threaded(n, NUM_WORKERS)
                t_mt = run_multithreaded(n, NUM_WORKERS, warm_threads)
                t_mp_pool = run_mp_warm_pool(n, NUM_WORKERS, warm_procs)
                t_mp_spawn = run_mp_cold_spawn(n, NUM_WORKERS)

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

            p_pool_vs_st = welch_t_test_p_value(st_times, mp_pool_times)
            p_spawn_vs_st = welch_t_test_p_value(st_times, mp_spawn_times)

            summary_rows.append({
                "total_n": n,
                "st_mean_ms": round(st_mean, 3),
                "st_sd_ms": round(statistics.stdev(st_times), 3),
                "st_ci95_ms": round(ci95(st_times), 3),
                "mt_mean_ms": round(mt_mean, 3),
                "mt_sd_ms": round(statistics.stdev(mt_times), 3),
                "mt_ci95_ms": round(ci95(mt_times), 3),
                "mp_pool_mean_ms": round(mp_pool_mean, 3),
                "mp_pool_sd_ms": round(statistics.stdev(mp_pool_times), 3),
                "mp_pool_ci95_ms": round(ci95(mp_pool_times), 3),
                "mp_spawn_mean_ms": round(mp_spawn_mean, 3),
                "mp_spawn_sd_ms": round(statistics.stdev(mp_spawn_times), 3),
                "mp_spawn_ci95_ms": round(ci95(mp_spawn_times), 3),
                "speedup_mt": round(st_mean / mt_mean, 3),
                "speedup_mp_pool": round(st_mean / mp_pool_mean, 3),
                "speedup_mp_spawn": round(st_mean / mp_spawn_mean, 3),
                "p_val_pool_vs_st": f"{p_pool_vs_st:.2e}",
                "p_val_spawn_vs_st": f"{p_spawn_vs_st:.2e}",
            })

    with open("raw_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=raw_rows[0].keys())
        writer.writeheader()
        writer.writerows(raw_rows)

    with open("summary_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== UPDATED SUMMARY TABLE ===")
    for r in summary_rows:
        print(
            f"N={r['total_n']:>9,} | ST={r['st_mean_ms']:>7.3f}±{r['st_ci95_ms']:<5.3f} | "
            f"MT={r['mt_mean_ms']:>7.3f}±{r['mt_ci95_ms']:<5.3f} | "
            f"Pool={r['mp_pool_mean_ms']:>7.3f}±{r['mp_pool_ci95_ms']:<5.3f} (p={r['p_val_pool_vs_st']}) | "
            f"Spawn={r['mp_spawn_mean_ms']:>7.3f}±{r['mp_spawn_ci95_ms']:<6.3f} (p={r['p_val_spawn_vs_st']})"
        )

    generate_plots(summary_rows, empty_mean)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()