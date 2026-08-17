"""Ortak ölçüm yardımcıları: latency, bellek, istatistik."""

import time
import statistics
import os
import psutil


def peak_memory_mb():
    """Sürecin o ana kadarki en yüksek bellek kullanımı (MB)."""
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def benchmark(fn, warmup=2, runs=10):
    """
    fn'i warmup kez ısıtır, sonra runs kez ölçer.

    Döner: dict(mean, median, std, min, max, runs)
    Süreler saniye cinsinden.
    """
    for _ in range(warmup):
        fn()

    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - start)

    return {
        "mean": statistics.mean(timings),
        "median": statistics.median(timings),
        "std": statistics.stdev(timings) if len(timings) > 1 else 0.0,
        "min": min(timings),
        "max": max(timings),
        "runs": runs,
        "raw": timings,
    }


def system_snapshot():
    """Ölçüm anındaki sistem durumunu kaydet."""
    import platform
    return {
        "cpu_percent_before": psutil.cpu_percent(interval=1),
        "mem_available_mb": psutil.virtual_memory().available / 1024 / 1024,
        "load_avg": os.getloadavg(),
        "platform": platform.platform(),
    }
