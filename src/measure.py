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


def benchmark_interleaved(fns, warmup=3, runs=10):
    """
    Birden fazla işi tur tur ölçer (sıra etkisini azaltmak için).

    fns: {"isim": fonksiyon, ...}
    Döner: {"isim": stats_dict, ...}
    """
    # Her iş için warm-up
    for _ in range(warmup):
        for fn in fns.values():
            fn()

    timings = {name: [] for name in fns}

    # Tur tur ölç: her turda her iş bir kez
    for _ in range(runs):
        for name, fn in fns.items():
            start = time.perf_counter()
            fn()
            timings[name].append(time.perf_counter() - start)

    out = {}
    for name, ts in timings.items():
        out[name] = {
            "mean": statistics.mean(ts),
            "median": statistics.median(ts),
            "std": statistics.stdev(ts) if len(ts) > 1 else 0.0,
            "min": min(ts),
            "max": max(ts),
            "runs": runs,
            "raw": ts,
        }
    return out
