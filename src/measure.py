"""Shared timing, memory, and system snapshot helpers."""

import os
import statistics
import time
import psutil


def peak_memory_mb():
    """Current process RSS memory in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def benchmark(fn, warmup=2, runs=10):
    """Run warmup iterations, then return latency summary stats (in seconds) over `runs` executions."""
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
    """Capture baseline CPU load, free memory, and OS info before running benchmarks."""
    import platform

    return {
        "cpu_percent_before": psutil.cpu_percent(interval=1),
        "mem_available_mb": psutil.virtual_memory().available / 1024 / 1024,
        "load_avg": os.getloadavg(),
        "platform": platform.platform(),
    }


def benchmark_interleaved(fns, warmup=3, runs=10):
    """Interleave multiple callables across rounds to minimize cache and thermal ordering bias."""
    # Warm-up pass
    for _ in range(warmup):
        for fn in fns.values():
            fn()

    timings = {name: [] for name in fns}

    # Round-robin measurement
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