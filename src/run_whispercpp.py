"""Benchmark whisper.cpp quantization variants using interleaved runs."""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from measure import benchmark_interleaved, system_snapshot

WHISPER_CPP = os.path.expanduser("~/whisper.cpp")
BINARY = f"{WHISPER_CPP}/build/bin/whisper-cli"
AUDIO = "data/jfk.wav"
THREADS = 4

VARIANTS = {
    "fp16": f"{WHISPER_CPP}/models/ggml-tiny.bin",
    "q8_0": f"{WHISPER_CPP}/models/ggml-tiny-q8_0.bin",
    "q5_0": f"{WHISPER_CPP}/models/ggml-tiny-q5_0.bin",
}


def make_runner(model_path):
    def run():
        subprocess.run(
            [BINARY, "-m", model_path, "-f", AUDIO, "-t", str(THREADS), "-nt"],
            capture_output=True,
            check=True,
        )

    return run


def transcribe_once(model_path):
    out = subprocess.run(
        [BINARY, "-m", model_path, "-f", AUDIO, "-t", str(THREADS), "-nt"],
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


snapshot = system_snapshot()
print(f"CPU utilization: {snapshot['cpu_percent_before']:.1f}%")
print(f"Available RAM: {snapshot['mem_available_mb']:.0f} MB")
if snapshot["cpu_percent_before"] > 20:
    print("WARNING: High background CPU load; results may be noisy.")

texts = {p: transcribe_once(path) for p, path in VARIANTS.items()}

print("\nRunning benchmark (3 warmup + 10 interleaved rounds)...")
runners = {p: make_runner(path) for p, path in VARIANTS.items()}
all_stats = benchmark_interleaved(runners, warmup=3, runs=10)

results = []
for precision, path in VARIANTS.items():
    s = all_stats[precision]
    results.append({
        "runtime": "whisper.cpp",
        "precision": precision,
        "model_size_mb": round(os.path.getsize(path) / 1024 / 1024, 1),
        "threads": THREADS,
        "latency_ms": {k: round(s[k] * 1000, 1) for k in ["mean", "median", "std", "min", "max"]},
        "text": texts[precision],
    })

os.makedirs("results", exist_ok=True)
with open("results/whispercpp_all.json", "w") as f:
    json.dump({"system": snapshot, "results": results}, f, indent=2)

print("\n=== SUMMARY ===")
print(f"{'format':7s} {'size':>8s} {'median':>9s} {'±std':>8s} {'speedup':>8s}")
base = results[0]["latency_ms"]["median"]
for r in results:
    lm = r["latency_ms"]
    print(
        f"{r['precision']:7s} {r['model_size_mb']:6.0f}MB {lm['median']:7.0f}ms "
        f"{lm['std']:6.0f}ms {base/lm['median']:6.2f}x"
    )

same = len(set(texts.values())) == 1
print(f"\nTranscripts across variants: {'identical' if same else 'DIFFERENT'}.")
print("Saved results/whispercpp_all.json")