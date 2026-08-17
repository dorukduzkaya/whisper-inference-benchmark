"""whisper.cpp ölçümü (subprocess üzerinden)."""

import sys, os, json, subprocess, re
sys.path.insert(0, os.path.dirname(__file__))
from measure import benchmark

WHISPER_CPP = os.path.expanduser("~/whisper.cpp")
BINARY = f"{WHISPER_CPP}/build/bin/whisper-cli"
MODEL = f"{WHISPER_CPP}/models/ggml-tiny.bin"
AUDIO = "data/jfk.wav"
THREADS = 4

def run():
    subprocess.run(
        [BINARY, "-m", MODEL, "-f", AUDIO, "-t", str(THREADS), "-nt"],
        capture_output=True, check=True,
    )

# Doğruluk kontrolü
out = subprocess.run(
    [BINARY, "-m", MODEL, "-f", AUDIO, "-t", str(THREADS), "-nt"],
    capture_output=True, text=True,
).stdout.strip()
print(f"Çıktı: {out}")

print(f"\nÖlçüm başlıyor ({THREADS} threads, 2 warmup + 10 run)...")
stats = benchmark(run, warmup=2, runs=10)

print(f"\nOrtalama : {stats['mean']*1000:.0f} ms")
print(f"Medyan   : {stats['median']*1000:.0f} ms")
print(f"Std sapma: {stats['std']*1000:.0f} ms")
print(f"Min / Max: {stats['min']*1000:.0f} / {stats['max']*1000:.0f} ms")

result = {
    "runtime": "whisper.cpp",
    "model": "tiny",
    "precision": "fp16",
    "threads": THREADS,
    "latency_ms": {k: stats[k]*1000 for k in ["mean","median","std","min","max"]},
    "text": out,
}
with open("results/whispercpp_fp16.json", "w") as f:
    json.dump(result, f, indent=2)
print("\nresults/whispercpp_fp16.json kaydedildi.")
