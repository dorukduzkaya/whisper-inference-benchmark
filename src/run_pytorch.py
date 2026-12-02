"""Baseline CPU benchmark using PyTorch (openai-whisper)."""

import json
import os
import sys
import whisper

sys.path.insert(0, os.path.dirname(__file__))
from measure import benchmark, peak_memory_mb

AUDIO = "data/jfk.wav"
MODEL = "tiny"

print(f"Loading model: {MODEL}")
mem_before = peak_memory_mb()
model = whisper.load_model(MODEL)
mem_after = peak_memory_mb()
print(f"Model memory footprint: {mem_after - mem_before:.1f} MB")

# Verify transcript output before timing
text = model.transcribe(AUDIO)["text"].strip()
print(f"Transcript: {text}")

print("\nRunning benchmark (2 warmup + 10 runs)...")
stats = benchmark(lambda: model.transcribe(AUDIO), warmup=2, runs=10)

print(f"\nMean   : {stats['mean']*1000:.0f} ms")
print(f"Median : {stats['median']*1000:.0f} ms")
print(f"Std dev: {stats['std']*1000:.0f} ms")
print(f"Min/Max: {stats['min']*1000:.0f} / {stats['max']*1000:.0f} ms")
print(f"Total RSS memory: {peak_memory_mb():.1f} MB")

result = {
    "runtime": "pytorch",
    "model": MODEL,
    "precision": "fp32",
    "latency_ms": {k: stats[k] * 1000 for k in ["mean", "median", "std", "min", "max"]},
    "memory_mb": peak_memory_mb(),
    "text": text,
}

os.makedirs("results", exist_ok=True)
with open("results/pytorch_fp32.json", "w") as f:
    json.dump(result, f, indent=2)
print("\nSaved results/pytorch_fp32.json")