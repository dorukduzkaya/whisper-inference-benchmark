"""PyTorch (openai-whisper) ile referans ölçümü."""

import sys
import os
import json
import whisper

sys.path.insert(0, os.path.dirname(__file__))
from measure import benchmark, peak_memory_mb

AUDIO = "data/jfk.wav"
MODEL = "tiny"

print(f"Model yükleniyor: {MODEL}")
mem_before = peak_memory_mb()
model = whisper.load_model(MODEL)
mem_after = peak_memory_mb()
print(f"Model bellek maliyeti: {mem_after - mem_before:.1f} MB")

# İlk çalıştırma: çıktının doğruluğunu görelim
text = model.transcribe(AUDIO)["text"].strip()
print(f"Çıktı: {text}")

print("\nÖlçüm başlıyor (2 warmup + 10 run)...")
stats = benchmark(lambda: model.transcribe(AUDIO), warmup=2, runs=10)

print(f"\nOrtalama : {stats['mean']*1000:.0f} ms")
print(f"Medyan   : {stats['median']*1000:.0f} ms")
print(f"Std sapma: {stats['std']*1000:.0f} ms")
print(f"Min / Max: {stats['min']*1000:.0f} / {stats['max']*1000:.0f} ms")
print(f"Toplam bellek: {peak_memory_mb():.1f} MB")

result = {
    "runtime": "pytorch",
    "model": MODEL,
    "precision": "fp32",
    "latency_ms": {k: stats[k]*1000 for k in ["mean", "median", "std", "min", "max"]},
    "memory_mb": peak_memory_mb(),
    "text": text,
}

os.makedirs("results", exist_ok=True)
with open("results/pytorch_fp32.json", "w") as f:
    json.dump(result, f, indent=2)
print("\nresults/pytorch_fp32.json kaydedildi.")
