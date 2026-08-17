"""Ölçüm sonuçlarından grafik üret."""

import json
import matplotlib
matplotlib.use("Agg")  # ekransız ortamda çalışsın
import matplotlib.pyplot as plt

with open("results/whispercpp_all.json") as f:
    data = json.load(f)

results = data["results"]
labels = [r["precision"] for r in results]
sizes = [r["model_size_mb"] for r in results]
medians = [r["latency_ms"]["median"] for r in results]
stds = [r["latency_ms"]["std"] for r in results]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Sol: latency (hata çubuklarıyla)
bars = ax1.bar(labels, medians, yerr=stds, capsize=5,
               color=["#4C72B0", "#55A868", "#C44E52"])
ax1.set_ylabel("Median latency (ms)")
ax1.set_title("Latency by quantization format\n(error bars = std dev, 10 interleaved runs)")
ax1.set_ylim(0, max(medians) * 1.25)
for bar, val in zip(bars, medians):
    ax1.text(bar.get_x() + bar.get_width()/2, val + max(stds) + 20,
             f"{val:.0f} ms", ha="center", fontsize=10)

# Sağ: boyut vs latency
ax2.scatter(sizes, medians, s=120, color=["#4C72B0", "#55A868", "#C44E52"], zorder=3)
for label, x, y in zip(labels, sizes, medians):
    ax2.annotate(label, (x, y), textcoords="offset points",
                 xytext=(8, 6), fontsize=10)
ax2.set_xlabel("Model size (MB)")
ax2.set_ylabel("Median latency (ms)")
ax2.set_title("Size vs latency\n(smaller is not always faster)")
ax2.grid(alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig("results/quantization_comparison.png", dpi=150)
print("results/quantization_comparison.png kaydedildi.")
