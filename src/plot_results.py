"""Generate latency and model-size comparison plots from benchmark JSON."""

import json
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt

with open("results/whispercpp_all.json") as f:
    data = json.load(f)

results = data["results"]
labels = [r["precision"] for r in results]
sizes = [r["model_size_mb"] for r in results]
medians = [r["latency_ms"]["median"] for r in results]
stds = [r["latency_ms"]["std"] for r in results]

colors = ["steelblue", "seagreen", "indianred"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Left: median latency with std dev error bars
bars = ax1.bar(labels, medians, yerr=stds, capsize=5, color=colors)
ax1.set_ylabel("Median latency (ms)")
ax1.set_title("Latency by quantization format\n(error bars = std dev, 10 interleaved runs)")
ax1.set_ylim(0, max(medians) * 1.25)
for bar, val in zip(bars, medians):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + max(stds) + 20,
             f"{val:.0f} ms", ha="center", fontsize=10)

# Right: model size vs. median latency
ax2.scatter(sizes, medians, s=120, color=colors, zorder=3)
for label, x, y in zip(labels, sizes, medians):
    ax2.annotate(label, (x, y), textcoords="offset points",
                 xytext=(8, 6), fontsize=10)
ax2.set_xlabel("Model size (MB)")
ax2.set_ylabel("Median latency (ms)")
ax2.set_title("Size vs latency\n(smaller is not always faster)")
ax2.grid(alpha=0.3, zorder=0)

plt.tight_layout()
plt.savefig("results/quantization_comparison.png", dpi=150)
print("Saved results/quantization_comparison.png")