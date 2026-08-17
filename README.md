# Whisper Inference Benchmark

A methodologically careful comparison of Whisper-tiny inference across runtimes
and quantization levels on consumer CPU hardware.

The point of this project is not that quantization makes models faster — that is
well known. The point is **how easy it is to measure it wrong**, and what the
numbers look like once the common measurement mistakes are removed.

## Results

Whisper-tiny, `jfk.wav` (11 s), 4 threads, CPU only.

| Format | Model size | Median latency | ±std | Speedup | Output correct |
|--------|-----------:|---------------:|-----:|--------:|:--------------:|
| fp16   | 74 MB      | 891 ms         | 42 ms | 1.00×  | ✓ |
| q8_0   | 42 MB      | 741 ms         | 39 ms | 1.20×  | ✓ |
| q5_0   | 28 MB      | 817 ms         | 37 ms | 1.09×  | ✓ |

Runtime comparison (fp32/fp16, 4 threads):

| Runtime      | Latency  | Process memory |
|--------------|---------:|---------------:|
| PyTorch      | 1076 ms  | 809 MB |
| whisper.cpp  | 896 ms   | ~220 MB |

![Quantization comparison](results/quantization_comparison.png)

## Findings

**1. Smaller is not always faster.**
q5_0 is 33 % smaller than q8_0 but 10 % slower. 5-bit values do not align to
byte boundaries, so every weight must be unpacked with shifts and masks before
use. The unpacking cost eats the memory-bandwidth savings. q8_0 sits exactly on
a byte boundary and pays no such penalty.

**2. Measurement order changes the result by 14 %.**
Measuring each variant in a separate block (all fp16 runs, then all q8_0 runs)
gave a 1.37× speedup for q8_0. Interleaving the runs — one of each variant per
round — gave 1.20×. The first variant measured is systematically penalised by
cold caches, which inflates the reported speedup of everything after it.

**3. Warm-up is not optional.**
A single cold PyTorch run measured 1560 ms. The same work after two warm-up runs
measured 1076 ms. Reporting the cold number would have overstated PyTorch's
latency by roughly 45 %.

**4. The runtime gap is in memory, not speed.**
whisper.cpp is only ~17 % faster than PyTorch, but uses 3.7× less memory. Most
of PyTorch's footprint is the framework itself, not the 77 MB model. For a
server this is irrelevant; for an embedded target it decides whether the model
fits at all.

## Methodology

- 3 warm-up iterations before any timing
- 10 timed rounds, **interleaved** across variants to remove ordering bias
- Median reported alongside mean; standard deviation always reported
- CPU utilisation and free memory captured before each run; runs on a loaded
  system are flagged
- Output text compared across all variants to detect accuracy regressions
- All variants measured in a single session under identical conditions

Run-to-run variation is roughly ±5 %. Differences smaller than that are not
treated as meaningful.

## Test environment

| | |
|---|---|
| CPU | AMD Ryzen 7 4800H (8 cores / 16 threads, Zen 2) |
| SIMD | AVX2, F16C, FMA — **no AVX-512 / VNNI** |
| Memory | 4.8 GB allocated to WSL2 |
| OS | Ubuntu 24.04 on WSL2, Windows host |
| whisper.cpp | built with `-march=native` |

The absence of AVX-512/VNNI matters: INT8 speedups are expected to be larger on
CPUs with VNNI support. These numbers are a lower bound for q8_0.

Model files are cached by the OS after repeated runs, so these figures represent
**warm-start** latency. True cold start (model read from disk) is slower.

## Usage

```bash
python3 -m venv venv && source venv/bin/activate
pip install openai-whisper psutil

# PyTorch baseline
python3 src/run_pytorch.py

# whisper.cpp across quantization levels
python3 src/run_whispercpp.py
```

Requires whisper.cpp built at `~/whisper.cpp` with the tiny model and its
quantized variants:

```bash
./build/bin/whisper-quantize models/ggml-tiny.bin models/ggml-tiny-q8_0.bin q8_0
./build/bin/whisper-quantize models/ggml-tiny.bin models/ggml-tiny-q5_0.bin q5_0
```

## Limitations

- Single 11-second audio sample; accuracy is verified by exact string match
  rather than WER over a corpus
- CPU only; no GPU or NPU backends measured
- ONNX Runtime not yet included

## Next steps

- WER over a LibriSpeech subset instead of a single sample
- ONNX Runtime as a third runtime
- Thread scaling curves (preliminary: 2→8 threads gives only 1.69× speedup,
  suggesting a memory-bandwidth bound rather than a compute bound)
