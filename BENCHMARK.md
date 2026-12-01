# M3 Max Parity & Benchmark Report

- **Hardware**: Apple M3 Max (128 GiB Unified Memory), macOS Darwin arm64
- **Software**: `mlx==0.32.5`, `torch==2.15.0`, `torchaudio==2.11.1`, `transformers==4.57.1`
- **Audio Benchmark Clip**: `dots_seedtts_en_ref.wav` (`6.08s`, 16 kHz mono, 1 warmup + 3 timed runs in isolated subprocesses per backend/variant)
- **Additional Parity Clip**: `scenema_reference_obama.wav` (`16.00s`, 16 kHz mono) + `tests/fixtures/{ru_test.wav,de_test.wav}`

> **Contention Disclosure**:
> - Initial `GigaAM-v4` benchmarks ran with zero GPU contention.
> - Initial `GigaAM-Multilingual-v2` full suite (`benchmark_results.json`) overlapped with an external host MLX benchmark (`mlx-unlimited-svg`, started 15:26). Clean zero-contention re-checks were therefore run after that external job exited for `GigaAM-v4` MLX `float16`, `GigaAM-Multilingual-v2` `pytorch_mps`, and `GigaAM-Multilingual-v2` MLX `float16` / `q8`; both sets of observed numbers are disclosed below.

---

## 1. Numerical & Transcript Parity vs Upstream PyTorch (`fp32`)

| Model | Audio Clip | Frontend `max_abs` / `cos` | Encoder Full-Ctx `max_abs` / `cos` | Stream `160ms` `max_abs` / `cos` | Stream `320ms` `max_abs` / `cos` | Stream `640ms` `max_abs` / `cos` | `raw` & `e2e` Match (All Modes + `fp16`/`bf16`/`Q8`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GigaAM-v4` (238M) | `dots_seedtts_en_ref.wav` (6.08s) | `1.022e-3` / `1.000000000` | `1.431e-5` / `1.000000000` | `2.187e-5` / `1.000000000` | `1.884e-5` / `1.000000000` | `1.526e-5` / `1.000000000` | Exact (`100%`) |
| `GigaAM-v4` (238M) | `scenema_reference_obama.wav` (16.00s) | `5.299e-3` / `1.000000000` | `1.431e-5` / `1.000000000` | `4.989e-5` / `1.000000000` | `4.432e-5` / `1.000000000` | `5.621e-5` / `1.000000000` | Exact (`100%`) |
| `Multilingual-v2` (776M) | `dots_seedtts_en_ref.wav` (6.08s) | `1.022e-3` / `1.000000000` | `3.541e-5` / `1.000000000` | `4.625e-5` / `1.000000000` | `5.126e-5` / `1.000000000` | `5.996e-5` / `1.000000000` | Exact (`100%`) |
| `Multilingual-v2` (776M) | `scenema_reference_obama.wav` (16.00s) | `5.299e-3` / `1.000000000` | `2.118e-4` / `1.000000000` | `1.991e-4` / `1.000000000` | `2.090e-4` / `1.000000000` | `2.437e-4` / `1.000000000` | Exact (`100%`) |
| `Conformer VAD` (`vad.safetensors`) | `scenema_reference_obama.wav` (16.00s) | — | `5.364e-7` / `1.000000000` | — | — | — | Exact segments |

Analytical frontend (computed without checkpoint `fb`/`window` buffers) matched PyTorch `torchaudio.transforms.MelSpectrogram` with `max_abs = 1.333e-3` (`cos = 1.000000000`) on `dots_seedtts_en_ref.wav` and `max_abs = 7.732e-3` (`cos = 1.000000000`) on `scenema_reference_obama.wav`.

---

## 2. M3 Max Latency, RTF, Streaming & Memory Benchmarks (`6.08s` Audio)

### `ai-sage/GigaAM-v4` (`238M`)

| Backend / Precision | Full-Ctx Mean (ms) | Full-Ctx RTF | Stream `160ms` Chunk Mean (ms) | Stream `320ms` Chunk Mean (ms) | Stream `640ms` Chunk Mean (ms) | Peak RSS (MB) | MLX Peak / MPS Drv (MB) | Contention |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| PyTorch CPU (`fp32`) | 1056.2 | 0.1737 | 428.08 | 304.51 | 548.61 | 1815.6 | — | None |
| PyTorch MPS (`fp32`) | 563.6 | 0.0927 | 54.47 | 52.31 | 95.08 | 1722.0 | 1278.1 (MPS) | None |
| Pure MLX (`fp32`) | 33.2 | 0.0055 | 16.81 | 16.95 | 17.77 | 1077.3 | 1028.6 (MLX) | None |
| Pure MLX (`fp16`, clean) | **30.5** | **0.0050** | **11.56** | **11.52** | **12.97** | 1074.5 | 535.6 (MLX) | None |
| Pure MLX (`fp16`, initial) | 33.0 | 0.0054 | 14.97 | 36.67 | 27.52 | 1076.1 | 538.2 (MLX) | External startup overlap at 320/640ms |
| Pure MLX (`bf16`) | 34.2 | 0.0056 | 12.44 | 12.95 | 14.51 | 1076.0 | 537.8 (MLX) | None |
| Pure MLX (`8-bit Q8`) | **29.6** | **0.0049** | **11.73** | **11.95** | **13.31** | 1077.2 | 809.0 peak / **256.3 active** | None |

- **Speedup vs PyTorch MPS (`fp16` clean)**: **18.5x** faster full-context (`563.6 ms` -> `30.5 ms`, ~`199x` real-time), **4.7x / 4.5x / 7.3x** faster per streaming chunk (`160ms` / `320ms` / `640ms`).
- **Speedup vs PyTorch CPU (`fp16` clean)**: **34.6x** faster full-context (`1056.2 ms` -> `30.5 ms`).

### `ai-sage/GigaAM-Multilingual-v2` (`776M`, `language="en"`)

| Backend / Precision | Full-Ctx Mean (ms) | Full-Ctx RTF | Stream `160ms` Chunk Mean (ms) | Stream `320ms` Chunk Mean (ms) | Stream `640ms` Chunk Mean (ms) | Peak RSS (MB) | MLX Peak / MPS Drv (MB) | Contention |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| PyTorch CPU (`fp32`) | 1602.9 | 0.2636 | 3205.47 | 1694.36 | 1914.65 | 4907.8 | — | Shared host w/ external job |
| PyTorch MPS (`fp32`, clean) | 281.2 | 0.0463 | 72.98 | 187.38 | 205.02 | 4777.2 | 3149.1 (MPS) | None |
| PyTorch MPS (`fp32`, initial) | 314.1 | 0.0517 | 103.69 | 86.52 | 88.94 | 4776.4 | 3149.1 (MPS) | External GPU job |
| Pure MLX (`fp32`) | 74.9 | 0.0123 | 35.57 | 36.00 | 36.80 | 3161.9 | 3207.0 (MLX) | External GPU job |
| Pure MLX (`fp16`, clean) | **68.9** | **0.0113** | **21.73** | **22.84** | **25.08** | 3161.8 | 1648.1 (MLX) | None |
| Pure MLX (`bf16`) | 77.6 | 0.0128 | 23.06 | 24.65 | 25.70 | 3162.9 | 1648.1 (MLX) | External GPU job |
| Pure MLX (`8-bit Q8`, clean) | **62.5** | **0.0103** | **18.21** | **22.79** | **22.95** | 3161.6 | 2408.1 peak / **828.4 active** | None |

- **Speedup vs PyTorch MPS (`fp16` clean)**: **4.1x** faster full-context (`281.2 ms` -> `68.9 ms`, ~`88x` real-time), **3.4x / 8.2x / 8.2x** faster per streaming chunk (`160ms` / `320ms` / `640ms`).
- **Speedup vs PyTorch MPS (`8-bit Q8` clean)**: **4.5x** faster full-context (`281.2 ms` -> `62.5 ms`, ~`97x` real-time).

> Note on `8-bit Q8` memory: `model.quantize()` converts loaded `fp16` encoder linear layers into packed 8-bit weights + scales/biases transiently in memory before GC, so process-lifetime `mlx_peak_mb` reflects the transient pre-quantization footprint while post-quantization active MLX memory drops to **256.3 MB** (`GigaAM-v4`) and **828.4 MB** (`GigaAM-Multilingual-v2`).
