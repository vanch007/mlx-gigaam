# mlx-gigaam

Pure Apple Silicon **MLX** port of [`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) (`238M`, MIT) and [`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) (`776M`, 21 languages + `auto`, MIT) with **zero PyTorch / Torchaudio runtime dependencies**.

## Pre-Converted Hugging Face MLX Repositories

| Hugging Face Repository | Params | Safetensors Size | Languages | M3 Max Clean Latency (`6.08s` Audio) | Active 8-bit MLX RAM |
|---|---:|---:|---|---|---:|
| [`vanch007/GigaAM-v4-MLX`](https://huggingface.co/vanch007/GigaAM-v4-MLX) | `238M` | `464M` (`+ 5.1M` VAD) | Russian + English | **`29.6 ms`** Q8 / **`30.5 ms`** `fp16` (**`~199×` RT**, **`18.5×` PyTorch MPS**) | **`256.3 MB`** |
| [`vanch007/GigaAM-Multilingual-v2-MLX`](https://huggingface.co/vanch007/GigaAM-Multilingual-v2-MLX) | `776M` | `1.5G` (`+ 5.1M` VAD) | 21 langs + `auto` | **`62.5 ms`** Q8 (`~97×` RT, **`4.5×` PyTorch MPS**) / **`68.9 ms`** `fp16` | **`828.4 MB`** |

## Features

- **Zero PyTorch Runtime**: Pure `mlx`, `numpy`, `scipy`, `soundfile`, `sentencepiece`, and `huggingface-hub` inference and CLI.
- **Bit-Accurate Log-Mel Frontend**: Pure MLX periodic Hann window + `mx.fft.rfft` + HTK triangular mel filterbank (`cos = 1.000000000` vs Torchaudio).
- **Full `ZapformerEncoder`**: Multi-stage `Conv2d` + causal `ConvNeXt` frontend, `SiLU` (`GigaAM-v4`) and `SwishL`/`SwishR` (`GigaAM-Multilingual-v2`), `OrthogonalLinear`, interleaved RoPE, and chunk-aware gated depthwise 1D convolution + context-weighted mean.
- **Dual `raw` & `e2e` RNN-T Heads**: Greedy decoding with 8-frame lookahead and unified-memory CPU-stream acceleration for tiny sequential steps (plus CTC head support).
- **Language Conditioning (`Multilingual-v2`)**: 21 languages + `auto` mode via `LanguageEmbedding`, per-layer `LanguageFiLM`, and `LanguageLateFusion`.
- **Stateful Streaming & Pure MLX VAD**: Exact `160ms`, `320ms`, and `640ms` future-context streaming via `create_stream()` / `transcribe_partial()` / `flush()`, plus pure MLX Conformer VAD (`vad.safetensors`) for `>30s` `transcribe_longform()`.
- **Precision & Quantization**: Supports `float32`, `float16`, `bfloat16`, and `8-bit` (`quantize_bits=8`) encoder quantization.

## M3 Max Benchmarks (`6.08s` Audio)

| Model | Backend / Precision | Full-Ctx Mean (ms) | RTF | `160ms` Stream Chunk (ms) | Speedup vs PyTorch MPS |
|---|---|---:|---:|---:|---:|
| `GigaAM-v4` (`238M`) | Pure MLX `8-bit Q8` | **`29.6`** | `0.0049` | `11.73` | **`19.0×`** (`563.6 ms` MPS) |
| `GigaAM-v4` (`238M`) | Pure MLX `float16` | **`30.5`** | `0.0050` | **`11.56`** | **`18.5×`** full / **`4.7×`** `160ms` (`34.6×` CPU) |
| `Multilingual-v2` (`776M`) | Pure MLX `8-bit Q8` | **`62.5`** | `0.0103` | **`18.21`** | **`4.5×`** full / **`4.0×`** `160ms` (`281.2 ms` MPS) |
| `Multilingual-v2` (`776M`) | Pure MLX `float16` | **`68.9`** | `0.0113` | `21.73` | **`4.1×`** full (`~88×` realtime) |

`100%` exact `raw` and `e2e` transcript match vs upstream PyTorch across EN, RU, DE, `auto`, all streaming windows, and `Conformer VAD` (`5.36e-7` max diff, `cos = 1.000000000`). See [`BENCHMARK.md`](BENCHMARK.md) for full parity, contention disclosures, and memory tables.

## Installation

```bash
git clone https://github.com/vanch007/mlx-gigaam.git
cd mlx-gigaam
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

Optional PyTorch parity & benchmark dev dependencies:

```bash
uv pip install --python .venv/bin/python -e ".[parity]"
```

## Quick Start (Python)

```python
from mlx_gigaam import GigaAMModel, load_audio

# GigaAM-v4 (Russian + English)
model = GigaAMModel.from_pretrained("vanch007/GigaAM-v4-MLX", dtype="float16", quantize_bits=8)
res = model.transcribe("tests/fixtures/en_test.wav")
print("raw:", res["raw"].text)
print("e2e:", res["e2e"].text)

# Stateful 160ms streaming
wav = load_audio("tests/fixtures/en_test.wav")
stream = model.create_stream(future_context_ms=160)
for i in range(0, len(wav), 2560):
    pkt = stream.transcribe_partial(wav[i : i + 2560])
    print(pkt["e2e"].text, end="", flush=True)
print(stream.flush()["e2e"].text)

# GigaAM-Multilingual-v2 (21 languages + auto)
mv2 = GigaAMModel.from_pretrained("vanch007/GigaAM-Multilingual-v2-MLX", dtype="float16", language="auto")
print(mv2.transcribe("tests/fixtures/de_test.wav", language="de")["e2e"].text)
```

## CLI

```bash
# GigaAM-v4 8-bit quantized with 160ms stateful streaming
mlx-gigaam tests/fixtures/en_test.wav \
  --model vanch007/GigaAM-v4-MLX \
  --dtype float16 \
  --quantize-bits 8 \
  --stream-ms 160 \
  --json

# GigaAM-Multilingual-v2 (auto or explicit language)
mlx-gigaam tests/fixtures/ru_test.wav \
  --model vanch007/GigaAM-Multilingual-v2-MLX \
  --language ru \
  --dtype float16 \
  --json
```

## Verification & License

- **Tests**: `HF_HUB_OFFLINE=1 .venv/bin/pytest -v` (`16 passed` — zero-PyTorch isolation, frontend/encoder/RNN-T/VAD parity, `fp16`/`bf16`/`8-bit` streaming, and CLI).
- **License**: MIT License ([LICENSE](LICENSE)), preserving upstream attribution to [`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) and [`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) (`Copyright (c) 2026 Giga`).
