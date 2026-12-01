"""Same-Mac M3 Max isolated-subprocess benchmark: PyTorch (CPU & MPS) vs Pure MLX."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _peak_rss_mb() -> float:
    # On macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _run_mlx_worker(
    repo_id: str,
    audio_path: str,
    dtype: str,
    quantize_bits: int | None,
    language: str | None,
    runs: int,
    warmup: int,
) -> Dict[str, Any]:
    import mlx.core as mx
    from mlx_gigaam import GigaAMModel, load_audio

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model = GigaAMModel.from_pretrained(
        repo_id,
        revision="rnnt",
        dtype=dtype,
        quantize_bits=quantize_bits,
        language=language,
        local_files_only=True,
    )
    load_s = time.perf_counter() - t0

    wav = load_audio(audio_path)
    dur_s = len(wav) / 16000.0

    # Full-context warmup + timed runs
    for _ in range(warmup):
        model.transcribe(wav, language=language)
    mx.reset_peak_memory()

    fc_times: List[float] = []
    last_text = {}
    for _ in range(runs):
        t_start = time.perf_counter()
        res = model.transcribe(wav, language=language)
        fc_times.append(time.perf_counter() - t_start)
        last_text = {k: v.text for k, v in res.items()}

    fc_mean_s = float(np.mean(fc_times))
    fc_min_s = float(np.min(fc_times))
    fc_rtf = fc_mean_s / dur_s

    # Streaming chunk latency (packet size matched to future_context_ms: 160/320/640ms)
    stream_stats: Dict[str, Dict[str, float]] = {}
    for ctx_ms in (160, 320, 640):
        pkt_samples = int(16000 * ctx_ms / 1000)
        packets = [wav[i : i + pkt_samples] for i in range(0, len(wav), pkt_samples)]

        # Warmup stream
        for _ in range(1):
            st = model.create_stream(future_context_ms=ctx_ms, language=language)
            for p in packets:
                st.transcribe_partial(p)
            st.flush()

        chunk_ms_list: List[float] = []
        total_stream_times: List[float] = []
        for _ in range(runs):
            st = model.create_stream(future_context_ms=ctx_ms, language=language)
            t_all = time.perf_counter()
            for p in packets:
                t_c = time.perf_counter()
                st.transcribe_partial(p)
                chunk_ms_list.append((time.perf_counter() - t_c) * 1000.0)
            t_f = time.perf_counter()
            st.flush()
            chunk_ms_list.append((time.perf_counter() - t_f) * 1000.0)
            total_stream_times.append(time.perf_counter() - t_all)

        stream_stats[str(ctx_ms)] = {
            "mean_chunk_ms": float(np.mean(chunk_ms_list)),
            "p50_chunk_ms": float(np.percentile(chunk_ms_list, 50)),
            "p95_chunk_ms": float(np.percentile(chunk_ms_list, 95)),
            "stream_rtf": float(np.mean(total_stream_times) / dur_s),
        }

    return {
        "backend": "mlx",
        "variant": f"q{quantize_bits}" if quantize_bits else dtype,
        "repo_id": repo_id,
        "audio_sec": dur_s,
        "load_sec": load_s,
        "fc_mean_ms": fc_mean_s * 1000.0,
        "fc_min_ms": fc_min_s * 1000.0,
        "fc_rtf": fc_rtf,
        "streaming": stream_stats,
        "mlx_peak_mb": mx.get_peak_memory() / (1024.0 * 1024.0),
        "rss_peak_mb": _peak_rss_mb(),
        "sample_e2e": last_text.get("e2e", ""),
    }


def _sync_pt(device: str, torch_mod: Any) -> None:
    if device == "mps":
        torch_mod.mps.synchronize()


def _run_pt_worker(
    repo_id: str,
    audio_path: str,
    device: str,
    language: str | None,
    runs: int,
    warmup: int,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoModel
    from mlx_gigaam import load_audio

    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(
        repo_id,
        revision="rnnt",
        trust_remote_code=True,
        local_files_only=True,
        device=device,
        language=language,
    ).eval()
    _sync_pt(device, torch)
    load_s = time.perf_counter() - t0

    wav_np = load_audio(audio_path)
    dur_s = len(wav_np) / 16000.0
    wav_t = torch.from_numpy(wav_np).to(device)[None, :]
    len_t = torch.tensor([len(wav_np)], device=device, dtype=torch.long)

    def _run_fc() -> Dict[str, str]:
        with torch.inference_mode():
            enc, enc_len = model.model(wav_t, len_t, language=language)
            dec = model.model._decode(enc, enc_len, len_t)
            _sync_pt(device, torch)
            return {k: v[0][0] for k, v in dec.items()}

    for _ in range(warmup):
        _run_fc()

    fc_times: List[float] = []
    last_text: Dict[str, str] = {}
    for _ in range(runs):
        t_s = time.perf_counter()
        last_text = _run_fc()
        fc_times.append(time.perf_counter() - t_s)

    fc_mean_s = float(np.mean(fc_times))
    fc_min_s = float(np.min(fc_times))
    fc_rtf = fc_mean_s / dur_s

    stream_stats: Dict[str, Dict[str, float]] = {}
    for ctx_ms in (160, 320, 640):
        pkt_samples = int(16000 * ctx_ms / 1000)
        packets = [
            torch.from_numpy(wav_np[i : i + pkt_samples]).to(device)
            for i in range(0, len(wav_np), pkt_samples)
        ]

        st = model.create_stream(future_context_ms=ctx_ms, language=language)
        for p in packets:
            st.transcribe_partial(p)
        st.flush()
        _sync_pt(device, torch)

        chunk_ms_list: List[float] = []
        total_stream_times: List[float] = []
        for _ in range(runs):
            st = model.create_stream(future_context_ms=ctx_ms, language=language)
            t_all = time.perf_counter()
            for p in packets:
                t_c = time.perf_counter()
                st.transcribe_partial(p)
                _sync_pt(device, torch)
                chunk_ms_list.append((time.perf_counter() - t_c) * 1000.0)
            t_f = time.perf_counter()
            st.flush()
            _sync_pt(device, torch)
            chunk_ms_list.append((time.perf_counter() - t_f) * 1000.0)
            total_stream_times.append(time.perf_counter() - t_all)

        stream_stats[str(ctx_ms)] = {
            "mean_chunk_ms": float(np.mean(chunk_ms_list)),
            "p50_chunk_ms": float(np.percentile(chunk_ms_list, 50)),
            "p95_chunk_ms": float(np.percentile(chunk_ms_list, 95)),
            "stream_rtf": float(np.mean(total_stream_times) / dur_s),
        }

    mps_alloc_mb = (
        torch.mps.driver_allocated_memory() / (1024.0 * 1024.0)
        if device == "mps" and hasattr(torch.mps, "driver_allocated_memory")
        else 0.0
    )

    return {
        "backend": f"pytorch_{device}",
        "variant": "float32",
        "repo_id": repo_id,
        "audio_sec": dur_s,
        "load_sec": load_s,
        "fc_mean_ms": fc_mean_s * 1000.0,
        "fc_min_ms": fc_min_s * 1000.0,
        "fc_rtf": fc_rtf,
        "streaming": stream_stats,
        "mps_driver_mb": mps_alloc_mb,
        "rss_peak_mb": _peak_rss_mb(),
        "sample_e2e": last_text.get("e2e", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo", default="ai-sage/GigaAM-v4")
    parser.add_argument("--backend", default="mlx")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--quantize-bits", type=int, default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument(
        "--audio",
        default=str(Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "en_test.wav"),
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--models", nargs="+", default=["v4", "mv2"])
    args = parser.parse_args()

    if args.worker:
        if args.backend == "mlx":
            res = _run_mlx_worker(
                args.repo,
                args.audio,
                args.dtype,
                args.quantize_bits,
                args.language,
                args.runs,
                args.warmup,
            )
        else:
            res = _run_pt_worker(
                args.repo,
                args.audio,
                args.backend.replace("pytorch_", ""),
                args.language,
                args.runs,
                args.warmup,
            )
        print(json.dumps(res))
        return

    jobs = []
    if "v4" in args.models:
        jobs.extend(
            [
                ("ai-sage/GigaAM-v4", "pytorch_cpu", "float32", None, None),
                ("ai-sage/GigaAM-v4", "pytorch_mps", "float32", None, None),
                ("ai-sage/GigaAM-v4", "mlx", "float32", None, None),
                ("ai-sage/GigaAM-v4", "mlx", "float16", None, None),
                ("ai-sage/GigaAM-v4", "mlx", "bfloat16", None, None),
                ("ai-sage/GigaAM-v4", "mlx", "float16", 8, None),
            ]
        )
    if "mv2" in args.models:
        jobs.extend(
            [
                ("ai-sage/GigaAM-Multilingual-v2", "pytorch_cpu", "float32", None, "en"),
                ("ai-sage/GigaAM-Multilingual-v2", "pytorch_mps", "float32", None, "en"),
                ("ai-sage/GigaAM-Multilingual-v2", "mlx", "float32", None, "en"),
                ("ai-sage/GigaAM-Multilingual-v2", "mlx", "float16", None, "en"),
                ("ai-sage/GigaAM-Multilingual-v2", "mlx", "bfloat16", None, "en"),
                ("ai-sage/GigaAM-Multilingual-v2", "mlx", "float16", 8, "en"),
            ]
        )

    results: List[Dict[str, Any]] = []
    for repo, backend, dtype, qbits, lang in jobs:
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--repo",
            repo,
            "--backend",
            backend,
            "--dtype",
            dtype,
            "--audio",
            args.audio,
            "--runs",
            str(args.runs),
            "--warmup",
            str(args.warmup),
        ]
        if qbits is not None:
            cmd.extend(["--quantize-bits", str(qbits)])
        if lang is not None:
            cmd.extend(["--language", lang])

        print(f"Running {repo} | {backend} | {f'q{qbits}' if qbits else dtype} ...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        line = proc.stdout.strip().splitlines()[-1]
        data = json.loads(line)
        results.append(data)
        s160 = data["streaming"]["160"]["mean_chunk_ms"]
        s320 = data["streaming"]["320"]["mean_chunk_ms"]
        s640 = data["streaming"]["640"]["mean_chunk_ms"]
        print(
            f"  fc={data['fc_mean_ms']:.1f}ms (RTF={data['fc_rtf']:.4f}) | "
            f"160ms={s160:.2f}ms 320ms={s320:.2f}ms 640ms={s640:.2f}ms | "
            f"RSS={data['rss_peak_mb']:.0f}MB"
            + (f" MLX_peak={data['mlx_peak_mb']:.0f}MB" if "mlx_peak_mb" in data else "")
            + (f" MPS_drv={data['mps_driver_mb']:.0f}MB" if data.get("mps_driver_mb") else ""),
            flush=True,
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
