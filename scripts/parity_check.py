"""Standalone numerical & transcript parity verification against upstream PyTorch GigaAM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import torch
from transformers import AutoModel

from mlx_gigaam import GigaAMConfig, GigaAMModel, load_audio
from mlx_gigaam.frontend import FeatureExtractor


def metrics(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    if a64.size == 0 and b64.size == 0:
        return 0.0, 0.0, 1.0
    max_abs = float(np.max(np.abs(a64 - b64)))
    mean_abs = float(np.mean(np.abs(a64 - b64)))
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    cos = float(np.dot(a64, b64) / denom) if denom > 0 else 1.0
    return max_abs, mean_abs, cos


def check_model(
    repo_id: str,
    audio_files: List[str],
    revision: str = "rnnt",
    language: Optional[str] = None,
    dtypes: Tuple[str, ...] = ("float32", "float16"),
) -> None:
    print(f"\n==================== {repo_id} ({revision}) ====================")
    pt_wrapper = AutoModel.from_pretrained(
        repo_id,
        revision=revision,
        trust_remote_code=True,
        local_files_only=True,
        language=language,
    ).eval()
    pt_model = pt_wrapper.model

    # Load MLX fp32 first for exact numerical comparisons
    mlx_f32 = GigaAMModel.from_pretrained(
        repo_id,
        revision=revision,
        dtype="float32",
        language=language,
        local_files_only=True,
    )
    # Also test pure-analytical frontend (without checkpoint fb/window buffers)
    analytical_fe = FeatureExtractor(mlx_f32.cfg.preprocessor)

    for audio_path in audio_files:
        wav_np = load_audio(audio_path)
        wav_pt = torch.from_numpy(wav_np)[None, :]
        len_pt = torch.tensor([len(wav_np)], dtype=torch.long)
        wav_mx = mx.array(wav_np, dtype=mx.float32)[None, :]
        len_mx = mx.array([len(wav_np)], dtype=mx.int32)

        with torch.inference_mode():
            feat_pt, feat_len_pt = pt_model.preprocessor(wav_pt, len_pt)
            enc_pt, enc_len_pt = pt_model(wav_pt, len_pt, language=language)
            res_pt = {
                name: pt_model._decode_head(
                    pt_model.heads[name],
                    pt_model.decodings[name],
                    enc_pt,
                    enc_len_pt,
                    len_pt,
                )[0][0]
                for name in pt_model.heads
            }

        feat_mx_ckpt, feat_len_mx = mlx_f32.preprocessor(wav_mx, len_mx)
        feat_mx_analyt, _ = analytical_fe(wav_mx, len_mx)
        mx.eval(feat_mx_ckpt, feat_mx_analyt, feat_len_mx)

        f_max_ckpt, _, f_cos_ckpt = metrics(np.asarray(feat_mx_ckpt), feat_pt.numpy())
        f_max_ana, _, f_cos_ana = metrics(np.asarray(feat_mx_analyt), feat_pt.numpy())

        enc_mx, enc_len_mx = mlx_f32(wav_mx, len_mx, language=language)
        mx.eval(enc_mx, enc_len_mx)
        e_max, e_mean, e_cos = metrics(np.asarray(enc_mx), enc_pt.numpy())

        res_mx_f32 = mlx_f32.transcribe(wav_np, language=language)
        print(f"\n[Audio] {Path(audio_path).name} ({len(wav_np)/16000:.2f}s)")
        print(
            f"  Frontend (ckpt fb/win): max_abs={f_max_ckpt:.3e} cos={f_cos_ckpt:.9f} | "
            f"(analytical): max_abs={f_max_ana:.3e} cos={f_cos_ana:.9f}"
        )
        print(
            f"  Encoder full-ctx (fp32): max_abs={e_max:.3e} mean_abs={e_mean:.3e} cos={e_cos:.9f}"
        )
        for head_name in res_pt:
            match = res_mx_f32[head_name].text == res_pt[head_name]
            print(f"  Transcript [{head_name}] match={match}")
            if not match:
                print(f"    PT : {res_pt[head_name]!r}")
                print(f"    MLX: {res_mx_f32[head_name].text!r}")
            else:
                print(f"    TEXT: {res_mx_f32[head_name].text!r}")

        # Streaming parity for 160ms, 320ms, 640ms
        for ctx_ms in (160, 320, 640):
            with torch.inference_mode():
                enc_chunk_pt, enc_chunk_len_pt = pt_model(
                    wav_pt, len_pt, language=language, future_context_ms=ctx_ms
                )
            enc_chunk_mx, enc_chunk_len_mx = mlx_f32(
                wav_mx, len_mx, language=language, future_context_ms=ctx_ms
            )
            mx.eval(enc_chunk_mx, enc_chunk_len_mx)
            c_max, _, c_cos = metrics(np.asarray(enc_chunk_mx), enc_chunk_pt.numpy())

            # Stateful packet-by-packet streaming (16000 samples = 1.0s packets)
            pt_stream = pt_wrapper.create_stream(future_context_ms=ctx_ms, language=language)
            mx_stream = mlx_f32.create_stream(future_context_ms=ctx_ms, language=language)
            pkt_size = 16000
            pt_chunks = {h: [] for h in pt_model.heads}
            mx_chunks = {h: [] for h in mlx_f32.heads}
            for pos in range(0, len(wav_np), pkt_size):
                seg = wav_np[pos : pos + pkt_size]
                p_res = pt_stream.transcribe_partial(torch.from_numpy(seg))
                m_res = mx_stream.transcribe_partial(seg)
                for h in pt_chunks:
                    pt_chunks[h].append(p_res[h].text)
                    mx_chunks[h].append(m_res[h].text)
            p_end = pt_stream.flush()
            m_end = mx_stream.flush()
            for h in pt_chunks:
                pt_chunks[h].append(p_end[h].text)
                mx_chunks[h].append(m_end[h].text)

            raw_match = "".join(mx_chunks["raw"]) == "".join(pt_chunks["raw"])
            e2e_match = "".join(mx_chunks["e2e"]) == "".join(pt_chunks["e2e"])
            print(
                f"  Stream {ctx_ms}ms: enc max_abs={c_max:.3e} cos={c_cos:.9f} | "
                f"raw_match={raw_match} e2e_match={e2e_match}"
            )
            if not (raw_match and e2e_match):
                print(f"    PT  raw={''.join(pt_chunks['raw'])!r} e2e={''.join(pt_chunks['e2e'])!r}")
                print(f"    MLX raw={''.join(mx_chunks['raw'])!r} e2e={''.join(mx_chunks['e2e'])!r}")

    # Check fp16 / bf16 / 8-bit transcript parity on first audio
    test_wav = load_audio(audio_files[0])
    with torch.inference_mode():
        pt_ref = pt_wrapper.transcribe(audio_files[0], language=language)
    for dt in dtypes:
        if dt == "float32":
            continue
        m_dt = GigaAMModel.from_pretrained(
            repo_id, revision=revision, dtype=dt, language=language, local_files_only=True
        )
        r_dt = m_dt.transcribe(test_wav, language=language)
        print(
            f"  Dtype {dt}: raw_match={r_dt['raw'].text == pt_ref['raw'].text} "
            f"e2e_match={r_dt['e2e'].text == pt_ref['e2e'].text}"
        )
    m_q8 = GigaAMModel.from_pretrained(
        repo_id,
        revision=revision,
        dtype="float16",
        quantize_bits=8,
        language=language,
        local_files_only=True,
    )
    r_q8 = m_q8.transcribe(test_wav, language=language)
    print(
        f"  8-bit Q8: raw_match={r_q8['raw'].text == pt_ref['raw'].text} "
        f"e2e_match={r_q8['e2e'].text == pt_ref['e2e'].text}"
    )

    # Check VAD parity
    from transformers.utils import cached_file
    import sys as _sys
    # Reuse upstream VAD loader from modeling_gigaam module already loaded by transformers
    mod = _sys.modules[type(pt_wrapper).__module__]
    vad_w = cached_file(repo_id, "vad.safetensors", revision=revision, local_files_only=True)
    vad_c = cached_file(repo_id, "vad_config.json", revision=revision, local_files_only=True)
    pt_vad = mod._load_vad_from_assets(vad_w, vad_c, torch.device("cpu"))
    wav0 = load_audio(audio_files[0])
    with torch.inference_mode():
        probs_pt = pt_vad.speech_probs(torch.from_numpy(wav0)).numpy()
    probs_mx = mlx_f32.vad.speech_probs(wav0)
    v_max, v_mean, v_cos = metrics(probs_mx, probs_pt)
    print(f"  VAD speech_probs: max_abs={v_max:.3e} mean_abs={v_mean:.3e} cos={v_cos:.9f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-only", action="store_true")
    parser.add_argument("--mv2-only", action="store_true")
    args = parser.parse_args()

    ref_dir = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    audio_clips = [
        str(ref_dir / "en_test.wav"),
        str(ref_dir / "ru_test.wav"),
    ]
    if not args.mv2_only:
        check_model("ai-sage/GigaAM-v4", audio_clips, dtypes=("float32", "float16", "bfloat16"))
    if not args.v4_only:
        check_model(
            "ai-sage/GigaAM-Multilingual-v2",
            audio_clips,
            language="en",
            dtypes=("float32", "float16", "bfloat16"),
        )


if __name__ == "__main__":
    main()
