"""ZapformerEncoder full-context and stateful streaming numerical parity tests."""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch
from transformers import AutoModel

from mlx_gigaam import GigaAMModel, load_audio

REF_WAV = os.environ.get(
    "GIGAAM_REF_EN",
    str(Path(__file__).resolve().parent / "fixtures" / "en_test.wav"),
)


@pytest.mark.parametrize(
    "repo_id,language",
    [
        ("ai-sage/GigaAM-v4", None),
        ("ai-sage/GigaAM-Multilingual-v2", "en"),
    ],
)
def test_encoder_full_and_streaming_parity(repo_id: str, language: str | None) -> None:
    pt_wrapper = AutoModel.from_pretrained(
        repo_id,
        revision="rnnt",
        trust_remote_code=True,
        local_files_only=True,
        language=language,
    ).eval()
    pt_model = pt_wrapper.model

    mlx_model = GigaAMModel.from_pretrained(
        repo_id,
        revision="rnnt",
        dtype="float32",
        language=language,
        local_files_only=True,
    )

    wav_np = load_audio(REF_WAV)
    wav_pt = torch.from_numpy(wav_np)[None, :]
    len_pt = torch.tensor([len(wav_np)], dtype=torch.long)
    wav_mx = mx.array(wav_np, dtype=mx.float32)[None, :]
    len_mx = mx.array([len(wav_np)], dtype=mx.int32)

    with torch.inference_mode():
        enc_pt, _ = pt_model(wav_pt, len_pt, language=language)
    enc_mx, _ = mlx_model(wav_mx, len_mx, language=language)
    mx.eval(enc_mx)

    a = np.asarray(enc_mx, dtype=np.float64).ravel()
    b = enc_pt.numpy().astype(np.float64).ravel()
    max_abs = float(np.max(np.abs(a - b)))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert max_abs < 5e-4, f"{repo_id} full-ctx max_abs={max_abs}"
    assert cos > 0.999999

    for ctx_ms in (160, 320, 640):
        with torch.inference_mode():
            c_pt, _ = pt_model(wav_pt, len_pt, language=language, future_context_ms=ctx_ms)
        c_mx, _ = mlx_model(wav_mx, len_mx, language=language, future_context_ms=ctx_ms)
        mx.eval(c_mx)
        ca = np.asarray(c_mx, dtype=np.float64).ravel()
        cb = c_pt.numpy().astype(np.float64).ravel()
        c_max = float(np.max(np.abs(ca - cb)))
        c_cos = float(np.dot(ca, cb) / (np.linalg.norm(ca) * np.linalg.norm(cb)))
        assert c_max < 5e-4, f"{repo_id} stream {ctx_ms}ms max_abs={c_max}"
        assert c_cos > 0.999999
