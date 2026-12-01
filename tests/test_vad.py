"""Conformer VAD probability and audio segmentation parity tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel
from transformers.utils import cached_file

from mlx_gigaam import GigaAMModel, load_audio, segment_audio

REF_WAV = os.environ.get(
    "GIGAAM_REF_VAD",
    str(Path(__file__).resolve().parent / "fixtures" / "en_test.wav"),
)


def test_vad_probs_and_segmentation_parity(tmp_path) -> None:
    pt_wrapper = AutoModel.from_pretrained(
        "ai-sage/GigaAM-v4", revision="rnnt", trust_remote_code=True, local_files_only=True
    ).eval()
    mod = sys.modules[type(pt_wrapper).__module__]
    vad_w = cached_file("ai-sage/GigaAM-v4", "vad.safetensors", revision="rnnt", local_files_only=True)
    vad_c = cached_file("ai-sage/GigaAM-v4", "vad_config.json", revision="rnnt", local_files_only=True)
    pt_vad = mod._load_vad_from_assets(vad_w, vad_c, torch.device("cpu"))

    mlx_model = GigaAMModel.from_pretrained(
        "ai-sage/GigaAM-v4", revision="rnnt", dtype="float16", local_files_only=True
    )

    wav = load_audio(REF_WAV)
    with torch.inference_mode():
        pt_probs = pt_vad.speech_probs(torch.from_numpy(wav)).numpy()
    mx_probs = mlx_model.vad.speech_probs(wav)

    assert mx_probs.shape == pt_probs.shape
    max_abs = float(np.max(np.abs(mx_probs - pt_probs)))
    assert max_abs < 1e-4, f"VAD max_abs_diff={max_abs}"

    # Create a >30s audio clip (repeated speech with 1s silence gaps) to test longform segmentation
    silence = np.zeros(16000, dtype=np.float32)
    parts = [wav]
    while sum(len(p) for p in parts) <= 32 * 16000:
        parts.extend([silence, wav])
    long_wav = np.concatenate(parts)
    long_path = tmp_path / "long_test.wav"
    sf.write(long_path, long_wav, 16000, subtype="PCM_16")

    _, pt_bounds = mod._segment_audio_file(str(long_path), 16000, vad=pt_vad)
    mx_segs, mx_bounds = segment_audio(str(long_path), mlx_model.vad)

    assert len(mx_bounds) == len(pt_bounds) >= 2
    for (ms, me), (ps, pe) in zip(mx_bounds, pt_bounds):
        assert abs(ms - ps) < 1e-6
        assert abs(me - pe) < 1e-6
    assert len(mx_segs) == len(mx_bounds)

    long_res = mlx_model.transcribe_longform(str(long_path))
    assert "raw" in long_res and "e2e" in long_res
    assert len(long_res["e2e"].segments) == len(mx_bounds)
    assert len(long_res["e2e"].text) > 20
