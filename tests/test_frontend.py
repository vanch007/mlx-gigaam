"""Frontend MelSpectrogram parity tests vs torchaudio reference."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import torch
import torchaudio

from mlx_gigaam.config import PreprocessorConfig
from mlx_gigaam.frontend import FeatureExtractor


def test_frontend_parity_synthetic_and_batch() -> None:
    cfg = PreprocessorConfig(
        sample_rate=16000,
        features=64,
        win_length=320,
        hop_length=160,
        n_fft=320,
        center=False,
        lowfreq=0.0,
        highfreq=8000.0,
        mel_scale="htk",
        mel_norm=None,
    )
    fe_mlx = FeatureExtractor(cfg)

    fe_torch = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_mels=64,
        win_length=320,
        hop_length=160,
        n_fft=320,
        center=False,
        mel_scale="htk",
        norm=None,
        f_min=0.0,
        f_max=8000.0,
    )

    rng = np.random.default_rng(42)
    wav_np = rng.standard_normal((2, 16000 * 3 + 123), dtype=np.float32) * 0.1
    lengths_np = np.array([wav_np.shape[1], 24000], dtype=np.int32)

    with torch.no_grad():
        mel_pt = fe_torch(torch.from_numpy(wav_np))
        log_mel_pt = torch.log(mel_pt.clamp(1e-9, 1e9)).numpy()

    log_mel_mx, out_lens_mx = fe_mlx(mx.array(wav_np), mx.array(lengths_np))
    mx.eval(log_mel_mx, out_lens_mx)

    arr_mx = np.asarray(log_mel_mx)
    assert arr_mx.shape == log_mel_pt.shape
    max_abs = float(np.max(np.abs(arr_mx - log_mel_pt)))
    assert max_abs < 1e-4, f"Frontend max_abs_diff={max_abs}"
    cos = float(
        np.dot(arr_mx.ravel(), log_mel_pt.ravel())
        / (np.linalg.norm(arr_mx.ravel()) * np.linalg.norm(log_mel_pt.ravel()))
    )
    assert cos > 0.999999
    assert out_lens_mx.tolist() == [(wav_np.shape[1] - 320) // 160 + 1, (24000 - 320) // 160 + 1]
