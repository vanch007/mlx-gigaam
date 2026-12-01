"""Pure MLX/NumPy log-mel spectrogram frontend matching torchaudio bit-for-bit."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import mlx.core as mx
import numpy as np

from .config import PreprocessorConfig


def _hz_to_mel(freq: float, mel_scale: str = "htk") -> float:
    if mel_scale == "htk":
        return 2595.0 * math.log10(1.0 + freq / 700.0)
    if mel_scale == "slaney":
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        if freq >= min_log_hz:
            logstep = math.log(6.4) / 27.0
            return min_log_mel + math.log(freq / min_log_hz) / logstep
        return freq / f_sp
    raise ValueError(f"Unsupported mel_scale: {mel_scale}")


def _mel_to_hz(mels: np.ndarray, mel_scale: str = "htk") -> np.ndarray:
    if mel_scale == "htk":
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    if mel_scale == "slaney":
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        freqs = f_sp * mels
        mask = mels >= min_log_mel
        freqs = np.where(mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
        return freqs
    raise ValueError(f"Unsupported mel_scale: {mel_scale}")


def build_mel_filterbank(
    n_freqs: int,
    f_min: float,
    f_max: Optional[float],
    n_mels: int,
    sample_rate: int,
    norm: Optional[str] = None,
    mel_scale: str = "htk",
) -> np.ndarray:
    """Construct triangular mel filterbank matching torchaudio.functional.melscale_fbanks."""
    if f_max is None:
        f_max = float(sample_rate // 2)
    all_freqs = np.linspace(0.0, float(sample_rate // 2), n_freqs, dtype=np.float32)
    m_min = _hz_to_mel(float(f_min), mel_scale=mel_scale)
    m_max = _hz_to_mel(float(f_max), mel_scale=mel_scale)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float32)
    f_pts = _mel_to_hz(m_pts, mel_scale=mel_scale).astype(np.float32)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(np.float32(0.0), np.minimum(down_slopes, up_slopes))
    if norm == "slaney":
        enorm = (2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])).astype(np.float32)
        fb = fb * enorm[None, :]
    return fb.astype(np.float32)


def build_hann_window(win_length: int, n_fft: int) -> np.ndarray:
    """Periodic Hann window padded symmetrically to n_fft when win_length < n_fft."""
    idx = np.arange(win_length, dtype=np.float64)
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * idx / float(win_length)))).astype(np.float32)
    if win_length < n_fft:
        left = (n_fft - win_length) // 2
        right = n_fft - win_length - left
        win = np.pad(win, (left, right), mode="constant")
    return win


class FeatureExtractor:
    """Pure MLX log-mel spectrogram extractor matching GigaAM's torchaudio frontend."""

    def __init__(self, cfg: PreprocessorConfig):
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self.n_mels = cfg.features
        self.win_length = cfg.win_length
        self.hop_length = cfg.hop_length
        self.n_fft = cfg.n_fft
        self.center = cfg.center
        self.fb = mx.array(
            build_mel_filterbank(
                n_freqs=self.n_fft // 2 + 1,
                f_min=cfg.lowfreq,
                f_max=cfg.highfreq,
                n_mels=self.n_mels,
                sample_rate=self.sample_rate,
                norm=cfg.mel_norm,
                mel_scale=cfg.mel_scale,
            ),
            dtype=mx.float32,
        )
        self.window = mx.array(
            build_hann_window(self.win_length, self.n_fft), dtype=mx.float32
        )

    def load_buffers(self, fb: Optional[mx.array] = None, window: Optional[mx.array] = None) -> None:
        """Optionally load exact filterbank/window tensors from checkpoint."""
        if fb is not None:
            self.fb = fb.astype(mx.float32)
        if window is not None:
            win = window.astype(mx.float32)
            if win.shape[0] < self.n_fft:
                left = (self.n_fft - win.shape[0]) // 2
                right = self.n_fft - win.shape[0] - left
                win = mx.pad(win, [(left, right)])
            self.window = win

    def out_len(self, input_lengths: mx.array) -> mx.array:
        if self.center:
            return input_lengths // self.hop_length + 1
        return (input_lengths - self.win_length) // self.hop_length + 1

    def __call__(
        self, input_signal: mx.array, lengths: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """Compute log-mel features `(B, n_mels, T_frames)` and output lengths `(B,)`."""
        if input_signal.ndim == 1:
            input_signal = input_signal[None, :]
        x = mx.contiguous(input_signal.astype(mx.float32))
        batch, length = x.shape

        if self.center:
            pad = self.n_fft // 2
            # Reflect pad along time axis matching torch.stft(center=True, pad_mode="reflect")
            x_np = np.pad(np.asarray(x), ((0, 0), (pad, pad)), mode="reflect")
            x = mx.array(x_np, dtype=mx.float32)
            length = x.shape[1]

        if length < self.n_fft:
            return mx.zeros((batch, self.n_mels, 0), dtype=mx.float32), mx.maximum(
                self.out_len(lengths), 0
            )

        n_frames = (length - self.n_fft) // self.hop_length + 1
        frames = mx.as_strided(
            x,
            shape=(batch, n_frames, self.n_fft),
            strides=(length, self.hop_length, 1),
        )
        windowed = frames * self.window[None, None, :]
        spec = mx.fft.rfft(windowed, n=self.n_fft, axis=-1)
        power = spec.real * spec.real + spec.imag * spec.imag
        mel = mx.matmul(power, self.fb)  # (B, n_frames, n_mels)
        log_mel = mx.log(mx.clip(mel, 1e-9, 1e9))
        return log_mel.transpose(0, 2, 1), self.out_len(lengths)
