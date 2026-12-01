"""Pure Python/SoundFile/SciPy audio loader without PyTorch or Torchaudio."""

from __future__ import annotations

import math
from pathlib import Path
from subprocess import CalledProcessError, run
from typing import Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000


def _load_via_ffmpeg(audio_path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        audio_path,
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-",
    ]
    try:
        raw = run(cmd, capture_output=True, check=True).stdout
    except (CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(f"Failed to load audio via ffmpeg: {audio_path}") from exc
    return np.frombuffer(raw, dtype=np.float32).copy()


def load_audio(
    audio: Union[str, Path, np.ndarray],
    sample_rate: int = SAMPLE_RATE,
    use_ffmpeg_fallback: bool = True,
) -> np.ndarray:
    """Load an audio file or array as mono float32 at `sample_rate`."""
    if isinstance(audio, np.ndarray):
        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        return np.ascontiguousarray(wav, dtype=np.float32)

    path_str = str(audio)
    try:
        data, sr = sf.read(path_str, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != sample_rate:
            gcd = math.gcd(int(sample_rate), int(sr))
            up = int(sample_rate) // gcd
            down = int(sr) // gcd
            data = resample_poly(data, up, down).astype(np.float32, copy=False)
        return np.ascontiguousarray(data, dtype=np.float32)
    except Exception:
        if use_ffmpeg_fallback:
            return _load_via_ffmpeg(path_str, sample_rate=sample_rate)
        raise
