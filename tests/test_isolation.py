"""Runtime isolation tests ensuring mlx_gigaam has zero PyTorch/Torchaudio imports."""

from __future__ import annotations

import subprocess
import sys


def test_zero_pytorch_imports_in_package() -> None:
    code = """
import sys
import mlx_gigaam
from mlx_gigaam import cli
forbidden = [m for m in sys.modules if m.startswith(("torch", "torchaudio", "transformers", "omegaconf", "cuda"))]
assert not forbidden, f"Forbidden modules imported: {forbidden}"
print("CLEAN:", len(sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CLEAN:" in proc.stdout


def test_zero_pytorch_during_v4_inference() -> None:
    code = """
import sys
import numpy as np
from mlx_gigaam import GigaAMModel

model = GigaAMModel.from_pretrained("ai-sage/GigaAM-v4", dtype="float16", local_files_only=True)
audio = np.zeros(16000, dtype=np.float32)
res = model.transcribe(audio)
assert "raw" in res and "e2e" in res
st = model.create_stream(future_context_ms=160)
st.transcribe_partial(audio[:8000])
st.transcribe_partial(audio[8000:])
st.flush()
forbidden = [m for m in sys.modules if m.startswith(("torch", "torchaudio", "transformers", "omegaconf", "cuda"))]
assert not forbidden, f"Forbidden modules imported during inference: {forbidden}"
"""
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
