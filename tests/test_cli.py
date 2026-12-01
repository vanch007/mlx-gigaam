"""CLI smoke tests verifying pure MLX CLI execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REF_WAV = os.environ.get(
    "GIGAAM_REF_EN",
    str(Path(__file__).resolve().parent / "fixtures" / "en_test.wav"),
)


def test_cli_v4_full_context_and_streaming() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_gigaam.cli",
            REF_WAV,
            "--model",
            "ai-sage/GigaAM-v4",
            "--dtype",
            "float16",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert "raw" in data and "e2e" in data
    assert len(data["e2e"]["text"]) > 5

    proc_stream = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_gigaam.cli",
            REF_WAV,
            "--model",
            "ai-sage/GigaAM-v4",
            "--dtype",
            "float16",
            "--stream-ms",
            "160",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data_s = json.loads(proc_stream.stdout)
    assert "raw" in data_s and "e2e" in data_s
    assert len(data_s["e2e"]["text"]) > 5


def test_cli_multilingual_v2_smoke() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_gigaam.cli",
            REF_WAV,
            "--model",
            "ai-sage/GigaAM-Multilingual-v2",
            "--language",
            "en",
            "--dtype",
            "float16",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert "raw" in data and "e2e" in data
    assert len(data["e2e"]["text"]) > 10
