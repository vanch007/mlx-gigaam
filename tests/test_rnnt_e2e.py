"""End-to-end RNN-T raw and e2e transcript parity tests across models, streaming, and languages."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from transformers import AutoModel

from mlx_gigaam import GigaAMModel, load_audio

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
REF_EN = os.environ.get("GIGAAM_REF_EN", str(FIXTURES_DIR / "en_test.wav"))
REF_RU = str(FIXTURES_DIR / "ru_test.wav")
REF_DE = str(FIXTURES_DIR / "de_test.wav")


@pytest.fixture(scope="module")
def v4_models():
    pt = AutoModel.from_pretrained(
        "ai-sage/GigaAM-v4", revision="rnnt", trust_remote_code=True, local_files_only=True
    ).eval()
    mx_m = GigaAMModel.from_pretrained(
        "ai-sage/GigaAM-v4", revision="rnnt", dtype="float32", local_files_only=True
    )
    return pt, mx_m


@pytest.fixture(scope="module")
def mv2_models():
    pt = AutoModel.from_pretrained(
        "ai-sage/GigaAM-Multilingual-v2",
        revision="rnnt",
        trust_remote_code=True,
        local_files_only=True,
        language="auto",
    ).eval()
    mx_m = GigaAMModel.from_pretrained(
        "ai-sage/GigaAM-Multilingual-v2",
        revision="rnnt",
        dtype="float32",
        language="auto",
        local_files_only=True,
    )
    return pt, mx_m


def _assert_parity(pt_model, mlx_model, wav_path: str, language: str | None) -> None:
    wav = load_audio(wav_path)
    with torch.inference_mode():
        pt_fc = pt_model.transcribe(wav_path, language=language)
    mlx_fc = mlx_model.transcribe(wav, language=language)
    assert mlx_fc["raw"].text == pt_fc["raw"].text
    assert mlx_fc["e2e"].text == pt_fc["e2e"].text

    for ctx_ms in (160, 320, 640):
        pt_st = pt_model.create_stream(future_context_ms=ctx_ms, language=language)
        mlx_st = mlx_model.create_stream(future_context_ms=ctx_ms, language=language)
        pt_raw, pt_e2e = [], []
        mx_raw, mx_e2e = [], []
        for pos in range(0, len(wav), 16000):
            seg = wav[pos : pos + 16000]
            pr = pt_st.transcribe_partial(torch.from_numpy(seg))
            mr = mlx_st.transcribe_partial(seg)
            pt_raw.append(pr["raw"].text)
            pt_e2e.append(pr["e2e"].text)
            mx_raw.append(mr["raw"].text)
            mx_e2e.append(mr["e2e"].text)
        pr_end = pt_st.flush()
        mr_end = mlx_st.flush()
        pt_raw.append(pr_end["raw"].text)
        pt_e2e.append(pr_end["e2e"].text)
        mx_raw.append(mr_end["raw"].text)
        mx_e2e.append(mr_end["e2e"].text)

        assert "".join(mx_raw) == "".join(pt_raw)
        assert "".join(mx_e2e) == "".join(pt_e2e)


@pytest.mark.parametrize("wav_path", [REF_EN, REF_RU])
def test_v4_full_context_and_streaming_parity(v4_models, wav_path: str) -> None:
    pt_model, mlx_model = v4_models
    _assert_parity(pt_model, mlx_model, wav_path, None)


@pytest.mark.parametrize(
    "wav_path,language",
    [
        (REF_EN, "en"),
        (REF_RU, "ru"),
        (REF_DE, "de"),
        (REF_RU, "auto"),
    ],
)
def test_mv2_full_context_and_streaming_parity(
    mv2_models, wav_path: str, language: str
) -> None:
    pt_model, mlx_model = mv2_models
    _assert_parity(pt_model, mlx_model, wav_path, language)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_v4_low_precision_and_8bit(v4_models, dtype: str) -> None:
    pt_model, _ = v4_models
    with torch.inference_mode():
        pt_res = pt_model.transcribe(REF_EN)

    mlx_dt = GigaAMModel.from_pretrained(
        "ai-sage/GigaAM-v4", revision="rnnt", dtype=dtype, local_files_only=True
    )
    res_dt = mlx_dt.transcribe(REF_EN)
    assert res_dt["raw"].text == pt_res["raw"].text
    assert res_dt["e2e"].text == pt_res["e2e"].text

    if dtype == "float16":
        mlx_q8 = GigaAMModel.from_pretrained(
            "ai-sage/GigaAM-v4",
            revision="rnnt",
            dtype="float16",
            quantize_bits=8,
            local_files_only=True,
        )
        res_q8 = mlx_q8.transcribe(REF_EN)
        assert res_q8["raw"].text == pt_res["raw"].text
        assert res_q8["e2e"].text == pt_res["e2e"].text
