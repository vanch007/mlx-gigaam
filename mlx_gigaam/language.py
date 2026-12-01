"""Language conditioning (Embedding, FiLM, LateFusion) and text normalization."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn


class LanguageEmbedding(nn.Module):
    """Language tag embedding table with weighted multi-tag / auto mixing."""

    def __init__(self, cfg: Dict[str, Any], default_auto: bool = False):
        super().__init__()
        self.languages: Tuple[str, ...] = tuple(cfg["languages"])
        self.slots: Dict[str, int] = {code: i + 1 for i, code in enumerate(self.languages)}
        self.slots["auto"] = 0
        self.default: Optional[str] = cfg.get("default_tag") or ("auto" if default_auto else None)
        self.weight = mx.zeros((int(cfg["num_slots"]), int(cfg["embedding_dim"])))

    def _vector(self, tag: Union[str, Sequence[str], Mapping[str, float]]) -> mx.array:
        if not isinstance(tag, Mapping):
            if isinstance(tag, str) and tag.startswith("["):
                values = json.loads(tag)
            elif isinstance(tag, str):
                values = [tag]
            else:
                values = tag
            tag_map: Dict[str, float] = {
                code: 1.0
                for value in values
                for code in value.strip().lower().split("-")
            }
        else:
            tag_map = dict(tag)

        vec = [0.0] * int(self.weight.shape[0])
        for code, val in tag_map.items():
            norm_code = code.strip().lower()
            if norm_code == "kz":
                norm_code = "kk"
            if norm_code not in self.slots:
                raise KeyError(f"Unsupported language tag: {code!r}")
            vec[self.slots[norm_code]] += float(val)
        arr = mx.array(vec, dtype=mx.float32)
        return arr / mx.sum(arr)

    def encode_tags(self, language: Any, batch_size: int = 1) -> mx.array:
        lang = self.default if language is None else language
        if lang is None:
            lang = "auto"
        tags = [lang] * batch_size if isinstance(lang, (str, Mapping)) else list(lang)
        return mx.stack([self._vector(t) for t in tags], axis=0)

    def __call__(self, language: Any, batch_size: int = 1) -> mx.array:
        vectors = self.encode_tags(language, batch_size)
        return self.forward_vectors(vectors)

    def forward_vectors(self, vectors: mx.array) -> mx.array:
        w = self.weight.astype(mx.float32)
        return mx.matmul(vectors.astype(mx.float32), w)


class LanguageFiLM(nn.Module):
    """Per-layer Feature-wise Linear Modulation conditioned on language embedding."""

    def __init__(self, widths: List[int], embedding_dim: int, cfg: Dict[str, Any]):
        super().__init__()
        every = int(cfg.get("every_n", 4))
        placement = cfg.get("placement", "every_n")
        if placement == "custom":
            layers = list(cfg["layers"])
        elif placement == "all":
            layers = list(range(len(widths)))
        else:
            layers = list(range(every - 1, len(widths), every))
        self.projections: Dict[str, nn.Linear] = {
            f"layer_{i}": nn.Linear(embedding_dim, 2 * widths[i]) for i in layers
        }

    def __call__(self, hidden: mx.array, index: int, embedding: mx.array) -> mx.array:
        key = f"layer_{index}"
        if key not in self.projections:
            return hidden
        proj_layer = self.projections[key]
        proj = proj_layer(embedding.astype(proj_layer.weight.dtype))[:, None, :]
        proj = proj.astype(hidden.dtype)
        gamma, beta = mx.split(proj, 2, axis=-1)
        return hidden * (1 + gamma) + beta


class LanguageLateFusion(nn.Module):
    """Residual MLP applied after ZapformerEncoder output."""

    def __init__(self, width: int, embedding_dim: int, cfg: Dict[str, Any]):
        super().__init__()
        hidden = int(cfg.get("hidden", 2048))
        self.fc1 = nn.Linear(width + embedding_dim, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def __call__(self, encoded: mx.array, embedding: mx.array) -> mx.array:
        # encoded has shape (B, D, T); compute in float32 matching upstream autocast=False
        orig_dtype = encoded.dtype
        enc_f32 = encoded.astype(mx.float32)
        frames = enc_f32.transpose(0, 2, 1)  # (B, T, D)
        lang = mx.broadcast_to(
            embedding.astype(mx.float32)[:, None, :],
            (frames.shape[0], frames.shape[1], embedding.shape[-1]),
        )
        fused = self.fc2(nn.relu(self.fc1(mx.concatenate([frames, lang], axis=-1))))
        return (enc_f32 + fused.transpose(0, 2, 1)).astype(orig_dtype)


def normalize_raw_text(text: str, language: Optional[str] = None) -> str:
    """Script-agnostic normalization matching upstream `normalize_raw_text`."""
    if language == "az":
        text = text.replace("I", "ı").replace("İ", "i")
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    for quote in ("’", "‘", "ʻ", "ʼ"):
        text = text.replace(quote, "'")
    out: List[str] = []
    for i, c in enumerate(text):
        if c == "'":
            if 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum():
                out.append(c)
            else:
                out.append(" ")
        elif c.isalnum() or c.isspace():
            out.append(c)
        elif unicodedata.category(c).startswith("P") and c not in "՛՜՞":
            out.append(" ")
    return " ".join("".join(out).split())
