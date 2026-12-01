"""Configuration dataclasses and helpers for MLX GigaAM models."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse_int_tuple(value: Any, count: Optional[int] = None) -> Tuple[int, ...]:
    """Parse a comma-separated string, int, or sequence into a tuple of ints."""
    if isinstance(value, str):
        values = tuple(int(v.strip()) for v in value.split(",") if v.strip())
    elif isinstance(value, int):
        values = (value,)
    else:
        values = tuple(int(v) for v in value)
    if count is not None and len(values) == 1:
        values = values * count
    return values


@dataclass
class PreprocessorConfig:
    sample_rate: int = 16000
    features: int = 64
    win_length: int = 320
    hop_length: int = 160
    n_fft: int = 320
    center: bool = False
    lowfreq: float = 0.0
    highfreq: Optional[float] = 8000.0
    mel_scale: str = "htk"
    mel_norm: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PreprocessorConfig":
        sr = int(d.get("sample_rate", 16000))
        return cls(
            sample_rate=sr,
            features=int(d.get("features", 64)),
            win_length=int(d.get("win_length", sr // 40)),
            hop_length=int(d.get("hop_length", sr // 100)),
            n_fft=int(d.get("n_fft", sr // 40)),
            center=bool(d.get("center", False)),
            lowfreq=float(d.get("lowfreq", 0.0)),
            highfreq=float(d["highfreq"]) if d.get("highfreq") is not None else None,
            mel_scale=str(d.get("mel_scale", "htk")),
            mel_norm=d.get("mel_norm"),
        )


@dataclass
class ZapformerConfig:
    in_channels: int = 64
    frontend_channels: Tuple[int, ...] = (16, 32, 64)
    downsampling_factor: Tuple[int, ...] = (1, 2, 1)
    embed_dim: Optional[int] = None
    encoder_dim: Tuple[int, ...] = (768, 1024, 768)
    num_encoder_layers: Tuple[int, ...] = (4, 11, 4)
    query_head_dim: Optional[Tuple[int, ...]] = (32, 32, 32)
    value_head_dim: Tuple[int, ...] = (32, 32, 32)
    num_heads: Tuple[int, ...] = (12, 16, 12)
    feedforward_multiple: Tuple[int, ...] = (4, 4, 4)
    conv_params: Tuple[int, ...] = (5, 0, 5)
    causal: bool = False
    causal_frontend: bool = True
    chunk_size: Any = (-1, 4, 8, 16)
    window_size: Any = ((-1, -1), (32, 0), (32, 0), (32, 0))
    chunk_window: Tuple[int, int] = (-1, -1)
    max_seq_len: int = 10000
    dual_mode: bool = True
    activation: str = "swish"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ZapformerConfig":
        ds = parse_int_tuple(d.get("downsampling_factor", "1,2,1"))
        n = len(ds)
        dims = parse_int_tuple(d.get("encoder_dim", "768,1024,768"), n)
        heads = parse_int_tuple(d.get("num_heads", "12,16,12"), n)
        q_raw = d.get("query_head_dim")
        qdims = (
            parse_int_tuple(q_raw, n)
            if q_raw is not None
            else tuple(ed // h for ed, h in zip(dims, heads))
        )
        return cls(
            in_channels=int(d.get("in_channels", 64)),
            frontend_channels=parse_int_tuple(d.get("frontend_channels", "16,32,64"), 3),
            downsampling_factor=ds,
            embed_dim=d.get("embed_dim"),
            encoder_dim=dims,
            num_encoder_layers=parse_int_tuple(d.get("num_encoder_layers", "4,11,4"), n),
            query_head_dim=qdims,
            value_head_dim=parse_int_tuple(d.get("value_head_dim", "32,32,32"), n),
            num_heads=heads,
            feedforward_multiple=parse_int_tuple(d.get("feedforward_multiple", "4,4,4"), n),
            conv_params=parse_int_tuple(d.get("conv_params", "5,0,5"), n),
            causal=bool(d.get("causal", False)),
            causal_frontend=bool(d.get("causal_frontend", True)),
            chunk_size=d.get("chunk_size", -1),
            window_size=d.get("window_size", (-1, -1)),
            chunk_window=tuple(d.get("chunk_window", (-1, -1))),
            max_seq_len=int(d.get("max_seq_len", 10000)),
            dual_mode=bool(d.get("dual_mode", False)),
            activation=str(d.get("activation", "swish")),
        )


@dataclass
class StreamingContextConfig:
    future_context_ms: int
    left_context: int


@dataclass
class GigaAMConfig:
    model_name: str
    preprocessor: PreprocessorConfig
    encoder: ZapformerConfig
    heads: Dict[str, Dict[str, Any]]
    decodings: Dict[str, Dict[str, Any]]
    streaming_contexts: List[StreamingContextConfig] = field(default_factory=list)
    language_conditioning: Optional[Dict[str, Any]] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "GigaAMConfig":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        cfg = payload.get("cfg", payload)
        contexts = [
            StreamingContextConfig(
                future_context_ms=int(c["future_context_ms"]),
                left_context=int(c["left_context"]),
            )
            for c in cfg.get("streaming", {}).get("contexts", [])
        ]
        return cls(
            model_name=str(cfg.get("model_name", "rnnt")),
            preprocessor=PreprocessorConfig.from_dict(cfg["preprocessor"]),
            encoder=ZapformerConfig.from_dict(cfg["encoder"]),
            heads=dict(cfg.get("heads", {})),
            decodings=dict(cfg.get("decodings", {})),
            streaming_contexts=contexts,
            language_conditioning=cfg.get("language_conditioning"),
            raw=cfg,
        )
