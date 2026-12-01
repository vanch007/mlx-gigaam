"""Core MLX building blocks: activations, RMSNorm variants, OrthogonalLinear, RoPE."""

from __future__ import annotations

import math
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn


class SwishL(nn.Module):
    """Learned parametric Swish variant used in ZapformerConvNeXt (Multilingual-v2)."""

    def __call__(self, x: mx.array) -> mx.array:
        return (
            nn.silu(0.639521598815918 * x - 2.087040662765503)
            - 0.021007252857089043 * x
            + 0.2303316444158554
        )


class SwishR(nn.Module):
    """Learned parametric Swish variant used in Zapformer layers (Multilingual-v2)."""

    def __call__(self, x: mx.array) -> mx.array:
        return (
            nn.silu(0.683202862739563 * x - 0.31602001190185547)
            - 0.012898006476461887 * x
            + 0.133248575988922
        )


def make_activation(name: str, variant: str = "r") -> nn.Module:
    """Create activation matching upstream `_zap_activation`."""
    if name.lower() == "silu":
        return nn.SiLU()
    return SwishL() if variant == "l" else SwishR()


class RMSNormTorch(nn.Module):
    """RMSNorm with learnable per-channel weight (matches upstream RMSNormTorch)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class RmsNorm(nn.Module):
    """Scalar-scale, scalar-eps RMSNorm used as ZapformerEncoder out_norm."""

    def __init__(self):
        super().__init__()
        self.scale = mx.array(0.2)
        self.eps = mx.array(0.1)

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        eps_f = self.eps.astype(mx.float32)
        scale_f = self.scale.astype(mx.float32)
        x_sq = mx.mean(x_f * x_f, axis=-1, keepdims=True) + eps_f * eps_f
        return (x_f * (scale_f * mx.rsqrt(x_sq))).astype(x.dtype)


class OrthogonalLinear(nn.Module):
    """Scaled linear projection supporting `transpose=True` for ZapformerStack exit."""

    def __init__(self, in_channels: int, out_channels: int, weight_rms: float = 0.3):
        super().__init__()
        self.weight = mx.zeros((out_channels, in_channels))
        self.weight_scale = (in_channels ** (-0.5)) / weight_rms

    def __call__(self, x: mx.array, transpose: bool = False) -> mx.array:
        w = self.weight * self.weight_scale
        return x @ w if transpose else x @ w.T


class ActivationAndLinear(nn.Module):
    """Activation followed by Linear projection (keeps `linear` quantizable)."""

    def __init__(self, in_channels: int, out_channels: int, activation: str = "swish"):
        super().__init__()
        self.activation = make_activation(activation)
        self.linear = nn.Linear(in_channels, out_channels)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(self.activation(x))


class RoPETable(nn.Module):
    """Precomputed RoPE cos/sin table matching upstream interleaved RoPE."""

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
        t = mx.arange(max_seq_len, dtype=mx.float32)
        freqs = t[:, None] * inv_freq[None, :]
        self.cos = mx.cos(freqs)[None, None, :, :]
        self.sin = mx.sin(freqs)[None, None, :, :]
        self.max_seq_len = max_seq_len

    @staticmethod
    def key(dim: int, max_seq_len: int, base: float = 10000.0) -> str:
        return f"ed{dim}_S{max_seq_len}_b{int(base)}"

    def __call__(self, positions: mx.array) -> Tuple[mx.array, mx.array]:
        cos = self.cos[:, :, positions, :]
        sin = self.sin[:, :, positions, :]
        return cos, sin


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply interleaved rotary position embeddings to `(B, H, S, D)`."""
    b, h, s, d = x.shape
    cos = cos.astype(x.dtype)
    sin = sin.astype(x.dtype)
    x_pair = x.reshape(b, h, s, d // 2, 2)
    x0 = x_pair[..., 0]
    x1 = x_pair[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return mx.stack((y0, y1), axis=-1).reshape(b, h, s, d)
