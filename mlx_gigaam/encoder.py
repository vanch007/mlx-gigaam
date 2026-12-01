"""Pure MLX ZapformerEncoder with full-context and stateful streaming support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import ZapformerConfig
from .layers import (
    ActivationAndLinear,
    OrthogonalLinear,
    RMSNormTorch,
    RmsNorm,
    RoPETable,
    apply_rope,
    make_activation,
)


@dataclass
class ZapformerLayerStreamState:
    query: Optional[mx.array] = None
    value: Optional[mx.array] = None
    mean: Optional[mx.array] = None
    convolution: Optional[mx.array] = None
    has_convolution: bool = True


@dataclass
class EncoderStreamState:
    pending: Optional[mx.array] = None
    position: int = 0
    valid: Optional[int] = None
    chunk_size: int = 16
    left_context: int = 32
    frontend: List[mx.array] = field(default_factory=list)
    layers: List[ZapformerLayerStreamState] = field(default_factory=list)

    def take_ready(
        self, x: mx.array, size: int, final: bool, axis: int = 2
    ) -> Tuple[mx.array, int]:
        self.pending = x if self.pending is None else mx.concatenate([self.pending, x], axis=axis)
        total = self.pending.shape[axis]
        count = total if final else (total // size) * size if size else 0
        if axis == 2:
            ready = self.pending[:, :, :count]
            self.pending = self.pending[:, :, count:]
        elif axis == 1:
            ready = self.pending[:, :count]
            self.pending = self.pending[:, count:]
        else:
            raise ValueError(f"Unsupported axis {axis}")
        return ready, count


class ZapformerConvNeXt(nn.Module):
    """Causal or symmetric ConvNeXt block for ZapformerFrontend."""

    def __init__(self, channels: int, causal: bool, activation: str = "swish"):
        super().__init__()
        self.causal = causal
        kernel = 3 if causal else 7
        pad = 0 if causal else 3
        self.depthwise_conv = nn.Conv2d(
            channels, channels, kernel_size=kernel, padding=pad, groups=channels
        )
        self.pointwise_conv1 = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.activation = make_activation(activation, "l")
        self.pointwise_conv2 = nn.Conv2d(channels * 3, channels, kernel_size=1)

    def __call__(self, x: mx.array) -> mx.array:
        # x is NHWC: (B, T, F, C)
        residual = x
        if self.causal:
            x = mx.pad(x, [(0, 0), (2, 0), (1, 1), (0, 0)])
        x = self.depthwise_conv(x)
        x = self.activation(self.pointwise_conv1(x))
        return residual + self.pointwise_conv2(x)


class ZapformerFrontend(nn.Module):
    """Strided 2D convolutional subsampling + ConvNeXt frontend (NHWC in MLX)."""

    def __init__(
        self,
        feat_in: int,
        dim: int,
        channels: Tuple[int, ...],
        causal: bool,
        activation: str = "swish",
    ):
        super().__init__()
        self.causal = causal
        c1, c2, c3 = channels
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=(0, 0) if causal else (1, 1))
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=(1, 0))
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=(1, 0))
        self.subsampling_factor = 4
        self.activation = make_activation(activation)
        self.convnext = ZapformerConvNeXt(c3, causal, activation)
        out_freq = ((feat_in - 1) // 2 - 1) // 2
        self.out = nn.Linear(c3 * out_freq, dim)

    @staticmethod
    def _tail(joined: mx.array, lengths: mx.array, width: int) -> mx.array:
        # joined is NHWC: (B, T_total, F, C). Slice for batch=1 or gather for B>1.
        if joined.shape[0] == 1:
            end = int(lengths[0].item())
            return joined[:, end : end + width, :, :]
        idx = lengths[:, None] + mx.arange(width)[None, :]
        # Gather along time axis 1
        rows = [joined[b : b + 1, idx[b], :, :] for b in range(joined.shape[0])]
        return mx.concatenate(rows, axis=0)

    def _conv2d_valid(self, x: mx.array, conv: nn.Conv2d) -> mx.array:
        # Direct mx.conv2d with padding=(0, 0) for streaming step where causal past is prepended.
        y = mx.conv2d(x, conv.weight, stride=conv.stride, padding=(0, 0), groups=conv.groups)
        if "bias" in conv:
            y = y + conv.bias
        return y

    def __call__(
        self,
        x: mx.array,
        lengths: mx.array,
        state: Optional[EncoderStreamState] = None,
    ) -> Tuple[mx.array, mx.array]:
        # x comes in as (B, T_mel, F)
        t_in = x.shape[1]
        valid = mx.arange(t_in)[None, :] < lengths[:, None]
        x = (x * valid[:, :, None].astype(x.dtype))[:, :, :, None]  # (B, T, F, 1)

        caches: List[mx.array] = []
        for i, conv in enumerate((self.conv1, self.conv2, self.conv3)):
            if state is None:
                if i == 0 and self.causal:
                    x = mx.pad(x, [(0, 0), (2, 0), (1, 1), (0, 0)])
                x = conv(x)
            else:
                context = 2 if i == 0 else 1
                past = (
                    state.frontend[i]
                    if state.frontend
                    else mx.zeros((x.shape[0], context, x.shape[2], x.shape[3]), dtype=x.dtype)
                )
                joined = mx.concatenate([past, x], axis=1)
                caches.append(self._tail(joined, lengths, context))
                if i == 0:
                    joined_pad = mx.pad(joined, [(0, 0), (0, 0), (1, 1), (0, 0)])
                    x = self._conv2d_valid(joined_pad, conv)
                else:
                    x = self._conv2d_valid(joined, conv)
            x = self.activation(x)
            if i > 0:
                lengths = (lengths + 1) // 2
            valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
            x = x * valid[:, :, None, None].astype(x.dtype)

        if state is None:
            x = self.convnext(x)
        else:
            past = (
                state.frontend[3]
                if state.frontend
                else mx.zeros((x.shape[0], 2, x.shape[2], x.shape[3]), dtype=x.dtype)
            )
            joined = mx.concatenate([past, x], axis=1)
            caches.append(self._tail(joined, lengths, 2))
            cn = self.convnext
            y = self._conv2d_valid(
                mx.pad(joined, [(0, 0), (0, 0), (1, 1), (0, 0)]),
                cn.depthwise_conv,
            )
            y = cn.activation(cn.pointwise_conv1(y))
            x = x + cn.pointwise_conv2(y)
            state.frontend = caches

        # Match PyTorch flatten order: (B, C3, T', F') -> transpose(1,2) -> (B, T', C3, F') -> flatten(2)
        b, t_out, f_out, c_out = x.shape
        flat = x.transpose(0, 1, 3, 2).reshape(b, t_out, c_out * f_out)
        return self.out(flat) * valid[:, :, None].astype(x.dtype), lengths


class ZapformerAttention(nn.Module):
    """Dual-input gated multi-head attention with interleaved RoPE."""

    def __init__(self, dim: int, heads: int, qdim: int, vdim: int):
        super().__init__()
        self.heads = heads
        self.qdim = qdim
        self.vdim = vdim
        self.in_norm = RMSNormTorch(dim)
        self.qk_in_proj = nn.Linear(dim, 2 * heads * qdim)
        self.vg_in_proj = nn.Linear(dim, 3 * heads * vdim)
        self.out_proj = nn.Linear(heads * vdim, dim)

    def __call__(
        self,
        x_qk: mx.array,
        x_vg: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array,
        offset: int = 0,
    ) -> mx.array:
        b, t, _ = x_qk.shape
        q, k = mx.split(self.qk_in_proj(self.in_norm(x_qk)), 2, axis=-1)
        q = apply_rope(
            q.reshape(b, t, self.heads, self.qdim).transpose(0, 2, 1, 3),
            cos,
            sin,
        )
        k = apply_rope(
            k.reshape(b, t, self.heads, self.qdim).transpose(0, 2, 1, 3),
            cos,
            sin,
        )
        v, gate_in, gate_out = mx.split(self.vg_in_proj(x_vg), 3, axis=-1)
        v = (
            (v * mx.sigmoid(gate_in))
            .reshape(b, t, self.heads, self.vdim)
            .transpose(0, 2, 1, 3)
        )

        # mask has True where masked-out (matching PyTorch convention)
        all_masked = mx.all(mask, axis=-1, keepdims=True)[:, None, :, :]
        q_slice = mx.where(all_masked, mx.zeros_like(q[:, :, offset:, :]), q[:, :, offset:, :])
        keep_mask = (~mask[:, None, :, :]) | all_masked

        if self.qdim == self.vdim:
            out = mx.fast.scaled_dot_product_attention(
                q_slice,
                k,
                v,
                scale=self.qdim ** -0.5,
                mask=keep_mask,
            )
        else:
            scores = mx.matmul(q_slice * (self.qdim ** -0.5), k.transpose(0, 1, 3, 2))
            scores = mx.where(keep_mask, scores, mx.array(-10000.0, dtype=scores.dtype))
            weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(v.dtype)
            out = mx.matmul(weights, v)

        out = out.transpose(0, 2, 1, 3).reshape(b, t - offset, self.heads * self.vdim)
        return self.out_proj(out * mx.sigmoid(gate_out[:, offset:, :]))


class ZapformerFeedForward(nn.Module):
    def __init__(self, dim: int, multiple: int, activation: str = "swish"):
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * multiple)
        self.activation = make_activation(activation)
        self.out_proj = nn.Linear(dim * multiple, dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_proj(self.activation(self.in_proj(x)))


class _WeightedMean(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weights = mx.zeros((dim,))


class ZapformerConvolution(nn.Module):
    """Chunk-aware gated depthwise 1D convolution with context-weighted mean."""

    def __init__(self, dim: int, kernel: int, chunk: int, activation: str = "swish"):
        super().__init__()
        self.chunk = chunk
        self.context = (kernel - 1) // 2
        self.kernel = kernel
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.depthwise_conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel,
            padding=0 if chunk > 0 else self.context,
            groups=dim,
        )
        self.weighted_mean = _WeightedMean(dim)
        self.out_proj = ActivationAndLinear(dim, dim, activation)

    def _streaming_conv(
        self,
        x: mx.array,
        cache: ZapformerLayerStreamState,
        chunk_size: int,
        position: int,
        lengths: Optional[mx.array] = None,
    ) -> mx.array:
        # x is NLC: (B, T_curr, C)
        radius = self.context
        b, t_curr, c = x.shape
        past = (
            cache.convolution
            if cache.convolution is not None
            else mx.zeros((b, radius, c), dtype=x.dtype)
        )
        joined = mx.concatenate([past, x], axis=1)  # (B, radius + T_curr, C)
        if lengths is not None and b > 1:
            rows = []
            for bi in range(b):
                end = int(lengths[bi].item())
                rows.append(joined[bi : bi + 1, end : end + radius, :])
            cache.convolution = mx.concatenate(rows, axis=0)
        else:
            cache.convolution = joined[:, -radius:, :] if radius else joined[:, :0, :]

        # Causal half of depthwise conv: weight has shape (C, K, 1)
        w = self.depthwise_conv.weight
        bias = self.depthwise_conv.bias if "bias" in self.depthwise_conv else None
        y = mx.conv1d(joined, w[:, : radius + 1, :], padding=0, groups=c)
        if bias is not None:
            y = y + bias[None, None, :]

        padded = mx.concatenate([x, mx.zeros_like(past)], axis=1)  # (B, T_curr + radius, C)
        pos_arr = mx.array(position, dtype=mx.int32).reshape(-1, 1)
        phase = (pos_arr + mx.arange(t_curr, dtype=mx.int32)[None, :]) % chunk_size
        for j in range(1, radius + 1):
            visible = (phase + j < chunk_size).astype(x.dtype)[:, :, None]
            tap_w = w[:, radius + j, 0][None, None, :]
            y = y + padded[:, j : j + t_curr, :] * tap_w * visible
        return y

    def __call__(
        self,
        x: mx.array,
        valid: mx.array,
        context: mx.array,
        cache: Optional[ZapformerLayerStreamState] = None,
        cache_len: int = 0,
        chunk_size: Optional[int] = None,
        position: int = 0,
        batched: bool = False,
    ) -> mx.array:
        chunk_sz = self.chunk if chunk_size is None else chunk_size
        x, gate = mx.split(self.in_proj(x), 2, axis=-1)
        x = x * valid[:, :, None].astype(x.dtype)
        history = (
            x
            if cache is None or cache.mean is None
            else mx.concatenate([cache.mean, x], axis=1)
        )
        accum = history.astype(mx.float32)
        ctx_f = context.astype(mx.float32)
        mean = mx.matmul(ctx_f, accum) / mx.maximum(mx.sum(ctx_f, axis=-1, keepdims=True), 1.0)
        mean = mean.astype(x.dtype) * self.weighted_mean.weights.astype(x.dtype)

        if cache is not None:
            lengths = mx.sum(valid.astype(mx.int32), axis=1) if batched else None
            if batched and lengths is not None and x.shape[0] > 1:
                rows = []
                for bi in range(x.shape[0]):
                    end = int(lengths[bi].item())
                    rows.append(history[bi : bi + 1, end : end + cache_len, :])
                cache.mean = mx.concatenate(rows, axis=0)
            else:
                cache.mean = history[:, -cache_len:, :] if cache_len else history[:, :0, :]
            y = self._streaming_conv(x, cache, chunk_sz, position, lengths)
        elif chunk_sz > 0:
            b, t, c = x.shape
            pad_t = (-t) % chunk_sz
            y = mx.pad(x, [(0, 0), (0, pad_t), (0, 0)]) if pad_t else x
            n_chunks = y.shape[1] // chunk_sz
            y = y.reshape(b, n_chunks, chunk_sz, c)
            if self.context > 0:
                left = y[:, :, -self.context :, :]
                if n_chunks > 1:
                    left = mx.concatenate(
                        [mx.zeros((b, 1, self.context, c), dtype=y.dtype), left[:, :-1, :, :]],
                        axis=1,
                    )
                else:
                    left = mx.zeros((b, 1, self.context, c), dtype=y.dtype)
                right = mx.zeros((b, n_chunks, self.context, c), dtype=y.dtype)
                y = mx.concatenate([left, y, right], axis=2)
            y = y.reshape(b * n_chunks, chunk_sz + 2 * self.context, c)
            y = self.depthwise_conv(y)
            y = y.reshape(b, n_chunks * chunk_sz, c)[:, :t, :]
        else:
            # Offline full-context: conv padding = self.context
            y = mx.conv1d(
                x,
                self.depthwise_conv.weight,
                padding=self.context,
                groups=x.shape[2],
            )
            if "bias" in self.depthwise_conv:
                y = y + self.depthwise_conv.bias[None, None, :]

        return self.out_proj((y + mean) * mx.sigmoid(gate))


class ZapformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        qdim: int,
        vdim: int,
        multiple: int,
        kernel: int,
        chunk: int,
        activation: str = "swish",
    ):
        super().__init__()
        self.feed_forward1 = ZapformerFeedForward(dim, multiple, activation)
        self.feed_forward2 = (
            ZapformerFeedForward(dim, multiple, activation) if kernel > 0 else None
        )
        self.self_attn = ZapformerAttention(dim, heads, qdim, vdim)
        self.conv_module = (
            ZapformerConvolution(dim, kernel, chunk, activation) if kernel > 0 else None
        )
        self.norm = RMSNormTorch(dim)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        valid: mx.array,
        allowed: mx.array,
        chunk_size: Optional[int] = None,
    ) -> mx.array:
        residual = x
        qk = x
        x = x + self.feed_forward1(x)
        mask = (~allowed[None, :, :]) | (~valid[:, None, :])
        x = x + self.self_attn(qk, x, cos, sin, mask)
        if self.conv_module is not None:
            x = x + self.conv_module(x, valid, ~mask, chunk_size=chunk_size)
        if self.feed_forward2 is not None:
            x = x + self.feed_forward2(x)
        return self.norm(residual + 0.25 * (x - residual))


class ZapformerStack(nn.Module):
    def __init__(
        self,
        input_dim: int,
        dim: int,
        layers: int,
        heads: int,
        qdim: int,
        vdim: int,
        multiple: int,
        kernel: int,
        chunk: int,
        activation: str = "swish",
    ):
        super().__init__()
        self.proj = OrthogonalLinear(input_dim, dim)
        self.layers = [
            ZapformerLayer(dim, heads, qdim, vdim, multiple, kernel, chunk, activation)
            for _ in range(layers)
        ]
        self.residual_scales = mx.array([-1.0] + [1.0 / layers] * layers)
        self.input_scale = mx.array([1.0])

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        valid: mx.array,
        allowed: mx.array,
        layer_hook: Optional[Callable[[mx.array, int], mx.array]] = None,
        chunk_size: Optional[int] = None,
    ) -> mx.array:
        residual = x
        x = self.proj(x)
        bypass = self.residual_scales[0] * x
        x = self.input_scale * x
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, valid, allowed, chunk_size)
            if layer_hook is not None:
                x = layer_hook(x, i)
            bypass = bypass + self.residual_scales[i + 1] * x
        return residual + self.proj(bypass, transpose=True)


class ZapformerEncoder(nn.Module):
    """Pure MLX ZapformerEncoder supporting offline, chunked, and stateful streaming."""

    def __init__(self, cfg: ZapformerConfig):
        super().__init__()
        self.cfg = cfg
        self.dual_mode = cfg.dual_mode
        self.language_film: Optional[Callable[[mx.array, int, mx.array], mx.array]] = None

        chunk_size = cfg.chunk_size
        window_size = cfg.window_size
        if cfg.dual_mode:
            chunks = (
                tuple(int(c) for c in chunk_size)
                if not isinstance(chunk_size, int)
                else (int(chunk_size),)
            )
            windows = (
                [tuple(int(v) for v in w) for w in window_size]
                if not isinstance(window_size[0], int)
                else [tuple(int(v) for v in window_size)] * len(chunks)
            )
            self._context_modes = dict(zip(chunks, windows))
            causal = False
            chunk_val = -1
            win_val: Tuple[int, int] = (-1, -1)
        else:
            self._context_modes = {}
            causal = cfg.causal
            chunk_val = int(chunk_size) if causal else -1
            win_val = tuple(int(v) for v in window_size)  # type: ignore[assignment]

        self.feat_in = cfg.in_channels
        self.causal = causal
        self.causal_frontend = cfg.causal_frontend
        self.downsampling_factor = cfg.downsampling_factor
        self.chunk_size = chunk_val
        self.window_size = win_val
        self.chunk_window = cfg.chunk_window
        self.max_seq_len = cfg.max_seq_len

        dims = cfg.encoder_dim
        layers = cfg.num_encoder_layers
        heads = cfg.num_heads
        vdims = cfg.value_head_dim
        multiples = cfg.feedforward_multiple
        kernels = cfg.conv_params
        qdims = cfg.query_head_dim or tuple(d // h for d, h in zip(dims, heads))
        self.qdims = qdims
        self.layer_dims = [dim for dim, count in zip(dims, layers) for _ in range(count)]

        dim = cfg.embed_dim or dims[0]
        self.feat_out = dim
        self.subsampling_factor = 4

        self.encoder_embed = ZapformerFrontend(
            cfg.in_channels,
            dim,
            cfg.frontend_channels,
            cfg.causal_frontend,
            cfg.activation,
        )
        self.rope_tables: Dict[str, RoPETable] = {
            RoPETable.key(q, cfg.max_seq_len): RoPETable(q, cfg.max_seq_len)
            for q in set(qdims)
        }
        self.encoders = [
            ZapformerStack(
                d * dim,
                e,
                l,
                h,
                q,
                v,
                m,
                k,
                self.chunk_size // d if causal else -1,
                cfg.activation,
            )
            for d, e, l, h, q, v, m, k in zip(
                self.downsampling_factor, dims, layers, heads, qdims, vdims, multiples, kernels
            )
        ]
        self.out_norm = RmsNorm()

    def _attention_mask(
        self,
        q: mx.array,
        k: mx.array,
        chunk: int,
        window_size: Tuple[int, int],
    ) -> mx.array:
        qc = q // chunk
        kc = k // chunk
        allowed = qc == kc
        for left, right, query, key in (
            (*window_size, q, k),
            (*self.chunk_window, qc, kc),
        ):
            if (left, right) != (-1, -1):
                left_ok = (key >= query - left) if left >= 0 else mx.ones_like(allowed)
                right_ok = (key <= query + right) if right >= 0 else mx.ones_like(allowed)
                allowed = allowed | (left_ok & right_ok)
        return allowed

    def _allowed(self, size: int, chunk: int, window_size: Tuple[int, int]) -> mx.array:
        if chunk <= 0:
            return mx.ones((size, size), dtype=mx.bool_)
        q = mx.arange(size, dtype=mx.int32)[:, None]
        k = q.T
        return self._attention_mask(q, k, chunk, window_size)

    def create_stream_state(self, chunk: int, left: int) -> EncoderStreamState:
        layer_states = [
            ZapformerLayerStreamState(has_convolution=layer.conv_module is not None)
            for stack in self.encoders
            for layer in stack.layers
        ]
        return EncoderStreamState(chunk_size=chunk, left_context=left, layers=layer_states)

    def _stream_geometry(
        self,
        qdim: int,
        t_cur: int,
        valid: mx.array,
        position: int,
        cache_valid: Optional[int],
        chunk_size: int,
        ds: int,
        n_past: int,
        history_frames: int,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        qpos = position + mx.arange(t_cur, dtype=mx.int32)[None, :, None] * ds
        kpos = position - n_past * ds + mx.arange(history_frames, dtype=mx.int32)[None, None, :] * ds
        window = self._context_modes[chunk_size] if self.dual_mode else self.window_size
        allowed = self._attention_mask(qpos, kpos, chunk_size, window)

        if cache_valid is None:
            past_valid = mx.ones((valid.shape[0], n_past), dtype=mx.bool_)
        else:
            cv = mx.array(cache_valid, dtype=mx.int32).reshape(-1, 1) // ds
            past_valid = mx.arange(n_past, dtype=mx.int32)[None, :] >= (n_past - cv)
            past_valid = mx.broadcast_to(past_valid, (valid.shape[0], n_past))

        key_valid = mx.concatenate([past_valid, valid], axis=1)
        context = allowed & key_valid[:, None, :]

        table = self.rope_tables[RoPETable.key(qdim, self.max_seq_len)]
        positions = mx.arange(history_frames, dtype=mx.int32)
        if cache_valid is not None:
            positions = mx.maximum(positions - n_past + (cache_valid // ds), 0)
        cos, sin = table(positions)
        return context, cos, sin

    def _stream_layer(
        self,
        layer: ZapformerLayer,
        x: mx.array,
        cache: ZapformerLayerStreamState,
        state: EncoderStreamState,
        ds: int,
        valid: mx.array,
        geometry: Dict[Tuple[int, int, int], Tuple[mx.array, mx.array, mx.array]],
    ) -> mx.array:
        chunk_size = state.chunk_size
        position = state.position
        cache_len = state.left_context // ds
        cache_valid = state.valid

        original = x
        qk = x
        x = x + layer.feed_forward1(x)
        history_q = qk if cache.query is None else mx.concatenate([cache.query, qk], axis=1)
        history_v = x if cache.value is None else mx.concatenate([cache.value, x], axis=1)
        n_past = history_q.shape[1] - x.shape[1]

        key = (ds, n_past, layer.self_attn.qdim)
        if key not in geometry:
            geometry[key] = self._stream_geometry(
                layer.self_attn.qdim,
                x.shape[1],
                valid,
                position,
                cache_valid,
                chunk_size,
                ds,
                n_past,
                history_q.shape[1],
            )
        context, cos, sin = geometry[key]

        x = x + layer.self_attn(history_q, history_v, cos, sin, ~context, offset=n_past)
        cache.query = history_q[:, -cache_len:, :] if cache_len else history_q[:, :0, :]
        cache.value = history_v[:, -cache_len:, :] if cache_len else history_v[:, :0, :]

        if layer.conv_module is not None:
            x = x + layer.conv_module(
                x,
                valid,
                context,
                cache=cache,
                cache_len=cache_len,
                chunk_size=chunk_size // ds,
                position=position // ds,
                batched=False,
            )
        if layer.feed_forward2 is not None:
            x = x + layer.feed_forward2(x)
        return layer.norm(original + 0.25 * (x - original))

    def _forward_chunk(
        self,
        x: mx.array,
        encoded_len: mx.array,
        state: EncoderStreamState,
        lang_embedding: Optional[mx.array] = None,
    ) -> mx.array:
        valid_full = mx.arange(x.shape[1], dtype=mx.int32)[None, :] < encoded_len[:, None]
        geometry: Dict[Tuple[int, int, int], Tuple[mx.array, mx.array, mx.array]] = {}
        idx = 0
        for ds, stack in zip(self.downsampling_factor, self.encoders):
            if ds > 1:
                x = x * valid_full[:, :, None].astype(x.dtype)
            x = x.reshape(x.shape[0], -1, x.shape[-1] * ds)
            original = x
            x = stack.proj(x)
            bypass = stack.residual_scales[0] * x
            x = stack.input_scale * x
            valid_ds = valid_full[:, ::ds]
            for i, layer in enumerate(stack.layers):
                x = self._stream_layer(layer, x, state.layers[idx], state, ds, valid_ds, geometry)
                if self.language_film is not None and lang_embedding is not None:
                    x = self.language_film(x, idx, lang_embedding)
                bypass = bypass + stack.residual_scales[i + 1] * x
                idx += 1
            x = original + stack.proj(bypass, transpose=True)
            x = x.reshape(x.shape[0], -1, x.shape[-1] // ds)
        return self.out_norm(x)

    def _stream_forward(
        self,
        signal: mx.array,
        lengths: mx.array,
        state: EncoderStreamState,
        final: bool,
        lang_embedding: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array, EncoderStreamState]:
        size = self.subsampling_factor * state.chunk_size
        x, count = state.take_ready(signal, size, final, axis=2)
        if not count:
            return mx.zeros((1, self.feat_out, 0), dtype=signal.dtype), mx.zeros((1,), dtype=mx.int32), state
        pad_len = (-count) % size
        if pad_len:
            x = mx.pad(x, [(0, 0), (0, 0), (0, pad_len)])
        x, encoded_len = self.encoder_embed(x.transpose(0, 2, 1), mx.array([count], dtype=mx.int32), state)
        x = self._forward_chunk(x, encoded_len, state, lang_embedding)
        valid_out = int(encoded_len[0].item())
        x = x[:, :valid_out, :]
        state.position += x.shape[1]
        return x.transpose(0, 2, 1), encoded_len, state

    def _forward_batch(
        self,
        signal: mx.array,
        lengths: mx.array,
        chunk: int,
        left: int,
        lang_embedding: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        state = self.create_stream_state(chunk, left)
        multiple = self.subsampling_factor
        pad_t = (-signal.shape[-1]) % multiple
        x = mx.pad(signal, [(0, 0), (0, 0), (0, pad_t)]) if pad_t else signal
        x, lengths = self.encoder_embed(x.transpose(0, 2, 1), lengths, state)
        max_ds = max(self.downsampling_factor)
        pad_enc = (-x.shape[1]) % max_ds
        if pad_enc:
            x = mx.pad(x, [(0, 0), (0, pad_enc), (0, 0)])
        encoded = self._forward_chunk(x, lengths, state, lang_embedding)
        original = (signal.shape[-1] + self.subsampling_factor - 1) // self.subsampling_factor
        return encoded[:, :original, :].transpose(0, 2, 1), lengths

    def __call__(
        self,
        audio_signal: mx.array,
        length: mx.array,
        state: Optional[EncoderStreamState] = None,
        final: bool = False,
        chunk_size: Optional[int] = None,
        lang_embedding: Optional[mx.array] = None,
        left_context: int = 32,
    ):
        if state is not None:
            return self._stream_forward(audio_signal, length, state, final, lang_embedding)
        if chunk_size is not None and chunk_size > 0:
            return self._forward_batch(audio_signal, length, chunk_size, left_context, lang_embedding)

        chunk = -1 if self.dual_mode else self.chunk_size
        window = self._context_modes[chunk] if self.dual_mode else self.window_size

        x, length = self.encoder_embed(audio_signal.transpose(0, 2, 1), length)
        original = x.shape[1]
        max_ds = max(self.downsampling_factor)
        pad_t = (-original) % max_ds
        if pad_t:
            x = mx.pad(x, [(0, 0), (0, pad_t), (0, 0)])

        valid = mx.arange(x.shape[1], dtype=mx.int32)[None, :] < length[:, None]
        allowed = self._allowed(x.shape[1], chunk, window)
        layer_offset = 0
        for ds, qdim, stack in zip(self.downsampling_factor, self.qdims, self.encoders):
            if ds > 1:
                x = x * valid[:, :, None].astype(x.dtype)
            x = x.reshape(x.shape[0], -1, x.shape[-1] * ds)
            table = self.rope_tables[RoPETable.key(qdim, self.max_seq_len)]
            cos, sin = table(mx.arange(x.shape[1], dtype=mx.int32))
            hook = (
                (lambda value, index, off=layer_offset: self.language_film(value, off + index, lang_embedding))
                if self.language_film is not None and lang_embedding is not None
                else None
            )
            x = stack(
                x,
                cos,
                sin,
                valid[:, ::ds],
                allowed[::ds, ::ds],
                hook,
                chunk // ds if chunk > 0 else chunk,
            )
            layer_offset += len(stack.layers)
            x = x.reshape(x.shape[0], -1, x.shape[-1] // ds)

        return self.out_norm(x[:, :original, :]).transpose(0, 2, 1), length
