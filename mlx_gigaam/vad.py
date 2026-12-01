"""Pure MLX Conformer VAD (vad.safetensors) and longform audio segmentation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from .audio import SAMPLE_RATE, load_audio
from .config import PreprocessorConfig
from .frontend import FeatureExtractor


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_rotary_pos_emb(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> Tuple[mx.array, mx.array]:
    # q, k have shape (T, B, H, D_k); cos, sin have shape (T, 1, 1, D_k)
    t = q.shape[0]
    cos_t = cos[:t].astype(q.dtype)
    sin_t = sin[:t].astype(q.dtype)
    return (
        q * cos_t + _rotate_half(q) * sin_t,
        k * cos_t + _rotate_half(k) * sin_t,
    )


class VADStridingSubsampling(nn.Module):
    def __init__(
        self,
        kernel_size: int,
        subsampling_factor: int,
        feat_in: int,
        conv_channels: int,
    ):
        super().__init__()
        self._sampling_num = int(math.log2(subsampling_factor))
        self._stride = 2
        self._kernel_size = kernel_size
        self._padding = (kernel_size - 1) // 2

        convs: List[nn.Conv1d] = []
        in_ch = feat_in
        for _ in range(self._sampling_num):
            convs.append(
                nn.Conv1d(
                    in_channels=in_ch,
                    out_channels=conv_channels,
                    kernel_size=kernel_size,
                    stride=self._stride,
                    padding=self._padding,
                )
            )
            in_ch = conv_channels
        self.convs = convs

    def calc_output_length(self, lengths: mx.array, num_stages: Optional[int] = None) -> mx.array:
        stages = self._sampling_num if num_stages is None else num_stages
        add_pad = 2 * self._padding - self._kernel_size
        cur = lengths.astype(mx.float32)
        for _ in range(stages):
            cur = mx.floor((cur + add_pad) / self._stride + 1.0)
        return cur.astype(mx.int32)

    @staticmethod
    def _mask_time(x: mx.array, lengths: mx.array) -> mx.array:
        # x is NLC: (B, T, C)
        mask = mx.arange(x.shape[1], dtype=mx.int32)[None, :] < lengths[:, None]
        return x * mask[:, :, None].astype(x.dtype)

    def __call__(self, x: mx.array, lengths: mx.array) -> Tuple[mx.array, mx.array]:
        # x comes in as (B, T, feat_in)
        cur_len = lengths
        x = self._mask_time(x, cur_len)
        for conv in self.convs:
            x = nn.relu(conv(x))
            cur_len = self.calc_output_length(cur_len, 1)
            x = self._mask_time(x, cur_len)
        return x, cur_len


class VADRotaryAttention(nn.Module):
    def __init__(self, n_head: int, n_feat: int):
        super().__init__()
        self.h = n_head
        self.d_k = n_feat // n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)

    def __call__(
        self,
        x: mx.array,
        pos_emb: Tuple[mx.array, mx.array],
        keep_mask: Optional[mx.array] = None,
    ) -> mx.array:
        b, t, _ = x.shape
        q_in = x.transpose(1, 0, 2).reshape(t, b, self.h, self.d_k)
        k_in = q_in
        cos, sin = pos_emb
        q_rot, k_rot = _apply_rotary_pos_emb(q_in, k_in, cos, sin)
        q_proj_in = q_rot.reshape(t, b, self.h * self.d_k).transpose(1, 0, 2)
        k_proj_in = k_rot.reshape(t, b, self.h * self.d_k).transpose(1, 0, 2)

        q = self.linear_q(q_proj_in).reshape(b, t, self.h, self.d_k).transpose(0, 2, 1, 3)
        k = self.linear_k(k_proj_in).reshape(b, t, self.h, self.d_k).transpose(0, 2, 1, 3)
        v = self.linear_v(x).reshape(b, t, self.h, self.d_k).transpose(0, 2, 1, 3)

        attn_mask = None
        if keep_mask is not None:
            attn_mask = keep_mask[:, None, :, :]
            all_bad = ~mx.any(attn_mask, axis=-1, keepdims=True)
            attn_mask = attn_mask | all_bad

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.d_k ** -0.5, mask=attn_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.h * self.d_k)
        return self.linear_out(out)


class VADConformerConvolution(nn.Module):
    def __init__(self, d_model: int, kernel_size: int):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
        )
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)

    def __call__(self, x: mx.array, pad_mask: Optional[mx.array] = None) -> mx.array:
        # x is NLC: (B, T, C)
        pw1 = self.pointwise_conv1(x)
        a, b = mx.split(pw1, 2, axis=-1)
        x = a * mx.sigmoid(b)  # GLU along channel axis
        if pad_mask is not None:
            x = mx.where(pad_mask[:, :, None], mx.zeros_like(x), x)
        x = self.depthwise_conv(x)
        x = nn.silu(self.norm(x))
        return self.pointwise_conv2(x)


class VADConformerFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear2(nn.silu(self.linear1(x)))


class VADConformerLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        conv_kernel_size: int,
    ):
        super().__init__()
        self.fc_factor = 0.5
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = VADConformerFeedForward(d_model, d_ff)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = VADRotaryAttention(n_heads, d_model)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = VADConformerConvolution(d_model, conv_kernel_size)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = VADConformerFeedForward(d_model, d_ff)
        self.norm_out = nn.LayerNorm(d_model)

    def __call__(
        self,
        x: mx.array,
        pos_emb: Tuple[mx.array, mx.array],
        keep_mask: Optional[mx.array] = None,
        pad_mask: Optional[mx.array] = None,
    ) -> mx.array:
        residual = x
        residual = residual + self.feed_forward1(self.norm_feed_forward1(x)) * self.fc_factor
        residual = residual + self.self_attn(
            self.norm_self_att(residual), pos_emb, keep_mask=keep_mask
        )
        residual = residual + self.conv(self.norm_conv(residual), pad_mask=pad_mask)
        residual = residual + self.feed_forward2(self.norm_feed_forward2(residual)) * self.fc_factor
        return self.norm_out(residual)


class GigaAMVAD(nn.Module):
    """Pure MLX Conformer VAD matching `vad.safetensors` & `vad_config.json`."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        pre_cfg = PreprocessorConfig.from_dict(cfg["preprocessor"])
        self.preprocessor = FeatureExtractor(pre_cfg)

        enc_cfg = cfg["encoder"]
        d_model = int(enc_cfg["d_model"])
        n_heads = int(enc_cfg["n_heads"])
        n_layers = int(enc_cfg["n_layers"])
        ff_exp = int(enc_cfg["ff_expansion_factor"])
        conv_k = int(enc_cfg["conv_kernel_size"])
        sub_factor = int(enc_cfg["subsampling_factor"])
        subs_k = int(enc_cfg["subs_kernel_size"])
        feat_in = int(enc_cfg["feat_in"])
        self.pos_emb_max_len = int(enc_cfg.get("pos_emb_max_len", 10000))
        self.subsampling_factor = sub_factor
        self.window_sec = float(cfg["vad"]["window_sec"])
        self.step_sec = sub_factor * self.preprocessor.hop_length / SAMPLE_RATE

        self.pre_encode = VADStridingSubsampling(subs_k, sub_factor, feat_in, d_model)
        self.layers = [
            VADConformerLayer(d_model, d_model * ff_exp, n_heads, conv_k)
            for _ in range(n_layers)
        ]
        self.head = nn.Conv1d(d_model, int(cfg["head"]["num_classes"]), kernel_size=1)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (self.pos_emb_max_len ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
        t = mx.arange(self.pos_emb_max_len, dtype=mx.float32)
        freqs = t[:, None] * inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        self._cos = mx.cos(emb)[:, None, None, :]
        self._sin = mx.sin(emb)[:, None, None, :]

    @classmethod
    def from_pretrained(cls, weights_path: str | Path, config_path: str | Path) -> "GigaAMVAD":
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        vad = cls(cfg)
        vad.load_weights_from_safetensors(weights_path)
        return vad

    def load_weights_from_safetensors(self, weights_path: str | Path) -> None:
        raw: Dict[str, mx.array] = {}
        with safe_open(str(weights_path), framework="numpy") as f:
            for k in f.keys():
                raw[k] = mx.array(f.get_tensor(k))

        fb = raw.pop("preprocessor.featurizer.0.mel_scale.fb", None)
        win = raw.pop("preprocessor.featurizer.0.spectrogram.window", None)
        self.preprocessor.load_buffers(fb, win)

        mapped: List[Tuple[str, mx.array]] = []
        for k, v in raw.items():
            if k.startswith("encoder.pre_encode.conv."):
                parts = k.split(".")
                pt_idx = int(parts[3])
                mlx_idx = pt_idx // 2  # PyTorch Sequential has Conv1d at 0, 2 (ReLU at 1, 3)
                param = parts[4]
                if param == "weight":
                    v = v.transpose(0, 2, 1)  # (out, in, k) -> (out, k, in)
                mapped.append((f"pre_encode.convs.{mlx_idx}.{param}", v))
            elif k.startswith("encoder.layers."):
                # Map batch_norm -> norm, Conv1d weights transposed (out, k, in)
                new_k = k.removeprefix("encoder.")
                new_k = new_k.replace(".conv.batch_norm.", ".conv.norm.")
                if (
                    ".conv.pointwise_conv1.weight" in new_k
                    or ".conv.depthwise_conv.weight" in new_k
                    or ".conv.pointwise_conv2.weight" in new_k
                ):
                    v = v.transpose(0, 2, 1)
                mapped.append((new_k, v))
            elif k.startswith("head.decoder_layers.0."):
                param = k.rsplit(".", 1)[-1]
                if param == "weight":
                    v = v.transpose(0, 2, 1)
                mapped.append((f"head.{param}", v))
            else:
                raise KeyError(f"Unexpected VAD key: {k}")

        self.load_weights(mapped, strict=True)
        mx.eval(self.parameters())

    def __call__(self, features: mx.array, lengths: mx.array) -> mx.array:
        # features: (B, 64, T_mel) -> pre_encode expects (B, T_mel, 64)
        x, out_lens = self.pre_encode(features.transpose(0, 2, 1), lengths)
        max_len = x.shape[1]
        pos_emb = (self._cos[:max_len], self._sin[:max_len])
        valid = mx.arange(max_len, dtype=mx.int32)[None, :] < out_lens[:, None]
        keep_mask = (valid[:, :, None] & valid[:, None, :]) if x.shape[0] > 1 else None
        pad_mask = ~valid
        for layer in self.layers:
            x = layer(x, pos_emb, keep_mask=keep_mask, pad_mask=pad_mask)
        logits = self.head(x)[:, :, 0]  # (B, T_enc)
        return logits

    def speech_probs(self, audio: np.ndarray, batch_size: int = 32) -> np.ndarray:
        hop = self.preprocessor.hop_length
        n_fft = self.preprocessor.n_fft
        subsampling = self.subsampling_factor
        step_samples = subsampling * hop
        min_samples = n_fft // 2 + 1 if self.preprocessor.center else n_fft
        if len(audio) < min_samples:
            return np.zeros((0,), dtype=np.float32)

        audio_mx = mx.array(audio, dtype=mx.float32)
        frames = int(self.preprocessor.out_len(mx.array([len(audio)], dtype=mx.int32))[0].item())

        def feature_frames(start: int, count: int) -> mx.array:
            s0 = start * hop
            sc = (count - 1) * hop + n_fft
            chunk = audio_mx[s0 : s0 + sc][None, :]
            feats, _ = self.preprocessor(chunk, mx.array([sc], dtype=mx.int32))
            return feats

        window_steps = round(self.window_sec * SAMPLE_RATE / step_samples)
        window = window_steps * subsampling
        complete, tail_frames = divmod(frames, window)
        probs: List[np.ndarray] = []

        for begin in range(0, complete, batch_size):
            start = begin * window
            count = min(batch_size, complete - begin) * window
            feats = feature_frames(start, count)  # (1, 64, count)
            batch = feats[0].reshape(feats.shape[1], -1, window).transpose(1, 0, 2)  # (N_win, 64, window)
            lens = mx.full((batch.shape[0],), window, dtype=mx.int32)
            p = mx.sigmoid(self(batch, lens)).reshape(-1)
            mx.eval(p)
            probs.append(np.asarray(p, dtype=np.float32))

        if tail_frames:
            tail = feature_frames(complete * window, tail_frames)
            lens = mx.array([tail.shape[-1]], dtype=mx.int32)
            p = mx.sigmoid(self(tail, lens))[0]
            mx.eval(p)
            probs.append(np.asarray(p, dtype=np.float32))

        return np.concatenate(probs) if probs else np.zeros((0,), dtype=np.float32)


def speech_timestamps(
    probs: np.ndarray,
    step_sec: float,
    duration: float,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration: float = 0.1,
    min_silence_duration: float = 0.1,
) -> List[Tuple[float, float]]:
    min_silence_steps = math.ceil(min_silence_duration / step_sec - 1e-9)
    steps_per_sec = 1.0 / step_sec
    speeches: List[Tuple[float, float]] = []
    triggered = False
    start = 0
    temp_end: Optional[int] = None

    for step, prob in enumerate(probs.tolist()):
        if prob >= threshold:
            temp_end = None
            if not triggered:
                triggered = True
                start = step
            continue
        if prob < neg_threshold and triggered:
            if temp_end is None:
                temp_end = step
            if step - temp_end + 1 < min_silence_steps:
                continue
            if (temp_end - start) * step_sec > min_speech_duration:
                speeches.append((start / steps_per_sec, temp_end / steps_per_sec))
            temp_end = None
            triggered = False

    if triggered and duration - start / steps_per_sec > min_speech_duration:
        speeches.append((start / steps_per_sec, duration))
    return speeches


def _min_prob_cuts(
    start: float,
    end: float,
    probs: np.ndarray,
    steps_per_sec: float,
    limit: float,
    margin: float,
) -> List[float]:
    if end - start <= limit:
        return []
    parts = math.ceil((end - start) / limit)
    steps = [
        k
        for k in range(
            math.ceil((start + margin) * steps_per_sec - 1e-9),
            math.ceil((end - margin) * steps_per_sec - 1e-9),
        )
        if math.ceil((k / steps_per_sec - start) / limit)
        + math.ceil((end - k / steps_per_sec) / limit)
        == parts
    ]
    if not steps:
        return [start + (end - start) * q / parts for q in range(1, parts)]
    cut = min(steps, key=lambda k: probs[k]) / steps_per_sec
    return [
        *_min_prob_cuts(start, cut, probs, steps_per_sec, limit, margin),
        cut,
        *_min_prob_cuts(cut, end, probs, steps_per_sec, limit, margin),
    ]


def segment_audio(
    audio_or_path: str | Path | np.ndarray,
    vad: GigaAMVAD,
    sr: int = SAMPLE_RATE,
    merge_gap: float = 0.7,
    pad: float = 0.2,
    strict_limit_duration: float = 30.0,
    vad_batch_size: int = 32,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration: float = 0.1,
    min_silence_duration: float = 0.1,
) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    audio = load_audio(audio_or_path, sample_rate=sr)
    probs = vad.speech_probs(audio, batch_size=vad_batch_size)
    step_sec = vad.step_sec
    total = len(audio) / sr
    speech = speech_timestamps(
        probs,
        step_sec,
        total,
        threshold,
        neg_threshold,
        min_speech_duration,
        min_silence_duration,
    )
    inner = strict_limit_duration - max(2 * pad, merge_gap) - 0.001
    margin = 0.1 * strict_limit_duration
    segs: List[Tuple[float, float]] = []
    for start, end in speech:
        cuts = _min_prob_cuts(start, end, probs, 1.0 / step_sec, inner, margin)
        edges = [start, *cuts, end]
        segs.extend(zip(edges, edges[1:]))

    groups: List[List[int]] = []
    for q in range(len(segs)):
        if groups and segs[q][0] - segs[q - 1][1] <= merge_gap + 1e-9:
            groups[-1][1] = q
        else:
            groups.append([q, q])

    boundaries: List[Tuple[float, float]] = []
    for i, j in groups:
        start = max(0.0, segs[i][0] - pad)
        end = min(total, segs[j][1] + pad)
        k = i
        while end - start > strict_limit_duration + 1e-9:
            cands = []
            for m in range(k, j):
                mid = (segs[m][1] + segs[m + 1][0]) / 2.0
                if mid - start > strict_limit_duration + 1e-9:
                    break
                cands.append((segs[m + 1][0] - segs[m][1], mid, m))
            _, mid, m = max(cands)
            boundaries.append((start, mid))
            start, k = mid, m + 1
        boundaries.append((start, end))

    segments = [audio[round(s * sr) : round(e * sr)] for s, e in boundaries]
    return segments, boundaries
