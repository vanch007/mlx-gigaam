"""High-level GigaAMModel, GigaAMStreaming, weight loading, and quantization in pure MLX."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import RevisionNotFoundError
from safetensors import safe_open

from .audio import SAMPLE_RATE, load_audio
from .config import GigaAMConfig
from .decoder import (
    CTCGreedyDecoding,
    CTCHead,
    DecoderStreamState,
    RNNTGreedyDecoding,
    RNNTHead,
    TranscriptionResult,
    Word,
    compute_frame_shift,
    frames_to_words,
    tokens_to_transcription,
)
from .encoder import EncoderStreamState, ZapformerEncoder
from .frontend import FeatureExtractor
from .language import LanguageEmbedding, LanguageFiLM, LanguageLateFusion
from .vad import GigaAMVAD, segment_audio

LONGFORM_THRESHOLD = 30 * SAMPLE_RATE

_DTYPE_MAP = {
    "float32": mx.float32,
    "fp32": mx.float32,
    "float16": mx.float16,
    "fp16": mx.float16,
    "bfloat16": mx.bfloat16,
    "bf16": mx.bfloat16,
}


def resolve_dtype(dtype: Union[str, mx.Dtype]) -> mx.Dtype:
    if isinstance(dtype, mx.Dtype):
        return dtype
    key = dtype.strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype!r}. Choose from {list(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


@dataclass
class Segment:
    text: str
    start: float
    end: float
    words: Optional[List[Word]] = None


@dataclass
class LongformTranscriptionResult:
    segments: List[Segment]

    @property
    def words(self) -> List[Word]:
        res: List[Word] = []
        for seg in self.segments:
            if seg.words:
                res.extend(seg.words)
        return res

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    def __str__(self) -> str:
        return self.text

    def __iter__(self):
        return iter(self.segments)

    def __len__(self) -> int:
        return len(self.segments)


def _cast_module_floats(module: nn.Module, target_dtype: mx.Dtype) -> None:
    """Cast all floating-point parameters of `module` to `target_dtype`."""
    params = module.parameters()
    flat = []

    def _walk(prefix: str, obj: Any) -> None:
        if isinstance(obj, mx.array):
            if mx.issubdtype(obj.dtype, mx.floating):
                flat.append((prefix, obj.astype(target_dtype)))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{prefix}.{k}" if prefix else str(k)
                _walk(p, v)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                p = f"{prefix}.{i}" if prefix else str(i)
                _walk(p, v)

    _walk("", params)
    if flat:
        module.load_weights(flat, strict=False)


class GigaAMModel(nn.Module):
    """Pure Apple Silicon MLX GigaAM-v4 and GigaAM-Multilingual-v2 ASR model."""

    def __init__(self, cfg: GigaAMConfig, model_dir: Path):
        super().__init__()
        self.cfg = cfg
        self.model_dir = model_dir
        self.preprocessor = FeatureExtractor(cfg.preprocessor)
        self.encoder = ZapformerEncoder(cfg.encoder)
        self.frame_shift_ms = (
            1000.0
            * self.preprocessor.hop_length
            * self.encoder.subsampling_factor
            / cfg.preprocessor.sample_rate
        )
        self.encoder_dtype: mx.Dtype = mx.float32
        self.default_language: Optional[str] = None

        self.language_embedding: Optional[LanguageEmbedding] = None
        self.language_fusion: Optional[LanguageLateFusion] = None
        self._init_language_conditioning(cfg)

        self.heads: Dict[str, Union[RNNTHead, CTCHead]] = {}
        self.decodings: Dict[str, Union[RNNTGreedyDecoding, CTCGreedyDecoding]] = {}
        for name in ("e2e", "raw"):
            if name not in cfg.heads:
                continue
            head_cfg = cfg.heads[name]
            dec_cfg = cfg.decodings[name]
            target = head_cfg.get("_target_", "")
            if target.endswith("RNNTHead") or "joint" in head_cfg:
                self.heads[name] = RNNTHead(head_cfg["decoder"], head_cfg["joint"])
                tok_path = dec_cfg.get("model_path")
                resolved_tok = str(model_dir / Path(tok_path).name) if tok_path else None
                self.decodings[name] = RNNTGreedyDecoding(
                    vocabulary=dec_cfg.get("vocabulary"),
                    model_path=resolved_tok,
                    max_symbols_per_step=int(dec_cfg.get("max_symbols_per_step", 10)),
                )
            else:
                self.heads[name] = CTCHead(
                    int(head_cfg["feat_in"]), int(head_cfg["num_classes"])
                )
                tok_path = dec_cfg.get("model_path")
                resolved_tok = str(model_dir / Path(tok_path).name) if tok_path else None
                self.decodings[name] = CTCGreedyDecoding(
                    vocabulary=dec_cfg.get("vocabulary", []),
                    model_path=resolved_tok,
                )

        self._vad: Optional[GigaAMVAD] = None
        self._stream: Optional["GigaAMStreaming"] = None

    def _init_language_conditioning(self, cfg: GigaAMConfig) -> None:
        cond = cfg.language_conditioning
        if not cond:
            return
        film_enabled = cond.get("film", {}).get("enabled", False)
        fusion_enabled = cond.get("late_fusion", {}).get("enabled", False)
        if not (film_enabled or fusion_enabled):
            return
        # Multilingual-v2 defaults to "auto" when language=None
        self.language_embedding = LanguageEmbedding(cond, default_auto=True)
        if film_enabled:
            self.encoder.language_film = LanguageFiLM(
                self.encoder.layer_dims,
                int(cond["embedding_dim"]),
                cond["film"],
            )
        if fusion_enabled:
            enc_hidden = int(cfg.heads["raw"]["joint"]["enc_hidden"])
            self.language_fusion = LanguageLateFusion(
                enc_hidden,
                int(cond["embedding_dim"]),
                cond["late_fusion"],
            )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        *,
        revision: str = "rnnt",
        dtype: Union[str, mx.Dtype] = "float32",
        quantize_bits: Optional[int] = None,
        group_size: int = 64,
        language: Optional[str] = None,
        local_files_only: bool = False,
    ) -> "GigaAMModel":
        local = Path(repo_or_path)
        if local.is_dir():
            model_dir = local
        else:
            try:
                model_dir = Path(
                    snapshot_download(
                        str(repo_or_path),
                        revision=revision,
                        local_files_only=local_files_only,
                    )
                )
            except RevisionNotFoundError:
                if revision == "main":
                    raise
                model_dir = Path(
                    snapshot_download(
                        str(repo_or_path),
                        revision="main",
                        local_files_only=local_files_only,
                    )
                )
        cfg = GigaAMConfig.from_json(model_dir / "config.json")
        model = cls(cfg, model_dir)
        if language is not None:
            model.default_language = language
        model.load_weights_from_safetensors(model_dir / "model.safetensors")

        target_dtype = resolve_dtype(dtype)
        model.set_encoder_dtype(target_dtype)
        if quantize_bits is not None:
            model.quantize(bits=quantize_bits, group_size=group_size)
        mx.eval(model.parameters())
        return model

    def set_encoder_dtype(self, dtype: Union[str, mx.Dtype]) -> None:
        target = resolve_dtype(dtype)
        self.encoder_dtype = target
        _cast_module_floats(self.encoder, target)
        # Keep language_film, language_embedding, language_fusion, and heads in float32
        if self.encoder.language_film is not None:
            _cast_module_floats(self.encoder.language_film, mx.float32)
        if self.language_embedding is not None:
            _cast_module_floats(self.language_embedding, mx.float32)
        if self.language_fusion is not None:
            _cast_module_floats(self.language_fusion, mx.float32)
        for head in self.heads.values():
            _cast_module_floats(head, mx.float32)

    def quantize(self, bits: int = 8, group_size: int = 64) -> None:
        """Quantize encoder nn.Linear layers (e.g. 8-bit) while keeping norms/conv/heads exact."""

        def predicate(path: str, module: nn.Module) -> bool:
            if not isinstance(module, nn.Linear):
                return False
            if "language_film" in path:
                return False
            in_dim = module.weight.shape[-1]
            return in_dim % group_size == 0

        nn.quantize(
            self.encoder,
            group_size=group_size,
            bits=bits,
            class_predicate=predicate,
        )

    def load_weights_from_safetensors(self, weights_path: str | Path) -> None:
        raw: Dict[str, mx.array] = {}
        with safe_open(str(weights_path), framework="numpy") as f:
            for k in f.keys():
                raw[k] = mx.array(f.get_tensor(k))

        # Strip outer "model." prefix if present
        stripped: Dict[str, mx.array] = {
            (k[6:] if k.startswith("model.") else k): v for k, v in raw.items()
        }

        fb = stripped.pop("preprocessor.featurizer.0.mel_scale.fb", None)
        win = stripped.pop("preprocessor.featurizer.0.spectrogram.window", None)
        self.preprocessor.load_buffers(fb, win)

        # Combine LSTM ih/hh biases
        lstm_prefixes = sorted(
            {
                k.rsplit(".", 1)[0]
                for k in stripped
                if ".decoder.lstm.weight_ih_l0" in k
            }
        )
        mapped: List[Tuple[str, mx.array]] = []
        consumed: set[str] = set()

        for pref in lstm_prefixes:
            w_ih = stripped[f"{pref}.weight_ih_l0"].astype(mx.float32)
            w_hh = stripped[f"{pref}.weight_hh_l0"].astype(mx.float32)
            b_ih = stripped[f"{pref}.bias_ih_l0"].astype(mx.float32)
            b_hh = stripped[f"{pref}.bias_hh_l0"].astype(mx.float32)
            mapped.append((f"{pref}.Wx", w_ih))
            mapped.append((f"{pref}.Wh", w_hh))
            mapped.append((f"{pref}.bias", b_ih + b_hh))
            consumed.update(
                {
                    f"{pref}.weight_ih_l0",
                    f"{pref}.weight_hh_l0",
                    f"{pref}.bias_ih_l0",
                    f"{pref}.bias_hh_l0",
                }
            )

        for k, v in stripped.items():
            if k in consumed:
                continue
            # Ignore duplicated per-stack rope_bank tables; load shared top-level table
            if ".encoders." in k and ".rope_bank.tables." in k:
                continue

            if k.startswith("encoder.encoder."):
                new_k = "encoder." + k.removeprefix("encoder.encoder.")
                new_k = new_k.replace("rope_bank.tables.", "rope_tables.")
                if ".conv_module.depthwise_conv.weight" in new_k:
                    v = v.transpose(0, 2, 1)  # (out, in, k) -> (out, k, in)
                elif ".conv_module.out_proj.weight" in new_k or ".conv_module.out_proj.bias" in new_k:
                    new_k = new_k.replace(".conv_module.out_proj.", ".conv_module.out_proj.linear.")
                mapped.append((new_k, v))
            elif k.startswith("encoder.encoder_embed."):
                if (
                    ".conv1.weight" in k
                    or ".conv2.weight" in k
                    or ".conv3.weight" in k
                    or ".depthwise_conv.weight" in k
                    or ".pointwise_conv1.weight" in k
                    or ".pointwise_conv2.weight" in k
                ):
                    v = v.transpose(0, 2, 3, 1)  # (out, in, kH, kW) -> (out, kH, kW, in)
                mapped.append((k, v))
            elif k.startswith("encoder.language_film."):
                # Avoid numeric dict keys ("3") that mlx.utils.tree_unflatten treats as list indices
                parts = k.split(".")
                if len(parts) >= 5 and parts[3].isdigit():
                    parts[3] = f"layer_{parts[3]}"
                mapped.append((".".join(parts), v.astype(mx.float32)))
            elif k.startswith("language_embedding."):
                mapped.append((k, v.astype(mx.float32)))
            elif k.startswith("language_fusion.kernel.0."):
                new_k = k.replace("language_fusion.kernel.0.", "language_fusion.fc1.")
                mapped.append((new_k, v.astype(mx.float32)))
            elif k.startswith("language_fusion.kernel.3."):
                new_k = k.replace("language_fusion.kernel.3.", "language_fusion.fc2.")
                mapped.append((new_k, v.astype(mx.float32)))
            elif k.startswith("heads."):
                if ".joint.joint_net.1." in k:
                    new_k = k.replace(".joint.joint_net.1.", ".joint.out.")
                elif ".decoder_layers.0." in k:
                    new_k = k.replace(".decoder_layers.0.", ".conv.")
                    if new_k.endswith(".weight"):
                        v = v.transpose(0, 2, 1)
                else:
                    new_k = k
                mapped.append((new_k, v.astype(mx.float32)))
            else:
                raise KeyError(f"Unrecognized weight key: {k}")

        self.load_weights(mapped, strict=True)
        mx.eval(self.parameters())

    @property
    def vad(self) -> GigaAMVAD:
        if self._vad is None:
            weights_path = self.model_dir / "vad.safetensors"
            config_path = self.model_dir / "vad_config.json"
            if not weights_path.is_file() or not config_path.is_file():
                raise FileNotFoundError(
                    f"Missing vad.safetensors or vad_config.json in {self.model_dir}"
                )
            self._vad = GigaAMVAD.from_pretrained(weights_path, config_path)
        return self._vad

    def encode_language(self, language: Any, batch_size: int = 1) -> Optional[mx.array]:
        if self.language_embedding is None:
            return None
        lang = self.default_language if language is None else language
        return self.language_embedding(lang, batch_size)

    def forward_features(
        self,
        features: mx.array,
        feature_lengths: mx.array,
        language: Any = None,
        future_context_ms: Optional[int] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Run encoder + optional language conditioning directly on mel features `(B, 64, T)`."""
        embedding = self.encode_language(language, features.shape[0])
        kwargs: Dict[str, Any] = {}
        if embedding is not None:
            kwargs["lang_embedding"] = embedding
        if future_context_ms:
            ctx = {c.future_context_ms: c for c in self.cfg.streaming_contexts}[future_context_ms]
            kwargs["chunk_size"] = int(future_context_ms / self.frame_shift_ms)
            kwargs["left_context"] = int(ctx.left_context)

        encoded, lengths = self.encoder(features.astype(self.encoder_dtype), feature_lengths, **kwargs)
        if self.language_fusion is not None and embedding is not None:
            encoded = self.language_fusion(encoded, embedding)
        return encoded, lengths

    def __call__(
        self,
        wav: mx.array,
        wav_lengths: mx.array,
        language: Any = None,
        *,
        future_context_ms: Optional[int] = None,
    ) -> Tuple[mx.array, mx.array]:
        features, feature_lengths = self.preprocessor(wav, wav_lengths)
        return self.forward_features(
            features,
            feature_lengths,
            language=language,
            future_context_ms=future_context_ms,
        )

    def prepare_wav(
        self, audio: Union[str, Path, np.ndarray], max_samples: Optional[int] = None
    ) -> Tuple[mx.array, mx.array]:
        wav_np = load_audio(audio, sample_rate=self.preprocessor.sample_rate)
        if max_samples is not None and len(wav_np) > max_samples:
            raise ValueError("Audio exceeds 30 seconds. Use transcribe_longform(...).")
        wav = mx.array(wav_np, dtype=mx.float32)[None, :]
        length = mx.array([len(wav_np)], dtype=mx.int32)
        return wav, length

    def embed_audio(
        self, audio: Union[str, Path, np.ndarray], language: Any = None
    ) -> Tuple[mx.array, mx.array]:
        wav, length = self.prepare_wav(audio)
        encoded, enc_len = self(wav, length, language=language)
        mx.eval(encoded, enc_len)
        return encoded, enc_len

    def _decode_head(
        self,
        head: Union[RNNTHead, CTCHead],
        decoding: Union[RNNTGreedyDecoding, CTCGreedyDecoding],
        encoded: mx.array,
        encoded_lengths: mx.array,
        wav_lengths: Optional[mx.array] = None,
        word_timestamps: bool = False,
    ) -> List[Tuple[str, Optional[List[Word]]]]:
        encoded_f32 = encoded.astype(mx.float32)
        decoded = decoding.decode(head, encoded_f32, encoded_lengths)  # type: ignore[arg-type]
        if not word_timestamps:
            return [(text, None) for text, _, _ in decoded]
        assert wav_lengths is not None
        return [
            (
                text,
                frames_to_words(
                    decoding.tokenizer,
                    tokens,
                    frames,
                    compute_frame_shift(int(wav_lengths[i].item()), int(encoded_lengths[i].item())),
                ),
            )
            for i, (text, tokens, frames) in enumerate(decoded)
        ]

    def transcribe(
        self,
        audio: Union[str, Path, np.ndarray],
        word_timestamps: bool = False,
        *,
        language: Any = None,
        future_context_ms: Optional[int] = None,
    ) -> Dict[str, TranscriptionResult]:
        wav, lengths = self.prepare_wav(audio, max_samples=LONGFORM_THRESHOLD)
        encoded, encoded_lengths = self(
            wav, lengths, language=language, future_context_ms=future_context_ms
        )
        mx.eval(encoded, encoded_lengths)
        out: Dict[str, TranscriptionResult] = {}
        for name, head in self.heads.items():
            items = self._decode_head(
                head,
                self.decodings[name],
                encoded,
                encoded_lengths,
                lengths,
                word_timestamps,
            )
            out[name] = TranscriptionResult(text=items[0][0], words=items[0][1])
        return out

    def transcribe_longform(
        self,
        audio: Union[str, Path, np.ndarray],
        word_timestamps: bool = False,
        *,
        language: Any = None,
        future_context_ms: Optional[int] = None,
        batch_size: int = 16,
        merge_gap: float = 0.7,
        pad: float = 0.2,
        strict_limit_duration: float = 30.0,
        vad_batch_size: int = 32,
        threshold: float = 0.5,
        neg_threshold: float = 0.35,
        min_speech_duration: float = 0.1,
        min_silence_duration: float = 0.1,
    ) -> Dict[str, LongformTranscriptionResult]:
        segments, boundaries = segment_audio(
            audio,
            self.vad,
            sr=self.preprocessor.sample_rate,
            merge_gap=merge_gap,
            pad=pad,
            strict_limit_duration=strict_limit_duration,
            vad_batch_size=vad_batch_size,
            threshold=threshold,
            neg_threshold=neg_threshold,
            min_speech_duration=min_speech_duration,
            min_silence_duration=min_silence_duration,
        )
        result_segments: Dict[str, List[Segment]] = {name: [] for name in self.heads}
        if not segments:
            return {
                name: LongformTranscriptionResult(segments=items)
                for name, items in result_segments.items()
            }

        for start_idx in range(0, len(segments), batch_size):
            batch_segs = segments[start_idx : start_idx + batch_size]
            lens = [len(s) for s in batch_segs]
            max_l = max(lens)
            wav_pad = np.zeros((len(batch_segs), max_l), dtype=np.float32)
            for bi, seg in enumerate(batch_segs):
                wav_pad[bi, : len(seg)] = seg
            wav_mx = mx.array(wav_pad, dtype=mx.float32)
            len_mx = mx.array(lens, dtype=mx.int32)
            encoded, enc_lens = self(
                wav_mx, len_mx, language=language, future_context_ms=future_context_ms
            )
            mx.eval(encoded, enc_lens)

            for name, head in self.heads.items():
                decoded = self._decode_head(
                    head,
                    self.decodings[name],
                    encoded,
                    enc_lens,
                    len_mx,
                    word_timestamps,
                )
                for offset, (text, words) in enumerate(decoded):
                    seg_start, seg_end = boundaries[start_idx + offset]
                    shifted_words = (
                        [
                            Word(
                                text=w.text,
                                start=round(w.start + seg_start, 3),
                                end=round(w.end + seg_start, 3),
                            )
                            for w in (words or [])
                        ]
                        if word_timestamps
                        else None
                    )
                    result_segments[name].append(
                        Segment(text=text, start=seg_start, end=seg_end, words=shifted_words)
                    )

        return {
            name: LongformTranscriptionResult(segments=items)
            for name, items in result_segments.items()
        }

    def create_stream(
        self,
        future_context_ms: Optional[int] = None,
        *,
        word_timestamps: bool = False,
        language: Any = None,
    ) -> "GigaAMStreaming":
        return GigaAMStreaming(
            self,
            future_context_ms=future_context_ms,
            language=language,
            word_timestamps=word_timestamps,
        )


class GigaAMStreaming:
    """Stateful chunked streaming transcriber for 160ms / 320ms / 640ms future context."""

    def __init__(
        self,
        model: GigaAMModel,
        future_context_ms: Optional[int] = None,
        language: Any = None,
        word_timestamps: bool = False,
    ):
        self.model = model
        self._language = language
        self.word_timestamps = word_timestamps
        self._decoders = {
            name: (model.heads[name], model.decodings[name]) for name in model.heads
        }
        self._contexts = {
            c.future_context_ms: c for c in model.cfg.streaming_contexts
        }
        self.sample_rate = model.preprocessor.sample_rate
        self._nfft = model.preprocessor.n_fft
        self._hop = model.preprocessor.hop_length
        self._frame_ms = model.frame_shift_ms
        self._configure_context(
            max(self._contexts) if future_context_ms is None else future_context_ms
        )
        self.reset_state()

    @property
    def future_context_ms(self) -> int:
        return int(self._chunk_size * self._frame_ms)

    @property
    def supported_future_context_ms(self) -> Tuple[int, ...]:
        return tuple(sorted(self._contexts))

    def _configure_context(self, value: int) -> None:
        if value not in self._contexts:
            raise ValueError(
                f"Unsupported future_context_ms={value}. Supported: {self.supported_future_context_ms}"
            )
        ctx = self._contexts[value]
        self._chunk_size = int(value / self._frame_ms)
        self._left_context = ctx.left_context

    def set_future_context_ms(self, value: int) -> None:
        self._configure_context(value)
        self.reset_state()

    def set_language(self, language: Any) -> None:
        self._language = language
        self.reset_state()

    def reset_state(self) -> None:
        self.encoder_state: EncoderStreamState = self.model.encoder.create_stream_state(
            self._chunk_size, self._left_context
        )
        self.decoder_states: Dict[str, DecoderStreamState] = {
            name: DecoderStreamState() for name in self._decoders
        }
        self._lang_embedding = self.model.encode_language(self._language, 1)
        if self._lang_embedding is not None:
            mx.eval(self._lang_embedding)
        self._wave: Optional[np.ndarray] = None
        self._samples = 0
        self._finished = False

    def _extract_packet_features(self, waveform: Union[np.ndarray, mx.array]) -> mx.array:
        wav_np = np.asarray(waveform, dtype=np.float32).reshape(-1)
        self._samples += len(wav_np)
        self._wave = wav_np if self._wave is None else np.concatenate([self._wave, wav_np])
        frames = max(0, (len(self._wave) - self._nfft) // self._hop + 1)
        if not frames:
            return mx.zeros((1, self.model.preprocessor.n_mels, 0), dtype=mx.float32)
        count = (frames - 1) * self._hop + self._nfft
        chunk_mx = mx.array(self._wave[:count], dtype=mx.float32)[None, :]
        feats, _ = self.model.preprocessor(chunk_mx, mx.array([count], dtype=mx.int32))
        self._wave = self._wave[frames * self._hop :].copy()
        return feats

    def transcribe_partial(
        self, waveform: Union[np.ndarray, mx.array], final: bool = False
    ) -> Dict[str, TranscriptionResult]:
        if self._finished:
            return {
                name: TranscriptionResult("", [] if self.word_timestamps else None)
                for name in self._decoders
            }
        features = self._extract_packet_features(waveform)
        lengths = mx.array([features.shape[-1]], dtype=mx.int32)
        encoded, _, self.encoder_state = self.model.encoder(
            features.astype(self.model.encoder_dtype),
            lengths,
            state=self.encoder_state,
            final=final,
            lang_embedding=self._lang_embedding,
        )
        if self.model.language_fusion is not None and self._lang_embedding is not None and encoded.shape[-1] > 0:
            encoded = self.model.language_fusion(encoded, self._lang_embedding)
        mx.eval(encoded)

        if encoded.shape[-1] > 0:
            enc_f32 = encoded.astype(mx.float32)
            enc_len = mx.array([enc_f32.shape[-1]], dtype=mx.int32)
            for name, (head, decoding) in self._decoders.items():
                decoding.decode(head, enc_f32, enc_len, [self.decoder_states[name]])  # type: ignore[arg-type]

        return self._publish_packet(final)

    def _publish_packet(self, final: bool) -> Dict[str, TranscriptionResult]:
        self._finished = final
        pieces: Dict[str, TranscriptionResult] = {}
        for name, (_, decoding) in self._decoders.items():
            pieces[name] = self._publish(
                decoding.tokenizer, self.decoder_states[name], final
            )
        return pieces

    def _publish(
        self, tokenizer: Any, state: DecoderStreamState, final: bool
    ) -> TranscriptionResult:
        count = len(state.tokens)
        if self.word_timestamps and not final:
            for index in range(count - 1, -1, -1):
                piece = tokenizer.id_to_str(state.tokens[index])
                if piece == " " or piece.startswith("▁"):
                    count = index + 1 if piece == " " else index
                    break
            else:
                count = 0

        result = tokens_to_transcription(
            tokenizer,
            state.tokens[:count],
            state.frames[:count],
            self._frame_ms / 1000.0 if self.word_timestamps else None,
        )
        if result.words is not None:
            result.words = result.words[state.published_words :]
            state.published_words += len(result.words)
            if final:
                for word in result.words:
                    word.end = min(word.end, self._samples / self.sample_rate)
        elif not final:
            result.text = result.text.rstrip("\ufffd")
        text = result.text
        result.text = text[len(state.published) :]
        state.published = text
        return result

    def flush(self) -> Dict[str, TranscriptionResult]:
        return self.transcribe_partial(np.zeros((0,), dtype=np.float32), final=True)
