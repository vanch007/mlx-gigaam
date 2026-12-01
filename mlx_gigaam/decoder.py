"""RNN-T and CTC heads, greedy decoders, SentencePiece tokenizer, and word timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from sentencepiece import SentencePieceProcessor

from .audio import SAMPLE_RATE


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class TranscriptionResult:
    text: str
    words: Optional[List[Word]] = None

    def __str__(self) -> str:
        return self.text


class Tokenizer:
    """SentencePiece or character-level vocabulary tokenizer."""

    def __init__(self, vocab: List[str], model_path: Optional[str] = None):
        self.charwise = model_path is None
        if self.charwise:
            self.vocab = vocab
            self.model = None
        else:
            self.vocab = []
            self.model = SentencePieceProcessor()
            self.model.load(str(model_path))

    def decode(self, tokens: List[int]) -> str:
        if self.charwise:
            return "".join(self.vocab[tok] for tok in tokens)
        assert self.model is not None
        return self.model.decode(tokens)

    def __len__(self) -> int:
        if self.charwise:
            return len(self.vocab)
        assert self.model is not None
        return len(self.model)

    def id_to_str(self, token_id: int) -> str:
        if self.charwise:
            return self.vocab[token_id]
        assert self.model is not None
        return self.model.IdToPiece(token_id)


def compute_frame_shift(audio_length_samples: int, seq_len: int) -> float:
    return audio_length_samples / SAMPLE_RATE / seq_len


def frames_to_words(
    tokenizer: Tokenizer,
    token_ids: List[int],
    token_frames: List[int],
    frame_shift: float,
) -> List[Word]:
    words: List[Word] = []
    current_chars: List[str] = []
    current_frames: List[int] = []

    def commit() -> None:
        if not current_chars:
            return
        text = "".join(current_chars).strip()
        if not text:
            current_chars.clear()
            current_frames.clear()
            return
        start = current_frames[0] * frame_shift
        end = (current_frames[-1] + 1) * frame_shift
        words.append(Word(text=text, start=start, end=end))
        current_chars.clear()
        current_frames.clear()

    for token_id, frame in zip(token_ids, token_frames):
        piece = tokenizer.id_to_str(token_id)
        if piece.startswith("▁"):
            commit()
            piece = piece[1:]
        elif piece == " ":
            commit()
            continue
        current_chars.append(piece)
        current_frames.append(frame)
    commit()
    return words


def tokens_to_transcription(
    tokenizer: Tokenizer,
    token_ids: List[int],
    token_frames: List[int],
    frame_shift: Optional[float] = None,
) -> TranscriptionResult:
    return TranscriptionResult(
        text=tokenizer.decode(token_ids),
        words=(
            frames_to_words(tokenizer, token_ids, token_frames, frame_shift)
            if frame_shift is not None
            else None
        ),
    )


class CTCHead(nn.Module):
    def __init__(self, feat_in: int, num_classes: int):
        super().__init__()
        self.conv = nn.Conv1d(feat_in, num_classes, kernel_size=1)

    def __call__(self, encoder_output: mx.array) -> mx.array:
        # encoder_output is (B, C, T) -> Conv1d expects (B, T, C)
        logits = self.conv(encoder_output.transpose(0, 2, 1))
        return nn.log_softmax(logits, axis=-1)


class RNNTJoint(nn.Module):
    supports_frame_windows = True

    def __init__(
        self, enc_hidden: int, pred_hidden: int, joint_hidden: int, num_classes: int
    ):
        super().__init__()
        self.enc_hidden = enc_hidden
        self.pred_hidden = pred_hidden
        self.pred = nn.Linear(pred_hidden, joint_hidden)
        self.enc = nn.Linear(enc_hidden, joint_hidden)
        self.out = nn.Linear(joint_hidden, num_classes)

    def project_enc(self, encoder_out: mx.array) -> mx.array:
        # encoder_out: (B, T, enc_hidden) -> (B, T, joint_hidden)
        return self.enc(encoder_out)

    def joint_projected(self, enc_proj: mx.array, decoder_out: mx.array) -> mx.array:
        # enc_proj: (B, W, joint_hidden), decoder_out: (B, 1, pred_hidden)
        pred_proj = self.pred(decoder_out)
        return self.out(nn.relu(enc_proj + pred_proj))

    def __call__(self, encoder_out: mx.array, decoder_out: mx.array) -> mx.array:
        # encoder_out: (B, T, enc_hidden), decoder_out: (B, U, pred_hidden)
        enc = self.enc(encoder_out)[:, :, None, :]
        pred = self.pred(decoder_out)[:, None, :, :]
        logits = self.out(nn.relu(enc + pred))
        return nn.log_softmax(logits, axis=-1)


class RNNTDecoder(nn.Module):
    def __init__(self, pred_hidden: int, pred_rnn_layers: int, num_classes: int):
        super().__init__()
        if pred_rnn_layers != 1:
            raise ValueError(f"Only pred_rnn_layers=1 is supported, got {pred_rnn_layers}")
        self.blank_id = num_classes - 1
        self.pred_hidden = pred_hidden
        self.embed = nn.Embedding(num_classes, pred_hidden)
        self.lstm = nn.LSTM(pred_hidden, pred_hidden)

    def predict(
        self,
        x: Optional[mx.array],
        state: Optional[Tuple[mx.array, mx.array]],
        batch_size: int = 1,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        if x is not None:
            emb = self.embed(x)  # (B, 1, H)
        else:
            emb = mx.zeros((batch_size, 1, self.pred_hidden), dtype=self.embed.weight.dtype)
        h_in, c_in = (None, None) if state is None else state
        all_h, all_c = self.lstm(emb, hidden=h_in, cell=c_in)
        return all_h, (all_h[:, 0, :], all_c[:, 0, :])


class RNNTHead(nn.Module):
    def __init__(self, decoder: Dict[str, int], joint: Dict[str, int]):
        super().__init__()
        self.decoder = RNNTDecoder(**decoder)
        self.joint = RNNTJoint(**joint)


@dataclass
class DecoderStreamState:
    previous: Optional[int] = None
    hidden: Optional[Tuple[mx.array, mx.array]] = None
    frame_offset: int = 0
    tokens: List[int] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)
    published: str = ""
    published_words: int = 0
    prediction: Optional[mx.array] = None
    prediction_hidden: Optional[Tuple[mx.array, mx.array]] = None


class CTCGreedyDecoding:
    def __init__(self, vocabulary: List[str], model_path: Optional[str] = None):
        self.tokenizer = Tokenizer(vocabulary, model_path)
        self.blank_id = len(self.tokenizer)

    def decode(
        self,
        head: CTCHead,
        encoded: mx.array,
        lengths: mx.array,
        states: Optional[List[DecoderStreamState]] = None,
    ) -> List[Tuple[str, List[int], List[int]]]:
        log_probs = head(encoded)
        labels = mx.argmax(log_probs, axis=-1).tolist()
        b = len(labels)
        t_max = log_probs.shape[1]
        lens = [max(0, min(int(v), t_max)) for v in lengths.tolist()]

        results: List[Tuple[str, List[int], List[int]]] = []
        for idx in range(b):
            count = lens[idx]
            row = labels[idx][:count]
            prev = (
                self.blank_id
                if states is None or states[idx].previous is None
                else states[idx].previous
            )
            tokens: List[int] = []
            frames: List[int] = []
            for frame_idx, tok in enumerate(row):
                if tok != self.blank_id and tok != prev:
                    tokens.append(tok)
                    frames.append(frame_idx)
                prev = tok
            if states is not None:
                st = states[idx]
                st.tokens.extend(tokens)
                st.frames.extend(f + st.frame_offset for f in frames)
                if count:
                    st.previous = row[-1]
                st.frame_offset += count
            results.append((self.tokenizer.decode(tokens), tokens, frames))
        return results


class RNNTGreedyDecoding:
    """Fast pure-MLX RNN-T greedy decoder with 8-frame lookahead window."""

    def __init__(
        self,
        vocabulary: Optional[List[str]] = None,
        model_path: Optional[str] = None,
        max_symbols_per_step: int = 10,
    ):
        self.tokenizer = Tokenizer(vocabulary or [], model_path)
        self.blank_id = len(self.tokenizer)
        self.max_symbols = max_symbols_per_step

    @staticmethod
    def _cat_states(
        states: List[Tuple[mx.array, mx.array]]
    ) -> Tuple[mx.array, mx.array]:
        hs = mx.concatenate([s[0] for s in states], axis=0)
        cs = mx.concatenate([s[1] for s in states], axis=0)
        return hs, cs

    @staticmethod
    def _split_state(
        state: Tuple[mx.array, mx.array]
    ) -> List[Tuple[mx.array, mx.array]]:
        h, c = state
        return [(h[i : i + 1], c[i : i + 1]) for i in range(h.shape[0])]

    def decode(
        self,
        head: RNNTHead,
        encoded: mx.array,
        enc_len: mx.array,
        states: Optional[List[DecoderStreamState]] = None,
    ) -> List[Tuple[str, List[int], List[int]]]:
        """Greedy decode `(B, D, T)` encoder output into `(text, token_ids, token_frames)`."""
        if encoded.shape[0] <= 4:
            # Small-batch sequential RNN-T steps avoid Metal kernel launch overhead via unified-memory CPU stream.
            mx.eval(encoded, enc_len)
            with mx.stream(mx.cpu):
                return self._decode_impl(head, encoded, enc_len, states)
        return self._decode_impl(head, encoded, enc_len, states)

    def _decode_impl(
        self,
        head: RNNTHead,
        encoded: mx.array,
        enc_len: mx.array,
        states: Optional[List[DecoderStreamState]] = None,
    ) -> List[Tuple[str, List[int], List[int]]]:
        x = encoded.transpose(0, 2, 1)  # (B, T, D)
        b, t_max, _ = x.shape
        hyps: List[List[int]] = [[] for _ in range(b)]
        token_frames: List[List[int]] = [[] for _ in range(b)]

        last_label = [st.previous for st in states] if states is not None else [None] * b
        dec_state = [st.hidden for st in states] if states is not None else [None] * b
        prediction = [st.prediction for st in states] if states is not None else [None] * b
        prediction_hidden = (
            [st.prediction_hidden for st in states] if states is not None else [None] * b
        )

        def predict_batch(batch_idx: List[int], fresh: bool) -> None:
            if fresh:
                g, hid = head.decoder.predict(None, None, batch_size=len(batch_idx))
            else:
                labels_arr = mx.array([[last_label[i]] for i in batch_idx], dtype=mx.int32)
                st_cat = self._cat_states([dec_state[i] for i in batch_idx])  # type: ignore[misc]
                g, hid = head.decoder.predict(labels_arr, st_cat, batch_size=len(batch_idx))
            splits = self._split_state(hid)
            for pos_i, sample_idx in enumerate(batch_idx):
                prediction[sample_idx] = g[pos_i : pos_i + 1]
                prediction_hidden[sample_idx] = splits[pos_i]

        # Pre-project encoder representations once for the entire utterance/chunk.
        enc_proj = head.joint.project_enc(x)
        mx.eval(enc_proj)

        window = 8
        limits = [min(int(v), t_max) for v in enc_len.tolist()]
        positions = [0] * b
        repeats = [0] * b
        active = [i for i, lim in enumerate(limits) if lim > 0]

        while active and self.max_symbols > 0:
            missing = [i for i in active if prediction[i] is None]
            fresh = [i for i in missing if last_label[i] is None]
            stateful = [i for i in missing if last_label[i] is not None]
            if fresh:
                predict_batch(fresh, fresh=True)
            if stateful:
                predict_batch(stateful, fresh=False)

            # Gather window of up to 8 frames per active batch element
            if len(active) == 1:
                i0 = active[0]
                p0 = positions[i0]
                end0 = min(p0 + window, t_max)
                features = enc_proj[i0 : i0 + 1, p0:end0, :]
                predicted = prediction[i0]
            else:
                feat_rows = []
                for i in active:
                    p = positions[i]
                    slice_i = enc_proj[i : i + 1, p : min(p + window, t_max), :]
                    if slice_i.shape[1] < window:
                        last_f = slice_i[:, -1:, :]
                        pad_f = mx.repeat(last_f, window - slice_i.shape[1], axis=1)
                        slice_i = mx.concatenate([slice_i, pad_f], axis=1)
                    feat_rows.append(slice_i)
                features = mx.concatenate(feat_rows, axis=0)
                predicted = mx.concatenate([prediction[i] for i in active], axis=0)  # type: ignore[arg-type]

            logits = head.joint.joint_projected(features, predicted)  # type: ignore[arg-type]
            labels_batch = mx.argmax(logits, axis=-1).tolist()

            for row_idx, i in enumerate(active):
                labels_row = labels_batch[row_idx]
                count = min(window, limits[i] - positions[i])
                emitted_delta: Optional[int] = None
                emitted_token = self.blank_id
                for delta, token in enumerate(labels_row[:count]):
                    if token != self.blank_id:
                        emitted_delta = delta
                        emitted_token = token
                        break
                if emitted_delta is None:
                    positions[i] += count
                    repeats[i] = 0
                    continue

                positions[i] += emitted_delta
                repeats[i] = 1 if emitted_delta else repeats[i] + 1
                hyps[i].append(emitted_token)
                token_frames[i].append(positions[i])
                last_label[i] = emitted_token
                dec_state[i] = prediction_hidden[i]
                prediction[i] = None
                prediction_hidden[i] = None
                if repeats[i] >= self.max_symbols:
                    positions[i] += 1
                    repeats[i] = 0

            active = [i for i in active if positions[i] < limits[i]]

        if states is not None:
            for index, st in enumerate(states):
                st.tokens.extend(hyps[index])
                st.frames.extend(f + st.frame_offset for f in token_frames[index])
                if last_label[index] is not None:
                    st.previous = last_label[index]
                st.hidden = dec_state[index]
                st.prediction = prediction[index]
                st.prediction_hidden = prediction_hidden[index]
                st.frame_offset += int(limits[index])

        return [
            (self.tokenizer.decode(h), h, tf)
            for h, tf in zip(hyps, token_frames)
        ]
