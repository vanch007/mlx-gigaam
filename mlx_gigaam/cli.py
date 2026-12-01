"""CLI entry point for pure MLX GigaAM ASR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .audio import load_audio
from .model import LONGFORM_THRESHOLD, GigaAMModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlx-gigaam",
        description="Pure Apple Silicon MLX inference for GigaAM-v4 and GigaAM-Multilingual-v2",
    )
    parser.add_argument("audio", help="Path to input audio file (WAV/FLAC/OGG/MP3)")
    parser.add_argument(
        "--model",
        default="ai-sage/GigaAM-v4",
        help="Hugging Face repo ID or local model directory (default: ai-sage/GigaAM-v4)",
    )
    parser.add_argument(
        "--revision",
        default="rnnt",
        help="Model revision/branch (default: rnnt)",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float32", "fp32", "float16", "fp16", "bfloat16", "bf16"],
        help="Encoder compute dtype (default: float16)",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        default=None,
        choices=[4, 8],
        help="Optional encoder linear quantization bits (e.g. 8)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language tag for GigaAM-Multilingual-v2 (e.g. auto, en, ru, de, fr)",
    )
    parser.add_argument(
        "--head",
        default="both",
        choices=["raw", "e2e", "both"],
        help="Which dual-ASR head to print (default: both)",
    )
    parser.add_argument(
        "--stream-ms",
        type=int,
        default=None,
        choices=[160, 320, 640],
        help="Enable stateful chunked streaming with future context in ms",
    )
    parser.add_argument(
        "--chunk-sec",
        type=float,
        default=1.0,
        help="Audio packet size in seconds when --stream-ms is enabled (default: 1.0)",
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Include word-level timestamps",
    )
    parser.add_argument(
        "--longform",
        action="store_true",
        help="Force VAD-segmented longform transcription (auto-enabled if >30s)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    model = GigaAMModel.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=args.dtype,
        quantize_bits=args.quantize_bits,
        language=args.language,
    )

    wav = load_audio(args.audio)
    heads = ["raw", "e2e"] if args.head == "both" else [args.head]

    if args.stream_ms is not None:
        stream = model.create_stream(
            future_context_ms=args.stream_ms,
            word_timestamps=args.word_timestamps,
            language=args.language,
        )
        pkt_samples = max(1, int(args.chunk_sec * stream.sample_rate))
        acc = {h: [] for h in heads}
        words_acc = {h: [] for h in heads}
        for offset in range(0, len(wav), pkt_samples):
            res = stream.transcribe_partial(wav[offset : offset + pkt_samples])
            for h in heads:
                if h in res:
                    acc[h].append(res[h].text)
                    if res[h].words:
                        words_acc[h].extend(
                            {"text": w.text, "start": w.start, "end": w.end}
                            for w in res[h].words
                        )
        res = stream.flush()
        for h in heads:
            if h in res:
                acc[h].append(res[h].text)
                if res[h].words:
                    words_acc[h].extend(
                        {"text": w.text, "start": w.start, "end": w.end}
                        for w in res[h].words
                    )
        payload = {
            h: {
                "text": "".join(acc[h]),
                **({"words": words_acc[h]} if args.word_timestamps else {}),
            }
            for h in heads
        }
    elif args.longform or len(wav) > LONGFORM_THRESHOLD:
        res = model.transcribe_longform(
            wav,
            word_timestamps=args.word_timestamps,
            language=args.language,
        )
        payload = {
            h: {
                "text": res[h].text,
                "segments": [
                    {
                        "start": s.start,
                        "end": s.end,
                        "text": s.text,
                        **(
                            {
                                "words": [
                                    {"text": w.text, "start": w.start, "end": w.end}
                                    for w in (s.words or [])
                                ]
                            }
                            if args.word_timestamps
                            else {}
                        ),
                    }
                    for s in res[h].segments
                ],
            }
            for h in heads
            if h in res
        }
    else:
        res = model.transcribe(
            wav,
            word_timestamps=args.word_timestamps,
            language=args.language,
        )
        payload = {
            h: {
                "text": res[h].text,
                **(
                    {
                        "words": [
                            {"text": w.text, "start": w.start, "end": w.end}
                            for w in (res[h].words or [])
                        ]
                    }
                    if args.word_timestamps
                    else {}
                ),
            }
            for h in heads
            if h in res
        }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for h in heads:
            if h in payload:
                print(f"[{h}] {payload[h]['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
