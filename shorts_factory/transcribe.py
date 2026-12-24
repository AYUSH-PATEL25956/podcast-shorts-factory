"""GPU 0: Faster-Whisper transcription with word-level timestamps."""

from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple


@dataclass
class WordTiming:
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class TranscriptSegment:
    id: int
    start: float
    end: float
    text: str
    words: List[WordTiming] = field(default_factory=list)


@dataclass
class TranscriptResult:
    language: str
    language_probability: float
    duration: float
    segments: List[TranscriptSegment]

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "language_probability": self.language_probability,
            "duration": self.duration,
            "segments": [asdict(s) for s in self.segments],
        }

    def save_json(self, path: str) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_json(cls, path: str) -> "TranscriptResult":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        segments = [
            TranscriptSegment(
                id=int(s["id"]),
                start=float(s["start"]),
                end=float(s["end"]),
                text=str(s["text"]),
                words=[WordTiming(**w) for w in s.get("words", [])],
            )
            for s in data.get("segments", [])
        ]
        return cls(
            language=str(data.get("language", "en")),
            language_probability=float(data.get("language_probability", 1.0)),
            duration=float(data.get("duration", 0.0)),
            segments=segments,
        )


def _parse_device(device_str: str) -> Tuple[str, int]:
    """Convert 'cuda:0' -> ('cuda', 0), 'cpu' -> ('cpu', 0)."""
    d = device_str.strip().lower()
    if d.startswith("cuda"):
        if ":" in d:
            return "cuda", int(d.split(":", 1)[1])
        return "cuda", 0
    return "cpu", 0


def transcribe_audio(
    wav_path: str,
    model_name: str = "large-v3-turbo",
    device: str = "cuda:0",
    compute_type: str = "float16",
    language: Optional[str] = None,
    cache_path: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> TranscriptResult:
    """Run Faster-Whisper on GPU 0 and return word-level timestamped segments."""
    if cache_path and Path(cache_path).exists():
        if progress_cb:
            progress_cb(f"Loaded cached transcript from {cache_path}")
        return TranscriptResult.load_json(cache_path)

    from faster_whisper import WhisperModel  # type: ignore

    dev_type, dev_idx = _parse_device(device)
    if dev_type == "cpu" and compute_type == "float16":
        compute_type = "int8"

    if progress_cb:
        progress_cb(f"Loading Whisper '{model_name}' on {device} ({compute_type})...")

    model = WhisperModel(model_name, device=dev_type, device_index=dev_idx, compute_type=compute_type)
    try:
        segments_iter, info = model.transcribe(
            wav_path,
            language=language or None,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            beam_size=5,
        )

        segments: List[TranscriptSegment] = []
        for idx, seg in enumerate(segments_iter):
            text = (seg.text or "").strip()
            if not text:
                continue
            words: List[WordTiming] = []
            for w in seg.words or []:
                token = (w.word or "").strip()
                if not token:
                    continue
                words.append(
                    WordTiming(
                        word=token,
                        start=round(float(w.start), 3),
                        end=round(float(w.end), 3),
                        probability=round(float(getattr(w, "probability", 1.0)), 3),
                    )
                )
            segments.append(
                TranscriptSegment(
                    id=idx,
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=text,
                    words=words,
                )
            )
            if progress_cb and idx % 20 == 0:
                progress_cb(f"Transcribed up to {seg.end:.0f}s / {info.duration:.0f}s...")

        result = TranscriptResult(
            language=info.language or (language or "en"),
            language_probability=round(float(getattr(info, "language_probability", 1.0)), 3),
            duration=round(float(info.duration), 3),
            segments=segments,
        )
        if cache_path:
            result.save_json(cache_path)
        return result
    finally:
        # Always free GPU 0 VRAM cleanly for downstream stages
        del model
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
