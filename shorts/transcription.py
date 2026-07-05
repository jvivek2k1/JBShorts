"""Audio transcription via faster-whisper.

Produces word- and segment-level timestamps used for segment selection and
optional burned-in captions.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    language: str
    duration: float
    segments: list[TranscriptSegment]

    @property
    def full_text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments).strip()


def transcribe(
    audio_or_video_path: str,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
    progress_cb=None,
) -> Transcript:
    """Transcribe a media file and return timestamped segments.

    Parameters
    ----------
    model_size: tiny | base | small | medium | large-v3
    progress_cb: optional callable(fraction_float, message_str)
    """
    # Imported lazily so the UI can load even before the model is installed.
    from faster_whisper import WhisperModel

    if progress_cb:
        progress_cb(0.02, f"Loading Whisper model '{model_size}'...")

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    if progress_cb:
        progress_cb(0.05, "Transcribing audio...")

    segments_iter, info = model.transcribe(
        audio_or_video_path,
        vad_filter=True,
        word_timestamps=True,
        beam_size=5,
    )

    total = float(getattr(info, "duration", 0.0)) or 0.0
    out_segments: list[TranscriptSegment] = []
    for seg in segments_iter:
        words = [
            Word(start=w.start, end=w.end, text=w.word)
            for w in (seg.words or [])
            if w.start is not None and w.end is not None
        ]
        out_segments.append(
            TranscriptSegment(
                start=seg.start,
                end=seg.end,
                text=seg.text.strip(),
                words=words,
            )
        )
        if progress_cb and total > 0:
            frac = 0.05 + 0.85 * min(seg.end / total, 1.0)
            progress_cb(min(frac, 0.9), "Transcribing audio...")

    if progress_cb:
        progress_cb(0.92, "Transcription complete.")

    return Transcript(
        language=getattr(info, "language", "en"),
        duration=total or (out_segments[-1].end if out_segments else 0.0),
        segments=out_segments,
    )
