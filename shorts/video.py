"""Create vertical (1080x1920) H.264/AAC Shorts clips with FFmpeg.

A blurred, zoomed copy of the frame fills the 9:16 canvas while the original
16:9 (or any aspect) frame is scaled to fit and centered on top. Optional
word-timed captions are burned in from the transcript.
"""
from __future__ import annotations

import os
import subprocess

from .transcription import Transcript
from .utils import format_srt_time

TARGET_W = 1080
TARGET_H = 1920

# Fill background (blurred, cover) + centered foreground (contain).
_VERTICAL_FILTER = (
    "[0:v]split=2[bg][fg];"
    f"[bg]scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=increase,"
    f"crop={TARGET_W}:{TARGET_H},boxblur=luma_radius=30:luma_power=2,"
    "eq=brightness=-0.06[bgb];"
    f"[fg]scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease[fgs];"
    "[bgb][fgs]overlay=(W-w)/2:(H-h)/2:format=auto[outv]"
)


def _build_srt(transcript: Transcript, start: float, end: float, path: str) -> bool:
    """Write an SRT covering [start, end] relative to the clip. Returns True if any cues."""
    cues: list[tuple[float, float, str]] = []
    for seg in transcript.segments:
        if seg.end <= start or seg.start >= end:
            continue
        words = [w for w in seg.words if w.end > start and w.start < end]
        if words:
            # Group into short caption chunks (~5 words) for readability.
            chunk: list = []
            for w in words:
                chunk.append(w)
                if len(chunk) >= 5:
                    cues.append(
                        (
                            max(chunk[0].start, start) - start,
                            min(chunk[-1].end, end) - start,
                            "".join(x.text for x in chunk).strip(),
                        )
                    )
                    chunk = []
            if chunk:
                cues.append(
                    (
                        max(chunk[0].start, start) - start,
                        min(chunk[-1].end, end) - start,
                        "".join(x.text for x in chunk).strip(),
                    )
                )
        else:
            cues.append(
                (
                    max(seg.start, start) - start,
                    min(seg.end, end) - start,
                    seg.text.strip(),
                )
            )

    if not cues:
        return False

    with open(path, "w", encoding="utf-8") as fh:
        for idx, (cs, ce, text) in enumerate(cues, start=1):
            if ce <= cs:
                ce = cs + 0.5
            fh.write(f"{idx}\n")
            fh.write(f"{format_srt_time(cs)} --> {format_srt_time(ce)}\n")
            fh.write(text + "\n\n")
    return True


def _escape_subtitle_path(path: str) -> str:
    # FFmpeg subtitles filter needs escaped backslashes and colon on Windows.
    p = path.replace("\\", "/")
    p = p.replace(":", "\\:")
    return p


def create_short(
    input_path: str,
    start: float,
    end: float,
    output_path: str,
    transcript: Transcript | None = None,
    burn_captions: bool = True,
    crf: int = 20,
    fps: int = 30,
) -> str:
    """Render a single vertical short and return the output path."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    filtergraph = _VERTICAL_FILTER
    last_label = "[outv]"
    srt_path = None

    if burn_captions and transcript is not None:
        srt_path = os.path.splitext(output_path)[0] + ".srt"
        if _build_srt(transcript, start, end, srt_path):
            style = (
                "FontName=Arial,FontSize=16,PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,"
                "Alignment=2,MarginV=140,Bold=1"
            )
            esc = _escape_subtitle_path(srt_path)
            filtergraph = (
                _VERTICAL_FILTER.replace("[outv]", "[pre];")
                + f"[pre]subtitles='{esc}':force_style='{style}'[outv]"
            )
        else:
            srt_path = None

    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-to",
        f"{end:.3f}",
        "-i",
        input_path,
        "-filter_complex",
        filtergraph,
        "-map",
        last_label,
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        output_path,
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "FFmpeg failed to render the short:\n" + proc.stderr[-2000:]
        )

    if srt_path and os.path.exists(srt_path):
        try:
            os.remove(srt_path)
        except OSError:
            pass

    return output_path
