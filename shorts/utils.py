"""Utility helpers: ffprobe metadata, ffmpeg discovery, timecode formatting."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass


class ToolNotFoundError(RuntimeError):
    """Raised when a required external tool (ffmpeg/ffprobe) is missing."""


def ensure_tools() -> None:
    """Verify ffmpeg and ffprobe are available on PATH."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise ToolNotFoundError(
                f"'{tool}' was not found on PATH. Install FFmpeg and restart."
            )


@dataclass
class VideoInfo:
    duration: float
    width: int
    height: int
    video_codec: str
    audio_codec: str | None
    size_bytes: int

    @property
    def has_audio(self) -> bool:
        return self.audio_codec is not None


def probe_video(path: str) -> VideoInfo:
    """Return basic metadata for a video file using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)

    width = height = 0
    video_codec = ""
    audio_codec: str | None = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and not video_codec:
            width = int(stream.get("width", 0))
            height = int(stream.get("height", 0))
            video_codec = stream.get("codec_name", "")
        elif stream.get("codec_type") == "audio" and audio_codec is None:
            audio_codec = stream.get("codec_name", "")

    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0.0))
    size_bytes = int(fmt.get("size", 0))

    return VideoInfo(
        duration=duration,
        width=width,
        height=height,
        video_codec=video_codec,
        audio_codec=audio_codec,
        size_bytes=size_bytes,
    )


def format_timecode(seconds: float) -> str:
    """Return a HH:MM:SS.mmm timecode string."""
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def format_srt_time(seconds: float) -> str:
    """Return an SRT timecode string HH:MM:SS,mmm."""
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis == 1000:
        millis = 0
        secs += 1
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
