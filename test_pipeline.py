"""Headless end-to-end pipeline test (no Streamlit)."""
import os
import time

from shorts import analyzer, content, transcription, video
from shorts.utils import ensure_tools, format_timecode, probe_video

SRC = r"C:\AI\YTVideo_Shorts\Source\SRE_AGent_HC.mp4"
OUT = os.path.join(os.path.dirname(__file__), "output")


def cb(frac, msg):
    print(f"  [{frac*100:5.1f}%] {msg}", end="\r")


def main():
    ensure_tools()
    info = probe_video(SRC)
    print(f"Video: {info.width}x{info.height} {info.video_codec}/{info.audio_codec} "
          f"{format_timecode(info.duration)}")

    t0 = time.time()
    print("Transcribing...")
    tr = transcription.transcribe(SRC, model_size="base", progress_cb=cb)
    print(f"\nTranscribed {len(tr.segments)} segments in {time.time()-t0:.0f}s. "
          f"lang={tr.language}")

    clips = analyzer.select_segments(tr, target_duration=30.0, max_clips=3)
    print(f"Selected {len(clips)} clips:")
    for i, c in enumerate(clips, 1):
        print(f"  #{i} {format_timecode(c.start)}->{format_timecode(c.end)} "
              f"({c.duration:.0f}s) score={c.score:.1f}")
        print(f"     text: {c.text[:120]}...")

    os.makedirs(OUT, exist_ok=True)
    for i, c in enumerate(clips, 1):
        out = os.path.join(OUT, f"short_{i}.mp4")
        print(f"Rendering {out} ...")
        video.create_short(SRC, c.start, c.end, out, transcript=tr, burn_captions=True)
        oi = probe_video(out)
        meta = content.generate_metadata(c.text, video_title_hint="SRE Agent HC")
        print(f"  -> {oi.width}x{oi.height} {oi.video_codec}/{oi.audio_codec} "
              f"{oi.duration:.1f}s")
        print(f"  TITLE ({len(meta.title)}): {meta.title}")
        print(f"  DESC  ({len(meta.description)}): {meta.description[:80]}...")
        print(f"  TAGS  : {meta.tags}")
    print("DONE")


if __name__ == "__main__":
    main()
