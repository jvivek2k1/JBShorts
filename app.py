"""Streamlit app: turn a long MP4 into 1-3 vertical YouTube Shorts.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import os
import tempfile
import time

import streamlit as st

from shorts import analyzer, content, transcription, video
from shorts.utils import ensure_tools, format_timecode, probe_video

st.set_page_config(page_title="YouTube Shorts Generator", page_icon="🎬", layout="wide")

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def _human_size(num: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024:
            return f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


st.title("🎬 YouTube Shorts Generator")
st.caption(
    "Analyze a long MP4 end-to-end and auto-produce 1-3 vertical (1080×1920, "
    "H.264/AAC) Shorts with clickbait titles, descriptions, and tags."
)

with st.sidebar:
    st.header("⚙️ Settings")
    model_size = st.selectbox(
        "Transcription model",
        ["tiny", "base", "small", "medium"],
        index=1,
        help="Larger = more accurate but slower. 'base' is a good balance.",
    )
    num_clips = st.slider("Number of Shorts", 1, 3, 3)
    target_dur = st.slider("Target length (seconds)", 15, 60, 30, step=5)
    burn_captions = st.checkbox("Burn in captions", value=True)
    st.divider()
    st.subheader("Optional: better copy with Azure OpenAI")
    st.caption(
        "Uses Microsoft Entra ID (your `az login` / managed identity) — no API "
        "key needed. Leave blank to use built-in offline heuristics."
    )
    azure_endpoint = st.text_input(
        "Azure OpenAI endpoint",
        value=os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
        placeholder="https://<resource>.openai.azure.com",
        help="Your Azure OpenAI resource endpoint. Auth uses Entra ID.",
    )
    azure_deployment = st.text_input(
        "Deployment name",
        value=os.environ.get("AZURE_OPENAI_DEPLOYMENT", ""),
        placeholder="e.g. gpt-4o-mini",
        help="The chat model deployment name in your Azure OpenAI resource.",
    )
    st.caption(
        "Requires the **Cognitive Services OpenAI User** role on the resource. "
        "Sign in first with `az login`."
    )

st.subheader("1. Choose your video")
tab_path, tab_upload = st.tabs(["📁 Local file path", "⬆️ Upload"])

source_path: str | None = None
with tab_path:
    default_path = r"C:\AI\YTVideo_Shorts\Source\SRE_AGent_HC.mp4"
    typed = st.text_input("Full path to an .mp4 file", value=default_path)
    if typed and os.path.isfile(typed):
        source_path = typed
        st.success(f"Found: {typed}")
    elif typed:
        st.warning("File not found at that path yet.")

with tab_upload:
    uploaded = st.file_uploader("Upload an MP4", type=["mp4", "mov", "mkv", "webm"])
    if uploaded is not None:
        tmp = os.path.join(tempfile.gettempdir(), uploaded.name)
        with open(tmp, "wb") as fh:
            fh.write(uploaded.getbuffer())
        source_path = tmp
        st.success(f"Uploaded: {uploaded.name}")

if source_path:
    try:
        info = probe_video(source_path)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Duration", format_timecode(info.duration).split(".")[0])
        c2.metric("Resolution", f"{info.width}×{info.height}")
        c3.metric("Size", _human_size(info.size_bytes))
        c4.metric("Audio", info.audio_codec or "none")
        if not info.has_audio:
            st.error("This video has no audio track; transcription-based analysis needs audio.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read video: {exc}")

st.subheader("2. Generate")
go = st.button("🚀 Analyze & Create Shorts", type="primary", disabled=not source_path)

if go and source_path:
    try:
        ensure_tools()
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        st.stop()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    hint = os.path.splitext(os.path.basename(source_path))[0].replace("_", " ")

    progress = st.progress(0.0, text="Starting...")

    def _cb(frac: float, msg: str) -> None:
        progress.progress(min(max(frac, 0.0), 1.0), text=msg)

    # 1) Transcribe
    with st.status("Transcribing & analyzing content...", expanded=True) as status:
        st.write("Running speech-to-text (this can take a while on CPU)...")
        transcript = transcription.transcribe(
            source_path, model_size=model_size, progress_cb=_cb
        )
        st.write(f"Detected language: **{transcript.language}** · "
                 f"{len(transcript.segments)} segments.")

        # 2) Select segments
        _cb(0.94, "Selecting the most important moments...")
        clips = analyzer.select_segments(
            transcript,
            target_duration=float(target_dur),
            max_clips=num_clips,
        )
        if not clips:
            status.update(label="No suitable segments found.", state="error")
            st.error("Could not find speech-rich segments to turn into Shorts.")
            st.stop()
        st.write(f"Selected **{len(clips)}** segment(s).")
        status.update(label="Analysis complete.", state="complete")

    progress.progress(0.95, text="Rendering vertical Shorts...")

    st.subheader("3. Your Shorts")
    all_meta: list[tuple[int, object, object]] = []
    for idx, clip in enumerate(clips, start=1):
        out_path = os.path.join(OUTPUT_DIR, f"short_{idx}.mp4")
        with st.spinner(f"Rendering Short {idx} ({clip.duration:.0f}s)..."):
            video.create_short(
                source_path,
                clip.start,
                clip.end,
                out_path,
                transcript=transcript,
                burn_captions=burn_captions,
            )
            meta = content.generate_metadata(
                clip.text,
                video_title_hint=hint,
                azure_endpoint=azure_endpoint or None,
                azure_deployment=azure_deployment or None,
            )
        all_meta.append((idx, clip, meta))

        st.markdown(f"### 🎯 Short {idx}")
        cols = st.columns([1, 2])
        with cols[0]:
            st.video(out_path)
            st.caption(
                f"Source: {format_timecode(clip.start).split('.')[0]} → "
                f"{format_timecode(clip.end).split('.')[0]} "
                f"({clip.duration:.0f}s) · score {clip.score:.1f}"
            )
            with open(out_path, "rb") as fh:
                st.download_button(
                    "⬇️ Download MP4",
                    fh.read(),
                    file_name=f"short_{idx}.mp4",
                    mime="video/mp4",
                    key=f"dl_{idx}",
                )
        with cols[1]:
            st.text_input(
                f"Title ({len(meta.title)}/90)",
                value=meta.title,
                key=f"title_{idx}",
            )
            st.text_area(
                f"Description ({len(meta.description)}/3200)",
                value=meta.description,
                height=180,
                key=f"desc_{idx}",
            )
            st.text_area(
                "Tags (comma separated, no #)",
                value=meta.tags,
                height=80,
                key=f"tags_{idx}",
            )
            with st.expander("📋 Copy-ready (one-click copy)"):
                st.caption("Title")
                st.code(meta.title, language="text")
                st.caption("Description")
                st.code(meta.description, language="text")
                st.caption("Tags")
                st.code(meta.tags, language="text")
        st.divider()

    # Combined export of every Short's metadata.
    export_lines: list[str] = []
    for idx, clip, meta in all_meta:
        export_lines.append(f"========== SHORT {idx} ==========")
        export_lines.append(
            f"Source: {format_timecode(clip.start).split('.')[0]} -> "
            f"{format_timecode(clip.end).split('.')[0]} ({clip.duration:.0f}s)"
        )
        export_lines.append("")
        export_lines.append("TITLE:")
        export_lines.append(meta.title)
        export_lines.append("")
        export_lines.append("DESCRIPTION:")
        export_lines.append(meta.description)
        export_lines.append("")
        export_lines.append("TAGS:")
        export_lines.append(meta.tags)
        export_lines.append("")
        export_lines.append("")
    export_text = "\n".join(export_lines)

    txt_path = os.path.join(OUTPUT_DIR, "shorts_metadata.txt")
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write(export_text)

    st.subheader("4. Export all metadata")
    st.download_button(
        "⬇️ Download all titles, descriptions & tags (.txt)",
        export_text,
        file_name="shorts_metadata.txt",
        mime="text/plain",
        key="dl_all_meta",
    )

    progress.progress(1.0, text="Done!")
    st.success(
        f"Created {len(clips)} Short(s) in: {OUTPUT_DIR}  ·  "
        f"Metadata saved to shorts_metadata.txt"
    )
