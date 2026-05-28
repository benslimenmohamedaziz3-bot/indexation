import time
import traceback
from pathlib import Path

import streamlit as st

from engine import build_index, load_index, search as search_visual, format_time as format_visual_time
from audio_engine import (
    build_audio_index,
    search_audio,
    format_time as format_audio_time,
    audio_index_exists,
)
from settings import (
    VIDEOS_DIR,
    INDEX_FILE,
    DEVICE,
    DETECTION_MODEL,
    CLIP_MODEL,
    GLOBAL_AUDIO_INDEX_PATH,
    SEMANTIC_AUDIO_INDEX_PATH,
)

st.set_page_config(page_title="Multimodal Video Search", page_icon="🎬", layout="wide")

st.title("🎬 Multimodal Video Search")
st.caption("Choose visual search or audio search without merging the backends.")

with st.sidebar:
    st.subheader("Project")
    st.write(f"**Device:** {DEVICE}")
    st.write(f"**Detector:** {DETECTION_MODEL}")
    st.write(f"**Visual model:** {CLIP_MODEL}")
    st.write(f"**Videos folder:** `{VIDEOS_DIR}`")
    st.write("**Files found:**", [p.name for p in VIDEOS_DIR.iterdir() if p.is_file()])

    st.divider()
    st.subheader("Indexing")
    index_mode = st.radio(
        "Index mode",
        options=["Image only", "Audio only"],
        index=0,
    )
    build_clicked = st.button("Build / Rebuild index", use_container_width=True)

if build_clicked:
    start = time.time()

    try:
        if index_mode == "Image only":
            with st.spinner("Building visual index..."):
                image_data = build_index(VIDEOS_DIR)

            elapsed = time.time() - start
            st.success(
                f"Visual index ready: {image_data['num_videos']} video(s), "
                f"{image_data['num_segments']} segment(s) in {elapsed:.1f}s."
            )

        elif index_mode == "Audio only":
            with st.spinner("Building audio index..."):
                audio_data = build_audio_index(VIDEOS_DIR)

            elapsed = time.time() - start
            st.success(
                f"Audio index ready: {audio_data['num_videos']} video(s) processed in {elapsed:.1f}s."
            )

    except Exception as e:
        st.error("Indexing failed.")
        st.code(str(e))
        st.code(traceback.format_exc())

image_index_available = INDEX_FILE.exists()
audio_index_available = audio_index_exists()

col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    query = st.text_input(
        "Search",
        placeholder="Examples: backpack, person with glasses, hello, meeting, machine learning",
    )

with col2:
    search_mode = st.selectbox(
        "Search mode",
        options=["text-img", "text-text"],
        index=0,
    )

with col3:
    top_k = st.slider("Results", min_value=3, max_value=30, value=12)

st.divider()

if not query:
    st.subheader("Indexed summary")

    if image_index_available:
        try:
            image_index_data = load_index()
            st.write(
                f"**Visual index:** {image_index_data['num_videos']} video(s) | "
                f"{image_index_data['num_segments']} segment(s)"
            )

            counts = {}
            for seg in image_index_data["segments"]:
                label = seg["label"]
                counts[label] = counts.get(label, 0) + 1

            with st.expander("Top visual labels"):
                for name, count in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:20]:
                    st.write(f"- {name}: {count}")
        except Exception as e:
            st.warning(f"Could not load visual index: {e}")
    else:
        st.info("Visual index not found yet.")

    if audio_index_available:
        st.write("**Audio index:** available")
        st.caption(f"Inverted index: `{GLOBAL_AUDIO_INDEX_PATH}`")
        st.caption(f"Semantic index: `{SEMANTIC_AUDIO_INDEX_PATH}`")
    else:
        st.info("Audio index not found yet.")

    st.stop()

if search_mode == "text-img" and not image_index_available:
    st.warning("Visual index not found. Build the image index first.")
    st.stop()

if search_mode == "text-text" and not audio_index_available:
    st.warning("Audio index not found. Build the audio index first.")
    st.stop()

visual_results = []
audio_results = []

with st.spinner("Searching..."):
    try:
        if search_mode == "text-img":
            image_index_data = load_index()
            visual_results = search_visual(image_index_data, query, top_k=top_k)

        elif search_mode == "text-text":
            audio_results = search_audio(query, top_k=top_k)

    except Exception as e:
        st.error(str(e))
        st.code(traceback.format_exc())
        st.stop()

st.subheader(f"Results for: {query}")

if search_mode == "text-img":
    st.markdown("## 🖼️ Visual results")
    if not visual_results:
        st.info("No visual results found.")
    else:
        for i, r in enumerate(visual_results, start=1):
            with st.container(border=True):
                c1, c2 = st.columns([3, 2])

                with c1:
                    if "yolo_label" in r:
                        st.write(
                            f"**#{i} — {r['label'].title()}** "
                            f"*(detected as: {r['yolo_label']})*"
                        )
                    else:
                        st.write(f"**#{i} — {r['label'].title()}**")

                    st.write(f"**Video:** {Path(r['video']).name}")
                    st.write(
                        f"**Time:** {format_visual_time(r['start_time'])} → "
                        f"{format_visual_time(r['end_time'])}"
                    )
                    st.write(f"**Score:** {r['score']:.3f}")

                with c2:
                    st.write("**Type:** text-img")
                    st.write(f"**File path:** `{r['video_path']}`")

elif search_mode == "text-text":
    st.markdown("## 🎤 Audio / Transcript results")
    if not audio_results:
        st.info("No audio results found.")
    else:
        for i, r in enumerate(audio_results, start=1):
            with st.container(border=True):
                c1, c2 = st.columns([3, 2])

                with c1:
                    st.write(f"**#{i} — Transcript match**")
                    st.write(f"**Video:** {Path(r['video']).name}")
                    st.write(
                        f"**Time:** {format_audio_time(r['start'])} → "
                        f"{format_audio_time(r['end'])}"
                    )
                    st.write(f"**Match type:** {r['match_type']}")
                    st.write(f"**Score:** {r['score']:.4f}")
                    st.write(f"**Text:** {r['text']}")

                with c2:
                    st.write("**Type:** text-text")
                    st.write(f"**Segment ID:** {r['segment_id']}")