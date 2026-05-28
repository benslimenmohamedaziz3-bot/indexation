import json
import os
import re
import subprocess
import wave
from contextlib import contextmanager
from pathlib import Path

import imageio_ffmpeg
import nltk
import numpy as np
import torch
import whisper
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer, util

from settings import (
    AUDIO_TRANSCRIPTS_DIR,
    AUDIO_EXTENSIONS,
    GLOBAL_AUDIO_INDEX_PATH,
    SEMANTIC_AUDIO_INDEX_PATH,
    WHISPER_MODEL,
    SEMANTIC_MODEL_NAME,
    AUDIO_TOP_K,
    AUDIO_SEMANTIC_THRESHOLD,
)

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

_SEMANTIC_MODEL = None
_WHISPER_MODEL = None


def get_semantic_model():
    global _SEMANTIC_MODEL
    if _SEMANTIC_MODEL is None:
        _SEMANTIC_MODEL = SentenceTransformer(SEMANTIC_MODEL_NAME)
    return _SEMANTIC_MODEL


def get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        _WHISPER_MODEL = whisper.load_model(WHISPER_MODEL)
    return _WHISPER_MODEL


def normalize_text(text):
    text = str(text).strip().lower()
    return " ".join(text.split())


def format_time(seconds):
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:05.2f}"


def tokenize(text):
    text = normalize_text(text)
    text = re.sub(r"[^\w\s]", " ", text)
    return word_tokenize(text)


def remove_stopwords(tokens):
    stop_words = set(stopwords.words("english"))
    stop_words.update(stopwords.words("french"))
    return [token for token in tokens if token not in stop_words]


def stem_tokens(tokens):
    stemmer_fr = SnowballStemmer("french")
    stemmer_en = SnowballStemmer("english")

    out = []
    for token in tokens:
        root_fr = stemmer_fr.stem(token)
        root_en = stemmer_en.stem(token)
        out.append(min(root_fr, root_en, key=len))
    return out


def preprocess(text):
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    return stem_tokens(tokens)


def load_global_audio_index():
    if GLOBAL_AUDIO_INDEX_PATH.exists():
        return json.loads(GLOBAL_AUDIO_INDEX_PATH.read_text(encoding="utf-8"))
    return {}


def save_global_audio_index(index):
    GLOBAL_AUDIO_INDEX_PATH.write_text(
        json.dumps(dict(sorted(index.items())), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_semantic_audio_index():
    if SEMANTIC_AUDIO_INDEX_PATH.exists():
        return json.loads(SEMANTIC_AUDIO_INDEX_PATH.read_text(encoding="utf-8"))
    return []


def save_semantic_audio_index(entries):
    SEMANTIC_AUDIO_INDEX_PATH.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def build_inverted_index(segments, video_name):
    inverted_index = {}

    for segment in segments:
        seg_id = segment["id"]
        start = float(segment["start"])
        end = float(segment["end"])
        text = segment["text"].strip()

        stemmed_tokens = preprocess(text)

        for token in set(stemmed_tokens):
            inverted_index.setdefault(token, []).append(
                {
                    "video": video_name,
                    "segment_id": seg_id,
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "text": text,
                }
            )

    return dict(sorted(inverted_index.items()))


def merge_into_global_audio_index(local_index):
    global_index = load_global_audio_index()

    for token, segments in local_index.items():
        global_index.setdefault(token, [])
        existing_keys = {(s["video"], s["segment_id"]) for s in global_index[token]}

        for seg in segments:
            key = (seg["video"], seg["segment_id"])
            if key not in existing_keys:
                global_index[token].append(seg)

    save_global_audio_index(global_index)
    return global_index


def build_semantic_index(segments, video_name):
    model = get_semantic_model()
    texts = [seg["text"].strip() for seg in segments]
    embeddings = model.encode(texts, convert_to_tensor=False)

    entries = []
    for i, seg in enumerate(segments):
        entries.append(
            {
                "video": video_name,
                "segment_id": seg["id"],
                "start": round(float(seg["start"]), 2),
                "end": round(float(seg["end"]), 2),
                "text": seg["text"].strip(),
                "embedding": embeddings[i].tolist(),
            }
        )
    return entries


def merge_into_semantic_audio_index(new_entries):
    existing = load_semantic_audio_index()
    existing_keys = {(e["video"], e["segment_id"]) for e in existing}

    for entry in new_entries:
        key = (entry["video"], entry["segment_id"])
        if key not in existing_keys:
            existing.append(entry)

    save_semantic_audio_index(existing)
    return existing


def _build_safe_ffmpeg_env(ffmpeg_exe: str) -> dict:
    env = os.environ.copy()
    ffmpeg_dir = str(Path(ffmpeg_exe).resolve().parent)

    original_path = env.get("PATH", "")
    parts = original_path.split(os.pathsep) if original_path else []

    conda_prefix = env.get("CONDA_PREFIX", "")
    filtered = []

    for p in parts:
        p_low = p.lower()
        if conda_prefix and str(conda_prefix).lower() in p_low:
            continue
        if "miniconda" in p_low or "anaconda" in p_low:
            continue
        if p_low.endswith("library\\bin") or p_low.endswith("library/bin"):
            continue
        filtered.append(p)

    system_root = env.get("SystemRoot", r"C:\Windows")
    safe_defaults = [
        ffmpeg_dir,
        str(Path(system_root) / "System32"),
        system_root,
    ]

    env["PATH"] = os.pathsep.join(safe_defaults + filtered)
    env["IMAGEIO_FFMPEG_EXE"] = ffmpeg_exe
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    return env


@contextmanager
def safe_ffmpeg_env():
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    old_env = os.environ.copy()
    try:
        os.environ.clear()
        os.environ.update(_build_safe_ffmpeg_env(ffmpeg_exe))
        yield ffmpeg_exe
    finally:
        os.environ.clear()
        os.environ.update(old_env)


def extract_audio(video_path, output_audio_path):
    video_path = Path(video_path)
    output_audio_path = Path(output_audio_path)
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)

    with safe_ffmpeg_env() as ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_audio_path),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        details = stderr if stderr else stdout
        raise RuntimeError(
            "FFmpeg audio extraction failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Details: {details}"
        )

    if not output_audio_path.exists() or output_audio_path.stat().st_size == 0:
        raise RuntimeError("Audio extraction finished, but the output audio file was not created.")


def load_wav_as_float32(audio_path):
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    with wave.open(str(audio_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frame_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width != 2:
        raise RuntimeError(f"Unsupported WAV sample width: {sample_width * 8} bits")
    if n_channels != 1:
        raise RuntimeError(f"Expected mono WAV, got {n_channels} channels")
    if frame_rate != 16000:
        raise RuntimeError(f"Expected 16kHz WAV, got {frame_rate}Hz")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def transcribe_audio(audio_path):
    model = get_whisper_model()
    audio_array = load_wav_as_float32(audio_path)
    return model.transcribe(audio_array, fp16=False)


def process_video_audio(video_path):
    video_path = Path(video_path)
    base_name = video_path.stem

    out_dir = AUDIO_TRANSCRIPTS_DIR / base_name
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_path = out_dir / f"{base_name}.wav"
    text_path = out_dir / f"{base_name}.txt"
    segments_path = out_dir / f"{base_name}_segments.json"
    local_index_path = out_dir / f"{base_name}_inverted_index.json"

    extract_audio(video_path, audio_path)
    result = transcribe_audio(audio_path)

    text_path.write_text(result["text"], encoding="utf-8")
    segments_path.write_text(
        json.dumps(result["segments"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    local_index = build_inverted_index(result["segments"], video_path.name)
    local_index_path.write_text(
        json.dumps(local_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    merge_into_global_audio_index(local_index)

    semantic_entries = build_semantic_index(result["segments"], video_path.name)
    merge_into_semantic_audio_index(semantic_entries)

    return {
        "video": video_path.name,
        "audio_path": str(audio_path),
        "text_path": str(text_path),
        "segments_path": str(segments_path),
        "local_index_path": str(local_index_path),
        "num_segments": len(result["segments"]),
    }


def build_audio_index(videos_dir):
    videos_dir = Path(videos_dir)
    processed = []

    for path in videos_dir.iterdir():
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            processed.append(process_video_audio(path))

    return {
        "num_videos": len(processed),
        "items": processed,
        "global_index_path": str(GLOBAL_AUDIO_INDEX_PATH),
        "semantic_index_path": str(SEMANTIC_AUDIO_INDEX_PATH),
    }


def search_audio_exact(query):
    if not GLOBAL_AUDIO_INDEX_PATH.exists():
        return []

    global_index = load_global_audio_index()
    stemmed_query = preprocess(query)

    seen = set()
    results = []

    for token in stemmed_query:
        for seg in global_index.get(token, []):
            key = (seg["video"], seg["segment_id"])
            if key in seen:
                continue
            seen.add(key)
            results.append(
                {
                    "match_type": "exact",
                    "score": 1.0,
                    "video": seg["video"],
                    "segment_id": seg["segment_id"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                }
            )

    return results


def search_audio_semantic(query, threshold=AUDIO_SEMANTIC_THRESHOLD, top_k=AUDIO_TOP_K):
    if not SEMANTIC_AUDIO_INDEX_PATH.exists():
        return []

    semantic_index = load_semantic_audio_index()
    if not semantic_index:
        return []

    model = get_semantic_model()
    query_embedding = model.encode(query, convert_to_tensor=True)

    results = []
    for entry in semantic_index:
        seg_embedding = torch.tensor(
            entry["embedding"],
            dtype=query_embedding.dtype,
            device=query_embedding.device,
        )
        score = float(util.cos_sim(query_embedding, seg_embedding)[0][0])

        if score >= threshold:
            results.append(
                {
                    "match_type": "semantic",
                    "score": round(score, 4),
                    "video": entry["video"],
                    "segment_id": entry["segment_id"],
                    "start": entry["start"],
                    "end": entry["end"],
                    "text": entry["text"],
                }
            )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def search_audio(query, threshold=AUDIO_SEMANTIC_THRESHOLD, top_k=AUDIO_TOP_K):
    exact_results = search_audio_exact(query)
    semantic_results = search_audio_semantic(query, threshold=threshold, top_k=top_k)

    seen = {(r["video"], r["segment_id"]) for r in exact_results}
    merged = list(exact_results)

    for item in semantic_results:
        key = (item["video"], item["segment_id"])
        if key not in seen:
            merged.append(item)

    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[: max(top_k, len(exact_results))]


def audio_index_exists():
    return GLOBAL_AUDIO_INDEX_PATH.exists() or SEMANTIC_AUDIO_INDEX_PATH.exists()


__all__ = [
    "build_audio_index",
    "search_audio",
    "format_time",
    "audio_index_exists",
]