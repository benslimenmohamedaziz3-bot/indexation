import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from ultralytics import YOLO

from settings import (
    VIDEOS_DIR,
    INDEX_FILE,
    THUMBS_DIR,
    DEVICE,
    DETECTION_MODEL,
    TRACKER_CFG,
    DETECTION_CONF,
    DETECTION_IOU,
    IMAGE_SIZE,
    FRAME_STRIDE,
    MAX_MISSED_FRAMES,
    EMBED_EVERY_N_FRAMES,
    BOX_IOU_SAVE_THRESHOLD,
    CLIP_MODEL,
    CLIP_PRETRAIN,
    MIN_SEARCH_SCORE,
    TOP_K,
    EXACT_LABEL_BONUS,
    ATTRIBUTE_BONUS,
    ATTRIBUTE_PROMPTS,
    PERSON_LABELS,
    THUMB_SIZE,
    VIDEO_EXTENSIONS,
)

_MODELS = None
_TEXT_BANK = None


def normalize_text(text):
    text = str(text).strip().lower()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def format_time(sec):
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:05.2f}"


def cosine_sim(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def get_models():
    global _MODELS
    if _MODELS is not None:
        return _MODELS

    detector = YOLO(DETECTION_MODEL)

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL,
        pretrained=CLIP_PRETRAIN,
        device=DEVICE,
    )
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)

    _MODELS = {
        "det": detector,
        "clip": clip_model,
        "prep": preprocess,
        "tokenizer": tokenizer,
    }
    return _MODELS


def clamp_box(box, w, h):
    x1, y1, x2, y2 = [int(v) for v in box]
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def crop_from_box(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(box, w, h)
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def encode_crops(crops):
    m = get_models()
    model = m["clip"]
    prep = m["prep"]

    imgs = []
    idxs = []

    for i, crop in enumerate(crops):
        if crop is None:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        imgs.append(prep(Image.fromarray(rgb)))
        idxs.append(i)

    if not imgs:
        return [None] * len(crops)

    batch = torch.stack(imgs).to(DEVICE)

    with torch.no_grad():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)

    feats = feats.cpu().numpy()

    out = [None] * len(crops)
    for i, j in enumerate(idxs):
        out[j] = feats[i]

    return out


def encode_text(text):
    m = get_models()
    model = m["clip"]
    tokenizer = m["tokenizer"]

    tokens = tokenizer([normalize_text(text)]).to(DEVICE)

    with torch.no_grad():
        feat = model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)

    return feat[0].cpu().numpy()


def split_frames(frames):
    if not frames:
        return []

    frames = sorted(frames)
    segments = []

    start = frames[0]
    prev = frames[0]

    for f in frames[1:]:
        if f - prev <= MAX_MISSED_FRAMES + 1:
            prev = f
        else:
            segments.append((start, prev))
            start = f
            prev = f

    segments.append((start, prev))
    return segments


def compute_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter

    return inter / union if union > 0 else 0.0


def should_save(tr, frame_idx, conf, box):
    if not tr["frames"]:
        return True

    if frame_idx % EMBED_EVERY_N_FRAMES == 0:
        return True

    if conf > tr["best_conf"]:
        return True

    last_box = tr.get("last_box")
    if last_box is None:
        return True

    iou = compute_iou(last_box, box)
    if iou < BOX_IOU_SAVE_THRESHOLD:
        return True

    return False


def process_video(video_path):
    m = get_models()
    model = m["det"]

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    tracks = {}
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if FRAME_STRIDE > 1 and frame_idx % FRAME_STRIDE != 0:
            frame_idx += 1
            continue

        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER_CFG,
            conf=DETECTION_CONF,
            iou=DETECTION_IOU,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False,
        )

        if not results or results[0].boxes is None:
            frame_idx += 1
            continue

        boxes = results[0].boxes
        ids = (
            boxes.id.int().cpu().numpy()
            if boxes.id is not None
            else np.arange(len(boxes.xyxy))
        )

        for box, conf, cls, tid in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy(),
            ids,
        ):
            label = normalize_text(results[0].names[int(cls)])
            tid = str(tid)

            if tid not in tracks:
                tracks[tid] = {
                    "frames": [],
                    "samples": [],
                    "best_conf": -1.0,
                    "label_votes": Counter(),
                    "last_box": None,
                }

            tr = tracks[tid]
            tr["frames"].append(frame_idx)
            tr["label_votes"][label] += 1

            crop = crop_from_box(frame, box)

            if should_save(tr, frame_idx, float(conf), box):
                emb = encode_crops([crop])[0]
                if emb is not None:
                    tr["samples"].append((frame_idx, emb))
                    tr["last_box"] = box.tolist()
                    tr["best_conf"] = max(tr["best_conf"], float(conf))

        frame_idx += 1

    cap.release()

    segments = []

    for tid, tr in tracks.items():
        if not tr["samples"] or not tr["frames"] or not tr["label_votes"]:
            continue

        label = tr["label_votes"].most_common(1)[0][0]

        for start_f, end_f in split_frames(tr["frames"]):
            embs = [e for f, e in tr["samples"] if start_f <= f <= end_f]
            if not embs:
                continue

            emb = np.mean(embs, axis=0)
            emb = emb / (np.linalg.norm(emb) + 1e-12)

            segments.append(
                {
                    "video": video_path.name,
                    "video_path": str(video_path),
                    "label": label,
                    "start_time": start_f / fps,
                    "end_time": (end_f + 1) / fps,
                    "embedding": emb.tolist(),
                }
            )

    return segments


def build_index(videos_dir=None):
    videos_dir = Path(videos_dir) if videos_dir is not None else VIDEOS_DIR
    videos = [
        p for p in videos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]

    all_segments = []
    for v in videos:
        all_segments.extend(process_video(v))

    data = {
        "num_videos": len(videos),
        "num_segments": len(all_segments),
        "segments": all_segments,
    }

    INDEX_FILE.write_text(json.dumps(data, indent=2))
    return data


def load_index():
    if not INDEX_FILE.exists() or INDEX_FILE.stat().st_size == 0:
        return {
            "num_videos": 0,
            "num_segments": 0,
            "segments": [],
        }

    data = json.loads(INDEX_FILE.read_text())

    if "segments" not in data:
        data["segments"] = []

    data.setdefault("num_videos", 0)
    data.setdefault("num_segments", len(data["segments"]))

    return data


_LABEL_CACHE = {}

def search(index, query, top_k=TOP_K):
    query_norm = normalize_text(query)
    q_emb = encode_text(query_norm)

    global _LABEL_CACHE

    results = []
    for seg in index.get("segments", []):
        sim = cosine_sim(q_emb, seg["embedding"])
        
        orig_label = seg["label"]
        if orig_label == query_norm:
            sim += EXACT_LABEL_BONUS

        if sim > MIN_SEARCH_SCORE:
            item = dict(seg)
            item["score"] = sim
            
            if orig_label not in _LABEL_CACHE:
                _LABEL_CACHE[orig_label] = encode_text(orig_label)
                
            sim_label = cosine_sim(_LABEL_CACHE[orig_label], item["embedding"])
            
            if sim > sim_label and orig_label != query_norm:
                item["label"] = query_norm
                item["yolo_label"] = orig_label

            results.append(item)

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


__all__ = ["build_index", "load_index", "search", "format_time"]