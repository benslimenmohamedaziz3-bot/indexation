from pathlib import Path
import torch

ROOT_DIR = Path(__file__).resolve().parent

VIDEOS_DIR = ROOT_DIR / "videos"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

THUMBS_DIR = ARTIFACTS_DIR / "thumbs"
INDEX_FILE = ARTIFACTS_DIR / "index.json"

AUDIO_ARTIFACTS_DIR = ARTIFACTS_DIR / "audio"
AUDIO_TRANSCRIPTS_DIR = AUDIO_ARTIFACTS_DIR / "transcripts"
GLOBAL_AUDIO_INDEX_PATH = AUDIO_ARTIFACTS_DIR / "global_inverted_index.json"
SEMANTIC_AUDIO_INDEX_PATH = AUDIO_ARTIFACTS_DIR / "semantic_index.json"

VIDEOS_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)
THUMBS_DIR.mkdir(exist_ok=True)
AUDIO_ARTIFACTS_DIR.mkdir(exist_ok=True)
AUDIO_TRANSCRIPTS_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DETECTION_MODEL = "yolo11x.pt"
TRACKER_CFG = "botsort.yaml"
DETECTION_CONF = 0.22
DETECTION_IOU = 0.55
IMAGE_SIZE = 1280

FRAME_STRIDE = 1
MAX_MISSED_FRAMES = 2

EMBED_EVERY_N_FRAMES = 3
BOX_IOU_SAVE_THRESHOLD = 0.85

CLIP_MODEL = "ViT-L-14"
CLIP_PRETRAIN = "openai"
MIN_SEARCH_SCORE = 0.20
TOP_K = 12
EXACT_LABEL_BONUS = 0.30
ATTRIBUTE_BONUS = 0.18

THUMB_SIZE = (320, 180)

ATTRIBUTE_PROMPTS = {
    "glasses": ("a person wearing glasses", "a person without glasses"),
    "sunglasses": ("a person wearing sunglasses", "a person without sunglasses"),
    "hat": ("a person wearing a hat", "a person without a hat"),
    "helmet": ("a person wearing a helmet", "a person without a helmet"),
    "beard": ("a person with a beard", "a person without a beard"),
    "mask": ("a person wearing a face mask", "a person without a face mask"),
    "backpack": ("a person carrying a backpack", "a person without a backpack"),
    "phone": ("a person using a phone", "a person not using a phone"),
    "running": ("a person running", "a person standing still"),
    "sitting": ("a person sitting", "a person standing"),
}

PERSON_LABELS = {"person", "man", "woman", "child"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

AUDIO_EXTENSIONS = VIDEO_EXTENSIONS
WHISPER_MODEL = "small"
SEMANTIC_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
AUDIO_SEMANTIC_THRESHOLD = 0.45
AUDIO_TOP_K = 10