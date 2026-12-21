"""Portable replay of the runs recorded in the source archive."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = json.loads((ROOT / "experiments" / "profiles.json").read_text(encoding="utf-8"))
PROFILE = os.getenv("HC_PROFILE", "inat19h_soft_cousin_v1")
if PROFILE not in PROFILES:
    raise ValueError(f"Unknown HC_PROFILE {PROFILE!r}. Run python config.py with HC_PROFILE unset.")
p = PROFILES[PROFILE]
base = Path(os.getenv("WORK") or Path.home()).expanduser()
if p["dataset"] == "inaturalist19_h":
    DATASET = "inaturalist19_h"
    default = base / "datasets" / "inaturalist-19-h"
    if (default / "inaturalist-19-h").is_dir():
        default = default / "inaturalist-19-h"
else:
    DATASET = "inat21"
    _, group, INAT21_SIZE = p["dataset"].split("_")
    default = base / "datasets" / ("inat21_subset_" + INAT21_SIZE) / group.capitalize()
DATASET_ROOT = Path(os.getenv("HC_DATASET_ROOT") or default).expanduser()
OUTPUT_ROOT = Path(os.getenv("HC_OUTPUT_ROOT") or base / "results" / "hc_replay").expanduser()
EXPERIMENT_NAME = PROFILE
INAT_HIERARCHY_FILE = os.getenv("HC_ISA_FILE") or None
INAT_CATEGORIES_FILE = os.getenv("HC_CATEGORIES_FILE") or None
INAT21_RANKS = ["order", "family", "genus", "species"]
INAT21_CHECK_FILES = True
MODEL_KEY = p["model"]["key"]
PRETRAINED = p["pretrained"]
IMAGE_SIZE = p["model"]["image_size"][0]
HEAD_DROPOUT = p["model"]["head_dropout"]
FREEZE_BATCH_NORM = p["model"]["freeze_bn"]
AUGMENTATION = p["augmentation"]
METHOD = p["method"]
HXE_NORMALIZE_WEIGHTS = False
EXPERIMENTS = [(v, tuple(x) if isinstance(x, list) else x) for v, x in p["experiments"]]
HAF_MARGIN = p["haf"].get("margin", 3.0)
HAF_MARGIN_MODE = p["haf"].get("margin_mode", "official")
HAF_MAX_PAIRS = p["haf"].get("max_pairs", 256)
HAF_MARGIN_RANKS = p["haf"].get("margin_ranks")
HAF_MONITOR = p["haf"].get("monitor", "val_loss")
SEEDS = [p["seed"]]
STAGES = [p["stage"]]
STAGE_SETTINGS = {p["stage"]: p["training"]}
BATCH_SIZE = p["batch_size"]
NUM_WORKERS = int(os.getenv("HC_WORKERS", p["num_workers"]))
DEVICE = os.getenv("HC_DEVICE", "auto")
RUN_TRAINING = True
RESUME_TRAINING = True
EVALUATE_VALIDATION = True
EVALUATE_TEST = False
SAVE_PROBABILITIES = False
MAKE_PLOTS = True
PREVIEW_AUGMENTATIONS = True

if __name__ == "__main__":
    print("Available campaigns")
    for name in sorted(PROFILES):
        print(name)
    print("Selected", PROFILE)
    print("Dataset", DATASET_ROOT)
    print("Results", OUTPUT_ROOT / EXPERIMENT_NAME)
    print("Runs", EXPERIMENTS)
