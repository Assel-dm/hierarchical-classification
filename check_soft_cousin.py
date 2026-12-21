"""Kairos interactive check: one real iNat19-H update, without writing checkpoints."""
import torch

import config as cfg
from common.data import build_loaders
from common.models import SpeciesClassifier, make_optimizer, resolve_model_settings
from common.training import seed_everything
from datasets.inaturalist19 import load_inaturalist19
from main import build_criterion


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: start this check inside runGHSession.sh")
    variant, params = "soft_cousin", (10, 0.5)
    if cfg.DATASET != "inaturalist19_h" or cfg.METHOD != "mbm" or (variant, params) not in cfg.EXPERIMENTS:
        raise ValueError("Check DATASET, METHOD and EXPERIMENTS in config.py")
    device = torch.device("cuda")
    seed = cfg.SEEDS[0]
    seed_everything(seed)
    print("GPU:", torch.cuda.get_device_name(device), "| dataset:", cfg.DATASET_ROOT, flush=True)
    data = load_inaturalist19(cfg.DATASET_ROOT, cfg.INAT_HIERARCHY_FILE, cfg.INAT_CATEGORIES_FILE)
    counts = {split: len(samples) for split, samples in data["samples"].items()}
    print("Species:", len(data["species"]), "| images:", counts, flush=True)
    if len(data["species"]) != 1010 or counts != {"train": 187385, "validation": 40121, "test": 40737}:
        raise ValueError("Dataset counts differ from the Sureli iNat19-H reference")
    settings = resolve_model_settings(cfg.MODEL_KEY, cfg.IMAGE_SIZE, cfg.HEAD_DROPOUT, cfg.FREEZE_BATCH_NORM)
    model = SpeciesClassifier(settings, len(data["species"]), pretrained=cfg.PRETRAINED)
    model.set_stage("full")
    model.to(device).train()
    loss_fn = build_criterion(variant, params, data, {}).to(device)
    optimizer = make_optimizer(model, cfg.STAGE_SETTINGS["full"]["learning_rate"])
    loaders = build_loaders(data, settings, cfg.BATCH_SIZE, cfg.NUM_WORKERS, seed, cfg.AUGMENTATION, device)
    x, y = next(iter(loaders["train"]))
    loss = loss_fn(model(x.to(device)), y.to(device))
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    print(f"OK Soft Cousin | beta=10 gamma=0.5 | batch={len(y)} | loss={loss.item():.4f}", flush=True)


if __name__ == "__main__":
    main()
