"""Run supervised patch training on the train and validation partitions."""

import argparse
from pathlib import Path
import sys
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, get_worker_info
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.augment import WeakAugmentation
from src.data import PatchDataset25D, VolumeLRUCache, load_splits, select_label_budget
from src.engine import SupervisedEngine
from src.losses import build_supervised_loss
from src.models import build_model


def load_config(path):
    child = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "inherits" not in child:
        return child
    cfg = load_config(path.parent / child.pop("inherits"))
    for key, value in child.items():
        if isinstance(value, dict):
            cfg.setdefault(key, {}).update(value)
        else:
            cfg[key] = value
    return cfg


def seed_worker(worker_id):
    dataset = get_worker_info().dataset
    dataset.rng = np.random.default_rng(torch.initial_seed())
    dataset.transform.rng = np.random.default_rng(torch.initial_seed() + 1)


class FixedValidationPatches(PatchDataset25D):
    """Replay the same unaugmented locations each epoch without storing patches."""

    def __init__(self, *args, seed, **kwargs):
        super().__init__(*args, seed=seed, **kwargs)
        self.seed = seed

    def __getitem__(self, index):
        self.rng = np.random.default_rng([self.seed, index])
        return super().__getitem__(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/supervised.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labeled-ratio", type=float, default=1.)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.get("method", "supervised") != "supervised" or not 0 < args.labeled_ratio <= 1:
        parser.error("Expected supervised mode and labeled ratio in (0, 1]")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    data, train = cfg["data"], cfg["train"]
    if args.epochs is not None:
        train["epochs"] = args.epochs
    if args.batch_size is not None:
        data["batch_size"] = args.batch_size
    if args.output_dir:
        train["output_dir"] = str(args.output_dir)
    splits = load_splits(ROOT / cfg["dataset"]["splits_file"])
    if args.smoke:
        train["epochs"] = 2
        data.update(batch_size=2, patches_per_patient=2, num_workers=0)
        train_ids, val_ids = splits["train"][:2], splits["val"][:1]
    else:
        train_ids, _ = select_label_budget(splits["train"], args.labeled_ratio, args.seed)
        val_ids = splits["val"]
    if min(train["epochs"], data["batch_size"]) < 1:
        parser.error("Epochs and batch size must be positive")
    cfg.update(seed=args.seed, train_ids=train_ids, val_ids=val_ids, smoke=args.smoke)
    name = args.run_name or datetime.now().strftime(
        ("smoke" if args.smoke else "supervised") + "_%Y%m%d_%H%M%S")
    output = ROOT / train["output_dir"] / name
    cache = VolumeLRUCache(data["lru_cache_patients"])
    common = dict(cache_dir=ROOT / cfg["dataset"]["cache_dir"], patch_size=data["patch_size"],
                  slice_context=data["slice_context"], patches_per_patient=data["patches_per_patient"],
                  seed=args.seed, lru_cache=cache)
    training = PatchDataset25D(train_ids, **common, fg_oversample_prob=data["fg_oversample_prob"],
                               transform=WeakAugmentation(seed=args.seed, **cfg["augment"]["weak"]))
    validation = FixedValidationPatches(val_ids, **common,
                                        fg_oversample_prob=1. if args.smoke else data["fg_oversample_prob"])
    train_loader = DataLoader(training, batch_size=data["batch_size"], shuffle=True,
                              num_workers=data["num_workers"], worker_init_fn=seed_worker)
    val_loader = DataLoader(validation, batch_size=data["batch_size"])
    model = build_model(cfg)
    engine = SupervisedEngine(model, build_supervised_loss(cfg), cfg, device, output)
    print(f"device={device} amp={engine.amp} parameters={sum(p.numel() for p in model.parameters())}")
    print(f"train={len(train_ids)} val={len(val_ids)} batch_size={data['batch_size']} output={output}")
    if args.smoke:
        print(f"train_ids={train_ids} val_ids={val_ids}", flush=True)
    engine.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()
