"""Run supervised or semi-supervised patch training on the train and validation partitions."""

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

from src.augment import WeakAugmentation, WeakAugmentation3D
from src.data import PatchDataset25D, PatchDataset3D, VolumeLRUCache, load_splits, select_label_budget
from src.engine import SupervisedEngine, SSLEngine
from copy import deepcopy
from src.losses import build_supervised_loss
from src.models import build_model
from src.methods import SSL_METHODS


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


class _FixedValidation:
    """Replay the same unaugmented locations each epoch without storing patches."""

    def __init__(self, *args, seed, **kwargs):
        super().__init__(*args, seed=seed, **kwargs)
        self.seed = seed

    def __getitem__(self, index):
        self.rng = np.random.default_rng([self.seed, index])
        return super().__getitem__(index)


class FixedValidationPatches(_FixedValidation, PatchDataset25D):
    pass


class FixedValidationPatches3D(_FixedValidation, PatchDataset3D):
    pass


def select_device(requested):
    """Pin this process to one visible CUDA device, or use the CPU."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"Requested device cuda:{index} unavailable. "
                             f"Visible GPUs: {torch.cuda.device_count()}")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--labeled-ratio", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps-per-epoch", type=int,
                        help="Successful optimizer updates per epoch (overrides YAML and smoke defaults)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="auto",
                        choices=("auto", "cpu", "cuda", "cuda:0", "cuda:1"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--splits-file", type=Path)
    parser.add_argument("--cache-patients", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume and not args.config:
        cfg = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)["config"]
    else:
        cfg = load_config(args.config or ROOT / "configs/supervised.yaml")
    if args.seed is None:
        args.seed = cfg.get("seed", 42)
    if args.labeled_ratio is None:
        args.labeled_ratio = cfg.get("labeled_ratio", 1.)
    args.smoke = args.smoke or cfg.get("smoke", False)
    method = cfg.get("method", "supervised")
    if method not in ("supervised", *SSL_METHODS) or not 0 < args.labeled_ratio <= 1:
        parser.error("Expected a supported training method and labeled ratio in (0, 1]")
    ssl = method != "supervised" and args.labeled_ratio < 1.
    try:
        device = select_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    cfg["device"] = str(device)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    data, train = cfg["data"], cfg["train"]
    is_3d = cfg["model"]["name"] == "resunet3d"
    if args.smoke:
        if is_3d and device.type == "cpu":
            data["patch_size_3d"] = [48, 48, 24]
        train["epochs"] = 2
        # Fresh smoke checks use tiny loader lengths. Keep a saved smoke budget on resume.
        if not args.resume or args.config:
            train["steps_per_epoch"] = None
        data.update(batch_size=2, patches_per_patient=2, num_workers=0)
    for key in ("cache_dir", "splits_file"):
        override = getattr(args, key)
        cfg["dataset"][key] = str((override or ROOT / cfg["dataset"][key]).resolve())
    if args.cache_patients is not None:
        data["lru_cache_patients"] = args.cache_patients
    if args.num_workers is not None:
        data["num_workers"] = args.num_workers
    if args.lr is not None:
        train["lr"] = args.lr
    if min(data["lru_cache_patients"], data["num_workers"]) < 0 or not train["lr"] > 0:
        parser.error("Cache and workers must be nonnegative, LR must be positive")
    if args.epochs is not None:
        train["epochs"] = args.epochs
    if args.steps_per_epoch is not None:
        if args.steps_per_epoch < 1:
            parser.error("--steps-per-epoch must be positive")
        train["steps_per_epoch"] = args.steps_per_epoch
    if args.batch_size is not None:
        data["batch_size"] = args.batch_size
    if args.output_dir:
        train["output_dir"] = str(args.output_dir.resolve())
    splits = load_splits(ROOT / cfg["dataset"]["splits_file"])
    if ssl:
        train_ids, unlabeled_ids = select_label_budget(splits["train"], args.labeled_ratio, args.seed)
        val_ids = splits["val"]
        if not train_ids or not unlabeled_ids:
            parser.error("SSL requires both labeled and unlabeled training patients")
        if args.smoke:
            train_ids, unlabeled_ids, val_ids = train_ids[:2], unlabeled_ids[:2], val_ids[:1]
        cfg["unlabeled_ids"] = unlabeled_ids
    elif args.smoke:
        train_ids, val_ids = splits["train"][:2], splits["val"][:1]
    else:
        train_ids, _ = select_label_budget(splits["train"], args.labeled_ratio, args.seed)
        val_ids = splits["val"]
    if min(train["epochs"], data["batch_size"]) < 1:
        parser.error("Epochs and batch size must be positive")
    cfg.update(labeled_ratio=args.labeled_ratio, seed=args.seed, train_ids=train_ids, val_ids=val_ids, smoke=args.smoke)
    name = args.run_name or datetime.now().strftime(
        (("smoke_" if args.smoke else "") + method) + "_%Y%m%d_%H%M%S_%f")
    output = ROOT / train["output_dir"] / name
    if args.resume and not args.run_name:
        output = (args.output_dir / args.resume.parent.name if args.output_dir
                  else args.resume.parent).resolve()
    if args.resume and output.resolve() != args.resume.resolve().parent and (output / "metrics.csv").exists():
        parser.error("Choose an unused output directory for a relocated checkpoint")
    if not args.resume and (output / "metrics.csv").exists():
        parser.error("Run exists. Choose a new name or pass --resume")
    train["output_dir"] = str(output.parent)
    cfg["run_dir"] = str(output)
    cache = VolumeLRUCache(data["lru_cache_patients"])
    common = dict(cache_dir=ROOT / cfg["dataset"]["cache_dir"],
                  patches_per_patient=data["patches_per_patient"], seed=args.seed, lru_cache=cache)
    weak = cfg["augment"]["weak"]
    if is_3d:
        dataset, fixed = PatchDataset3D, FixedValidationPatches3D
        common["patch_size"] = data["patch_size_3d"]
        transform = WeakAugmentation3D(seed=args.seed, **{k: weak[k] for k in ("brightness", "contrast", "gamma")})
    else:
        dataset, fixed = PatchDataset25D, FixedValidationPatches
        common.update(patch_size=data["patch_size"], slice_context=data["slice_context"])
        transform = WeakAugmentation(seed=args.seed, **weak)
    print(f"model={cfg['model']['name']} patch_size={common['patch_size']}")
    training = dataset(train_ids, **common, fg_oversample_prob=data["fg_oversample_prob"],
                       transform=transform)
    validation = fixed(val_ids, **common, fg_oversample_prob=1. if args.smoke else data["fg_oversample_prob"])
    train_loader = DataLoader(training, batch_size=data["batch_size"], shuffle=True,
                              num_workers=data["num_workers"], worker_init_fn=seed_worker)
    val_loader = DataLoader(validation, batch_size=data["batch_size"])
    model = build_model(cfg)
    engine_args = (model, build_supervised_loss(cfg), cfg, device, output)
    if ssl:
        unlabeled = dataset(unlabeled_ids, **common, include_labels=False, transform=deepcopy(transform))
        unlabeled_loader = DataLoader(unlabeled, batch_size=data["batch_size"], shuffle=True,
                                      num_workers=data["num_workers"], worker_init_fn=seed_worker)
        engine = SSLEngine(*engine_args, unlabeled_loader=unlabeled_loader)
        print(f"method={method} unlabeled={len(unlabeled_ids)} eval_teacher={cfg['ssl'].get('eval_teacher', False)}")
        if args.smoke:
            print(f"unlabeled_ids={unlabeled_ids}")
    else:
        engine = SupervisedEngine(*engine_args)
    if args.resume:
        engine.load_checkpoint(args.resume)
        print(f"Resumed {args.resume} epoch={engine.epoch} best={engine.best_score}")
    (output / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"cache_dir={common['cache_dir']} cache_patients={cache.max_items} "
          f"num_workers={data['num_workers']} lr={engine.optimizer.param_groups[0]['lr']}")
    print(f"device={device} amp={engine.amp} parameters={sum(p.numel() for p in model.parameters())}")
    print(f"train={len(train_ids)} val={len(val_ids)} batch_size={data['batch_size']} output={output}")
    if args.smoke:
        print(f"train_ids={train_ids} val_ids={val_ids}", flush=True)
    engine.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()
