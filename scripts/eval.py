"""Evaluate cached volumes with a supervised checkpoint."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train import load_config
from src.data import load_splits
from src.engine import sliding_window_predict_volume, sliding_window_predict_volume_3d
from src.metrics import component_size_stratification, compute_patient_metrics
from src.models import build_model


def summarize(rows, components):
    """Patient-weighted metrics and component-weighted detection/recall."""
    metrics = {}
    failures = {}
    for key in rows[0]:
        if key == "patient_id":
            continue
        values = np.asarray([r[key] for r in rows])
        if key.endswith("_failure"):
            failures[key] = int(values.sum())
            continue
        valid = values[np.isfinite(values)]
        metrics[key] = dict(mean=float(valid.mean()) if valid.size else None,
                            std=float(valid.std()) if valid.size else None,
                            nan_count=int(values.size - valid.size))
    pooled = {}
    for region, groups in components[0].items():
        pooled[region] = {}
        for group in groups:
            entries = [c[region][group] for c in components]
            n = sum(e["count"] for e in entries)
            hits = sum(e["detected"] for e in entries)
            recall = sum(e["mean_component_recall"] * e["count"] for e in entries if e["count"])
            pooled[region][group] = dict(count=n, detected=hits, detection_rate=hits/n if n else None,
                                          mean_component_recall=recall/n if n else None)
    return dict(patient_count=len(rows), metrics=metrics, empty_pred_failures=failures,
                components=pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--splits-file", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final_test:
        parser.error("Test split is locked. Final evaluation requires --confirm-final-test")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    cfg = load_config(args.config)
    settings, dataset = cfg["eval"], cfg["dataset"]
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        cfg["data"]["batch_size"] = args.batch_size
    ids = load_splits(args.splits_file or ROOT / dataset["splits_file"])[args.split][:args.limit]
    cache = args.cache_dir or ROOT / dataset["cache_dir"]
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("Requested CUDA device is unavailable")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_cfg = state.get("config", cfg)["model"]
    model = build_model(model_cfg)
    model.load_state_dict(state["model"])
    is_3d = model_cfg["name"] == "resunet3d"
    saved_data = state.get("config", {}).get("data", {})
    del state
    layout = torch.channels_last_3d if is_3d else torch.channels_last
    model.to(device, memory_format=layout).eval()
    options = dict(patch_size=cfg["data"]["patch_size"], slice_context=model_cfg["in_channels"],
                   overlap=settings["overlap"], num_classes=model_cfg["num_classes"],
                   batch_size=cfg["data"]["batch_size"], device=device, use_amp=cfg["train"]["use_amp"],
                   tta_flips=args.tta or settings["tta_flips"],
                   gaussian_sigma_scale=settings["gaussian_sigma_scale"], return_probs=False)
    predict = sliding_window_predict_volume
    if is_3d:
        predict = sliding_window_predict_volume_3d
        options.pop("slice_context")
        options["patch_size"] = cfg["data"].get("patch_size_3d", saved_data.get("patch_size_3d", [128, 128, 48]))
        if args.batch_size is None:
            options["batch_size"] = cfg["data"]["batch_size"] if "patch_size_3d" in cfg["data"] else saved_data.get("batch_size", 1)
    rows, components = [], []
    for pid in ids:
        spacing = manifest.get(pid, {}).get("target_spacing", cfg["preprocess"]["target_spacing"])
        with np.load(cache / f"{pid}.npz", allow_pickle=False) as archive:
            image, target = archive["image"], archive["label"]
        print(f"{pid}: inference {image.shape} on {device}", flush=True)
        pred, _ = predict(model, image, **options)
        del image
        print(f"{pid}: scoring at {spacing} mm", flush=True)
        row = compute_patient_metrics(pred, target, spacing)
        rows.append(dict(patient_id=pid, **row))
        components.append(component_size_stratification(
            pred, target, settings["small_component_max_voxels"], settings["medium_component_max_voxels"]))
        print(f"{pid}: mean_fg_dice={row['mean_fg_dice']:.6f}", flush=True)
        del pred, target

    output = args.output_dir or args.checkpoint.parent / f"eval_{args.split}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "patient_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, components)
    summary.update(split=args.split, checkpoint=str(args.checkpoint), patient_ids=ids,
                   evaluation={**settings, "tta_flips": options["tta_flips"]})
    (output / "eval_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} patient results to {output}")


if __name__ == "__main__":
    main()
