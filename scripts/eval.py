"""Evaluate cached volumes with supervised checkpoint ensembles."""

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
from src.data import load_external_ids, load_splits
from src.engine import sliding_window_predict_volume, sliding_window_predict_volume_3d
from src.metrics import (component_size_stratification, compute_patient_metrics,
                         postprocess_prediction, tune_postprocess, validate_postprocess_params)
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


def load_member(path, cfg, device, batch_size, tta_mode, use_student=False):
    """Resolve geometry independently for each checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model_cfg = state.get("config", cfg)["model"]
    data = state.get("config", {}).get("data", {})
    model = build_model(model_cfg)
    if "teacher_state_dict" in state and not use_student:
        model.load_state_dict(state["teacher_state_dict"])
        model.weight_source = "teacher"
    else:
        model.load_state_dict(state.get("model_state_dict", state.get("model")))
        model.weight_source = "student"
    is_3d = model_cfg["name"] == "resunet3d"
    if model_cfg.get("num_classes", 3) != 3:
        raise ValueError("Expected three-class checkpoints")
    settings = cfg["eval"]
    key = "patch_size_3d" if is_3d else "patch_size"
    patch = data.get(key, cfg["data"].get(key, [128, 128, 48]))
    options = dict(patch_size=patch, overlap=settings["overlap"], num_classes=3,
                   batch_size=batch_size or data.get("batch_size", 1 if is_3d else cfg["data"]["batch_size"]),
                   device=device, use_amp=cfg["train"]["use_amp"], tta_mode=tta_mode,
                   gaussian_sigma_scale=settings["gaussian_sigma_scale"], return_probs=True)
    if not is_3d:
        options["slice_context"] = model_cfg.get("in_channels", 5)
    predict = sliding_window_predict_volume_3d if is_3d else sliding_window_predict_volume
    layout = torch.channels_last_3d if is_3d else torch.channels_last
    return model.to(memory_format=layout).eval(), predict, options


def normalized_weights(weights, count):
    values = np.ones(count) if weights is None else np.asarray(weights, dtype=float)
    if (values.shape != (count,) or not np.isfinite(values).all() or
            (values < 0).any() or not np.isfinite(values.sum()) or values.sum() <= 0):
        raise ValueError("Supply one finite nonnegative weight per checkpoint with positive total")
    return values / values.sum()


def ensemble_probabilities(members, image, weights=None):
    """Accumulate one patient's softmax maps, keeping only one model on GPU."""
    result = np.zeros((3, *image.shape), dtype=np.float32)
    for (model, predict, options), weight in zip(members, normalized_weights(weights, len(members))):
        if not weight:
            continue
        model.to(options["device"])
        try:
            _, probabilities = predict(model, image, **options)
            probabilities *= float(weight)
            result += probabilities
            del probabilities
        finally:
            if len(members) > 1:
                model.cpu()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True, nargs="+")
    parser.add_argument("--use-student", action="store_true",
                        help="Use student weights even when an EMA teacher is available")
    parser.add_argument("--ensemble-weights", type=float, nargs="+")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--split", choices=("val", "test", "external"), default="val")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit", type=int)
    tta = parser.add_mutually_exclusive_group()
    tta.add_argument("--tta-mode", choices=("none", "lr", "all"))
    tta.add_argument("--tta", dest="tta_mode", action="store_const", const="all")
    filters = parser.add_mutually_exclusive_group()
    filters.add_argument("--tune-postprocess", action="store_true")
    filters.add_argument("--postprocess-params", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--splits-file", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    args = parser.parse_args()
    if args.split != "val" and args.tune_postprocess:
        parser.error("--tune-postprocess is allowed only on --split val")
    if args.split == "test" and not args.confirm_final_test:
        parser.error("Test split is locked. Final evaluation requires --confirm-final-test")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    cfg = load_config(args.config)
    settings, dataset = cfg["eval"], cfg["dataset"]
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    mode = args.tta_mode or ("all" if settings["tta_flips"] else "none")
    try:
        weights = normalized_weights(args.ensemble_weights, len(args.checkpoint))
        params = {}
        if args.postprocess_params:
            frozen = json.loads(args.postprocess_params.read_text(encoding="utf-8"))
            params = frozen.get("params", frozen)
        params = validate_postprocess_params(params)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.split == "external":
        ids = load_external_ids(args.splits_file or ROOT / "splits/external_ircadb.json")
        cache = args.cache_dir or ROOT / "data_cache/external_preprocessed"
    else:
        ids = load_splits(args.splits_file or ROOT / dataset["splits_file"])[args.split]
        cache = args.cache_dir or ROOT / dataset["cache_dir"]
    ids = ids[:args.limit]
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    if args.split == "external" and path.exists():
        if any(pid not in manifest for pid in ids):
            parser.error("External split contains IDs missing from the cache manifest")
        if any(manifest[pid].get("source", {}).get("roi_policy") == "body_only"
               and manifest[pid].get("cohort") != "external" for pid in ids):
            parser.error("Use the external cache instead of the Task08 cache")
    selected = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("Requested CUDA device is unavailable")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    members = [load_member(p, cfg, device, args.batch_size, mode, args.use_student)
               for p in args.checkpoint]
    sources = [model.weight_source for model, _, _ in members]
    print(f"Checkpoint weights: {sources}")
    output = args.output_dir or args.checkpoint[0].parent / f"eval_{args.split}"
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "validation_predictions"
    if args.tune_postprocess:
        predictions.mkdir(exist_ok=True)

    def spacing(pid):
        return manifest.get(pid, {}).get("target_spacing", cfg["preprocess"]["target_spacing"])

    def cached_cases():
        for pid in ids:
            with np.load(predictions / f"{pid}.npz") as stored, np.load(cache / f"{pid}.npz") as source:
                yield stored["pred"], source["label"], spacing(pid)

    def score(pred, target, mm):
        metrics = compute_patient_metrics(pred, target, mm)
        if args.split == "external" and not np.any(target == 2):
            # Tumor Dice is conditional on tumor presence. Keep union and FP metrics intact.
            metrics["c2_dice"] = np.nan
            metrics["mean_fg_dice"] = metrics["c1_dice"]
        return (metrics,
                component_size_stratification(pred, target, settings["small_component_max_voxels"],
                                              settings["medium_component_max_voxels"]))

    raw, processed = [], []

    def apply_filters(pred, target, mm, index):
        filtered = postprocess_prediction(pred, params)
        processed.append(raw[index] if np.array_equal(filtered, pred) else score(filtered, target, mm))

    for i, pid in enumerate(ids):
        with np.load(cache / f"{pid}.npz") as archive:
            image, target = archive["image"], archive["label"]
        print(f"{pid}: {len(members)} model(s), TTA={mode}, device={device}", flush=True)
        pred = ensemble_probabilities(members, image, weights).argmax(0).astype(np.uint8)
        del image
        if args.tune_postprocess:
            np.savez_compressed(predictions / f"{pid}.npz", pred=pred)
        raw.append(score(pred, target, spacing(pid)))
        if not args.tune_postprocess:
            apply_filters(pred, target, spacing(pid), i)
        del pred, target

    if args.tune_postprocess:
        params, grid = tune_postprocess(cached_cases)
        for i, case in enumerate(cached_cases()):
            apply_filters(*case, i)
        print(f"Validation parameters: {params}")

    summary = dict(weights=sources[0] if len(set(sources)) == 1 else sources, split=args.split, patient_ids=ids, patient_count=len(ids),
                   checkpoints=list(map(str, args.checkpoint)), ensemble_weights=weights.tolist(),
                   evaluation={**settings, "tta_mode": mode, "tta_flips": mode != "none"},
                   params=params)
    rows = []
    for stage, results in (("raw", raw), ("postprocessed", processed)):
        summary[stage] = summarize(*zip(*results))
        for pid, (metrics, _) in zip(ids, results):
            rows.append(dict(patient_id=pid, stage=stage, **metrics))
    with (output / "patient_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "eval_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.tune_postprocess:
        (output / "postprocess_params.json").write_text(
            json.dumps(dict(**summary, grid=grid), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(ids)} patient results to {output}")


if __name__ == "__main__":
    main()
