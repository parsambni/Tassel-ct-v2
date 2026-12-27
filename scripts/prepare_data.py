"""Audit, split or preprocess Task08 and prepare external NIfTI cohorts."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import nibabel as nib
import numpy as np
import yaml

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data

CSV = ROOT / "data_cache/task08_audit.csv"
SUMMARY = CSV.with_name("task08_audit_summary.json")
SPLITS = ROOT / "splits/task08_v2.json"


def detect_root():
    name = "Task08_HepaticVessel"
    for base in (ROOT.parent / "dataset", ROOT.parent):
        for path in (base / name, base / name / name):
            if all((path / folder).is_dir() for folder in ("imagesTr", "labelsTr")):
                return path
    raise FileNotFoundError("Pass --data-root pointing to imagesTr and labelsTr's parent")


def sanity_previews(patients, manifest, cache, config):
    """Compare corresponding axial slices, using only training cases."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    output = ROOT / "outputs/preprocess_sanity"
    output.mkdir(parents=True, exist_ok=True)
    train = set(data.load_splits(ROOT / config["dataset"]["splits_file"])["train"])
    colors = ["#00d9ff", "#ff5378"]
    selected = [p for p in patients if p["patient_id"] in train and p["patient_id"] in manifest]
    for patient in selected[:3]:
        pid = patient["patient_id"]
        with np.load(cache / f"{pid}.npz") as archive:
            image, label = archive["image"], archive["label"]
        counts = [np.sum(label == c, axis=(0, 1)) for c in (1, 2)]
        z = int(np.argmax((counts[0] + 1) * (counts[1] + 1)))
        start, stop = manifest[pid]["crop"][2]
        native_z = start + round(z * (stop - start - 1) / max(1, label.shape[2] - 1))
        native = nib.load(patient["image_path"]).dataobj[:, :, native_z]
        mask = nib.load(patient["label_path"]).dataobj[:, :, native_z]
        native = data.window_and_normalize_ct(native, *config["preprocess"]["hu_window"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 6))
        for ax, img, seg, title in [
            (axes[0], native, mask, f"Original · z={native_z}"),
            (axes[1], image[:, :, z], label[:, :, z], f"Preprocessed · z={z}"),
        ]:
            ax.imshow(img.T.astype(float), cmap="gray", vmin=0, vmax=1, origin="lower")
            for c, color in enumerate(colors, 1):
                if (seg == c).any():
                    ax.contour((seg == c).T, levels=[0.5], colors=[color], linewidths=1)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(pid, weight="bold")
        fig.legend([Patch(color=c) for c in colors], ["1  Vessel", "2  Tumor"],
                   loc="lower center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, .06, 1, .98))
        fig.savefig(output / f"{pid}.png", dpi=150)
        plt.close(fig)
        print(output / f"{pid}.png")


def run_preprocess(args):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = args.data_root or ROOT / config["dataset"]["data_root"]
    cache = ROOT / config["dataset"]["cache_dir"]
    patients = data.discover_msd_patients(root)
    if args.splits_file:
        config["dataset"]["splits_file"] = str(args.splits_file.resolve())
    if args.splits:
        path = ROOT / config["dataset"].get("splits_file", SPLITS)
        splits = data.load_splits(path)
        selected = {pid for name in args.splits for pid in splits[name]}
        missing = selected.difference(p["patient_id"] for p in patients)
        if missing:
            raise ValueError(f"Split patients missing from dataset: {sorted(missing)}")
        patients = [p for p in patients if p["patient_id"] in selected]
    patients = patients[:args.limit]
    ids = [p["patient_id"] for p in patients]
    start = perf_counter()
    manifest = data.preprocess_dataset(root, cache, config, ids, args.overwrite)
    print(f"Cache time: {perf_counter() - start:.2f} s", flush=True)
    print("Directory bytes:", sum(p.stat().st_size for p in cache.iterdir() if p.is_file()))
    shapes = np.array([m["new_shape"] for m in manifest.values()])
    print("Min/median/max:", shapes.min(0), np.median(shapes, 0), shapes.max(0))
    print("Lost classes:", {k: m["lost_classes"] for k, m in manifest.items() if m["lost_classes"]})
    if args.sanity_viz:
        sanity_previews(patients, manifest, cache, config)
        sample = np.random.default_rng(2026).choice(ids, 100, replace=len(ids) < 100)
        start = perf_counter()
        for pid in sample:
            with np.load(cache / f"{pid}.npz") as archive:
                for key in archive.files:
                    archive[key]  # Force full array reads, not just the ZIP directory.
        print(f"100 full NPZ reads: {perf_counter() - start:.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--make-splits", action="store_true")
    mode.add_argument("--preprocess", action="store_true")
    mode.add_argument("--prepare-external", action="store_true")
    parser.add_argument("--external-root", type=Path)
    parser.add_argument("--external-cache-dir", type=Path, default=ROOT / "data_cache/external_preprocessed")
    parser.add_argument("--external-splits-out", type=Path, default=ROOT / "splits/external_ircadb.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        help="Preprocess only these partitions, before applying --limit")
    parser.add_argument("--splits-file", type=Path,
                        help="Override the configured split file (default splits/task08_v2.json)")
    parser.add_argument("--sanity-viz", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.splits or args.splits_file) and not args.preprocess:
        parser.error("--splits and --splits-file require --preprocess")
    if args.prepare_external:
        if not args.external_root:
            parser.error("--prepare-external requires --external-root")
        from scripts.train import load_config

        config = load_config(args.config)
        manifest = data.preprocess_external_dataset(
            args.external_root, args.external_cache_dir, config, args.external_splits_out)
        print(f"Prepared {len(manifest)} external patients in {args.external_cache_dir}")
        print(f"External split: {args.external_splits_out}")
        return
    if args.preprocess:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        return run_preprocess(args)
    root = args.data_root or detect_root()
    print(f"Dataset: {root}")
    refresh = args.audit_only or not (CSV.exists() and SUMMARY.exists())
    if not refresh:
        df = pd.read_csv(CSV, dtype={"patient_id": str})
        patients = data.discover_msd_patients(root)
        refresh = df[list(patients[0])].to_dict("records") != patients or any(
            Path(row[key]).stat().st_mtime_ns > CSV.stat().st_mtime_ns
            for row in patients for key in ("image_path", "label_path")
        )
    if refresh:
        df, summary = data.audit_dataset(root, CSV)
        SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(SUMMARY.read_text(encoding="utf-8"), end="")
    if args.audit_only:
        return

    splits = data.make_stratified_splits(df)
    if SPLITS.exists() and data.load_splits(SPLITS) != splits:
        raise ValueError("Refusing to overwrite a different locked split")
    data.save_splits(splits, SPLITS)
    for name in ("train", "val", "test"):
        subset = df.set_index("patient_id").loc[splits[name]]
        print(f"{name}: {len(subset)} patients")
        for c in (1, 2):
            fraction = subset[f"class{c}_pct"] / 100
            print(f"  Class {c}: mean={fraction.mean():.8f}, median={fraction.median():.8f}")


if __name__ == "__main__":
    main()
