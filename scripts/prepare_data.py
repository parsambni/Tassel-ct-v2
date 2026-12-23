"""Audit Task08 and generate the locked V2 patient split."""

import argparse
import json
from pathlib import Path
import sys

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--make-splits", action="store_true")
    args = parser.parse_args()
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
