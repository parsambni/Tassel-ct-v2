"""Patient-level discovery, label audit and deterministic split management."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def discover_msd_patients(data_root):
    """Pair MSD training images and labels by ID, rejecting ambiguous pairs."""
    def index(folder):
        files = {}
        for path in (Path(data_root) / folder).iterdir():
            if path.name.startswith(".") or not path.name.endswith((".nii", ".nii.gz")):
                continue
            key = path.name.removesuffix(".gz").removesuffix(".nii")
            if key in files:
                raise ValueError(f"Duplicate {folder} ID: {key}")
            files[key] = str(path.resolve())
        return files

    images, labels = index("imagesTr"), index("labelsTr")
    if not images or images.keys() != labels.keys():
        raise ValueError(f"Empty or unpaired dataset: {sorted(images.keys() ^ labels.keys())}")
    return [dict(patient_id=i, image_path=images[i], label_path=labels[i])
            for i in sorted(images)]


def audit_dataset(data_root, output_csv=None):
    """Read image headers and one label volume at a time. Percentages use 0–100."""
    rows = []
    for patient in discover_msd_patients(data_root):
        image = nib.load(patient["image_path"])
        label = nib.load(patient["label_path"])
        shape = image.shape[:3]
        if len(shape) != 3 or label.shape != shape:
            raise ValueError(f"{patient['patient_id']}: shape mismatch {shape} vs {label.shape}")
        spacing = tuple(map(float, image.header.get_zooms()[:3]))
        if not np.all(np.isfinite(spacing)) or min(spacing) <= 0:
            raise ValueError(f"Invalid spacing for {patient['patient_id']}")
        mask = np.asanyarray(label.dataobj)
        row = {**patient, **dict(zip(("H", "W", "D"), shape)),
               **dict(zip(("sx", "sy", "sz"), spacing))}
        for c in range(3):
            count = int(np.count_nonzero(mask == c))
            row[f"class{c}_count"] = count
            row[f"class{c}_pct"] = 100 * count / mask.size
            row[f"has_class{c}"] = count > 0
        unexpected = {}
        if sum(row[f"class{c}_count"] for c in range(3)) != mask.size:
            ids, counts = np.unique(mask, return_counts=True)
            unexpected = {str(i): int(n) for i, n in zip(ids, counts) if i not in (0, 1, 2)}
        row["unexpected_counts"] = json.dumps(unexpected)
        row["unexpected_pct"] = 100 * sum(unexpected.values()) / mask.size
        row["affine_mismatch"] = not np.allclose(image.affine, label.affine, atol=1e-4)
        rows.append(row)
        del mask

    df = pd.DataFrame(rows)
    summary = {"total_patients": len(df)}
    for name, columns in [("shape_HWD", ["H", "W", "D"]), ("spacing_mm", ["sx", "sy", "sz"])]:
        summary[name] = {stat: df[columns].agg(stat).tolist() for stat in ("min", "median", "max")}
    summary["missing_classes"] = {
        str(c): df.loc[~df[f"has_class{c}"], "patient_id"].tolist() for c in range(3)
    }
    summary["unexpected_counts"] = {r.patient_id: json.loads(r.unexpected_counts)
                                    for r in df.itertuples() if r.unexpected_counts != "{}"}
    summary["affine_mismatches"] = df.loc[df.affine_mismatch, "patient_id"].tolist()
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df, summary


PARTS = ("train", "val", "test")


def validate_splits(splits, available_patients=None):
    """Require three nonempty, disjoint ID lists and optional exact coverage."""
    seen = set()
    for name in PARTS:
        ids = splits.get(name)
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids):
            raise ValueError(f"Invalid or empty {name} split")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"Duplicate or overlapping IDs in {name}")
        seen.update(ids)
    if available_patients is not None and seen != set(available_patients):
        raise ValueError("Patient coverage mismatch")
    return True


def save_splits(splits, path):
    """Persist a validated split manifest."""
    validate_splits(splits)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")


def load_splits(path):
    """Read and validate a split manifest."""
    splits = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_splits(splits)
    return splits


def _allocate(weights, total, keys=None):
    """Largest-remainder allocation, including strata too small for sklearn."""
    quotas = np.asarray(weights, dtype=float) * total / sum(weights)
    counts = np.floor(quotas).astype(int)
    # Resolve tied remainders by the largest class and quartile deficits.
    remaining = set(range(len(counts)))
    for _ in range(total - counts.sum()):
        deficit = quotas - counts

        def priority(i):
            if keys is None:
                return deficit[i], -i
            presence = sum(deficit[j] for j, k in enumerate(keys) if k[:2] == keys[i][:2])
            quartile = sum(deficit[j] for j, k in enumerate(keys) if k[2] == keys[i][2])
            return deficit[i], presence, quartile, -i

        winner = max(remaining, key=priority)
        counts[winner] += 1
        remaining.remove(winner)
    return counts


def make_stratified_splits(audit_df, train_ratio=0.70, val_ratio=0.15,
                           test_ratio=0.15, seed=2026):
    """Stratify by class presence and quartiles of foreground volume in mm³."""
    ratios = [train_ratio, val_ratio, test_ratio]
    if min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Positive ratios must sum to one")
    df = audit_df.sort_values("patient_id").reset_index(drop=True)
    if len(df) < 3 or not df.patient_id.is_unique:
        raise ValueError("Need at least three unique patients and no duplicates")
    targets = _allocate(ratios, len(df))
    for i in np.flatnonzero(targets == 0):
        targets[targets.argmax()] -= 1
        targets[i] += 1

    volume = (df.class1_count + df.class2_count) * df.sx * df.sy * df.sz
    df["quartile"] = np.searchsorted(volume.quantile([.25, .5, .75]), volume)
    rng = np.random.default_rng(seed)
    strata = df.groupby(["has_class1", "has_class2", "quartile"])
    groups = [rng.permutation(group.patient_id).tolist() for _, group in strata]
    sizes = np.array(list(map(len, groups)))
    keys = list(strata.indices)
    train = _allocate(sizes, targets[0], keys)
    val = _allocate(sizes - train, targets[1], keys)
    splits = {name: [] for name in PARTS}
    for ids, n, m in zip(groups, train, val):
        splits["train"].extend(ids[:n])
        splits["val"].extend(ids[n:n + m])
        splits["test"].extend(ids[n + m:])
    for name in PARTS:
        splits[name].sort()
    splits.update(seed=seed, ratios=dict(zip(PARTS, ratios)), test_locked=True)
    validate_splits(splits, df.patient_id)
    return splits


def select_label_budget(train_ids, labeled_ratio, seed, audit_df=None):
    """Sample train only, reserving joint or separate class carriers if needed."""
    ids = sorted(train_ids)
    if not 0 <= labeled_ratio <= 1 or len(set(ids)) != len(ids):
        raise ValueError("Expected a ratio in [0, 1] and unique train IDs")
    if labeled_ratio == 0 or labeled_ratio == 1 or not ids:
        return (ids, []) if labeled_ratio == 1 else ([], ids)
    n = max(1, round(len(ids) * labeled_ratio))
    order = np.random.default_rng(seed).permutation(ids).tolist()
    required = []
    if audit_df is not None:
        flags = audit_df.set_index("patient_id").loc[order, ["has_class1", "has_class2"]]
        joint = flags.index[flags.all(axis=1)]
        if len(joint):
            required = [joint[0]]
        else:
            for col in flags:
                carriers = flags.index[flags[col]]
                if len(carriers):
                    required.append(carriers[0])
        if len(required) > n:
            raise ValueError("Label budget too small to cover both classes")
    chosen = set((required + [i for i in order if i not in required])[:n])
    return sorted(chosen), sorted(set(ids) - chosen)
