"""Patient-level discovery, label audit and deterministic split management."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom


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


def resample_volume(img_vol, label_vol, orig_spacing, target_spacing):
    """Resample aligned HWD arrays with linear HU and nearest label interpolation."""
    if img_vol.shape != label_vol.shape or img_vol.ndim != 3:
        raise ValueError("Expected matching 3D arrays")
    spacing = np.asarray([orig_spacing, target_spacing], dtype=float)
    if spacing.shape != (2, 3) or not np.isfinite(spacing).all() or spacing.min() <= 0:
        raise ValueError("Expected three positive spacings")
    factors = spacing[0] / spacing[1]
    if np.any(np.rint(factors * img_vol.shape) < 1):
        raise ValueError("Target spacing would collapse a dimension")
    image = zoom(img_vol, factors, order=1, output=np.float32)
    return image, zoom(label_vol, factors, order=0)


def compute_body_roi_bbox(img_hu, label_vol, body_hu_threshold=-500.0, margin=12):
    """Return native-grid slices enclosing body and labels, or all for empty scans."""
    if margin < 0 or img_hu.shape != label_vol.shape or img_hu.ndim != 3:
        raise ValueError("Expected matching volumes and nonnegative margin")
    mask = (img_hu > body_hu_threshold) | (label_vol > 0)
    bounds = []
    for axis, size in enumerate(mask.shape):
        indices = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        if not len(indices):
            return tuple(slice(0, n) for n in mask.shape)
        bounds.append(slice(max(0, int(indices[0]) - margin),
                            min(size, int(indices[-1]) + margin + 1)))
    return tuple(bounds)


def window_and_normalize_ct(img_hu, hu_min=-100.0, hu_max=300.0):
    """Clip and scale HU without modifying the source volume."""
    if not hu_min < hu_max:
        raise ValueError("Expected increasing window limits")
    out = np.array(img_hu, dtype=np.float32, copy=True)
    np.clip(out, hu_min, hu_max, out=out)
    out -= hu_min
    out /= hu_max - hu_min
    return out


def preprocess_patient(image_path, label_path, target_spacing=(0.8, 0.8, 2.5),
                       hu_window=(-100.0, 300.0), body_hu_threshold=-500.0, margin=12):
    """Return cache arrays and JSON metadata. Crop before changing the voxel grid."""
    scan, seg = nib.load(image_path), nib.load(label_path)
    if scan.shape != seg.shape or not np.allclose(scan.affine, seg.affine, atol=1e-4):
        raise ValueError(f"Unaligned image and mask: {image_path}")
    spacing = list(map(float, scan.header.get_zooms()[:3]))
    image = scan.get_fdata(dtype=np.float32, caching="unchanged")
    label = np.asanyarray(seg.dataobj)
    if not np.isfinite(image).all() or not ((label == 0) | (label == 1) | (label == 2)).all():
        raise ValueError(f"Invalid intensities or labels: {image_path}")
    label = label.astype(np.uint8, copy=False)
    box = compute_body_roi_bbox(image, label, body_hu_threshold, margin)
    original = [int(np.count_nonzero(label == c)) for c in (1, 2)]
    if np.count_nonzero(label[box]) != sum(original):
        raise ValueError(f"Crop lost foreground: {image_path}")
    image, label = resample_volume(image[box], label[box], spacing, target_spacing)
    if max(label.shape) > 65536:
        raise ValueError("Volume exceeds uint16 coordinate range")
    arrays = dict(image=window_and_normalize_ct(image, *hu_window).astype(np.float16),
                  label=label, fg_z_indices=np.flatnonzero(label.any(axis=(0, 1))).astype(np.uint16))
    meta = dict(orig_shape=list(scan.shape), orig_spacing=spacing, new_shape=list(label.shape),
                target_spacing=list(target_spacing), crop=[[s.start, s.stop] for s in box],
                lost_classes=[])
    rng = np.random.default_rng(2026)
    for c in (1, 2):
        indices = np.flatnonzero(label == c)
        meta[f"class{c}_voxels"] = len(indices)
        if original[c - 1] and not len(indices):
            meta["lost_classes"].append(c)
        if len(indices) > 50000:
            indices = rng.choice(indices, 50000, replace=False)
        arrays[f"class{c}_coords"] = np.column_stack(
            np.unravel_index(indices, label.shape)).astype(np.uint16)
    return arrays, meta


def preprocess_dataset(data_root, cache_dir, config, patient_ids=None, overwrite=False):
    """Build uncompressed caches atomically, retaining completed patients on resume."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    patients = {p["patient_id"]: p for p in discover_msd_patients(data_root)}
    ids = sorted(patients if patient_ids is None else set(patient_ids))
    if not ids or not set(ids).issubset(patients):
        raise ValueError("Empty or unknown patient selection")
    params = dict(config.get("preprocess", config))
    if "roi_margin_voxels" in params:
        params["margin"] = params.pop("roi_margin_voxels")

    def process(pid):
        p = patients[pid]
        dest = cache / f"{pid}.npz"
        sources = [p["image_path"], p["label_path"]]
        signature = dict(paths=sources, modified=[Path(s).stat().st_mtime_ns for s in sources],
                         params=params)
        old = manifest.get(pid, {})
        if (not overwrite and old.get("source") == signature and dest.exists()
                and dest.stat().st_size == old.get("bytes")):
            return old
        arrays, meta = preprocess_patient(*sources, **params)
        tmp = cache / f"{pid}.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(dest)
        return dict(meta, source=signature, bytes=dest.stat().st_size)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (pid, meta) in enumerate(zip(ids, pool.map(process, ids)), 1):
            manifest[pid] = meta
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            tmp.replace(path)
            if i % 10 == 0 or i == len(ids):
                print(f"Cached {i}/{len(ids)}", flush=True)
    return {pid: manifest[pid] for pid in ids}
