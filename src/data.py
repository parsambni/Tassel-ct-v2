"""Patient-level discovery, label audit and deterministic split management."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom
from torch.utils.data import Dataset


def discover_msd_patients(data_root):
    """Pair MSD training images and labels by ID, rejecting ambiguous pairs."""
    root = Path(data_root)
    return _paired_patients(root / "imagesTr", root / "labelsTr")


def _paired_patients(image_dir, label_dir):
    def index(folder):
        files = {}
        for path in _nifti_files(folder):
            key = path.name[:-7] if path.name.lower().endswith(".nii.gz") else path.name[:-4]
            if not key or key in files:
                raise ValueError(f"Duplicate or empty {folder} ID: {key}")
            files[key] = str(path.resolve())
        return files

    images, labels = index(image_dir), index(label_dir)
    if not images or images.keys() != labels.keys():
        raise ValueError(f"Empty or unpaired dataset: {sorted(images.keys() ^ labels.keys())}")
    return [dict(patient_id=i, image_path=images[i], label_path=labels[i])
            for i in sorted(images)]


def _nifti_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")
                  and p.name.lower().endswith((".nii", ".nii.gz")))


def discover_external_patients(external_root):
    """Discover paired NIfTIs or one CT and named binary masks per patient directory."""
    root = Path(external_root).resolve()
    images = next((root / n for n in ("images", "imagesTr") if (root / n).is_dir()), None)
    labels = next((root / n for n in ("labels", "labelsTr") if (root / n).is_dir()), None)
    if images or labels:
        if not (images and labels):
            raise ValueError("External dataset needs both images and labels directories")
        return _paired_patients(images, labels)

    patients = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        masks = next((folder / n for n in ("MASKS_NIFTI", "masks") if (folder / n).is_dir()), None)
        scans = _nifti_files(folder)
        if not masks and not scans:
            continue
        if not masks:
            raise ValueError(f"Missing mask directory for {folder.name}")
        for preferred in ("patientiso", "image"):
            matches = [p for p in scans if p.name.lower() in (preferred + ".nii", preferred + ".nii.gz")]
            if matches:
                scans = matches
                break
        if len(scans) != 1:
            raise ValueError(f"Expected one identifiable CT in {folder}")
        groups = {"vessel": [], "tumor": []}
        for path in _nifti_files(masks):
            name = "".join(c for c in path.name.lower() if c.isalnum())
            if any(k in name for k in ("tumor", "lesion")):
                groups["tumor"].append(str(path))
            elif any(k in name for k in ("vessel", "portalvein", "venacava", "hepaticvein")):
                groups["vessel"].append(str(path))
        if not any(groups.values()):
            raise ValueError(f"No recognized vessel or tumor masks in {masks}")
        patients.append(dict(patient_id=folder.name, image_path=str(scans[0]), mask_paths=groups))
    if not patients:
        raise ValueError(f"No external patients found in {root}")
    return patients


def _aligned_mask(scan, path):
    mask = nib.load(path)
    if scan.shape != mask.shape or not np.allclose(scan.affine, mask.affine, atol=1e-4):
        raise ValueError(f"Unaligned image and mask: {path}")
    return np.asanyarray(mask.dataobj)


def _merge_masks(scan, paths):
    """Merge on the native CT grid, assigning tumor last so it wins overlaps."""
    merged = np.zeros(scan.shape, np.uint8)
    for label, group in enumerate(("vessel", "tumor"), 1):
        for path in paths[group]:
            mask = _aligned_mask(scan, path)
            if not np.isfinite(mask).all() or mask.min() < 0:
                raise ValueError(f"Invalid binary mask: {path}")
            merged[mask > 0] = label
    return merged


def preprocess_external_dataset(external_root, cache_dir, config, splits_out_path):
    """Build an isolated external cohort with the Task08 preprocessing policy."""
    path = Path(splits_out_path)
    cache = Path(cache_dir)
    if path.exists() and "external" not in json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("Refusing to replace a non-external split")
    patients = discover_external_patients(external_root)
    manifest = _cache_patients(patients, cache, config, external=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(external=list(manifest), cohort="external"), indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
    return manifest


def load_external_ids(path):
    """Keep external evaluation separate from the locked train/val/test schema."""
    splits = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = splits.get("external")
    if (not isinstance(ids, list) or not ids or any(k in splits for k in PARTS)
            or not all(isinstance(i, str) and i and not i.startswith(".")
                       and "/" not in i and "\\" not in i and ":" not in i for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Expected a standalone external split with unique patient IDs")
    return ids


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


def compute_body_roi_bbox(img_hu, body_hu_threshold=-500.0, margin=12):
    """Return native-grid slices enclosing CT body alone, or all for empty scans."""
    if margin < 0 or not np.isscalar(body_hu_threshold) or img_hu.ndim != 3:
        raise ValueError("Expected 3D CT, scalar threshold and nonnegative margin")
    mask = img_hu > body_hu_threshold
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
    scan = nib.load(image_path)
    label = (_merge_masks(scan, label_path) if isinstance(label_path, dict)
             else _aligned_mask(scan, label_path))
    spacing = list(map(float, scan.header.get_zooms()[:3]))
    image = scan.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(image).all() or not ((label == 0) | (label == 1) | (label == 2)).all():
        raise ValueError(f"Invalid intensities or labels: {image_path}")
    label = label.astype(np.uint8, copy=False)
    box = compute_body_roi_bbox(image, body_hu_threshold, margin)
    original = [int(np.count_nonzero(label == c)) for c in (1, 2)]
    cropped = label[box]
    outside = [n - int(np.count_nonzero(cropped == c)) for c, n in enumerate(original, 1)]
    image, label = resample_volume(image[box], label[box], spacing, target_spacing)
    if max(label.shape) > 65536:
        raise ValueError("Volume exceeds uint16 coordinate range")
    arrays = dict(image=window_and_normalize_ct(image, *hu_window).astype(np.float16),
                  label=label, fg_z_indices=np.flatnonzero(label.any(axis=(0, 1))).astype(np.uint16))
    meta = dict(orig_shape=list(scan.shape), orig_spacing=spacing, new_shape=list(label.shape),
                target_spacing=list(target_spacing), crop=[[s.start, s.stop] for s in box],
                outside_roi_voxels=sum(outside), outside_roi_by_class=dict(zip(("c1", "c2"), outside)),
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
    return _cache_patients(discover_msd_patients(data_root), cache_dir, config, patient_ids, overwrite)


def _cache_patients(records, cache_dir, config, patient_ids=None, overwrite=False, *, external=False):
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    patients = {p["patient_id"]: p for p in records}
    if any((m.get("cohort") == "external") != external for m in manifest.values()):
        raise ValueError("Use separate Task08 and external cache directories")
    if external:
        manifest = {k: v for k, v in manifest.items() if k in patients}
    ids = sorted(patients if patient_ids is None else set(patient_ids))
    if not ids or not set(ids).issubset(patients):
        raise ValueError("Empty or unknown patient selection")
    params = dict(config.get("preprocess", config))
    if "roi_margin_voxels" in params:
        params["margin"] = params.pop("roi_margin_voxels")

    def process(pid):
        p = patients[pid]
        dest = cache / f"{pid}.npz"
        masks = p.get("mask_paths")
        labels = masks["vessel"] + masks["tumor"] if masks else [p["label_path"]]
        sources = [p["image_path"], *labels]
        signature = dict(roi_policy="body_only", paths=sources, modified=[Path(s).stat().st_mtime_ns for s in sources],
                         params=params)
        old = manifest.get(pid, {})
        if (not overwrite and old.get("source") == signature and dest.exists()
                and dest.stat().st_size == old.get("bytes")):
            return old
        arrays, meta = preprocess_patient(p["image_path"], masks or p["label_path"], **params)
        if external:
            meta["cohort"] = "external"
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


class VolumeLRUCache:
    """Keep at most max_items patient volumes; expose only permitted arrays."""

    def __init__(self, max_items=24):
        if max_items < 0:
            raise ValueError("Cache size cannot be negative")
        self.max_items = max_items
        self._items = OrderedDict()

    def get(self, path, include_labels=True):
        path = Path(path)
        entry = self._items.get(path, {})
        keys = ["image"]
        if include_labels:
            keys.extend(("label", "class1_coords", "class2_coords"))
        missing = [key for key in keys if key not in entry]
        if missing:
            with np.load(path, allow_pickle=False) as archive:
                # Current archives need no copy. Compact older, wider arrays on load.
                for key in missing:
                    array = archive[key]
                    if key == "image":
                        array = array.astype(np.float16, copy=False)
                    elif key == "label":
                        array = array.astype(np.uint8, copy=False)
                    entry[key] = array
        if self.max_items:
            self._items[path] = entry
            self._items.move_to_end(path)
            if len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return {key: entry[key] for key in keys}


class _PatchDataset(Dataset):
    """Draw a fresh patch per access, grouping consecutive indices by patient."""

    def __init__(self, patient_ids, cache_dir, patch_size=(256, 256), slice_context=5,
                 patches_per_patient=4, fg_oversample_prob=.66, include_labels=True,
                 transform=None, lru_cache=None, seed=42):
        if len(patch_size) != self.spatial_dims or min(patch_size) < 1 or patches_per_patient < 1:
            raise ValueError("Expected positive patch dimensions and patch count")
        if slice_context < 1 or slice_context % 2 == 0 or not 0 <= fg_oversample_prob <= 1:
            raise ValueError("Expected odd positive context and probability in [0, 1]")
        self.patient_ids = list(patient_ids)
        self.cache_dir = Path(cache_dir)
        self.patch_size = tuple(patch_size)
        self.context = np.arange(slice_context) - slice_context // 2
        self.patches_per_patient = patches_per_patient
        self.fg_oversample_prob = fg_oversample_prob
        self.include_labels = include_labels
        self.transform = transform
        self.cache = VolumeLRUCache() if lru_cache is None else lru_cache
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.patient_ids) * self.patches_per_patient

    def _center(self, volume):
        image = volume["image"]
        rng = self.rng
        if not self.include_labels:
            # Rejection sampling avoids a full-volume scan on ordinary CTs.
            candidates = rng.integers(image.shape, size=(128, 3))
            valid = image[tuple(candidates.T)] > .05
            if valid.any():
                return candidates[valid.argmax()]
            tissue = np.flatnonzero(image > .05)
            if tissue.size:
                return np.unravel_index(rng.choice(tissue), image.shape)
        elif rng.random() < self.fg_oversample_prob:
            c = int(rng.integers(1, 3))
            coords = volume[f"class{c}_coords"]
            if not len(coords):
                coords = volume[f"class{3 - c}_coords"]
            if len(coords):
                center = coords[rng.integers(len(coords))].astype(int)
                radius = np.array(self.patch_size) // 4
                center[:self.spatial_dims] += rng.integers(-radius, radius + 1)
                return np.clip(center, 0, np.array(image.shape) - 1)
        return rng.integers(image.shape)

    def __getitem__(self, index):
        pid = self.patient_ids[index // self.patches_per_patient]
        volume = self.cache.get(self.cache_dir / f"{pid}.npz", self.include_labels)
        image = volume["image"]
        cy, cx, z = self._center(volume)
        raw, clamped = [], []
        for center, size, length in zip((cy, cx, z), self.patch_size, image.shape):
            # Keep full-size crops inside the scan. Center smaller scans in padding.
            start = (int(np.clip(center - size // 2, 0, length - size))
                     if length >= size else -(size - length) // 2)
            raw.append(np.arange(size) + start)
            clamped.append(np.clip(raw[-1], 0, length - 1))
        if self.spatial_dims == 3:
            patch = image[np.ix_(*clamped)][None].astype(np.float32)
        else:
            slices = np.clip(z + self.context, 0, image.shape[2] - 1)
            patch = image[np.ix_(*clamped, slices)].transpose(2, 0, 1).astype(np.float32)
        if self.include_labels:
            mask = volume["label"]
            if self.spatial_dims == 2:
                mask = mask[:, :, z]
            label = mask[np.ix_(*clamped)].astype(np.int64)
            for axis, (indices, valid) in enumerate(zip(raw, clamped)):
                np.moveaxis(label, axis, 0)[indices != valid] = 0
        else:
            label = np.full(self.patch_size, -1, dtype=np.int64)
        if self.transform is not None:
            patch, label = self.transform(patch, label)
        if not self.include_labels:
            label = np.full(self.patch_size, -1, dtype=np.int64)
        return dict(image=torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32)),
                    label=torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64)),
                    patient_id=pid, z_index=int(z), is_labeled=self.include_labels)


class PatchDataset25D(_PatchDataset):
    spatial_dims = 2


class PatchDataset3D(_PatchDataset):
    """Single-channel CHWD patches with aligned volumetric labels."""
    spatial_dims = 3

    def __init__(self, patient_ids, cache_dir, patch_size=(128, 128, 48),
                 patches_per_patient=4, fg_oversample_prob=.66, include_labels=True,
                 transform=None, lru_cache=None, seed=42):
        super().__init__(patient_ids, cache_dir, patch_size, 1, patches_per_patient,
                         fg_oversample_prob, include_labels, transform, lru_cache, seed)
