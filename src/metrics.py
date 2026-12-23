"""Patient-level segmentation metrics on the cached HWD grid."""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def _pair(pred, target):
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape or pred.ndim not in (2, 3):
        raise ValueError("Expected matching 2D or 3D masks")
    return pred.astype(bool, copy=False), target.astype(bool, copy=False)


def compute_binary_overlap_metrics(pred_mask, target_mask):
    """Both empty is undefined. A single empty mask scores zero."""
    p, t = _pair(pred_mask, target_mask)
    a, b = np.count_nonzero(p), np.count_nonzero(t)
    if not a or not b:
        return dict.fromkeys(("dice", "iou", "precision", "recall"), 0. if a or b else np.nan)
    hits = np.count_nonzero(p & t)
    return dict(dice=2 * hits / (a + b), iou=hits / (a + b - hits),
                precision=hits / a, recall=hits / b)


def compute_cldice(pred_mask, target_mask):
    """Harmonic mean of predicted and reference centerline coverage."""
    p, t = _pair(pred_mask, target_mask)
    if not t.any():
        return np.nan
    if not p.any():
        return 0.

    def coverage(mask, other):
        skel = skeletonize(np.ascontiguousarray(mask)).astype(bool, copy=False)
        n = np.count_nonzero(skel)
        return np.count_nonzero(skel & other) / n if n else 0.

    precision, sensitivity = coverage(p, t), coverage(t, p)
    if not precision or not sensitivity:
        return 0.
    return 2 * precision * sensitivity / (precision + sensitivity)


def compute_surface_distances(pred_mask, target_mask, spacing_mm=(.8, .8, 2.5)):
    """Pool both directions of nearest surface-voxel distances in mm."""
    p, t = _pair(pred_mask, target_mask)
    spacing = np.asarray(spacing_mm, dtype=float)
    if spacing.shape != (p.ndim,) or not np.isfinite(spacing).all() or spacing.min() <= 0:
        raise ValueError("Provide one positive spacing per axis")
    has_p, has_t = bool(p.any()), bool(t.any())
    if not has_p or not has_t:
        return dict(hd95_mm=np.nan, assd_mm=np.nan, empty_pred_failure=has_p != has_t)
    # Restrict EDT memory to the union bounds without removing any surface.
    bounds = ndi.find_objects((p | t).view(np.uint8), max_label=1)[0]
    structure = ndi.generate_binary_structure(p.ndim, 1)

    def surface(mask):
        return mask ^ ndi.binary_erosion(mask, structure=structure)

    a, b = surface(p[bounds]), surface(t[bounds])

    def directed(src, dst):
        return ndi.distance_transform_edt(~dst, sampling=spacing)[src]

    distances = np.concatenate((directed(a, b), directed(b, a)))
    return dict(hd95_mm=float(np.percentile(distances, 95)),
                assd_mm=float(distances.mean()), empty_pred_failure=False)


def _regions(pred, target):
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("Expected matching HWD volumes")
    for c in (1, 2):
        yield f"c{c}", pred == c, target == c
    yield "fg", pred > 0, target > 0


def compute_patient_metrics(pred_vol, target_vol, spacing_mm=(.8, .8, 2.5)):
    """Flat CSV-ready metrics. Macro means omit undefined values and flag any failure."""
    result = {}
    for name, p, t in _regions(pred_vol, target_vol):
        metrics = compute_binary_overlap_metrics(p, t)
        metrics["cldice"] = compute_cldice(p, t)
        metrics.update(compute_surface_distances(p, t, spacing_mm))
        result.update({f"{name}_{k}": v for k, v in metrics.items()})
    for key in metrics:
        values = [result[f"c{c}_{key}"] for c in (1, 2)]
        valid = [v for v in values if np.isfinite(v)]
        result[f"mean_fg_{key}"] = (any(values) if key == "empty_pred_failure"
                                    else sum(valid) / len(valid) if valid else np.nan)
    return result


def component_size_stratification(pred_vol, target_vol, small_max=100, medium_max=1000):
    """Score 6-connected reference components. A single correct voxel detects a component."""
    if not 0 < small_max < medium_max:
        raise ValueError("Component thresholds must increase")
    result = {}
    for name, p, t in _regions(pred_vol, target_vol):
        labels, n = ndi.label(t, structure=ndi.generate_binary_structure(3, 1))
        size = np.bincount(labels.ravel(), minlength=n + 1)[1:]
        hits = np.bincount(labels[p & t], minlength=n + 1)[1:]
        del labels
        groups = {"small": size <= small_max,
                  "medium": (size > small_max) & (size <= medium_max),
                  "large": size > medium_max}
        result[name] = {}
        for group, selected in groups.items():
            count = int(selected.sum())
            detected = int(np.count_nonzero(hits[selected]))
            result[name][group] = dict(
                count=count, detected=detected, detection_rate=detected / count if count else np.nan,
                mean_component_recall=float((hits[selected] / size[selected]).mean()) if count else np.nan)
    return result
