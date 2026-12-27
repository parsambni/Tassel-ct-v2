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



def validate_postprocess_params(params):
    """Validate frozen settings, allowing omitted filters to be disabled."""
    defaults = dict(min_size_c1=0, min_size_c2=0, keep_largest_k_c2=None)
    if not isinstance(params, dict) or params.keys() - defaults.keys():
        raise ValueError("Unknown postprocessing parameters")
    for key, value in params.items():
        if key == "keep_largest_k_c2" and value is None:
            continue
        if type(value) is not int or value < int(key == "keep_largest_k_c2"):
            raise ValueError(f"Invalid {key}: {value}")
    return {**defaults, **params}


def _rank_components(mask):
    """Return 26-connected labels and IDs ordered by decreasing size, then scan order."""
    labels, n = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    ids = np.argsort(-sizes[1:], kind="stable") + 1
    return labels, ids, sizes[ids]


def _retained_count(sizes, minimum, k):
    count = int(np.count_nonzero(sizes >= minimum))
    return count if k is None else min(k, count)


def _retained_mask(labels, ids, count):
    keep = np.zeros(len(ids) + 1, dtype=bool)
    keep[ids[:count]] = True
    return keep[labels]


def postprocess_prediction(pred_vol, params):
    """Filter each class independently, preserving the original prediction."""
    params = validate_postprocess_params(params)
    if pred_vol.ndim != 3:
        raise ValueError("Expected HWD prediction")
    result = pred_vol.copy()
    for c in (1, 2):
        minimum = params[f"min_size_c{c}"]
        k = params["keep_largest_k_c2"] if c == 2 else None
        if minimum <= 1 and k is None:
            continue
        mask = pred_vol == c
        labels, ids, sizes = _rank_components(mask)
        count = _retained_count(sizes, minimum, k)
        result[mask & ~_retained_mask(labels, ids, count)] = 0
        del labels
    return result


def _class_scores(pred, truth, spacing, settings, distance):
    """Compute scores for every distinct retained prefix with one component labeling."""
    labels, ids, sizes = _rank_components(pred)
    hits = np.bincount(labels[truth], minlength=len(ids) + 1)[ids]
    mass = np.r_[0, sizes.cumsum()] + np.count_nonzero(truth)
    overlap = np.r_[0, hits.cumsum()]
    cache, scores = {}, {}
    for setting in settings:
        n = _retained_count(sizes, *setting)
        if n not in cache:
            if distance:
                mask = _retained_mask(labels, ids, n)
                cache[n] = compute_surface_distances(mask, truth, spacing)["hd95_mm"]
            else:
                cache[n] = 2 * overlap[n] / mass[n] if mass[n] else np.nan
        scores[setting] = cache[n]
    return scores


def _mean(values):
    valid = [float(x) for x in values if x is not None and np.isfinite(x)]
    return sum(valid) / len(valid) if valid else None


def tune_postprocess(load_cases):
    """Replay a callable yielding (prediction, target, spacing) from validation cache.

    Only score class settings independently. Combine their scalar scores per
    patient before averaging, so absent classes follow compute_patient_metrics.
    """
    grid = [(a, b, k) for k in (None, 1, 2, 3, 5) for a in (0, 10, 25, 50, 100)
            for b in (0, 50, 100, 250, 500, 1000)]

    def evaluate(keys, distance=False):
        results = {key: [] for key in keys}
        first = {(a, None) for a, _, _ in keys}
        second = {(b, k) for _, b, k in keys}
        for pred, target, spacing in load_cases():
            c1 = _class_scores(pred == 1, target == 1, spacing, first, distance)
            c2 = _class_scores(pred == 2, target == 2, spacing, second, distance)
            for a, b, k in keys:
                results[a, b, k].append(_mean([c1[a, None], c2[b, k]]))
        return {key: _mean(values) for key, values in results.items()}

    dice = evaluate(grid)
    best = max((v for v in dice.values() if v is not None), default=None)
    if best is None:
        raise ValueError("No defined validation foreground Dice")
    tied = [key for key in grid if dice[key] == best]
    hd = evaluate(tied, distance=True)
    winner = min(tied, key=lambda key: hd[key] if hd[key] is not None else np.inf)

    def params(key):
        return dict(min_size_c1=key[0], min_size_c2=key[1], keep_largest_k_c2=key[2])

    return params(winner), [
        dict(**params(key), mean_fg_dice=dice[key], mean_fg_hd95_mm=hd.get(key),
             hd95_evaluated=key in hd) for key in grid
    ]


def bootstrap_ci(values, n_resamples=5000, ci=0.95, seed=42):
    """Finite-sample mean, sample SD and percentile bootstrap interval of the mean."""
    if not 0 < ci < 1 or n_resamples < 1:
        raise ValueError("Expected 0 < ci < 1 and positive n_resamples")
    x = np.asarray(values, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return (np.nan,) * 4
    if x.size == 1:
        return x[0], np.nan, x[0], x[0]
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, 256):
        block = means[start:start + 256]
        block[:] = rng.choice(x, size=(len(block), len(x))).mean(axis=1)
    tail = (1 - ci) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return x.mean(), x.std(ddof=1), low, high


def paired_significance_test(vals_a, vals_b):
    """Two-sided matched tests and Cohen's dz for A minus B. Stars use raw Wilcoxon p."""
    from scipy.stats import ttest_rel, wilcoxon

    a, b = (np.asarray(x, dtype=float).ravel() for x in (vals_a, vals_b))
    if a.shape != b.shape:
        raise ValueError("Paired samples must have equal lengths")
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    diff = a - b
    n = len(diff)
    mean = diff.mean() if n else np.nan
    t = tp = w = wp = effect = np.nan
    if n and not diff.any():
        t, tp, w, wp, effect = 0., 1., 0., 1., 0.
    elif n >= 2:
        sd = diff.std(ddof=1)
        if sd <= 16 * np.finfo(float).eps * np.max(np.abs(diff)):
            # Constant nonzero differences have a limiting t statistic, undefined dz.
            t, tp = np.copysign(np.inf, mean), 0.
        else:
            t, tp = ttest_rel(a, b)
            effect = mean / sd
        # Exclude zero differences under the Wilcoxon signed-rank convention.
        nonzero = diff[diff != 0]
        w, wp = wilcoxon(nonzero) if len(nonzero) > 1 else (0., 1.)
    marker = "***" if wp < .001 else "**" if wp < .01 else "*" if wp < .05 else "ns"
    return dict(n=n, diff_mean=mean, t_stat=t, t_pvalue=tp, w_stat=w, w_pvalue=wp,
                cohens_d=effect, significance=marker)
