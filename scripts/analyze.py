"""Aggregate a single evaluation split. Manifest paths are relative to the manifest.
Scanning reads run metadata from JSON, config_resolved.yaml or method_10pct_seed42 paths.
Intervals resample seed means. Patient tests average matched seed observations per patient.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import bootstrap_ci, paired_significance_test

METRICS = {
    "c1_dice": "Vessel Dice", "c1_cldice": "Vessel clDice",
    "c2_dice": "Tumor Dice", "fg_dice": "Union Dice",
    "mean_fg_dice": "Mean FG Dice", "c1_hd95_mm": "Vessel HD95 (mm)",
    "c2_hd95_mm": "Tumor HD95 (mm)", "mean_fg_assd_mm": "Mean ASSD (mm)",
}
KEYS = ["labeled_ratio", "method", "seed"]


def metadata(folder, report):
    keys = ("method", "labeled_ratio", "seed")
    for info in (report, report.get("config", {})):
        if all(k in info for k in keys):
            return info
    for parent in (folder, folder.parent):
        config = parent / "config_resolved.yaml"
        if config.exists():
            return yaml.safe_load(config.read_text(encoding="utf-8"))
    name = "_".join(folder.parts[-5:])
    match = re.search(r"(?:^|_)(tassel_v2|supervised|mt|bcp|uamt|cps|mcnet|urpc)"
                      r"[_-](?:(?:ratio|r)[_-]?)?(\d+(?:\.\d+)?)(pct|%)?[_-](?:seed[_-]?|s)?(\d+)(?:_|$)", name)
    if not match:
        raise ValueError(f"Cannot identify {folder}. Supply --manifest-csv")
    method, ratio, percent, seed = match.groups()
    return dict(method=method, labeled_ratio=float(ratio) / (100 if percent else 1), seed=seed)


def discover(args):
    if args.manifest_csv:
        with args.manifest_csv.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                yield args.manifest_csv.parent / row["eval_dir"], row
    else:
        for path in sorted(args.runs_dir.rglob("eval_metrics.json")):
            if path.with_name("patient_metrics.csv").is_file():
                yield path.parent, None


def load_runs(args):
    summaries, patients, splits, seen = [], [], set(), set()
    for folder, row in discover(args):
        report = json.loads((folder / "eval_metrics.json").read_text(encoding="utf-8"))
        info = row or metadata(folder, report)
        ratio = str(info["labeled_ratio"]).strip()
        value = float(ratio.rstrip("%"))
        if ratio.endswith("%") or value > 1:
            value /= 100
        if not 0 < value <= 1:
            raise ValueError(f"Invalid label ratio in {folder}")
        key = (value, info["method"].strip(), int(info["seed"]))
        if key in seen or folder.resolve() in seen:
            raise ValueError(f"Duplicate ratio/method/seed {key} in {folder}")
        seen.update((key, folder.resolve()))
        if report.get("split"):
            splits.add(report["split"])
        if len(splits) > 1:
            raise ValueError("Cannot pool different evaluation splits")
        stage = report.get(args.section)
        if stage is None:
            if "raw" in report or "postprocessed" in report:
                raise ValueError(f"Missing {args.section} in {folder}")
            stage = report.get("metrics", report)
        metrics = stage.get("metrics", stage)
        frame = pd.read_csv(folder / "patient_metrics.csv", dtype={"patient_id": str})
        if "stage" in frame:
            frame = frame.loc[frame.stage == args.section]
        if frame.empty or frame.patient_id.isna().any() or frame.patient_id.duplicated().any():
            raise ValueError(f"Missing or duplicate patients in {folder}")
        if not set(METRICS).intersection(frame):
            raise ValueError(f"No supported patient metrics in {folder}")
        frame = frame.set_index("patient_id").reindex(columns=list(METRICS)).astype(float)
        frame = frame.replace([np.inf, -np.inf], np.nan)
        ident = dict(zip(KEYS, key))
        means = {}
        for metric in METRICS:
            entry = metrics.get(metric, frame[metric].mean())
            means[metric] = entry.get("mean") if isinstance(entry, dict) else entry
        summaries.append({**ident, **means})
        patients.append(frame.reset_index().assign(**ident))
    if not summaries:
        raise ValueError("No evaluation pairs found")
    runs = pd.DataFrame(summaries).set_index(KEYS).astype(float).sort_index()
    individuals = pd.concat(patients).set_index(KEYS + ["patient_id"]).sort_index()
    return runs.replace([np.inf, -np.inf], np.nan), individuals


def summarize(runs):
    rows = []
    for (ratio, method), group in runs.groupby(level=KEYS[:2]):
        row = dict(labeled_ratio=ratio, method=method, n_seeds=len(group))
        for metric in METRICS:
            values = group[metric].to_numpy()
            row[metric + "_n"] = int(np.isfinite(values).sum())
            for suffix, value in zip(("mean", "std", "ci_low", "ci_high"), bootstrap_ci(values)):
                row[f"{metric}_{suffix}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def comparisons(runs, patients, reference):
    rows = []
    for ratio in runs.index.unique("labeled_ratio"):
        seeds, cases = runs.loc[ratio], patients.loc[ratio]
        methods = seeds.index.unique("method")
        if reference not in methods:
            continue
        for baseline in methods.drop(reference):
            shared = seeds.loc[reference].index.intersection(seeds.loc[baseline].index)
            if shared.empty:
                continue
            for metric in METRICS:
                for level, source in (("patient", cases), ("seed", seeds)):
                    pair = pd.concat([source.loc[m, metric] for m in (reference, baseline)],
                                     axis=1, join="inner", keys=["a", "b"]).dropna()
                    n_shared = pair.index.unique("seed").size
                    if level == "patient":
                        # Pair on BOTH patient and seed before averaging to avoid pseudoreplication.
                        pair = pair.groupby(level="patient_id").mean()
                    elif len(pair) < 3:
                        continue
                    rows.append(dict(labeled_ratio=ratio, reference_method=reference,
                                     baseline_method=baseline, metric=metric, level=level,
                                     n_shared_seeds=n_shared, **paired_significance_test(pair.a, pair.b)))
    columns = ["labeled_ratio", "reference_method", "baseline_method", "metric", "level",
               "n_shared_seeds", *paired_significance_test([], [])]
    return pd.DataFrame(rows, columns=columns)


def latex_table(summary):
    """Two panels, using only standard LaTeX commands."""
    lines = []
    for group in (list(METRICS)[:4], list(METRICS)[4:]):
        title = "Segmentation overlap" if "c1_dice" in group else "Mean Dice and surface distances"
        lines.extend([r"\begin{table*}[htbp]", r"\centering\scriptsize",
                      r"\caption{" + title + r". Seed means $\pm$ sample SD and 95\% bootstrap intervals.}",
                      r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.25}",
                      r"\begin{tabular}{llrcccc}\hline",
                      "Labels & Method & Seeds & " + " & ".join(METRICS[m] for m in group)
                      + r" \\\hline"])
        for row in summary.to_dict("records"):
            method = re.sub(r"([_&%#$\{\}])", r"\\\1", row["method"])
            cells = [f"{row['labeled_ratio'] * 100:g}\\%", method, str(row["n_seeds"])]
            for m in group:
                mean, sd, lo, hi = (row[f"{m}_{k}"] for k in ("mean", "std", "ci_low", "ci_high"))
                text = f"{mean:.3f}" if np.isfinite(mean) else "--"
                if np.isfinite(sd):
                    text = rf"\shortstack{{{mean:.3f} $\pm$ {sd:.3f}\\{{[{lo:.3f}, {hi:.3f}]}}}}"
                cells.append(text)
            lines.append(" & ".join(cells) + r" \\")
        lines.extend([r"\hline\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def plot(summary, reference, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4.7))
    axes = fig.subplots(1, 2)
    ticks = sorted(summary.labeled_ratio.unique())
    for ax, metric in zip(axes, ("mean_fg_dice", "c1_cldice")):
        for i, (method, data) in enumerate(summary.groupby("method")):
            ax.errorbar(data.labeled_ratio, data[metric + "_mean"],
                        yerr=data[metric + "_std"].fillna(0), label=method,
                        marker="os^DvP<X>"[i % 9], markersize=5, capsize=3,
                        linewidth=2.4 if method == reference else 1.3)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{100*t:g}%" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Labeled training patients")
        ax.set_title(METRICS[metric])
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, .16, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs-dir", type=Path)
    source.add_argument("--manifest-csv", type=Path,
                        help="CSV columns method,labeled_ratio,seed,eval_dir")
    parser.add_argument("--section", choices=["postprocessed", "raw"], default="postprocessed")
    parser.add_argument("--reference-method", default="tassel_v2")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/analysis"))
    args = parser.parse_args()
    try:
        runs, patients = load_runs(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    summary = summarize(runs)
    tests = comparisons(runs, patients, args.reference_method)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary_table.csv", index=False)
    (out / "summary_table.tex").write_text(latex_table(summary), encoding="utf-8")
    tests.to_csv(out / "significance_tests.csv", index=False)
    plot(summary, args.reference_method, out / "label_efficiency.png")
    print(f"{len(runs)} runs, {len(summary)} groups, {len(tests)} comparisons saved to {out}")
    if tests.empty:
        print("No matching reference and baseline seeds", file=sys.stderr)


if __name__ == "__main__":
    main()
