"""End-to-end analysis on artificial evaluations with repeated patient IDs."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.analyze import METRICS, comparisons, load_runs
from src.metrics import bootstrap_ci, paired_significance_test


def test_bootstrap():
    values = [1, 2, np.nan, 3]
    result = bootstrap_ci(values)
    assert result == bootstrap_ci(values, seed=42)
    assert result == pytest.approx((2, 1, 1, 3))
    assert np.isnan(bootstrap_ci([np.nan])).all()
    assert np.isnan(bootstrap_ci([1])[1])


def test_paired():
    x = np.linspace(.2, .7, 20)
    result = paired_significance_test(x + .05, x)
    assert result["diff_mean"] == pytest.approx(.05)
    assert result["t_pvalue"] < .01 and result["w_pvalue"] < .01
    assert result["significance"] == "***"
    for delta in (0, np.tile([-.02, .02], 10)):
        assert paired_significance_test(x + delta, x)["significance"] == "ns"
    assert paired_significance_test([1, np.nan], [2, 3])["n"] == 1
    assert paired_significance_test([np.nan], [1])["n"] == 0


def test_cli(tmp_path):
    root = tmp_path / "runs"
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "labeled_ratio", "seed", "eval_dir"])
        for method, gain in (("supervised", 0), ("mt", .02), ("tassel_v2", .05)):
            for ratio in (.1, .2):
                for seed in range(5):
                    folder = root / f"{method}_{ratio:.0%}_seed{seed}"
                    folder.mkdir(parents=True)
                    writer.writerow([method, ratio, seed, folder.relative_to(tmp_path)])
                    report = {"split": "val"}
                    rows = []
                    for stage, offset in [("raw", 0), ("postprocessed", .1)]:
                        scores = np.arange(15) * .01 + .3 + gain + offset + seed * .01
                        report[stage] = {"metrics": {m: {"mean": scores.mean()} for m in METRICS}}
                        for i, score in enumerate(scores):
                            rows.append(dict(patient_id=f"{i:03}", stage=stage,
                                             **dict.fromkeys(METRICS, score)))
                    (folder / "eval_metrics.json").write_text(json.dumps(report))
                    pd.DataFrame(rows[::-1] if gain else rows).to_csv(folder / "patient_metrics.csv", index=False)

    for source, inputs, offset in [("--runs-dir", [root], .1),
                                   ("--manifest-csv", [manifest, "--section", "raw"], 0)]:
        out = tmp_path / source
        subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/analyze.py"),
                        source, *inputs, "--output-dir", out], check=True, cwd=tmp_path)
        summary = pd.read_csv(out / "summary_table.csv")
        assert len(summary) == 6 and (summary.n_seeds == 5).all()
        assert summary.query("method == 'mt'").c1_dice_mean.tolist() == pytest.approx([.41 + offset]*2)
        table = (out / "summary_table.tex").read_text()
        assert r"tassel\_v2" in table and r"\pm" in table
        with Image.open(out / "label_efficiency.png") as image:
            assert image.info["dpi"][0] == pytest.approx(300, abs=.1)
            image.verify()
        tests = pd.read_csv(out / "significance_tests.csv")
        assert len(tests) == 2 * 2 * 2 * len(METRICS)
        assert (tests.query("level == 'patient'").n == 15).all()
        assert (tests.query("level == 'seed'").n == 5).all()
        assert np.allclose(tests.query("baseline_method == 'mt'").diff_mean, .03)


def test_flat_and_incomplete_pairs(tmp_path):
    from argparse import Namespace

    for method in ("mt", "tassel_v2"):
        for seed in (1, 2):
            folder = tmp_path / method / str(seed) / "eval_val"
            folder.mkdir(parents=True)
            (folder.parent / "config_resolved.yaml").write_text(
                f"method: {method}\nseed: {seed}\nlabeled_ratio: 0.1\n")
            (folder / "eval_metrics.json").write_text('{"metrics":{"c1_dice":0.5}}')
            score = .2 if method == "mt" else (.3 if seed == 1 else .9)
            if method == "mt" and seed == 2:
                score = ""
            (folder / "patient_metrics.csv").write_text(f"patient_id,c1_dice\n001,{score}\n")
    runs, patients = load_runs(Namespace(runs_dir=tmp_path, section="raw", manifest_csv=None))
    result = comparisons(runs, patients, "tassel_v2")
    assert set(result.level) == {"patient"}
    row = result.query("metric == 'c1_dice'").iloc[0]
    assert row.n == 1 and row.diff_mean == pytest.approx(.1)
