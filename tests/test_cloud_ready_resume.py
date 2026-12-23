"""Cloud path overrides, annotation-free crops and epoch-boundary resume."""

import csv
import inspect
import json
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import torch
import yaml

from src.data import compute_body_roi_bbox, preprocess_patient


ROOT = Path(__file__).resolve().parents[1]


def test_image_only_roi(tmp_path):
    assert list(inspect.signature(compute_body_roi_bbox).parameters) == [
        "img_hu", "body_hu_threshold", "margin"]
    image = np.full((24, 24, 8), -1000, np.float32)
    image[7:17, 6:18, 2:6] = 100
    scan, seg = tmp_path / "image.nii", tmp_path / "label.nii"
    nib.save(nib.Nifti1Image(image, np.eye(4)), scan)
    mask = np.zeros(image.shape, np.uint8)
    mask[10, 10, 4] = 1
    for outside in (0, 1):
        mask[0, 0, 0] = 2 * outside
        nib.save(nib.Nifti1Image(mask, np.eye(4)), seg)
        _, meta = preprocess_patient(scan, seg, target_spacing=(1, 1, 1), margin=1)
        assert meta["crop"] == [[6, 18], [5, 19], [1, 7]]
        assert meta["outside_roi_voxels"] == outside
        assert meta["outside_roi_by_class"] == {"c1": 0, "c2": outside}


def test_cloud_resume_and_eval(tmp_path):
    cache = tmp_path / "custom cache"
    cache.mkdir()
    split = tmp_path / "ids.json"
    split.write_text(json.dumps(dict(train=["a"], val=["b"], test=["locked"], test_locked=True)))
    label = np.zeros((32, 32, 3), dtype=np.uint8)
    label[4:12, 4:12, :] = 1
    label[18:25, 18:25, :] = 2
    for pid in ("a", "b"):
        np.savez(cache / f"{pid}.npz", image=label.astype(np.float16) / 2, label=label,
                 class1_coords=np.argwhere(label == 1), class2_coords=np.argwhere(label == 2))
    cfg = tmp_path / "mini.yaml"
    cfg.write_text(yaml.safe_dump(dict(
        inherits=str(ROOT / "configs/supervised.yaml"),
        model=dict(base_channels=4, channel_mults=[1, 2, 4, 8]),
        data=dict(patch_size=[32, 32], patches_per_patient=2, fg_oversample_prob=1.))))
    paths = ["--cache-dir", cache.name, "--splits-file", split.name]

    def run(script, *args):
        result = subprocess.run([sys.executable, ROOT / "scripts" / script, *args],
                                cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    log = run("train.py", "--config", cfg, *paths, "--epochs", "1", "--batch-size", "2",
              "--cache-patients", "1", "--num-workers", "0", "--lr", "0.001",
              "--output-dir", "runs", "--run-name", "mini")
    assert "cache_patients=1" in log
    folder = tmp_path / "runs/mini"
    last = folder / "last.pt"
    before = torch.load(last, map_location="cpu", weights_only=True)
    assert before["epoch"] == 1
    metrics = folder / "metrics.csv"
    with metrics.open("a", newline="") as stream:
        stream.write("1,duplicate\n3,future\n")
    run("train.py", "--resume", last, "--epochs", "2")
    after = torch.load(last, map_location="cpu", weights_only=True)
    assert after["epoch"] == after["scheduler"]["last_epoch"] == 2
    assert after["best"] >= before["best"]
    assert next(iter(after["optimizer"]["state"].values()))["step"].item() == 2
    assert any(not torch.equal(v, after["model"][k]) for k, v in before["model"].items())
    with metrics.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert float(rows[0]["lr"]) == .001 and float(rows[1]["lr"]) > 0
    resolved = yaml.safe_load((folder / "config_resolved.yaml").read_text())
    assert resolved["data"]["lru_cache_patients"] == 1
    assert Path(resolved["dataset"]["cache_dir"]) == cache
    assert Path(resolved["dataset"]["splits_file"]) == split
    run("eval.py", "--checkpoint", last, "--config", cfg, *paths, "--batch-size", "1",
        "--device", "cpu", "--output-dir", "evaluation")
    summary = json.loads((tmp_path / "evaluation/eval_metrics.json").read_text())
    assert summary["patient_ids"] == ["b"]
