"""Cache storage, split-restricted preprocessing and single-device training."""

import json
from pathlib import Path
import re
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest
import torch
import yaml

from scripts.train import select_device
from src.data import PatchDataset25D, PatchDataset3D, VolumeLRUCache


ROOT = Path(__file__).resolve().parents[1]


def run_cli(tmp_path, script, *args):
    result = subprocess.run([sys.executable, ROOT / "scripts" / script, *args],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_compact_cache_and_float_patches(tmp_path):
    image = np.full((32, 32, 16), .25, dtype=np.float32)
    label = np.zeros_like(image, dtype=np.int64)
    label[10:16, 10:16, 3:8] = 1
    path = tmp_path / "a.npz"
    np.savez(path, image=image, label=label, class1_coords=np.argwhere(label == 1),
             class2_coords=np.argwhere(label == 2))
    cache = VolumeLRUCache()
    first = cache.get(path, include_labels=False)
    assert set(first) == {"image"} and first["image"].dtype == np.float16
    for dataset, size, shape in [(PatchDataset25D, (256, 256), (5, 256, 256)),
                                 (PatchDataset3D, (128, 128, 48), (1, 128, 128, 48))]:
        item = dataset(["a"], tmp_path, patch_size=size, lru_cache=cache)[0]
        assert item["image"].shape == shape and item["image"].dtype == torch.float32
        assert item["label"].dtype == torch.int64
        entry = cache.get(path)
        assert entry["image"] is first["image"]
        assert entry["label"].dtype == np.uint8
        assert entry["image"].nbytes + entry["label"].nbytes == image.size * 3


def test_filter_and_merge(tmp_path):
    cache = tmp_path / "cache"
    splits = dict(train=["a"], val=["b", "c"], test=["d"])
    (tmp_path / "ids.json").write_text(json.dumps(splits))
    cfg = dict(dataset=dict(cache_dir=str(cache)), preprocess=dict(target_spacing=[1, 1, 1]))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    for folder in ("imagesTr", "labelsTr"):
        (tmp_path / folder).mkdir()
        for pid in "abcd":
            path = tmp_path / folder / f"{pid}.nii.gz"
            if pid == "d":
                path.write_bytes(b"test volume must never be opened")
            else:
                nib.save(nib.Nifti1Image(np.ones((8, 8, 4), np.uint8), np.eye(4)), path)
    args = ["--preprocess", "--data-root", tmp_path, "--config", "cfg.yaml",
            "--splits-file", "ids.json", "--splits"]
    run_cli(tmp_path, "prepare_data.py", *args, "val")
    manifest = cache / "manifest.json"
    before = json.loads(manifest.read_text())
    assert set(before) == {p.stem for p in cache.glob("*.npz")} == {"b", "c"}
    run_cli(tmp_path, "prepare_data.py", *args, "train", "val", "--limit", "1")
    after = json.loads(manifest.read_text())
    assert set(after) == {p.stem for p in cache.glob("*.npz")} == {"a", "b", "c"}
    assert all(after[k] == v for k, v in before.items())


def test_cuda_selection(monkeypatch):
    selected = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    for name in ("auto", "cuda", "cuda:0", "cuda:1", "cpu"):
        select_device(name)
    assert selected == [0, 0, 0, 1]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="unavailable"):
        select_device("cuda:1")


def test_cpu_smoke_timing(tmp_path):
    splits = dict(train=["a", "b"], val=["v"], test=["locked"])
    (tmp_path / "ids.json").write_text(json.dumps(splits))
    label = np.zeros((32, 32, 5), np.uint8)
    label[4:10, 4:10] = 1
    label[19:26, 19:26] = 2
    for pid in ("a", "b", "v"):
        np.savez(tmp_path / f"{pid}.npz", image=label.astype(np.float16) / 2, label=label,
                 class1_coords=np.argwhere(label == 1), class2_coords=np.argwhere(label == 2))
    cfg = dict(inherits=str(ROOT / "configs/supervised.yaml"),
               data=dict(patch_size=[32, 32]), model=dict(base_channels=4, channel_mults=[1, 2, 4, 8]))
    (tmp_path / "mini.yaml").write_text(yaml.safe_dump(cfg))
    log = run_cli(tmp_path, "train.py", "--device", "cpu", "--smoke", "--config", "mini.yaml",
                  "--cache-dir", tmp_path, "--splits-file", "ids.json",
                  "--output-dir", tmp_path, "--run-name", "mini")
    assert "device=cpu amp=False" in log
    times = re.findall(r"^epoch=(\d+) .*epoch_sec=([\d.]+)", log, re.MULTILINE)
    assert [epoch for epoch, _ in times] == ["1", "2"]
    assert all(float(seconds) > 0 for _, seconds in times)
    assert (tmp_path / "mini/last.pt").is_file()
