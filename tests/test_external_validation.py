"""Synthetic NIfTI cohorts and checkpoint-backed external evaluation."""

import csv
import json
import sys
import zipfile

import nibabel as nib
import numpy as np
import pytest
import torch

from scripts import eval as evaluation, prepare_data
from src import data
from src.models import build_model


def save(path, array, spacing=(.8, .8, 2.5)):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, np.diag([*spacing, 1])), path)
    return path


def prepare(root, monkeypatch):
    cache, split = root / "cache", root / "splits/cohort.json"
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--prepare-external",
                        "--external-root", str(root), "--external-cache-dir", str(cache),
                        "--external-splits-out", str(split)])
    prepare_data.main()
    ids = json.loads(split.read_text())
    manifest = json.loads((cache / "manifest.json").read_text())
    assert ids == {"cohort": "external", "external": sorted(manifest)}
    return manifest


def evaluate(root, monkeypatch):
    model = dict(name="resunet3d", in_channels=1, num_classes=3, base_channels=2,
                 channel_mults=[1, 2, 4, 8])
    config = dict(model=model, data=dict(patch_size_3d=[16, 16, 8], batch_size=2))
    net = build_model(model)
    for parameter in net.parameters():
        parameter.detach().zero_()  # Deterministic background argmax.
    checkpoint = root / "tiny.pt"
    torch.save(dict(config=config, model=net.state_dict()), checkpoint)
    output = root / "evaluation"
    monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", str(checkpoint),
                        "--split", "external", "--cache-dir", str(root / "cache"),
                        "--splits-file", str(root / "splits/cohort.json"),
                        "--device", "cpu", "--output-dir", str(output)])
    evaluation.main()
    report = json.loads((output / "eval_metrics.json").read_text())
    assert report["split"] == "external"
    with (output / "patient_metrics.csv").open() as stream:
        return report, list(csv.DictReader(stream))


@pytest.mark.parametrize("suffix", ["", "Tr"])
def test_msd_external(tmp_path, monkeypatch, suffix):
    image = np.full((40, 40, 4), -1000, np.int16)
    image[16:24, 16:24] = 100
    label = np.zeros(image.shape, np.uint8)
    label[0, 0, 0] = 1  # Annotations must not enlarge the CT-only crop.
    label[16:19, 16:19] = 1
    label[20:23, 20:23] = 2
    ct = save(tmp_path / f"images{suffix}/a.nii", image, (.8, .8, 5))
    seg = save(tmp_path / f"labels{suffix}/a.nii.gz", label, (.8, .8, 5))
    (ct.parent / "._a.nii").touch()
    assert [p["patient_id"] for p in data.discover_external_patients(tmp_path)] == ["a"]
    manifest = prepare(tmp_path, monkeypatch)
    expected, meta = data.preprocess_patient(ct, seg)
    assert manifest["a"]["outside_roi_voxels"] == 1
    assert manifest["a"]["new_shape"] == meta["new_shape"] == [32, 32, 8]
    path = tmp_path / "cache/a.npz"
    with zipfile.ZipFile(path) as archive:
        assert all(item.compress_type == zipfile.ZIP_STORED for item in archive.infolist())
    with np.load(path) as cached:
        for key in expected:
            np.testing.assert_array_equal(cached[key], expected[key])
        assert cached["image"].max() == .5
    report, rows = evaluate(tmp_path, monkeypatch)
    assert report["patient_ids"] == ["a"]
    assert [r["stage"] for r in rows] == ["raw", "postprocessed"]


def test_ircadb(tmp_path, monkeypatch):
    shape = (16, 16, 8)
    portal, cava, tumor = np.zeros((3, *shape), np.uint8)
    portal[2:7, 2:7] = 1
    cava[10:14, 10:14] = 255
    tumor[4:8, 4:8, 2:6] = 1
    ids = ["3Dircadb1.1", "3Dircadb1.2"]
    for i, pid in enumerate(ids):
        folder = tmp_path / pid
        save(folder / ("image.nii" if i else "patientIso.nii.gz"), np.zeros(shape, np.int16))
        masks = folder / ("masks" if i else "MASKS_NIFTI")
        save(masks / "portalvein.nii.gz", portal)
        save(masks / "venacava.nii.gz", cava)
        save(masks / "liver.nii.gz", np.ones(shape, np.uint8))
        if not i:
            save(masks / "livertumor1.nii.gz", tumor)
    manifest = prepare(tmp_path, monkeypatch)
    assert list(manifest) == ids
    for i, pid in enumerate(ids):
        expected = ((portal > 0) | (cava > 0)).astype(np.uint8)
        if not i:
            expected[tumor > 0] = 2
        with np.load(tmp_path / f"cache/{pid}.npz") as patient:
            np.testing.assert_array_equal(patient["label"], expected)
    report, rows = evaluate(tmp_path, monkeypatch)
    assert report["patient_ids"] == ids and len(rows) == 4
    for stage in ("raw", "postprocessed"):
        assert report[stage]["metrics"]["c2_dice"]["nan_count"] == 1
    for row in rows:
        if row["patient_id"] == ids[1]:
            assert np.isnan(float(row["c2_dice"]))
            assert row["mean_fg_dice"] == row["c1_dice"]
        else:
            assert float(row["c2_dice"]) == 0


def test_misaligned_mask(tmp_path):
    scan = np.zeros((8, 8, 8), np.uint8)
    save(tmp_path / "patient_1/ct.nii", scan)
    save(tmp_path / "patient_1/masks/hepatic_vein.nii", scan, (1, 1, 1))
    with pytest.raises(ValueError, match="Unaligned"):
        data.preprocess_external_dataset(tmp_path, tmp_path / "cache", {}, tmp_path / "ids.json")
    assert not (tmp_path / "ids.json").exists()


def test_no_external_tuning(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", "missing.pt",
                                     "--split", "external", "--tune-postprocess"])
    with pytest.raises(SystemExit) as err:
        evaluation.main()
    assert err.value.code == 2
    assert "only on --split val" in capsys.readouterr().err


def test_reject_task08_cache(tmp_path, monkeypatch, capsys):
    ids = tmp_path / "external.json"
    ids.write_text(json.dumps({"external": ["a"]}))
    (tmp_path / "manifest.json").write_text(json.dumps({"a": {"source": {"roi_policy": "body_only"}}}))
    monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", "missing.pt",
                        "--split", "external", "--splits-file", str(ids), "--cache-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as err:
        evaluation.main()
    assert err.value.code == 2
    assert "Task08 cache" in capsys.readouterr().err
