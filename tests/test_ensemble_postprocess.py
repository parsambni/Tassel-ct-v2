"""Synthetic, checkpoint-backed evaluation without real patient data."""

import csv
import json
import sys

import numpy as np
import pytest
import torch

from scripts import eval as cli
from src.engine import _flip_views
from src.metrics import postprocess_prediction, tune_postprocess
from src.models import build_model


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def checkpoints(root):
    paths = []
    for name, channels in (("resunet25d", 5), ("resunet3d", 1)):
        model = dict(name=name, in_channels=channels, num_classes=3, base_channels=2,
                     channel_mults=[1, 2, 4, 8])
        data = dict(patch_size=[16, 16], patch_size_3d=[16, 16, 8], batch_size=2)
        path = root / (name + ".pt")
        torch.save(dict(config=dict(model=model, data=data),
                        model=build_model(model).state_dict()), path)
        paths.append(path)
    return paths


def test_mixed_ensemble(tmp_path):
    cfg = cli.load_config(cli.ROOT / "configs/base.yaml")
    members = [cli.load_member(p, cfg, torch.device("cpu"), 2, "lr") for p in checkpoints(tmp_path)]
    image = np.random.default_rng(42).random((19, 17, 9), dtype=np.float32)
    a, b = [cli.ensemble_probabilities([m], image) for m in members]
    probs = cli.ensemble_probabilities(members, image, [3, 1])
    assert probs.shape == (3, *image.shape)
    np.testing.assert_allclose(probs.sum(0), 1, atol=1e-6)
    np.testing.assert_allclose(probs, .75 * a + .25 * b, atol=1e-6)
    np.testing.assert_allclose(cli.ensemble_probabilities(members, image), (a+b)/2, atol=1e-6)
    for invalid in ([1], [-1, 2], [0, 0], [np.nan, 2]):
        with pytest.raises(ValueError):
            cli.normalized_weights(invalid, 2)
    for dim in (2, 3):
        assert _flip_views("lr", False, dim) == [(), (3,)]
        assert len(_flip_views("all", False, dim)) == 2 ** dim
        assert _flip_views("none", True, dim) == [()]


def test_filtering():
    pred = np.zeros((20, 20, 20), np.uint8)
    pred[0, 0, 0] = pred[1, 1, 1] = pred[16, 16, 16] = 1
    pred[3:7, 3:7, 3:7] = 2
    pred[10:13, 10:13, 10:13] = 2
    pred[18, 0, 0] = 2
    original = pred.copy()
    out = postprocess_prediction(pred, dict(min_size_c1=2, min_size_c2=27))
    assert (out == 1).sum() == 2 and (out == 2).sum() == 91
    out = postprocess_prediction(pred, dict(keep_largest_k_c2=1))
    assert (out == 2).sum() == 64
    np.testing.assert_array_equal(out == 1, pred == 1)
    np.testing.assert_array_equal(pred, original)
    assert not np.shares_memory(out, pred)


@pytest.mark.parametrize("confirmation", [[], ["--confirm-final-test"]])
def test_no_test_tuning(monkeypatch, capsys, confirmation):
    monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", "missing.pt",
                                     "--split", "test", "--tune-postprocess", *confirmation])
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 2
    assert "only on --split val" in capsys.readouterr().err


def test_grid():
    target = np.zeros((24, 24, 24), np.uint8)
    target[2:7, 2:7, 2:7] = 1
    target[11:21, 11:21, 11:21] = 2
    pred = target.copy()
    pred[0:2, 15, 15] = pred[22, 0, 0] = 2
    params, grid = tune_postprocess(lambda: [(pred, target, (.8, .8, 2.5))])
    assert len(grid) == 150 and params["min_size_c2"] > 0
    assert grid[0]["mean_fg_dice"] < max(r["mean_fg_dice"] for r in grid) == 1
    np.testing.assert_array_equal(postprocess_prediction(pred, params), target)


def test_cli_round_trip(tmp_path, monkeypatch):
    paths = checkpoints(tmp_path)
    (tmp_path / "ids.json").write_text(json.dumps(dict(train=["a"], val=["v"], test=["t"])))
    label = np.zeros((16, 16, 8), np.uint8)
    label[2:6, 2:6, 2:6] = 1
    label[9:14, 9:14, 2:6] = 2
    np.savez(tmp_path / "v.npz", image=label / 2, label=label)
    args = ["eval.py", "--checkpoint", *map(str, paths), "--cache-dir", str(tmp_path),
            "--splits-file", str(tmp_path / "ids.json"), "--device", "cpu"]
    tuned, frozen = tmp_path / "tuned", tmp_path / "frozen"
    monkeypatch.setattr(sys, "argv", args + ["--tta", "--output-dir", str(tuned), "--tune-postprocess"])
    cli.main()
    file = tuned / "postprocess_params.json"
    assert len(json.loads(file.read_text())["grid"]) == 150
    monkeypatch.setattr(sys, "argv", args + ["--tta-mode", "all", "--output-dir", str(frozen),
                                             "--postprocess-params", str(file)])
    cli.main()
    for name in ("eval_metrics.json", "patient_metrics.csv"):
        assert (tuned / name).read_text() == (frozen / name).read_text()
    with (frozen / "patient_metrics.csv").open() as stream:
        assert [row["stage"] for row in csv.DictReader(stream)] == ["raw", "postprocessed"]


def test_hd95_breaks_dice_tie():
    # Removing the second component trades 10 true positives for 12 false
    # positives. Dice is 120/132 before and 100/110 after, but HD95 drops.
    target = np.zeros((12, 12, 24), np.uint8)
    target[1:6, 1:11, 1] = 2
    target[7, 1:11, 1] = 2
    pred = target.copy()
    pred[7, 1, 2:14] = 2
    params, grid = tune_postprocess(lambda: [(pred, target, (.8, .8, 2.5))])
    assert params["min_size_c2"] == 50
    assert grid[0]["mean_fg_dice"] == grid[1]["mean_fg_dice"]
    assert grid[0]["mean_fg_hd95_mm"] > grid[1]["mean_fg_hd95_mm"]
