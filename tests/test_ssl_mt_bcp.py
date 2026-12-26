"""SSL numerical, information-boundary and checkpoint integration tests."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from scripts.train import load_config
from src.losses import (build_supervised_loss, masked_pseudo_dice_ce_loss,
                        probability_consistency_loss, sigmoid_rampup)
from src.methods import EMAModel, build_ssl_method, compute_confidence, generate_cutmix_mask
from src.models import build_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_ema():
    student = torch.nn.Linear(1, 1, bias=False)
    ema = EMAModel(student, .6)
    for value, expected in [(1., 1.), (3., 2.), (4., 2.8)]:
        with torch.no_grad():
            student.weight.fill_(value)
        ema.update(student)
        assert ema.teacher.weight.item() == pytest.approx(expected)
    assert not ema.teacher.training and not ema.teacher.weight.requires_grad
    assert not ema(torch.ones(1, 1, requires_grad=True)).requires_grad
    assert sigmoid_rampup(0, 20) == pytest.approx(np.exp(-5))
    assert sigmoid_rampup(20, 20) == sigmoid_rampup(1, 0) == 1


@pytest.mark.parametrize("shape", [(17, 19), (12, 15, 7)])
def test_losses(shape):
    s = torch.randn(2, 3, *shape, requires_grad=True)
    t = torch.randn_like(s, requires_grad=True)
    pseudo = t.argmax(1)
    empty = torch.zeros_like(pseudo, dtype=torch.bool)
    zero = masked_pseudo_dice_ce_loss(s, torch.full_like(pseudo, -1), empty)
    assert zero.item() == 0 and not torch.autograd.grad(zero, s)[0].any()
    mask = generate_cutmix_mask(shape).bool().expand_as(pseudo)
    assert mask.any() and not mask.all()
    loss = masked_pseudo_dice_ce_loss(s, pseudo, mask)
    grad = torch.autograd.grad(loss, s, retain_graph=True)[0]
    assert not grad.movedim(1, -1)[~mask].any()
    assert grad.abs().sum() > 0
    assert probability_consistency_loss(s, t, empty).item() == 0
    mse = probability_consistency_loss(s, t)
    torch.testing.assert_close(mse, (s.softmax(1) - t.softmax(1)).square().mean())
    (loss + mse + probability_consistency_loss(s, t, mask, "kl")).backward()
    assert torch.isfinite(s.grad).all() and t.grad is None
    for method in ("entropy", "maxprob"):
        conf = compute_confidence(t, method)
        assert conf.shape == pseudo.shape and 0 <= conf.min() <= conf.max() <= 1


class ImageOnly(dict):
    def __getitem__(self, key):
        assert key == "image", "Unlabeled targets cannot be accessed"
        return super().__getitem__(key)


@pytest.mark.parametrize("name", ["mt", "bcp"])
@pytest.mark.parametrize("shape", [(2, 1, 32, 32, 16), (2, 5, 32, 32)])
def test_student_teacher(name, shape):
    cfg = load_config(ROOT / f"configs/baselines/{name}.yaml")
    cfg["model"].update(name="resunet3d" if len(shape) == 5 else "resunet25d",
                        in_channels=shape[1], base_channels=4, channel_mults=[1, 2, 4, 8])
    cfg["ssl"]["pseudo_threshold"] = .4
    student = build_model(cfg)
    method = build_ssl_method(cfg, student, build_supervised_loss(cfg), "cpu")
    labeled = dict(image=torch.rand(shape), label=torch.randint(3, (2, *shape[2:])))
    loss = method(labeled, ImageOnly(image=torch.rand(shape)), 10)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    for p in student.parameters():
        assert p.grad is not None and p.grad.isfinite().all()
    assert any(p.grad.abs().sum() > 0 for p in student.parameters())
    assert all(not p.requires_grad and p.grad is None for p in method.ema.parameters())


@pytest.mark.parametrize("name", ["mt", "bcp"])
def test_ssl_cli(tmp_path, name):
    def run(script, *args):
        result = subprocess.run([sys.executable, ROOT / "scripts" / script, *args],
                                cwd=tmp_path, text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    cfg = dict(inherits=str(ROOT / f"configs/baselines/{name}.yaml"),
               model=dict(base_channels=2, channel_mults=[1, 2, 4, 8]))
    (tmp_path / "mini.yaml").write_text(yaml.safe_dump(cfg))
    split = dict(train=["a", "b"], val=["v"], test=["locked"])
    (tmp_path / "ids.json").write_text(json.dumps(split))
    y = np.zeros((24, 24, 12), np.uint8)
    y[5:9, 5:9] = 1
    y[14:20, 14:20] = 2
    for pid in ("a", "b", "v"):
        np.savez(tmp_path / f"{pid}.npz", image=y.astype(np.float16) / 2, label=y,
                 class1_coords=np.argwhere(y == 1), class2_coords=np.argwhere(y == 2))
    paths = ["--device", "cpu", "--cache-dir", tmp_path, "--splits-file", "ids.json"]
    folder = tmp_path / name
    run("train.py", "--config", "mini.yaml", "--labeled-ratio", "0.10", "--smoke",
        "--output-dir", tmp_path, "--run-name", name, "--epochs", "1", *paths)
    first = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    assert first["ema_step"] == 1 and "teacher_state_dict" in first
    assert set(first["config"]["train_ids"]).isdisjoint(first["config"]["unlabeled_ids"])
    last = folder / "last.pt"
    run("train.py", "--resume", last, "--epochs", "2", "--device", "cpu")
    state = torch.load(last, weights_only=True, map_location="cpu")
    assert state["epoch"] == state["ema_step"] == 2
    with (folder / "metrics.csv").open() as f:
        assert [row["epoch"] for row in csv.DictReader(f)] == ["1", "2"]
    for key, value in state["teacher_state_dict"].items():
        expected = .5 * (first["teacher_state_dict"][key] + state["model_state_dict"][key])
        torch.testing.assert_close(value, expected)
    for source, flags in [("teacher", []), ("student", ["--use-student"])]:
        run("eval.py", "--checkpoint", last, "--output-dir", source, *paths, *flags)
        report = json.loads((tmp_path / source / "eval_metrics.json").read_text())
        assert report["weights"] == source and report["patient_ids"] == ["v"]
