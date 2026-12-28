"""Cumulative ablations, spatial alignment, and exact threshold resume checks."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

from scripts import eval as evaluation, train
from src.augment import apply_boundary_uncertainty_augmentation
from src.engine import SSLEngine
from src.losses import (build_supervised_loss, class_balanced_pseudo_dice_ce_loss,
                        topological_consistency_loss)
from src.methods import build_ssl_method
from src.models import build_model

ROOT = Path(__file__).resolve().parents[1]
TOGGLES = ("use_class_adaptive_threshold", "use_class_balanced_pseudo",
           "use_targeted_aug", "use_topo_consistency")


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


class ImageOnly:
    def __init__(self, image):
        self.image = image

    def __getitem__(self, key):
        assert key == "image"
        return self.image


@pytest.mark.parametrize("shape", [(2, 1, 32, 32, 16), (2, 5, 64, 64)])
@pytest.mark.parametrize("level", range(5), ids=["mt", "adaptive", "balanced", "targeted", "full"])
def test_ablation(level, shape):
    torch.manual_seed(42)
    cfg = train.load_config(ROOT / "configs/ours.yaml")
    cfg["model"].update(name="resunet3d" if len(shape) == 5 else "resunet25d",
                        in_channels=shape[1], base_channels=4, channel_mults=[1, 2, 4, 8])
    cfg["ssl"].update({key: i < level for i, key in enumerate(TOGGLES)})
    cfg["ssl"].update(use_confident_copypaste=True, copypaste_prob=1.)
    student = build_model(cfg)
    criterion = build_supervised_loss(cfg)
    method = build_ssl_method(cfg, student, criterion, "cpu")
    labeled = dict(image=torch.rand(shape), label=torch.randint(3, (2, *shape[2:])))
    unlabeled = ImageOnly(torch.rand(shape))
    if level:
        probs = torch.tensor([.96, .01, .03]).view(1, 3, *([1] * (len(shape)-2)))
        thresholds = method.update_thresholds(probs)
        assert thresholds[1] < thresholds[0]
        torch.testing.assert_close(thresholds, torch.tensor([.95, .75, .75]))
    else:
        cfg_mt = train.load_config(ROOT / "configs/baselines/mt.yaml")
        cfg_mt["model"] = cfg["model"]
        base = build_ssl_method(cfg_mt, student, criterion, "cpu")
        with torch.no_grad():
            expected = base(labeled, unlabeled, 10)
    calls = []
    hook = student.register_forward_hook(lambda m, args, out: calls.append(len(args[0])))
    loss = method(labeled, unlabeled, 10)
    hook.remove()
    assert calls == ([2, 2, 4] if level >= 3 else [2, 2])
    if not level:
        torch.testing.assert_close(loss, expected)
        assert method.diagnostics["thr_c1"].item() == pytest.approx(.85)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in student.parameters())
    assert next(student.parameters()).grad.abs().sum() > 0
    assert all(p.grad is None for p in method.ema.parameters())
    assert all(0 <= value <= 1 for value in method.diagnostics.values())


@pytest.mark.parametrize("shape", [(2, 3, 16, 16), (2, 3, 16, 16, 8)])
def test_helpers(shape):
    x = torch.full(shape, .5)
    pseudo = torch.zeros_like(x[:, 0], dtype=torch.long)
    pseudo[:, 6:10, 6:10] = 1
    conf = torch.ones_like(x[:, 0])
    assert torch.equal(apply_boundary_uncertainty_augmentation(x, pseudo, conf), x)
    torch.manual_seed(123)
    plain = apply_boundary_uncertainty_augmentation(x, pseudo, conf * 0, boundary_emphasis=0)
    torch.manual_seed(123)
    enhanced = apply_boundary_uncertainty_augmentation(x, pseudo, conf * 0)
    assert enhanced.shape == x.shape and 0 <= enhanced.min() <= enhanced.max() <= 1
    assert torch.equal(plain[:, :, 0], enhanced[:, :, 0])
    assert (enhanced[:, :, 6] - .5).abs().sum() > (plain[:, :, 6] - .5).abs().sum()
    student = torch.randn(shape, requires_grad=True)
    teacher = torch.randn(shape, requires_grad=True)
    empty = torch.zeros_like(pseudo, dtype=torch.bool)
    assert class_balanced_pseudo_dice_ce_loss(student, pseudo, empty).item() == 0
    ce = torch.nn.functional.cross_entropy(student, pseudo, reduction="none")
    reliable = torch.rand_like(ce) > .2
    weights = torch.tensor([1., 2., 1.5])[pseudo] * reliable
    expected = (ce * weights).sum() / weights.sum()
    torch.testing.assert_close(class_balanced_pseudo_dice_ce_loss(
        student, pseudo, reliable, dice_weight=0), expected)
    assert topological_consistency_loss(student, teacher, empty).item() == 0
    topo = topological_consistency_loss(student, teacher)
    topo.backward()
    assert teacher.grad is None and student.grad.isfinite().all() and student.grad.abs().sum() > 0


@pytest.mark.parametrize("cls,ratio", [(1, 2.), (2, 1.5)])
def test_voxel_ce_gradient_ratio(cls, ratio):
    # Isolate CE at equal confidence, with one ignored voxel at the end.
    for background in (1, 1000):
        logits = torch.zeros(1, 3, 1, background + 2, requires_grad=True)
        labels = torch.zeros_like(logits[:, 0], dtype=torch.long)
        labels[..., 0], labels[..., -1] = cls, -1
        loss = class_balanced_pseudo_dice_ce_loss(
            logits, labels, labels >= 0, dice_weight=0, bg_weight=.85, class_weights=(1., 2., 1.5))
        loss.backward()
        grad = logits.grad[0, :, 0]
        assert grad[:, -1].count_nonzero() == 0
        assert (grad[cls, 0] / grad[0, 1]).item() == pytest.approx(ratio)
        assert grad[cls, 0].item() == pytest.approx(-2 / 3 * ratio / (background + ratio))


def test_legacy_bg_weight():
    logits = torch.randn(1, 3, 1, 3)
    labels = torch.arange(3).reshape(1, 1, 3)
    expected = torch.nn.functional.cross_entropy(logits, labels, weight=torch.tensor([.85, 1., 1.]))
    actual = class_balanced_pseudo_dice_ce_loss(logits, labels, labels >= 0, .85, dice_weight=0)
    torch.testing.assert_close(actual, expected)


def test_smoke_resume_and_eval(tmp_path, monkeypatch):
    mini = tmp_path / "mini.yaml"
    mini.write_text(yaml.safe_dump(dict(inherits=str(ROOT / "configs/ours.yaml"),
                                        model=dict(base_channels=2, channel_mults=[1, 2, 4, 8]))))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(dict(train=["a", "b"], val=["v"], test=["locked"])))
    y = np.zeros((24, 24, 12), np.uint8)
    y[3:8, 3:8] = 1
    y[13:19, 13:19] = 2
    for pid in ("a", "b", "v"):
        np.savez(tmp_path / f"{pid}.npz", image=y.astype(np.float16) / 2, label=y,
                 class1_coords=np.argwhere(y == 1), class2_coords=np.argwhere(y == 2))
    paths = ["--cache-dir", str(tmp_path), "--splits-file", str(ids), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(mini), "--smoke", "--epochs", "1",
                                     "--labeled-ratio", "0.10", "--run-name", "ours",
                                     "--output-dir", str(tmp_path), *paths])
    train.main()
    folder = tmp_path / "ours"
    last = folder / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=True)
    assert (folder / "best.pt").exists() and "teacher_state_dict" in state
    buffers = state["method_state_dict"]
    assert set(buffers) == {"tau_g", "p_c"} and buffers["tau_g"] > 0
    original = SSLEngine.load_checkpoint

    def verify_restore(engine, path):
        epoch = original(engine, path)
        for key, value in buffers.items():
            assert torch.equal(getattr(engine.method, key), value)
        return epoch

    monkeypatch.setattr(SSLEngine, "load_checkpoint", verify_restore)
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume", str(last), "--epochs", "2", "--device", "cpu"])
    train.main()
    resumed = torch.load(last, map_location="cpu", weights_only=True)
    assert resumed["epoch"] == resumed["ema_step"] == 2
    assert not torch.equal(resumed["method_state_dict"]["p_c"], buffers["p_c"])
    with (folder / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    for key in ("thr_c0", "thr_c1", "thr_c2", "cov_c1", "cov_c2"):
        assert all(0 <= float(row[key]) <= 1 for row in rows)
    monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", str(last),
                                     "--output-dir", str(folder), *paths])
    evaluation.main()
    summary = json.loads((folder / "eval_metrics.json").read_text())
    assert summary["weights"] == "teacher" and summary["patient_ids"] == ["v"]
