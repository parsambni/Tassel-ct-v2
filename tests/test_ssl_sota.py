"""Regression tests for four SSL baselines with synthetic data and CLI checkpoints."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

from scripts import eval as evaluation
from scripts import train
from src.losses import build_supervised_loss
from src.methods import build_ssl_method
from src.models import build_model


NAMES = ("uamt", "cps", "mcnet", "urpc")
CONFIGS = Path(__file__).resolve().parents[1] / "configs/baselines"


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


class ImageOnly:
    def __init__(self, image):
        self.image = image

    def __getitem__(self, key):
        assert key == "image", f"Unlabeled access to {key}"
        return self.image


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("shape", [(2, 1, 32, 32, 16), (2, 5, 32, 32)])
def test_ssl_gradients(name, shape):
    torch.manual_seed(42)
    cfg = train.load_config(CONFIGS / f"{name}.yaml")
    cfg["model"].update(name="resunet3d" if len(shape) == 5 else "resunet25d",
                        in_channels=shape[1], base_channels=4, channel_mults=[1, 2, 4, 8])
    model = build_model(cfg)
    method = build_ssl_method(cfg, model, build_supervised_loss(cfg), "cpu")
    x = torch.rand(shape)
    labeled = dict(image=x, label=torch.randint(3, (2, *shape[2:])))
    u = torch.rand(shape, requires_grad=True)
    if name == "uamt":
        passes = []
        teacher = method.ema.teacher
        hook = teacher.register_forward_hook(lambda m, args, out: passes.append(out))
        method.options["uncertainty_threshold_end"] = 1.
    loss = method(labeled, ImageOnly(u), 20)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss > 0
    loss.backward()
    assert u.grad is not None and u.grad.isfinite().all() and u.grad.abs().sum() > 0
    for key, param in method.named_parameters():
        if not param.requires_grad:
            assert param.grad is None
        else:
            assert param.grad is not None and param.grad.isfinite().all(), key
    if name == "uamt":
        hook.remove()
        assert len(passes) == 4 and not torch.equal(passes[0], passes[1])
        assert not any(layer.training for layer in teacher.modules())
        assert all(not out.requires_grad for out in passes)
    elif name == "cps":
        a, b = next(model.parameters()), next(method.model_b.parameters())
        assert method.model_a is model and not torch.equal(a, b)
        assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
    elif name == "mcnet":
        with torch.no_grad():
            (a, _), (b, _) = model(x)
            assert not torch.equal(a, b)
            torch.testing.assert_close(model.eval()(x), .5 * (a + b))
    else:
        assert all(head.weight.grad.abs().sum() > 0 for head in model.heads)


@pytest.mark.parametrize("name", NAMES)
def test_smoke_checkpoints(name, tmp_path, monkeypatch):
    # Inherit the production config, reducing only widths and stages for CPU tests.
    mini = tmp_path / "mini.yaml"
    mini.write_text(yaml.safe_dump(dict(inherits=str(CONFIGS / f"{name}.yaml"),
                                        model=dict(base_channels=2, channel_mults=[1, 2, 4, 8]))))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(dict(train=["a", "b"], val=["v"], test=["locked"])))
    y = np.zeros((24, 24, 12), np.uint8)
    y[5:9, 5:9] = 1
    y[14:20, 14:20] = 2
    for pid in ("a", "b", "v"):
        np.savez(tmp_path / f"{pid}.npz", image=y.astype(np.float16) / 2, label=y,
                 class1_coords=np.argwhere(y == 1), class2_coords=np.argwhere(y == 2))
    folder = tmp_path / name
    paths = ["--cache-dir", str(tmp_path), "--splits-file", str(ids), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(mini), "--smoke",
                                     "--labeled-ratio", "0.10", "--run-name", name,
                                     "--output-dir", str(tmp_path), *paths])
    train.main()
    for file in ("best.pt", "last.pt"):
        path = folder / file
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert ("teacher_state_dict" in state) == (name == "uamt")
        assert ("model_b_state_dict" in state) == (name == "cps")
        output = tmp_path / f"eval_{file}"
        monkeypatch.setattr(sys, "argv", ["eval.py", "--checkpoint", str(path),
                                         "--output-dir", str(output), *paths])
        evaluation.main()
        summary = json.loads((output / "eval_metrics.json").read_text())
        assert summary["patient_ids"] == ["v"]
        assert summary["weights"] == ("teacher" if name == "uamt" else "student")
    assert state["epoch"] == 2
    if name == "cps":
        count = len(list(build_model(state["config"]).parameters()))
        assert len(state["optimizer"]["state"]) == 2 * count
        monkeypatch.setattr(sys, "argv", ["train.py", "--resume", str(path),
                                         "--epochs", "3", "--device", "cpu"])
        train.main()
        resumed = torch.load(path, map_location="cpu", weights_only=True)
        assert resumed["epoch"] == 3
        assert all(item["step"].item() == 3 for item in resumed["optimizer"]["state"].values())
        for key in ("model_state_dict", "model_b_state_dict"):
            assert any(not torch.equal(v, resumed[key][k]) for k, v in state[key].items())
