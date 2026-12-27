"""Check actual AdamW and EMA updates independently of the reported step budget."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
import yaml

from scripts import train
from src.engine import SSLEngine, SupervisedEngine

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def loader(size, labeled=True):
    samples = []
    for i in range(size):
        sample = {"image": torch.rand(5, 16, 16)}
        if labeled:
            sample["label"] = torch.full((16, 16), 1 + i % 2, dtype=torch.long)
        samples.append(sample)
    return DataLoader(samples, batch_size=1)


def engine_args(path, output):
    cfg = train.load_config(CONFIGS / path)
    cfg["model"].update(name="resunet25d", in_channels=5)
    cfg["train"]["epochs"] = 2
    return torch.nn.Conv2d(5, 3, 1), torch.nn.CrossEntropyLoss(), cfg, "cpu", output


def check_epoch(engine, epoch, steps):
    assert engine.history[-1]["steps"] == steps
    assert all(state["step"].item() == steps * epoch for state in engine.optimizer.state.values())
    with (engine.output / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(int(r["epoch"]), int(r["steps"])) for r in rows] == [
        (i, steps) for i in range(1, epoch + 1)]


@pytest.mark.parametrize("budget,expected", [(None, 2), (5, 5), (1, 1)])
def test_supervised(tmp_path, budget, expected, capsys):
    engine = SupervisedEngine(*engine_args("supervised.yaml", tmp_path), steps_per_epoch=budget)
    engine.fit(loader(2), loader(3))
    check_epoch(engine, 2, expected)
    assert capsys.readouterr().out.count(f"steps={expected} ") == 2


def test_skipped_optimizer_call(tmp_path, monkeypatch):
    engine = SupervisedEngine(*engine_args("supervised.yaml", tmp_path), steps_per_epoch=5)
    original = engine.scaler.step
    attempts = []

    def skip_once(optimizer):
        attempts.append(1)
        if len(attempts) > 1:
            original(optimizer)

    monkeypatch.setattr(engine.scaler, "step", skip_once)
    engine.fit(loader(2), loader(1))
    check_epoch(engine, 2, 5)
    assert len(attempts) == 11


@pytest.mark.parametrize("path", ["ours.yaml", "baselines/mt.yaml"])
@pytest.mark.parametrize("length", [3, 8])
def test_ssl_resume(tmp_path, path, length):
    for epoch in (1, 2):
        args = engine_args(path, tmp_path)
        args[2]["train"].update(epochs=epoch, steps_per_epoch=5)
        engine = SSLEngine(*args, unlabeled_loader=loader(length, labeled=False))
        last = tmp_path / "last.pt"
        if epoch == 2:
            engine.load_checkpoint(last)
        engine.fit(loader(2), loader(1))
        check_epoch(engine, epoch, 5)
        assert torch.load(last, weights_only=True)["ema_step"] == engine.ema.step == epoch * 5


def test_ssl_default(tmp_path):
    engine = SSLEngine(*engine_args("baselines/mt.yaml", tmp_path), loader(3, False))
    assert engine.steps_per_epoch == 150
    engine.steps_per_epoch = None
    engine.fit(loader(2), loader(1))
    check_epoch(engine, 2, 3)


def test_cli_smoke(tmp_path, monkeypatch, capsys):
    cfg = dict(inherits=str(CONFIGS / "baselines/mt.yaml"),
               model=dict(base_channels=2, channel_mults=[1, 2, 4, 8]))
    config = tmp_path / "mini.yaml"
    config.write_text(yaml.safe_dump(cfg))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(dict(train=["a", "b"], val=["v"], test=["locked"])))
    y = np.zeros((24, 24, 12), np.uint8)
    y[4:8] = 1
    y[14:18] = 2
    for pid in ("a", "b", "v"):
        np.savez(tmp_path / f"{pid}.npz", image=y.astype(np.float16) / 2, label=y,
                 class1_coords=np.argwhere(y == 1), class2_coords=np.argwhere(y == 2))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config),
                        "--steps-per-epoch", "3", "--smoke", "--device", "cpu",
                        "--labeled-ratio", "0.10", "--cache-dir", str(tmp_path),
                        "--splits-file", str(ids), "--output-dir", str(tmp_path), "--run-name", "mini"])
    train.main()
    assert capsys.readouterr().out.count("steps=3 ") == 2
    state = torch.load(tmp_path / "mini/last.pt", weights_only=True)
    assert state["ema_step"] == 6
    assert state["config"]["train"]["steps_per_epoch"] == 3
