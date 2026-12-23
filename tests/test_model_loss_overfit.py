"""Architecture, differentiability and two-sample memorization checks."""

import pytest
import torch

from src.engine import foreground_dice_counts
from src.losses import DeepSupervisionWrapper, DiceCECLDiceLoss
from src.models import ResUNet25D


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@torch.no_grad()
def test_architecture():
    model = ResUNet25D()
    count = sum(p.numel() for p in model.parameters())
    print("Parameters:", count)
    assert count == 6_932_937
    for h, w in [(256, 256), (173, 195), (9, 11)]:
        x = torch.randn(1, 5, h, w)
        main, aux = model.train()(x)
        assert main.shape == (1, 3, h, w)
        assert [a.shape for a in aux] == [(1, 3, (h+s-1)//s, (w+s-1)//s) for s in (2, 4)]
        assert model.eval()(x).shape == main.shape


def synthetic_batch():
    """Two offset branching tubes and disks with noisy five-slice contrast."""
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    labels = []
    for offset in (0, 5):
        dx = x - 17 - offset
        trunk = (dx >= 0) & (dx < 2) & (y >= 25) & (y < 58)
        arms = ((dx.abs() - (25 - y)).abs() == 0) | (dx.abs() == 26 - y)
        tube = trunk | (arms & (y >= 11) & (y <= 25))
        disk = (x - 46)**2 + (y - 39 + offset)**2 <= 10**2
        labels.append(tube.long() + 2 * disk.long())
    target = torch.stack(labels)
    image = .4 + .5 * (target == 1).float() - .35 * (target == 2).float()
    return (image[:, None] + .03 * torch.randn(2, 5, 64, 64)).clamp(0, 1), target


def test_loss_gradients():
    torch.manual_seed(42)
    x, y = synthetic_batch()
    for deep in (False, True):
        model = ResUNet25D(base_channels=8, deep_supervision=deep)
        criterion = DiceCECLDiceLoss()
        if deep:
            criterion = DeepSupervisionWrapper(criterion)
        loss = criterion(model(x), y)
        assert loss.ndim == 0 and torch.isfinite(loss) and loss > 0
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0, name


def test_overfit():
    torch.manual_seed(42)
    x, y = synthetic_batch()
    model = ResUNet25D(base_channels=16, channel_mults=[1, 2, 4, 8])
    criterion = DeepSupervisionWrapper(DiceCECLDiceLoss())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = model.eval()(x).argmax(1)
    scores = [2 * ((pred == c) & (y == c)).sum().item() /
              ((pred == c).sum() + (y == c).sum()).item() for c in (1, 2)]
    print("Overfit Dice:", scores)
    assert min(scores) > .85


def test_empty_targets_do_not_score():
    truth = torch.zeros(2, 4, 4, dtype=torch.long)
    prediction = truth.clone()
    assert not foreground_dice_counts(prediction, truth).any()
    truth[0, 0, :2] = 1
    prediction[0, 0, 0] = 1
    prediction[1] = 1
    assert foreground_dice_counts(prediction, truth).tolist() == [[2, 3], [0, 0]]
