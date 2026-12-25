"""Volumetric supervised pipeline, using synthetic patches only."""

import numpy as np
import pytest
import torch

from src.augment import StrongIntensityAugmentation3D, WeakAugmentation3D
from src.data import PatchDataset3D
from src.engine import sliding_window_predict_volume_3d
from src.losses import DeepSupervisionWrapper, DiceCECLDiceLoss
from src.models import ResUNet3D, build_model


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(3)
    yield
    torch.set_num_threads(old)


def small_model():
    return ResUNet3D(base_channels=8, channel_mults=[1, 2, 4, 8])


def synthetic():
    h, w, d = torch.meshgrid(torch.arange(48), torch.arange(48), torch.arange(24), indexing="ij")
    targets = []
    for shift in (0, 4):
        tube = (h - 12 - shift)**2 + (w - 14 - d // 5)**2 <= 3**2
        sphere = (h - 33)**2 + (w - 32)**2 + (d - 10 - shift)**2 <= 8**2
        targets.append(tube.long() + 2 * sphere.long())
    y = torch.stack(targets)
    x = .45 + .5 * (y == 1).float() - .4 * (y == 2).float()
    return (x + .02 * torch.randn_like(x))[:, None], y


def test_architecture():
    # Check full production dimensions without allocating the large feature maps.
    with torch.device("meta"):
        model = build_model({"model": {"name": "resunet3d"}})
        assert sum(p.numel() for p in model.parameters()) == 18_777_865
        depths = []
        for stage in model.down:
            stage.register_forward_hook(lambda module, args, out: depths.append(out.shape[-1]))
        main, aux = model(torch.empty(1, 1, 128, 128, 48))
        assert depths == [24, 12, 6, 6]
        assert main.shape == (1, 3, 128, 128, 48)
        assert [a.shape for a in aux] == [(1, 3, 64, 64, 24), (1, 3, 32, 32, 12)]
    model = ResUNet3D(base_channels=4)
    x = torch.randn(1, 1, 37, 43, 19)
    with torch.no_grad():
        main, aux = model(x)
        assert [a.shape[2:] for a in aux] == [(19, 22, 10), (10, 11, 5)]
        assert model.eval()(x).shape == main.shape == (1, 3, 37, 43, 19)


def test_gradients():
    x, y = synthetic()
    model = small_model()
    loss = DeepSupervisionWrapper(DiceCECLDiceLoss())(model(x), y)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0, name


def test_unlabeled(tmp_path, monkeypatch):
    image = np.ones((10, 12, 5), np.float16)
    np.savez(tmp_path / "a.npz", image=image, label=np.full(image.shape, 99))
    original = np.lib.npyio.NpzFile.__getitem__

    def guard(archive, key):
        assert key == "image"
        return original(archive, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", guard)
    item = PatchDataset3D(["a"], tmp_path, patch_size=(32, 32, 16), include_labels=False,
                          transform=WeakAugmentation3D(seed=42))[0]
    assert item["image"].shape == (1, 32, 32, 16)
    assert item["image"].dtype == torch.float32
    assert item["label"].shape == (32, 32, 16) and item["label"].dtype == torch.long
    assert (item["label"] == -1).all() and not item["is_labeled"]


def test_foreground_and_views(tmp_path):
    label = np.zeros((80, 80, 40), np.uint8)
    label[12, 12, 4], label[55, 55, 33] = 1, 2
    np.savez(tmp_path / "a.npz", image=label / 2, label=label,
             class1_coords=np.argwhere(label == 1), class2_coords=np.argwhere(label == 2))
    weak = WeakAugmentation3D(seed=42, contrast=(1, 1), gamma=(1, 1), brightness=0)
    ds = PatchDataset3D(["a"], tmp_path, patch_size=(16, 16, 8), patches_per_patient=150,
                        transform=weak)
    counts = [0, 0, 0]
    for item in ds:
        assert torch.equal(item["image"][0] * 2, item["label"])
        counts[item["label"].max().item()] += 1
    assert sum(counts[1:]) > len(ds) / 2 and min(counts[1:]) > 25
    strong = StrongIntensityAugmentation3D(seed=4, blur_prob=1, cutout_prob=1)
    out = strong(item["image"])
    assert out.shape == (1, 16, 16, 8) and 0 <= out.min() <= out.max() <= 1


def test_overfit():
    torch.manual_seed(42)
    x, y = synthetic()
    model = small_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008)
    criterion = DeepSupervisionWrapper(DiceCECLDiceLoss())
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred = model.eval()(x).argmax(1)
    scores = [2 * ((pred == c) & (y == c)).sum().item() /
              ((pred == c).sum() + (y == c).sum()).item() for c in (1, 2)]
    print("3D overfit Dice:", scores)
    assert min(scores) > .85


def test_sliding_window():
    image = np.random.default_rng(42).random((140, 150, 52), dtype=np.float32)
    model = ResUNet3D(base_channels=2)
    pred, prob = sliding_window_predict_volume_3d(model, image)
    assert model.training and pred.shape == image.shape and prob.shape == (3, *image.shape)
    assert np.isfinite(prob).all()
    np.testing.assert_allclose(prob.sum(0), 1., atol=1e-6)
    np.testing.assert_array_equal(pred, prob.argmax(0))


def test_tta_alignment():
    class Probe(torch.nn.Module):
        def forward(self, x):
            return torch.cat([x, -x, x * 0], dim=1)

    image = np.random.default_rng(1).random((11, 30, 9), dtype=np.float32)
    _, prob = sliding_window_predict_volume_3d(Probe(), image, patch_size=(16, 16, 8),
                                               tta_flips=True, batch_size=2)
    expected = Probe()(torch.from_numpy(image)[None, None]).softmax(1)[0]
    np.testing.assert_allclose(prob, expected.numpy(), atol=1e-6)
