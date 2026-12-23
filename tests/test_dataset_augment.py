"""Patch geometry, aligned views and strict image-only access."""

import numpy as np
import pytest
import torch

from src.augment import StrongIntensityAugmentation, WeakAugmentation, apply_paired_spatial_transform
from src.data import PatchDataset25D, VolumeLRUCache


def save(path, image, label):
    np.savez(path, image=image, label=label,
             class1_coords=np.argwhere(label == 1).astype(np.uint16),
             class2_coords=np.argwhere(label == 2).astype(np.uint16))


@pytest.mark.parametrize("z,expected", [(0, [0, 0, 0, .5, 1]), (2, [0, .5, 1, 1, 1])])
def test_context_padding(tmp_path, z, expected):
    image = np.broadcast_to(np.array([0, .5, 1], np.float16), (16, 20, 3))
    label = np.zeros(image.shape, np.uint8)
    label[:, :, z] = 1
    save(tmp_path / "p.npz", image, label)
    item = PatchDataset25D(["p"], tmp_path, fg_oversample_prob=1)[0]
    assert item["image"].shape == (5, 256, 256)
    assert item["label"].shape == (256, 256)
    assert item["image"].dtype == torch.float32 and item["label"].dtype == torch.int64
    assert item["z_index"] == z and item["is_labeled"]
    assert item["label"].numpy().sum() == 16 * 20
    assert item["image"][:, 0, 0].tolist() == expected


def test_unlabeled_reads_only_image(tmp_path, monkeypatch):
    image = np.zeros((14, 12, 7), np.float16)
    image[2, 3, 4] = 1
    np.savez(tmp_path / "p.npz", image=image, label=np.full(image.shape, 99))
    reads = []
    original = np.lib.npyio.NpzFile.__getitem__

    def guard(archive, key):
        reads.append(key)
        assert key == "image"
        return original(archive, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", guard)
    dataset = PatchDataset25D(["p"], tmp_path, include_labels=False, transform=WeakAugmentation(2))
    for item in dataset:
        assert not item["is_labeled"] and item["z_index"] == 4
        assert (item["label"].numpy() == -1).all()
    assert reads == ["image"]


def test_cache_access_and_eviction(tmp_path):
    cache = VolumeLRUCache(2)
    a, b, c = [tmp_path / f"{i}.npz" for i in range(3)]
    for path in (a, b, c):
        save(path, np.ones((2, 2, 2)), np.zeros((2, 2, 2)))
    first = cache.get(a, False)["image"]
    second = cache.get(b, False)["image"]
    assert cache.get(a)["image"] is first
    assert set(cache.get(a, False)) == {"image"}
    cache.get(c)
    assert cache.get(b, False)["image"] is not second


def test_oversampling(tmp_path):
    label = np.zeros((300, 320, 20), np.uint8)
    label[100, 100, 1] = 1
    label[200, 200, 14] = 2
    save(tmp_path / "p.npz", label.astype(np.float16) / 2, label)
    ds = PatchDataset25D(["p"], tmp_path, patch_size=(64, 64), patches_per_patient=200,
                         fg_oversample_prob=.8)
    counts = np.bincount([item["label"].numpy().max() for item in ds], minlength=3)
    assert counts[1:].sum() > len(ds) / 2 and min(counts[1:]) > 45


def test_aligned_views():
    label = np.zeros((64, 64), np.uint8)
    label[10:28, 12:24] = 1
    label[32:52, 35:55] = 2
    image = np.repeat(label[None], 5, axis=0).astype(np.float32) / 2
    x, y, conf = apply_paired_spatial_transform(
        image, label, label, flip_h=True, k=1, angle=12, scale=.97, confidence_order=0)
    np.testing.assert_array_equal(y, conf)
    assert (np.abs(x[0] - y / 2) < .1).mean() > .95
    for a, b in [(x, y), WeakAugmentation(42, rotation_prob=1)(image, label)]:
        assert a.dtype == np.float32 and np.isfinite(a).all() and 0 <= a.min() <= a.max() <= 1
        assert b.dtype == np.int64 and set(np.unique(b)) == {0, 1, 2}
    strong = StrongIntensityAugmentation(42, blur_prob=1, cutout_prob=1)
    for view in (strong(image), strong(torch.from_numpy(image)).numpy()):
        assert view.shape == image.shape and view.dtype == np.float32
        assert np.isfinite(view).all() and 0 <= view.min() <= view.max() <= 1
