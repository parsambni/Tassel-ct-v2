"""Analytical geometry, empty cases, component bins and sliding windows."""

import numpy as np
import pytest
import torch

from src.engine import sliding_window_predict_volume
from src.metrics import (component_size_stratification, compute_binary_overlap_metrics,
                         compute_cldice, compute_patient_metrics, compute_surface_distances)
from src.models import ResUNet25D


@pytest.mark.parametrize("axis,shift,mm", [(2, 1, 2.5), (0, 2, 1.6)])
def test_physical_distances(axis, shift, mm):
    # Parallel one-voxel lines perpendicular to the translation.
    target = np.zeros((12, 12, 12), bool)
    target[4, 2:10, 4] = True
    result = compute_surface_distances(np.roll(target, shift, axis), target, (.8, .8, 2.5))
    assert result["hd95_mm"] == pytest.approx(mm)
    assert result["assd_mm"] == pytest.approx(mm)
    assert not result["empty_pred_failure"]


def test_topology():
    target = np.zeros((13, 13, 40), bool)
    target[5:8, 5:8, 2:38] = True
    broken = target.copy()
    broken[:, :, 14:26] = False
    assert compute_cldice(target, target) == pytest.approx(1)
    assert 0 < compute_cldice(broken, target) < .9
    assert compute_cldice(target[6], target[6]) == pytest.approx(1)


def test_empty_cases():
    empty = np.zeros((8, 8, 8), bool)
    target = empty.copy()
    target[2:5, 2:5, 2:5] = True
    assert all(np.isnan(v) for v in compute_binary_overlap_metrics(empty, empty).values())
    assert all(v == 0 for v in compute_binary_overlap_metrics(empty, target).values())
    assert compute_cldice(empty, target) == 0
    assert np.isnan(compute_cldice(target, empty))
    for a, b in ((empty, target), (target, empty)):
        result = compute_surface_distances(a, b)
        assert result["empty_pred_failure"]
        assert np.isnan(result["hd95_mm"]) and np.isnan(result["assd_mm"])
    assert not compute_surface_distances(empty, empty)["empty_pred_failure"]


def test_components_and_macro():
    target = np.zeros((30, 20, 20), np.uint8)
    target[0, :10, :10] = 1
    target[3:13, :10, :10] = 1
    target[15:26, :10, :10] = 1
    target[28, 0, 0] = 2
    pred = target.copy()
    pred[0, :5] = 0
    pred[3:13] = 0
    bins = component_size_stratification(pred, target)["c1"]
    assert [b["count"] for b in bins.values()] == [1, 1, 1]
    assert bins["small"]["mean_component_recall"] == .5
    assert bins["small"]["detection_rate"] == 1
    assert bins["medium"]["detection_rate"] == 0
    assert bins["large"]["mean_component_recall"] == 1
    row = compute_patient_metrics(pred, target)
    assert row["c2_dice"] == 1
    assert row["mean_fg_dice"] == pytest.approx((row["c1_dice"] + 1) / 2)
    assert row["fg_dice"] != row["mean_fg_dice"]


@pytest.fixture(scope="module")
def cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("shape", [(280, 300, 7), (180, 200, 4)])
def test_sliding_window(cpu, shape):
    image = np.random.default_rng(12).random(shape, dtype=np.float32)
    model = ResUNet25D(base_channels=8, channel_mults=[1, 2, 4, 8])
    pred, prob = sliding_window_predict_volume(model, image)
    assert model.training
    assert pred.shape == shape and prob.shape == (3, *shape)
    assert np.isfinite(prob).all()
    np.testing.assert_allclose(prob.sum(0), 1., atol=1e-6)
    np.testing.assert_array_equal(pred, prob.argmax(0))


def test_tta_alignment_and_context(cpu):
    class Probe(torch.nn.Module):
        def forward(self, x):
            return x[:, [0, 2, 4]]

    image = np.random.default_rng(22).random((17, 35, 4), dtype=np.float32)
    pred, prob = sliding_window_predict_volume(
        Probe(), image, patch_size=(24, 16), tta_flips=True, batch_size=2)
    for z in range(4):
        slices = image[..., [max(0, z-2), z, min(3, z+2)]]
        expected = torch.from_numpy(slices).softmax(-1).numpy().transpose(2, 0, 1)
        np.testing.assert_allclose(prob[..., z], expected, atol=1e-6)
    labels, omitted = sliding_window_predict_volume(Probe(), image, return_probs=False)
    assert omitted is None
    np.testing.assert_array_equal(pred, labels)
