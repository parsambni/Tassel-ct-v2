"""Synthetic native-grid and cache invariants."""

import json
import zipfile

import nibabel as nib
import numpy as np

from src import data


def volumes():
    image = np.full((32, 36, 8), -1000, dtype=np.int16)
    image[9:23, 10:26, 2:6] = 100
    label = np.zeros_like(image, dtype=np.uint8)
    label[10:13, 14:17, 3:5] = 1
    label[2:4, 3:6, 1:3] = 2
    return image, label


def test_resample():
    image, label = volumes()
    image, label = data.resample_volume(image, label, (.8, .8, 5), (.8, .8, 2.5))
    assert image.shape == label.shape == (32, 36, 16)
    assert label.dtype == np.uint8
    assert set(np.unique(label)) == {0, 1, 2}
    assert -1000 < image[10, 12, 4] < 100


def test_window():
    out = data.window_and_normalize_ct(np.array([-500, -100, 100, 300, 400]))
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, [0, 0, .5, 1, 1])


def test_crop():
    image, label = volumes()
    box = data.compute_body_roi_bbox(image, label, margin=2)
    assert box == (slice(0, 25), slice(1, 28), slice(0, 8))
    for c in (1, 2):
        assert (label[box] == c).sum() == (label == c).sum()


def test_cache_roundtrip(tmp_path):
    paths = []
    for folder, array in zip(("imagesTr", "labelsTr"), volumes()):
        path = tmp_path / folder / "hepaticvessel_001.nii.gz"
        path.parent.mkdir()
        nib.save(nib.Nifti1Image(array, np.diag([.8, .8, 5, 1])), path)
        paths.append(path)
    expected, meta = data.preprocess_patient(*paths, margin=2)
    cache = tmp_path / "cache"
    config = {"preprocess": {"roi_margin_voxels": 2}}
    result = data.preprocess_dataset(tmp_path, cache, config)
    assert result == json.loads((cache / "manifest.json").read_text())
    assert meta["new_shape"] == [25, 27, 16]
    assert not meta["lost_classes"]
    path = cache / "hepaticvessel_001.npz"
    with zipfile.ZipFile(path) as archive:
        assert all(a.compress_type == zipfile.ZIP_STORED for a in archive.infolist())
    with np.load(path) as arrays:
        for key, value in expected.items():
            np.testing.assert_array_equal(arrays[key], value)
        image, label = arrays["image"], arrays["label"]
        assert image.dtype == np.float16 and np.isfinite(image).all()
        assert 0 <= image.min() <= image.max() <= 1
        assert label.dtype == np.uint8 and set(np.unique(label)) == {0, 1, 2}
        np.testing.assert_array_equal(arrays["fg_z_indices"], np.flatnonzero(label.any((0, 1))))
        for c in (1, 2):
            coords = arrays[f"class{c}_coords"]
            assert coords.dtype == np.uint16
            assert coords.shape == (meta[f"class{c}_voxels"], 3)
            assert (label[tuple(coords.T)] == c).all()
