"""Synthetic patient-level audit and leakage checks."""

import nibabel as nib
import numpy as np
import pytest

from src.data import (
    PARTS, audit_dataset, discover_msd_patients, load_splits, make_stratified_splits,
    save_splits, select_label_budget, validate_splits,
)


def write_case(root, i, mask):
    affine = np.diag([0.75, 1.25, 3, 1])
    for folder, array in [("imagesTr", np.zeros_like(mask)), ("labelsTr", mask)]:
        path = root / folder / f"hepaticvessel_{i:03}.nii.gz"
        path.parent.mkdir(exist_ok=True)
        nib.save(nib.Nifti1Image(array, affine), path)


def test_discovery_and_audit(tmp_path):
    mask = np.zeros((4, 5, 6), dtype=np.uint8)
    mask.flat[:6] = [1, 1, 2, 2, 2, 9]
    write_case(tmp_path, 1, mask)
    for folder in ("imagesTr", "labelsTr"):
        (tmp_path / folder / "._hepaticvessel_001.nii.gz").touch()
    assert [p["patient_id"] for p in discover_msd_patients(tmp_path)] == ["hepaticvessel_001"]
    path = tmp_path / "cache/audit.csv"
    df, summary = audit_dataset(tmp_path, path)
    assert path.exists()
    row = df.iloc[0]
    assert tuple(row[["H", "W", "D"]]) == mask.shape
    assert tuple(row[["sx", "sy", "sz"]]) == (0.75, 1.25, 3)
    for c, count in enumerate([114, 2, 3]):
        assert row[f"class{c}_count"] == count
        assert row[f"class{c}_pct"] == pytest.approx(100 * count / mask.size)
    assert summary["unexpected_counts"] == {"hepaticvessel_001": {"9": 1}}


def test_missing_pair_and_shape_mismatch(tmp_path):
    write_case(tmp_path, 1, np.zeros((2, 3, 4), dtype=np.uint8))
    label = next((tmp_path / "labelsTr").iterdir())
    label.unlink()
    with pytest.raises(ValueError, match="unpaired"):
        discover_msd_patients(tmp_path)
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 5)), np.eye(4)), label)
    with pytest.raises(ValueError, match="shape mismatch"):
        audit_dataset(tmp_path)


@pytest.fixture(scope="module")
def audit(tmp_path_factory):
    root = tmp_path_factory.mktemp("task08")
    for i in range(80):
        mask = np.zeros((4, 5, 6), dtype=np.uint8)
        mask.flat[:i + 1] = 1
        if i % 2:
            mask.flat[0] = 2
        write_case(root, i, mask)
    return audit_dataset(root)[0]


def test_stratification_and_roundtrip(audit, tmp_path):
    splits = make_stratified_splits(audit)
    assert splits == make_stratified_splits(audit.iloc[::-1])
    assert splits["test_locked"] is True
    assert [len(splits[name]) for name in PARTS] == [56, 12, 12]
    assert sorted(sum((splits[k] for k in PARTS), [])) == sorted(audit.patient_id)
    for name in PARTS:
        subset = audit.set_index("patient_id").loc[splits[name]]
        assert subset.has_class2.mean() == pytest.approx(.5, abs=.09)
        assert abs((subset.class1_count + subset.class2_count).mean() - 40.5) < 10
    path = tmp_path / "splits.json"
    save_splits(splits, path)
    assert load_splits(path) == splits
    with pytest.raises(ValueError, match="overlapping"):
        validate_splits({**splits, "val": splits["train"]})
    with pytest.raises(ValueError, match="coverage"):
        validate_splits(splits, audit.patient_id.iloc[:-1])


@pytest.mark.parametrize("ratio", [.05, .10, .20])
def test_train_only_budget(audit, ratio):
    splits = make_stratified_splits(audit)
    train = splits["train"]
    labeled, unlabeled = select_label_budget(train, ratio, 2026, audit)
    assert len(labeled) == round(len(train) * ratio)
    assert sorted(labeled + unlabeled) == sorted(train)
    assert not set(labeled + unlabeled).intersection(splits["val"] + splits["test"])
    assert audit.set_index("patient_id").loc[labeled, ["has_class1", "has_class2"]].any().all()


def test_separate_rare_carriers(audit):
    df = audit.copy()
    df["has_class1"] = df.index == 0
    df["has_class2"] = df.index == 1
    ids = df.patient_id.tolist()
    assert select_label_budget(ids, .05, 1, df)[0][:2] == ids[:2]
    with pytest.raises(ValueError, match="too small"):
        select_label_budget(ids, .01, 1, df)
