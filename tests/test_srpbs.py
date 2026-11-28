import nibabel as nib
import numpy as np
import pytest

import srpbs_preprocess as prep


def test_volume_numbers_are_numeric_and_contiguous(tmp_path):
    for n in (*range(10, 13), *range(1, 10)):
        (tmp_path / f"vol_{n:03}").touch()
    assert [int(path.name[4:]) for path in prep.volume_paths(tmp_path)] == list(range(1, 13))
    (tmp_path / "vol_007").unlink()
    with pytest.raises(AssertionError):
        prep.volume_paths(tmp_path)


def test_tr_comes_from_protocol_even_when_header_differs(tmp_path):
    for n in range(1, 7):
        image = nib.Nifti1Image(np.full((4, 5, 6), n, dtype=np.int16), np.eye(4))
        image.header["pixdim"][4] = 1.0
        (tmp_path / f"vol_{n:03}").write_bytes(image.to_bytes())
    data, _, tr, _ = prep.load_bold(tmp_path, protocol=4)
    assert tr == 2.7 and data.shape == (4, 5, 6, 2)
    np.testing.assert_array_equal(data[0, 0, 0], [5, 6])
    assert prep.volume_tr(7) == 2.0
    assert prep.volume_tr(14) == 2.5


@pytest.mark.parametrize(("default_agrees", "qform_agrees", "qform_code", "sform_code", "source"), [
    (False, True, 1, 2, "qform"),
    (True, False, 1, 2, "sform"),
    (False, False, 1, 2, None),
    (False, True, 0, 2, None),
    (True, True, 1, 0, "qform"),
    (True, True, 0, 0, "none"),
])
def test_affine_source_checks_only_retained_frames(
    tmp_path, default_agrees, qform_agrees, qform_code, sform_code, source
):
    scanner = np.diag([3., 3., 3., 1.])
    aligned = scanner.copy()
    aligned[0, 3] = 25
    for n in range(1, 8):
        qform = scanner.copy()
        sform = aligned.copy()
        if n < 5 or (n == 6 and not qform_agrees):
            qform[1, 3] = 40
        if n < 5 or (n == 6 and not default_agrees):
            sform[0, 3] = 60
        image = nib.Nifti1Image(np.full((3, 4, 5), n, dtype=np.int16), aligned)
        image.set_qform(qform, code=qform_code)
        image.set_sform(sform, code=sform_code)
        (tmp_path / f"vol_{n:03}").write_bytes(image.to_bytes())

    if source is None:
        with pytest.raises(AssertionError):
            prep.load_bold(tmp_path, protocol=4)
    else:
        data, affine, _, actual_source = prep.load_bold(tmp_path, protocol=4)
        assert actual_source == source
        expected = {"qform": scanner, "sform": aligned, "none": image.header.get_base_affine()}
        np.testing.assert_allclose(affine, expected[source])
        np.testing.assert_array_equal(data[0, 0, 0], [5, 6, 7])


def test_kept_features_and_diagnosis_use_subject_row_positions(tmp_path):
    import pandas as pd

    from srpbs_features import load_feature_rows
    from srpbs_signal import task_indices

    ids = ["sub-0003", "sub-0002", "sub-0005", "sub-0001", "sub-0004"]
    subjects = pd.DataFrame({
        "participant_id": ids, "site": ["KUT", "KUT", "UTO", "KTT", "UTO"],
        "diag": [0, 2, 4, 0, 2], "exclude_reason": ["", "head_motion", "", "", ""],
    })
    subjects.to_csv(tmp_path / "subjects.csv", index=False)
    np.save(tmp_path / "features_nogsr.npy", np.array([[3.], [np.nan], [5.], [1.], [4.]]))
    rows, features = load_feature_rows(tmp_path, tmp_path, "nogsr")
    mdd, y_mdd = task_indices(rows, "MDD")
    sz, y_sz = task_indices(rows, "SZ")
    assert rows.participant_id.to_list() == ids
    np.testing.assert_array_equal(features[mdd, 0], [3., 4.])
    np.testing.assert_array_equal(features[sz, 0], [3., 5., 1.])
    np.testing.assert_array_equal(y_mdd, [0, 1])
    np.testing.assert_array_equal(y_sz, [0, 1, 0])


def test_loso_train_and_inner_folds_exclude_held_site():
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold

    from srpbs_signal import evaluation_folds, SEED

    subjects = pd.DataFrame({
        "site": np.repeat(["A", "B", "C"], 20),
        "diag": np.tile(np.repeat([0, 2], 10), 3),
    })
    indices = np.arange(len(subjects))
    y = subjects.diag.eq(2).to_numpy(int)
    for train, test in evaluation_folds(subjects, indices, y, "loso"):
        assert set(subjects.iloc[test].site).isdisjoint(subjects.iloc[train].site)
        assert set(train).isdisjoint(test)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        for tr, va in cv.split(train, y[train]):
            assert set(train[tr]).union(train[va]).isdisjoint(test)
