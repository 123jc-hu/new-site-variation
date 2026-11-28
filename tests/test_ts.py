import nibabel as nib
import numpy as np
import pandas as pd

import ts_features
import ts_preprocess
from srpbs_features import fisher_z


def test_inventory_matches_every_bold_and_the_same_session_t1():
    rows = ts_preprocess.runs()
    root = ts_preprocess.RAW
    assert len(rows) == rows.run_id.nunique() == 405
    assert set(rows.bold_path) == set(root.glob("sub-*/ses-*/func/*_bold.nii.gz"))
    for subject, group in rows.groupby("subject_id"):
        sessions = pd.read_csv(root / subject / f"{subject}_sessions.tsv", sep="\t").set_index("session_id")
        for row in group.itertuples(index=False):
            assert row.bold_path.parents[2].name == row.t1_path.parents[2].name == subject
            assert row.bold_path.parents[1].name == row.t1_path.parents[1].name == row.session_id
            metadata = sessions.loc[row.session_id]
            assert (row.site, row.day) == (metadata.site, metadata.day)
            assert row.run_id == f"{subject}_{row.session_id}_run-{row.run:02}"


def test_bold_crops_after_four_volumes_and_uses_constant_tr(tmp_path):
    source = np.broadcast_to(np.arange(250, dtype=np.int16), (2, 3, 4, 250)).copy()
    image = nib.Nifti1Image(source, np.eye(4))
    image.header.set_zooms((1, 1, 1, 7))
    path = tmp_path / "bold.nii.gz"
    nib.save(image, path)
    data, affine, tr, n_volumes = ts_preprocess.load_bold(path)
    assert data.dtype == np.float32 and data.shape == (2, 3, 4, 233)
    np.testing.assert_array_equal(data, source[..., 4:237])
    np.testing.assert_array_equal(affine, image.affine)
    assert tr == 2.5 and n_volumes == 250


def test_features_follow_sequence_table_and_use_t21_mask(tmp_path):
    mask = ts_features.kept_roi()
    expected_mask = np.load(ts_preprocess.T21_DERIVED / "kept_roi.npy")
    np.testing.assert_array_equal(mask, expected_mask)
    assert mask.shape == (190,) and mask.dtype == bool and mask.sum() == 178
    (tmp_path / "ts_nogsr").mkdir()
    generator = np.random.default_rng(0)
    rows = pd.DataFrame({"run_id": ["z", "a", "m"], "exclude_reason": ["", "coverage", ""]})
    source = {run_id: generator.normal(size=(233, 190)).astype(np.float32) for run_id in rows.run_id}
    for run_id, data in source.items():
        np.save(tmp_path / "ts_nogsr" / f"{run_id}.npy", data)
    features = ts_features.assemble_features(rows, tmp_path, "nogsr", mask)
    assert features.shape == (3, 15753)
    np.testing.assert_array_equal(features[0], fisher_z(source["z"], expected_mask).astype(np.float32))
    assert np.isnan(features[1]).all()
    np.testing.assert_array_equal(features[2], fisher_z(source["m"], expected_mask).astype(np.float32))
