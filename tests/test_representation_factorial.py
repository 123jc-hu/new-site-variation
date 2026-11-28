import numpy as np
import pandas as pd
import pytest

import representation_factorial as rf
from representation_factorial_report import bootstrap_plan


def test_features_follow_srpbs_ids_and_diagnostic_labels(tmp_path, monkeypatch):
    panel = tmp_path / "subjects.csv"
    rows = pd.DataFrame({
        "participant_id": ["second", "first", "removed"],
        "site": ["UTO", "UTO", "UTO"],
        "diag": [2, 0, 2],
        "exclude_reason": ["", "", "head_motion"],
    })
    rows.to_csv(panel, index=False)
    np.save(tmp_path / "kept_roi.npy", np.array([True, False, True]))
    ts = tmp_path / "ts_nogsr"
    ts.mkdir()
    t = np.arange(20.)
    np.save(ts / "first.npy", np.column_stack([t, t, t]))
    np.save(ts / "second.npy", np.column_stack([t, t, -t]))
    monkeypatch.setattr(rf, "SRPBS_SUBJECTS", panel)
    monkeypatch.setattr(rf, "SRPBS_DERIVED", tmp_path)
    table, features, _ = rf.prepare_cohort("MDD", "nogsr")
    assert table.subject_id.to_list() == ["second", "first"]
    np.testing.assert_array_equal(table.label, [1, 0])
    np.testing.assert_allclose(features["R1"][:, 0], np.arctanh([-.999999, .999999]))


def test_features_follow_abide_file_ids_and_diagnostic_labels(tmp_path, monkeypatch):
    panel = tmp_path / "subjects.csv"
    rows = pd.DataFrame({"FILE_ID": ["second", "first"], "site": ["A", "B"],
                         "DX_GROUP": [2, 1], "label": [0, 1], "n_zero_roi": [0, 1]})
    rows.to_csv(panel, index=False)
    t = np.arange(20.)
    np.savetxt(tmp_path / "first_rois_cc200.1D", np.column_stack([t, t, np.zeros_like(t)]),
               header="a b c")
    np.savetxt(tmp_path / "second_rois_cc200.1D", np.column_stack([t, -t, t]), header="a b c")
    monkeypatch.setattr(rf, "ABIDE_SUBJECTS", panel)
    monkeypatch.setattr(rf, "ABIDE_TIMESERIES", tmp_path)
    table, features, zero = rf.prepare_cohort("ABIDE-I", "pcp")
    assert table.subject_id.to_list() == ["second", "first"]
    np.testing.assert_array_equal(table.label, [0, 1])
    np.testing.assert_allclose(features["R1"][:, 0], np.arctanh([-.999999, .999999]))
    assert zero == 1 and features["R2"][1, 1] == features["R2"][1, 2] == 0


@pytest.fixture
def fold_data():
    sites = np.repeat(["A", "B", "held"], 10)
    values = np.linspace(-.3, 1.7, len(sites))
    rows = pd.DataFrame({"site": sites, "label": np.tile([0] * 5 + [1] * 5, 3)})
    arrays = {"corr": np.exp(values)[:, None, None], "log_corr": values[:, None, None]}
    return rows, arrays, values


@pytest.mark.parametrize("representation", ["R3", "R4"])
def test_outer_reference_uses_only_permitted_subjects(fold_data, representation):
    rows, arrays, values = fold_data
    train, test, _ = rf.site_folds(rows, "held")
    assert set(train).isdisjoint(test)
    sites = rows.site.to_numpy()
    actual = rf.fold_features(representation, arrays, sites, train, test)[:, 0]
    joined = np.r_[train, test]
    expected = (
        values[joined] - values[train].mean()
        if representation == "R3" else
        np.concatenate([values[sites == site] - values[sites == site].mean() for site in ("A", "B", "held")])
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    # Changes made at the held site cannot affect the transformed training rows.
    changed = {name: matrix.copy() for name, matrix in arrays.items()}
    changed["corr"][test] *= np.exp(3)
    changed["log_corr"][test] += 3
    result = rf.fold_features(representation, changed, sites, train, test)[:, 0]
    np.testing.assert_allclose(result[:len(train)], actual[:len(train)], atol=1e-12)
    if representation == "R4":
        np.testing.assert_allclose(result, actual, atol=1e-12)
    else:
        np.testing.assert_allclose(result[len(train):], actual[len(train):] + 3, atol=1e-12)


@pytest.mark.parametrize("representation", ["R3", "R4"])
def test_inner_references_are_refitted_without_validation_or_held(fold_data, representation):
    rows, arrays, values = fold_data
    outer, held, folds = rf.site_folds(rows, "held")
    sites = rows.site.to_numpy()
    for train, valid in folds:
        assert set(train).union(valid) == set(outer)
        assert set(train).isdisjoint(valid)
        assert set(train).union(valid).isdisjoint(held)
        joined = np.r_[train, valid]
        actual = rf.fold_features(representation, arrays, sites, train, valid)[:, 0]
        reference = np.full(len(joined), values[train].mean())
        if representation == "R4":
            reference = np.array([values[train[sites[train] == site]].mean() for site in sites[joined]])
        np.testing.assert_allclose(actual, values[joined] - reference, atol=1e-12)


def test_bootstraps_preserve_each_site_diagnosis_count():
    sites = np.array(["A", "B", "A", "A", "B", "B", "B", "B"])
    label = np.array([1, 0, 0, 0, 1, 1, 0, 1])
    plan = bootstrap_plan(sites, label)
    for site, (cases, controls, case_counts, control_counts) in plan.items():
        np.testing.assert_array_equal(cases, np.flatnonzero((sites == site) & (label == 1)))
        np.testing.assert_array_equal(controls, np.flatnonzero((sites == site) & (label == 0)))
        np.testing.assert_array_equal(case_counts.sum(axis=1), np.full(1000, len(cases)))
        np.testing.assert_array_equal(control_counts.sum(axis=1), np.full(1000, len(controls)))
