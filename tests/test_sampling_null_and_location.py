import numpy as np
import pandas as pd
import pytest

import sampling_null_and_location as t31


def test_draws_preserve_each_target_sites_observed_class_counts():
    rng = np.random.default_rng(0)
    counts = [(3, 5), (11, 2), (4, 20)]
    for n1, n0 in counts:
        cases, controls = t31.resample_counts(rng, n1, n0, 13, 17)
        assert cases.shape == (2000, 13) and controls.shape == (2000, 17)
        np.testing.assert_array_equal(cases.sum(axis=1), n1)
        np.testing.assert_array_equal(controls.sum(axis=1), n0)


def test_calibration_controls_are_excluded_from_target_evaluation():
    labels = np.array([1] * 7 + [0] * 20 + [1] * 3 + [0] * 5)
    pairs = list(t31.control_splits(labels))
    assert len(pairs) == 50
    for calibration, evaluate in pairs:
        assert len(calibration) == len(np.unique(calibration)) == 15
        assert np.all(labels[calibration] == 0) and not evaluate[calibration].any()
        np.testing.assert_array_equal(np.where(~evaluate)[0], np.sort(calibration))
        assert (labels[evaluate] == 1).sum() == 10 and (labels[evaluate] == 0).sum() == 10


@pytest.mark.parametrize("metric", ["ba_default", "ba_oos"])
def test_baseline_gate_rejects_a_changed_cohort_mean(metric):
    reference = pd.DataFrame(dict(cohort=["ABIDE-I", "ABIDE-I", "SZ"], site=["A", "B", "X"],
                                  ba_default=[.4, .6, .51], ba_oos=[.7, .8, .76]))
    t31.verify_b(reference.iloc[::-1], reference)
    wrong = reference.copy()
    wrong.loc[0, metric] += .01
    with pytest.raises(AssertionError):
        t31.verify_b(wrong, reference)
