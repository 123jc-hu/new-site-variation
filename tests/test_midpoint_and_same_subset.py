import numpy as np
import pandas as pd
import pytest

import midpoint_and_same_subset as t33


@pytest.mark.parametrize("metric", ["sensitivity", "specificity"])
def test_check_replay_rejects_a_changed_site_draw(metric):
    saved = pd.DataFrame({"cohort": ["MDD", "MDD"], "site": ["A", "A"], "draw": [0, 1],
                          "sensitivity": [.4, .6], "specificity": [.7, .8]})
    actual = saved.assign(method="centered")
    assert t33.check_replay(actual.iloc[::-1], saved)[metric] == 0.0
    actual.loc[1, metric] += 1e-10
    with pytest.raises(AssertionError):
        t33.check_replay(actual, saved)


def test_both_thresholds_evaluate_identical_remaining_subjects(monkeypatch):
    y = np.array([1, 0, 1] + [0] * 21)
    z = np.arange(len(y), dtype=float)
    scores = pd.DataFrame({"cohort": "MDD", "site": "A", "label": y, "logit": z,
                           "oos_threshold": .5, "local_controls_threshold": .25})
    evaluated = []

    def record(labels, logits, threshold):
        evaluated.append((labels.copy(), logits.copy(), threshold))
        return .5, .5, .5

    monkeypatch.setattr(t33.t31, "operating", record)
    t33.replay_draws(scores)
    assert len(evaluated) == 2 * t33.t31.CONTROL_DRAWS
    for i, (calibration, keep) in enumerate(t33.t31.control_splits(y)):
        original, centered = evaluated[2 * i:2 * i + 2]
        np.testing.assert_array_equal(original[0], y[keep])
        np.testing.assert_array_equal(centered[0], y[keep])
        np.testing.assert_array_equal(original[1], z[keep])
        np.testing.assert_array_equal(centered[1], z[keep] - z[calibration].mean())
        assert original[2] == .5 and centered[2] == .25
