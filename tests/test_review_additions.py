import numpy as np
import pandas as pd

import review_additions as t27


def test_kappa_corrected_components_recover_known_values():
    rng = np.random.default_rng(0)
    delta = np.array([1.0, -.75, .6, -.3])
    offsets = np.array([[.75, 0, 0, 0], [-.75, 0, 0, 0],
                        [0, .75, 0, 0], [0, -.75, 0, 0]])
    observed = []
    for _ in range(200):
        groups = [(rng.normal(size=(50, 4)) + delta + offset, rng.normal(size=(50, 4)))
                  for offset in offsets]
        result = t27.kappa_summary(groups)
        observed.append([result["sigma_eta2"], result["D"]])
    truth = [(offsets ** 2).sum() / (len(offsets) - 1), delta @ delta]
    np.testing.assert_allclose(np.mean(observed, axis=0), truth, rtol=.10)


def test_logit_intervals_are_bounded_ordered_and_nested():
    pairs = pd.DataFrame({"auc": [.52, .62, .70, .80], "n1": [30, 40, 25, 50], "n0": [36, 35, 68, 48]})
    target = pd.Series({"cohort": "example", "site": "s0", "actual": .73, "n1": 30, "n0": 50})
    result = t27.logit_row(target, pairs)
    for distribution in ("normal", "t"):
        lo95, lo80 = (result[f"{distribution}{lvl}_lower"] for lvl in (95, 80))
        hi80, hi95 = (result[f"{distribution}{lvl}_upper"] for lvl in (80, 95))
        assert 0 < lo95 < lo80 < result["mu_auc"] < hi80 < hi95 < 1
    assert result["t95_width"] > result["normal95_width"]
