"""T47 第七节：划分、对齐、测试标签不进入拟合、重抽公式与逐次展开一致。"""
import numpy as np
import pandas as pd
import pytest

import harmonization_decomposition as H
import representation_factorial as F
import split_scheme_comparison as T


def toy(seed=0):
    rng = np.random.default_rng(seed)
    s = np.repeat(["A", "B", "C"], [30, 40, 50])
    y = np.r_[np.repeat([1, 0], [10, 20]), np.repeat([1, 0], [25, 15]), np.repeat([1, 0], [20, 30])]
    table = pd.DataFrame(dict(subject_id=[f"p{i}" for i in range(120)], site=s, label=y))
    return table, s, y, rng


def test_folds_predict_each_subject_once_in_site_number_of_folds():
    table, *_ = toy()
    assert len(T.folds(table, 0, "RK")) == 3 and len(T.folds(table, 0, "R10")) == 10
    for scheme in T.SCHEMES:
        counts = np.zeros(120)
        for train, test in T.folds(table, 1, scheme):
            counts[test] += 1
            assert len(train) + len(test) == 120 and not set(train) & set(test)
        assert (counts == 1).all()


def test_aligned_restores_order_and_rejects_wrong_labels():
    table, *_ = toy()
    saved = table.assign(score=np.arange(120.)).sample(frac=1, random_state=0)
    np.testing.assert_array_equal(T.aligned(table, saved), np.arange(120.))
    with pytest.raises(AssertionError):
        T.aligned(table, saved.assign(label=1 - saved.label))


def test_fit_ignores_test_labels():
    table, s, y, rng = toy()
    corr = np.stack([F.shrink_corr(rng.normal(size=(40, 5)) + .5 * label * rng.normal(size=(40, 1))) for label in y])
    logs = np.stack([F.spectral(c, np.log) for c in corr])
    train, test = T.folds(table, 0, "RK")[0]
    flipped = y.copy()
    flipped[test] = 1 - flipped[test]
    np.testing.assert_array_equal(T.fit_fold(corr, logs, y, train, test)[0], T.fit_fold(corr, logs, flipped, train, test)[0])


def test_resampled_parts_match_expanded_resamples():
    _, s, y, rng = toy()
    loso, scores = rng.normal(size=120) + y, [rng.normal(size=120) + y + (s == "B") for _ in range(3)]
    weights = T.draw_weights(s, y)[:5]
    d = np.mean([T.concordance(y, z) for z in scores], axis=0) - T.concordance(y, loso)
    fast = T.resampled_parts(y, s, d, weights)
    pi = H.decomposition(y, loso, s)["pi"]
    for i, w in enumerate(weights):
        rows = np.repeat(np.arange(120), w.astype(int))
        base = T.metrics(y[rows], loso[rows], s[rows])
        new = pd.DataFrame([T.metrics(y[rows], z[rows], s[rows]) for z in scores]).mean()
        assert np.isclose(base["pi"], pi, atol=1e-12, rtol=0)
        expected = dict(pooled=new.pooled_auc - base["pooled_auc"], within_pairs=new.within_pairs_auc - base["within_pairs_auc"],
                        pi_gap=pi * (new.gap - base["gap"]), mean_within=new.mean_within_auc - base["mean_within_auc"])
        for name, value in expected.items():
            assert np.isclose(fast[name][i], value, atol=1e-12, rtol=0)
        assert np.isclose(T.weighted_centered_auc(y, loso, s, w), base["centered_auc"], atol=1e-12, rtol=0)
