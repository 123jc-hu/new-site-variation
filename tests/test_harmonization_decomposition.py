"""T43 第六节：无标签、无泄漏、分解恒等式。S 与 B0 相同、F2 平移、B0 与 E3 一致在运行中用 assert 守住。"""
import numpy as np
from sklearn.metrics import roc_auc_score

import harmonization_decomposition as H
import representation_factorial as F


def synthetic(seed=0, sites=4, per_site=12, rois=5):
    rng = np.random.default_rng(seed)
    s = np.repeat([f"S{i}" for i in range(sites)], per_site)
    y = np.tile(np.r_[np.ones(per_site // 3), np.zeros(per_site - per_site // 3)], sites).astype(int)
    corr = np.stack([F.shrink_corr(rng.normal(size=(40, rois)) + .3 * i * rng.normal(size=(40, 1)))
                     for i in range(len(s))])
    prep = dict(corr=corr, log_corr=np.stack([F.spectral(c, np.log) for c in corr]))
    return prep, y, s


def scores(prep, y, s, held):
    r4 = F.fold_features("R4", prep, s, np.arange(len(s)), np.array([], dtype=int))
    _, target, z, _ = H.fit_fold(prep, r4, y, s, held)
    return target, z


def test_unseen_labels_and_other_unseen_site_do_not_enter():
    prep, y, s = synthetic()
    held = ("S0", "S1")
    target, z = scores(prep, y, s, held)
    # 留出站点的标签换掉，所有做法的分数不变。
    flipped = y.copy()
    flipped[np.isin(s, held)] = 1 - flipped[np.isin(s, held)]
    _, z_flip = scores(prep, flipped, s, held)
    # 被当作未见站点的 S1 换成别的影像：S0 的分数不变，说明 S1 不进入校正参数和训练。
    other, _, _ = synthetic(seed=1)
    changed = {key: value.copy() for key, value in prep.items()}
    changed["corr"][s == "S1"] = other["corr"][s == "S1"]
    changed["log_corr"][s == "S1"] = other["log_corr"][s == "S1"]
    _, z_other = scores(changed, y, s, held)
    keep = s[target] == "S0"
    for arm in H.FITTED:
        np.testing.assert_array_equal(z[arm], z_flip[arm])
        np.testing.assert_allclose(z[arm][keep], z_other[arm][keep], atol=1e-10, rtol=0)
        assert not np.allclose(z[arm][~keep], z_other[arm][~keep])


def test_pooled_auc_decomposition_with_ties():
    rng = np.random.default_rng(0)
    s = rng.choice(["A", "B", "C"], 300)
    y = rng.integers(0, 2, 300)
    z = np.round(rng.normal(size=300) + y + (s == "B"), 1)
    row = H.decomposition(y, z, s)
    assert np.isclose(row["pooled_auc"], roc_auc_score(y, z))
    pairs = sum((y[s == a] == 1).sum() * (y[s == a] == 0).sum() for a in "ABC")
    assert np.isclose(row["pi"], 1 - pairs / ((y == 1).sum() * (y == 0).sum()))
