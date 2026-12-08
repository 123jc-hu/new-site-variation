"""T46 第六节：CT 不用测试标签，CA 用到测试标签。划分、协变量列与分解恒等式在运行中用 assert 守住。"""
import numpy as np
import pandas as pd

import random_split_combat as T
import representation_factorial as F


def test_ct_ignores_test_labels_and_ca_uses_them():
    rng = np.random.default_rng(0)
    s = np.repeat(["A", "B", "C"], 30)
    y = np.tile(np.r_[np.ones(10), np.zeros(20)], 3).astype(int)
    corr = np.stack([F.shrink_corr(rng.normal(size=(40, 5)) + (.3 * "ABC".index(site) + .5 * label) * rng.normal(size=(40, 1)))
                     for site, label in zip(s, y)])
    prep = dict(corr=corr, log_corr=np.stack([F.spectral(c, np.log) for c in corr]))
    table = pd.DataFrame(dict(site=s, label=y))
    train, test = T.splits(table, 0)[0]
    z = T.fit_fold(prep, y, s, 0, 0, train, test)[3]
    flipped = y.copy()
    flipped[test] = 1 - flipped[test]
    z_flip = T.fit_fold(prep, flipped, s, 0, 0, train, test)[3]
    for arm in ("N", "CT", "CA0"):
        np.testing.assert_array_equal(z[arm], z_flip[arm])
    assert not np.allclose(z["CA"], z_flip["CA"])


def test_map_test_reproduces_combat_without_covariates():
    # 无协变量时 mod.mean 为 0，把训练数据自身映射一遍应得到 neuroCombat 的输出。
    rng = np.random.default_rng(2)
    s = np.repeat(["A", "B", "C"], 20)
    x = rng.normal(size=(60, 8)) * (1 + (s == "B")[:, None]) + 2 * (s == "C")[:, None]
    fitted, estimates = T.combat(x, s, None)
    np.testing.assert_allclose(T.map_test(x, s, estimates), fitted, atol=1e-10, rtol=0)
