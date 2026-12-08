"""T45 第六节：留出站点标签不进入任何一步；显式 RBF 核与 SVC(kernel="rbf") 等价。S 的性质、TS 扫描仪在运行中用 assert 守住。"""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import harmonization_svm as T
import representation_factorial as F


def synthetic(sites=4, per_site=20, rois=5):
    rng = np.random.default_rng(0)
    s = np.repeat([f"S{i}" for i in range(sites)], per_site)
    y = np.tile(np.r_[np.ones(per_site // 2), np.zeros(per_site // 2)], sites).astype(int)
    corr = np.stack([F.shrink_corr(rng.normal(size=(40, rois)) + (.3 * k + .4 * y[i]) * rng.normal(size=(40, 1)))
                     for i, k in enumerate(np.repeat(np.arange(sites), per_site))])
    prep = dict(corr=corr, log_corr=np.stack([F.spectral(c, np.log) for c in corr]))
    r4 = F.fold_features("R4", prep, s, np.arange(len(s)), np.array([], dtype=int))
    return pd.DataFrame(dict(subject_id=np.arange(len(s)), site=s, label=y)), prep, r4


def test_held_out_labels_do_not_enter():
    table, prep, r4 = synthetic()
    _, test, z, chosen, _, _ = T.fit_fold("ABIDE-I", table, prep, r4, None, "S0", False)
    flipped = table.assign(label=np.where(table.site.eq("S0"), 1 - table.label, table.label))
    _, test_flip, z_flip, chosen_flip, _, _ = T.fit_fold("ABIDE-I", flipped, prep, r4, None, "S0", False)
    assert np.array_equal(test, test_flip) and chosen == chosen_flip
    for arm in z:
        np.testing.assert_array_equal(z[arm], z_flip[arm])


def test_precomputed_kernel_matches_rbf_svc():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(60, 30)) * rng.uniform(.5, 3, 30), rng.normal(size=(25, 30))
    y = (a[:, 0] + rng.normal(size=60) > 0).astype(int)
    d_train, d_test = T.distances(a, b)
    for C, g in ((.1, .1), (1, 1), (100, 10)):
        reference = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma=g / 30)).fit(a, y).decision_function(b)
        np.testing.assert_allclose(T.svm_scores(d_train, d_test, y, C, g / 30), reference, atol=1e-6, rtol=0)
