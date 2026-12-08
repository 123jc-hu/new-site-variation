"""T44 第六节：六方法 DeLong 协方差与 T26 的配对方差一致；居中不改变站内 AUC 由运行时 assert 守住。"""
import numpy as np

import power_analysis as power
from offsets_ranking_location import delong_cov, kendall


def test_delong_covariance_matches_paired_delong():
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(20), np.zeros(31)].astype(int)
    scores = rng.normal(size=(51, 6)) + labels[:, None] * .5
    scores[:, 3] = np.round(scores[:, 3], 1)  # 带并列
    auc, cov = delong_cov(scores, labels)
    for a, b in ((0, 1), (2, 3), (4, 5)):
        d, v = power.paired_delong(scores[labels == 1][:, [a, b]], scores[labels == 0][:, [a, b]])
        assert np.isclose(d, auc[a] - auc[b], atol=1e-12)
        assert np.isclose(v, cov[a, a] + cov[b, b] - 2 * cov[a, b], atol=1e-12)


def test_kendall_tau_reversal():
    a = np.arange(6.)[None]
    assert kendall(a, a)[0] == 1 and kendall(a, -a)[0] == -1
