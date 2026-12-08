import numpy as np
import pytest
from scipy.stats import norm

from minimum_sites import AUC, detectable_difference, minimum_sites, paired_variance
from power_analysis import mde, paired_delong, simulate_method


@pytest.mark.parametrize("n_case, n_control, rho", [(20, 20, .62), (10, 40, .5), (50, 50, .95)])
def test_paired_variance_matches_simulated_delong(n_case, n_control, rho):
    rng = np.random.default_rng(1)
    values = []
    for _ in range(100):
        cases, controls = (rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], (400, n)) for n in (n_case, n_control))
        values.append(paired_delong(cases + np.sqrt(2) * norm.ppf(AUC), controls)[1])
    values = np.concatenate(values)
    assert abs(values.mean() - paired_variance(n_case, n_control, rho)) < 4 * values.std() / np.sqrt(values.size)


def test_detectable_difference_matches_minimum_sites_and_simulation():
    k = minimum_sites(.02, 50, .6)
    assert detectable_difference([50] * k, [50] * k, .6) <= .02 < detectable_difference([50] * (k - 1), [50] * (k - 1), .6)
    # 人数悬殊的站点：公式按方差倒数加权，应与随机效应检验的模拟一致
    n = np.array([15] * 20 + [80] * 20)
    grid = np.arange(0, .05, .001)
    power = simulate_method(0., np.array([paired_variance(m, m, .6) for m in n]), grid)
    simulated = mde(grid, power[power.test.eq("random_effects_z")].rejection_rate.to_numpy())
    assert abs(detectable_difference(n, n, .6) / simulated - 1) < .1
