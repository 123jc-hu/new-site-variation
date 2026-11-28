"""T27 的 κ 与 E3 logit 尺度描述性补充。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, t
from threadpoolctl import threadpool_limits

import power_analysis as t26
from heterogeneity_signflip import block_slices, q_stats, site_blocks

KAPPA_OUT = Path("outputs/T27")
E3_OUT = Path("outputs/E3")
N_BOOT, SEED = 1000, 0


def kappa_summary(groups):
    q, eq, _, w, avg = q_stats(groups)
    tv = np.array([a.var(axis=0, ddof=1).sum() / len(a) + b.var(axis=0, ddof=1).sum() / len(b)
                   for a, b in groups])
    W = w.sum()
    sigma = (q - eq) / np.sum(w * (1 - w / W))
    bar_norm = avg @ avg
    var_bar = (w / W) ** 2 @ tv
    D = bar_norm - var_bar
    return dict(Q=q, expected_Q=eq, sigma_eta2=sigma, bar_delta_sq=bar_norm, var_bar_delta_trace=var_bar,
                D=D, kappa=sigma / D)


def quadratic_rows(coef, gram):
    return np.einsum("ij,ij->i", coef @ gram, coef)


def bootstrap_kappa(groups):
    counts = np.array([(len(a), len(b)) for a, b in groups])
    weights = t26.weights_for(counts)
    W = weights.sum()
    by_class, by_site = block_slices(counts)
    rng = np.random.default_rng(SEED)
    coef = np.empty((N_BOOT, counts.sum()))
    for row in coef:
        for group in by_class:
            n = group.stop - group.start
            row[group] = np.bincount(rng.integers(0, n, n), minlength=n) / n
    rows = np.concatenate([g for pair in groups for g in pair]).astype(np.float64)
    gram = rows @ rows.T
    traces = np.empty((N_BOOT, len(by_class)))
    for i, group in enumerate(by_class):
        local = coef[:, group]
        expected_energy = local @ gram.diagonal()[group]
        mean_energy = quadratic_rows(local, gram[group, group])
        # Sample covariance trace divided by the class count.
        traces[:, i] = (expected_energy - mean_energy) / (group.stop - group.start - 1)
    tv = traces[:, ::2] + traces[:, 1::2]
    mean_weights = np.empty_like(coef)
    total = np.zeros(N_BOOT)
    for (n1, _), site, weight in zip(counts, by_site, weights):
        difference = coef[:, site].copy()
        difference[:, n1:] *= -1
        total += weight * quadratic_rows(difference, gram[site, site])
        mean_weights[:, site] = (weight / W) * difference
    mean_sq = quadratic_rows(mean_weights, gram)
    q = total - W * mean_sq
    eq = tv @ (weights * (1 - weights / W))
    sigma = (q - eq) / np.sum(weights * (1 - weights / W))
    D = mean_sq - tv @ ((weights / W) ** 2)
    return sigma / D


def run_kappa():
    started = perf_counter()
    rows = []
    with threadpool_limits(limits=4):
        for cohort, variant in t26.PANELS:
            table, x = t26.cohort_features(cohort, variant)
            groups = site_blocks(x, t26.site_groups(table.label.to_numpy(), table.site.to_numpy()))
            estimate = kappa_summary(groups)
            lower, upper = np.percentile(bootstrap_kappa(groups), [2.5, 97.5])
            rows.append(dict(cohort=cohort, **estimate, kappa_p025=lower, kappa_p975=upper))
    result = pd.DataFrame(rows)
    KAPPA_OUT.mkdir(exist_ok=True, parents=True)
    result.to_csv(KAPPA_OUT / "summary_kappa.csv", index=False)
    print(result.to_string(index=False), flush=True)
    print(f"κ 用时 {perf_counter() - started:.2f} 秒", flush=True)


def hm_var(a, n1, n0):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)


def logit_row(target, pairs):
    a = pairs.auc.to_numpy()
    assert ((0 < a) & (a < 1)).all(), pairs.loc[~pairs.auc.between(0, 1, inclusive="neither")]
    v = hm_var(a, pairs.n1.to_numpy(), pairs.n0.to_numpy()) / (a * (1 - a)) ** 2
    mu, se, tau2 = t26.dersimonian_laird(logit(a), v)
    mu_auc = expit(mu)
    target_var = hm_var(mu_auc, target.n1, target.n0) / (mu_auc * (1 - mu_auc)) ** 2
    total_sd = np.sqrt(tau2 + se ** 2 + target_var)
    df = len(a) - 2
    result = dict(cohort=target.cohort, site=target.site, n1=target.n1, n0=target.n0, actual=target.actual,
                  k=len(a), df=df, mu_logit=mu, mu_auc=mu_auc, tau2_logit=tau2, mu_var_logit=se ** 2,
                  target_var_logit=target_var)
    for name, distribution in (("normal", norm), ("t", t(df))):
        last = (mu_auc, mu_auc)
        for level in (80, 95):
            width = distribution.ppf(.5 + level / 200) * total_sd
            lower, upper = expit([mu - width, mu + width])
            assert 0 < lower <= last[0] <= last[1] <= upper < 1
            result.update({f"{name}{level}_lower": lower, f"{name}{level}_upper": upper,
                           f"{name}{level}_cover": lower <= target.actual <= upper,
                           f"{name}{level}_width": upper - lower})
            last = lower, upper
    return result


def run_logit():
    started = perf_counter()
    targets = pd.read_csv(E3_OUT / "e3_prediction_interval.csv", float_precision="round_trip")
    panels = pd.read_csv(E3_OUT / "pairs.csv", float_precision="round_trip")
    assert len(targets) == 27 and len(panels) == 314
    assert not panels.duplicated(["cohort", "target_site", "other_site"]).any()
    rows = []
    for target in targets.itertuples(index=False):
        panel = panels[(panels.cohort == target.cohort) & (panels.target_site == target.site)]
        others = targets[(targets.cohort == target.cohort) & (targets.site != target.site)]
        expected = others.set_index("site")[["n1", "n0"]].sort_index()
        pd.testing.assert_frame_equal(panel.set_index("other_site")[["n1", "n0"]].sort_index(),
                                      expected, check_names=False)
        rows.append(logit_row(target, panel))
    result = pd.DataFrame(rows)
    result.to_csv(E3_OUT / "summary_prediction_interval_logit.csv", index=False)
    for cohort, block in [("total", result), *result.groupby("cohort", sort=False)]:
        for name in ("normal", "t"):
            cells = [f"{block[f'{name}{level}_cover'].sum()}/{len(block)}，"
                     f"{block[f'{name}{level}_width'].mean():.4f}" for level in (80, 95)]
            print(cohort, name, *cells, flush=True)
    print(f"logit 尺度用时 {perf_counter() - started:.2f} 秒", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("kappa", "logit"))
    if parser.parse_args().mode == "kappa":
        run_kappa()
    else:
        run_logit()
