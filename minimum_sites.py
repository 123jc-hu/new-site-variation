"""最小站点数公式：单站配对 DeLong 方差的显式表达，以及论文表 4 和补充材料 S7 的站点数。"""
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

OUT = Path("outputs/minimum_sites")
AUC = .70
PER_GROUP = (20, 50, 100)
GRID = np.arange(0, .1205, .001)  # T26 的 8 点网格插值使最小可检出差偏大至多 0.003，论文改用这一网格
HIGH_CORRELATION = .95  # 同一表示上两种损失的分数相关，实测 0.89 到 0.99


def paired_variance(n_case, n_control, correlation, auc=AUC):
    """等方差双正态、两种方法 AUC 相同时，配对 DeLong 方差估计的期望。"""
    c = norm.ppf(auc)

    def both(rho):
        return multivariate_normal.cdf([c, c], cov=[[1, rho], [rho, 1]], abseps=1e-10, releps=1e-10)

    shared = 2 * (both(.5) - both(correlation / 2))  # 两对共用一名病例或一名对照
    same = 2 * (auc - both(correlation))             # 同一对
    return shared * (1 / n_case + 1 / n_control) + 2 * (same - 2 * shared) / (n_case * n_control)


def minimum_sites(delta, per_group, correlation, tau2=0., auc=AUC, alpha=.05, power=.8):
    z = norm.isf(alpha) + norm.ppf(power)
    return ceil(z ** 2 * (paired_variance(per_group, per_group, correlation, auc) + tau2) / delta ** 2)


def detectable_difference(n_case, n_control, correlation, tau2=0., auc=AUC, alpha=.05, power=.8):
    """给定各站两组人数；随机效应检验按方差倒数加权，所以各站的 v+tau2 取调和平均。"""
    weights = [1 / (paired_variance(a, t, correlation, auc) + tau2) for a, t in zip(n_case, n_control)]
    return (norm.isf(alpha) + norm.ppf(power)) / sum(weights) ** .5


def main():
    from power_analysis import mde, simulate_method  # 放在这里，规划函数单独使用时不必装 torch

    def simulated_power(tau2, v):
        power = simulate_method(tau2, v.to_numpy(), GRID).drop(columns="rejection_rate_t22_original")
        return power.assign(delta80=power.groupby("test").rejection_rate.transform(lambda p: mde(GRID, p.to_numpy())))

    def delta80(tau2, v):
        return simulated_power(tau2, v).query("test == 'random_effects_z'").delta80.iloc[0]

    OUT.mkdir(exist_ok=True)
    t28 = pd.read_csv("outputs/T28/summary_power_sensitivity.csv")
    t42 = pd.read_csv("outputs/T42/summary_design.csv")
    within = t28.groupby("cohort", sort=False).in_class_correlation.first().to_dict()
    within["ABIDE-II"] = t42.correlation.iloc[0]
    pooled = t28.groupby("cohort", sort=False).old_correlation.first().to_dict()

    design = [dict(cohort=cohort, correlation=r, per_group=m, v=paired_variance(m, m, r),
                   K_002=minimum_sites(.02, m, r), K_001=minimum_sites(.01, m, r))
              for cohort, r in {**within, "same representation": HIGH_CORRELATION,
                                "same representation, lowest observed": .89}.items() for m in PER_GROUP]  # ABIDE-II，T42 summary_tau_diff
    pd.DataFrame(design).to_csv(OUT / "summary_design.csv", index=False)

    tau = [(row.cohort, row.tau_source, row.tau2_d) for row in t28.itertuples()]
    # 总人数不变时怎样分配到站点：差异稳定与随站点变化两种情形
    allocation = pd.DataFrame([dict(tau2_d=t, per_group=m, cohort=cohort, K_002=minimum_sites(.02, m, r, t))
                               for t in (0., .0005) for m in PER_GROUP for cohort, r in within.items()])
    allocation.assign(participants=2 * allocation.per_group * allocation.K_002).to_csv(OUT / "summary_allocation.csv", index=False)

    differences = pd.concat([pd.read_csv("outputs/T26/summary_tau_diff.csv"),
                             pd.read_csv("outputs/T42/summary_tau_diff.csv").assign(cohort="ABIDE-II")])
    sites = differences[differences.method.eq("R3+M0") & differences.baseline.eq("R1+M0")]
    abide2 = differences[differences.cohort.eq("ABIDE-II")].iloc[0]
    tau += [("ABIDE-II", "zero", 0.), ("ABIDE-II", "0.0005", .0005),
            ("ABIDE-II", "cohort_median", abide2.tau2_plan), ("ABIDE-II", "cohort_max", abide2.tau2_max)]
    pd.DataFrame([dict(cohort=cohort, tau_source=source, tau2_d=t, delta80=delta80(t, sites[sites.cohort.eq(cohort)].v),
                       K_002_pooled=minimum_sites(.02, 50, pooled[cohort], t) if cohort in pooled else None,
                       K_002=minimum_sites(.02, 50, within[cohort], t), K_001=minimum_sites(.01, 50, within[cohort], t))
                  for cohort, source, t in tau]).to_csv(OUT / "summary_between_site_variance.csv", index=False)

    pd.DataFrame([dict(auc=auc, per_group=50, correlation=.6, v=paired_variance(50, 50, .6, auc),
                       K_002=minimum_sites(.02, 50, .6, auc=auc))
                  for auc in (.6, .65, .7, .75, .8)]).to_csv(OUT / "summary_auc.csv", index=False)

    ratio = [paired_variance(row.n_case, row.n_control, within[row.cohort]) / row.v for row in sites.itertuples()]
    sites.assign(ratio=ratio).groupby("cohort", sort=False).ratio.median().to_csv(OUT / "summary_variance_ratio.csv")

    # 各队列的功效曲线与最小可检出差，供图 5 和 graphical abstract
    pd.concat([simulated_power(g.tau2_plan.iloc[0], g.v).assign(cohort=cohort, tau2_d=g.tau2_plan.iloc[0])
               for cohort, g in sites.groupby("cohort", sort=False)]).to_csv(OUT / "summary_power.csv", index=False)

    # 公式用于真实站点规模，以及每个比较用自己的 v_s 模拟的最小可检出差（事后分析）
    pd.DataFrame([dict(cohort=cohort, n_sites=len(g), tau2_d=g.tau2_plan.iloc[0],
                       formula=detectable_difference(g.n_case, g.n_control, within[cohort], g.tau2_plan.iloc[0]))
                  for cohort, g in sites.groupby("cohort", sort=False)]).to_csv(OUT / "summary_detectable.csv", index=False)
    pd.DataFrame([dict(cohort=cohort, method=method, baseline=baseline, mean_difference=g.d.mean(),
                       delta80=delta80(g.tau2_plan.iloc[0], g.v))
                  for (cohort, method, baseline), g in differences.groupby(["cohort", "method", "baseline"], sort=False)]
                 ).to_csv(OUT / "summary_detectable_by_comparison.csv", index=False)
    for path in sorted(OUT.glob("*.csv")):
        if path.name != "summary_power.csv":
            print(path, pd.read_csv(path).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
