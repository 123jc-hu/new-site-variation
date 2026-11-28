"""T28 八项事后描述性计算。"""
from pathlib import Path
from time import perf_counter

from joblib import Parallel
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.stats import chi2, norm
from threadpoolctl import threadpool_limits

import power_analysis as t26
import representation_factorial as F
import threshold_analysis as threshold
import ts_subspace as travelers
from heterogeneity_signflip import q_stats, site_blocks
from representation_factorial_report import markdown
from review_additions import hm_var, kappa_summary

OUT = Path("outputs/T28")
N, SEED = 1000, 0
JOBS = 12


def compact_coordinates(x):
    """在完整行空间中保留内积，以减少重复计算的特征维数。"""
    x = x.astype(np.float64)
    values, basis = eigh(x @ x.T, check_finite=False)
    assert values.min() >= -1e-10 * values.max()
    return basis * np.sqrt(np.maximum(values, 0))


def energy(rows):
    return np.einsum("...j,...j->...", rows, rows)


def c1(cohort, groups, compact_groups):
    observed = kappa_summary(groups)
    known = pd.read_csv("outputs/T27/summary_kappa.csv").set_index("cohort").loc[cohort]
    np.testing.assert_allclose(list(observed.values()), known[list(observed)], atol=1e-10, rtol=0)
    _, _, _, w, _ = q_stats(groups)
    W = w.sum()
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1., 1.], size=(N, sum(len(x) for pair in groups for x in pair)))
    sum_diff = np.zeros((N, compact_groups[0][0].shape[1]))
    ss, expected, mean_var = np.zeros((3, N))
    offset = 0
    for weight, pair in zip(w, compact_groups):
        means, traces = [], []
        for x in pair:
            n = len(x)
            mean = x.mean(0)
            residual = np.sqrt(n / (n - 1)) * (x - mean)
            shift = signs[:, offset:offset+n] @ residual / n
            means.append(mean + shift)
            traces.append((energy(residual).sum() / n - energy(shift)) / (n - 1))
            offset += n
        d = means[0] - means[1]
        tv = traces[0] + traces[1]
        sum_diff += weight * d
        ss += weight * energy(d)
        expected += weight * (1 - weight / W) * tv
        mean_var += (weight / W) ** 2 * tv
    mean_sq = energy(sum_diff / W)
    sigma = (ss - W * mean_sq - expected) / (w * (1 - w / W)).sum()
    D = mean_sq - mean_var
    draws = np.column_stack([sigma, D, sigma / D])
    assert np.isfinite(draws).all()
    limits = np.percentile(draws, [2.5, 97.5], axis=0)
    return [dict(cohort=cohort, measure=name, estimate=observed[name], sd=draws[:, j].std(ddof=1),
                 p025=limits[0, j], p975=limits[1, j],
                 denominator_snr=observed["bar_delta_sq"] / observed["var_bar_delta_trace"])
            for j, name in enumerate(("sigma_eta2", "D", "kappa"))]


def q_profile(d, v):
    def q(tau2):
        w = 1 / (v + tau2)
        return w @ (d - np.average(d, weights=w)) ** 2

    def endpoint(cut):
        return 0. if q(0.) <= cut else brentq(lambda tau2: q(tau2) - cut, 0., 1000.)
    return endpoint(chi2.ppf(.975, len(d) - 1)), endpoint(chi2.ppf(.025, len(d) - 1))


def c2(site_rows):
    result = []
    for cohort, rows in site_rows.groupby("cohort", sort=False):
        d, v = rows.d.to_numpy(), rows.variance.to_numpy()
        mean, _, tau2 = t26.dersimonian_laird(d, v)
        lower, upper = q_profile(d, v)
        result.append(dict(cohort=cohort, weighted_d=mean, tau2_d=tau2, tau2_lower=lower, tau2_upper=upper,
                           tau2_over_d_sq=tau2 / mean ** 2, mean_energy_fraction=rows.energy_fraction.mean()))
    return pd.DataFrame(result)


def c3(tables):
    records, designs = [], []
    t22_pred = pd.read_csv(t26.T22_PRED, float_precision="round_trip")
    prior = pd.read_csv("outputs/T26/summary_tau_diff.csv")
    old_design = pd.read_csv("outputs/T26/summary_design.csv")
    z_sum = (norm.ppf(.95) + norm.ppf(.8)) ** 2
    for cohort, variant in t26.PANELS:
        table = tables[cohort]
        p = t22_pred.query("cohort == @cohort and variant == @variant and method == 'M0'")
        a, b = [t26.aligned_column(table, p[p.representation.eq(rep)]) for rep in ("R3", "R1")]
        labels, sites = table.label.to_numpy(), table.site.to_numpy()
        strata = t26.site_groups(labels, sites)
        per_class = [[np.corrcoef(a[index], b[index])[0, 1] for index in pair] for pair in strata]
        new_r = float(np.mean(per_class))
        plan = t26.planning_rows(prior[prior.cohort.eq(cohort)])
        old_r = plan.score_correlation.mean()
        v = plan.v.to_numpy()
        design = old_design.query("cohort == @cohort and correlation_source == 'observed'").set_index("n_per_class")
        new_v = {n: t26.design_variance(n, n, new_r) for n in t26.PER_CLASS}

        def required(variance, tau2, diff):
            return int(np.ceil(z_sum * (tau2 + variance) / diff ** 2))

        for name, tau in (("zero", 0.), ("0.0005", .0005), ("cohort_max", plan.tau2_max.iloc[0])):
            power = t26.simulate_method(tau, v, t26.DELTA).query("test == 'random_effects_z'")
            records.append(dict(cohort=cohort, tau_source=name, tau2_d=tau, old_correlation=old_r,
                                in_class_correlation=new_r,
                                mde=t26.mde(power.delta.to_numpy(), power.rejection_rate.to_numpy()),
                                old_K002=required(design.at[50, "v"], tau, .02),
                                old_K001=required(design.at[50, "v"], tau, .01),
                                new_K002=required(new_v[50], tau, .02),
                                new_K001=required(new_v[50], tau, .01)))
        for n in t26.PER_CLASS:
            ref = old_design.query("cohort == @cohort and correlation_source == '0.95' and n_per_class == @n").iloc[0]
            for source, corr, energy_var in (("original", old_r, design.at[n, "v"]),
                                             ("in_class", new_r, new_v[n]), ("0.95", .95, ref.v)):
                designs.append(dict(cohort=cohort, tau2_d=0., n_per_class=n, correlation_source=source,
                                    correlation=corr, v=energy_var, K002=required(energy_var, 0., .02),
                                    K001=required(energy_var, 0., .01)))
    return pd.DataFrame(records), pd.DataFrame(designs)


def c4(cohort, coordinates, labels, strata):
    residual, means = t26.residual_base(coordinates, labels, strata)
    trace = energy(residual).sum() / (len(residual) - 1)
    rows = []
    for rho in t26.RHO:
        realized = []
        for repeat in range(t26.A_REPEATS):
            _, panel = t26.draw_groups(residual, means, labels, strata, rho, np.random.default_rng(repeat), trace)
            q, eq, *_ = q_stats(panel)
            realized.append(q / eq - 1)
        lo, hi = np.percentile(realized, [10, 90])
        rows.append(dict(cohort=cohort, rho_injected=rho, mean=np.mean(realized), p10=lo, p90=hi))
    return rows


def group_counts(total, proportion):
    n1 = max(1, int(np.floor(total * proportion + .5)))
    return n1, total - n1


def c6():
    targets = pd.read_csv("outputs/E3/summary_prediction_interval.csv")
    pairs = pd.read_csv("outputs/E3/pairs.csv")
    rows = []
    for target in targets.itertuples(index=False):
        source = pairs.query("cohort == @target.cohort and target_site == @target.site")
        a = source.auc.to_numpy()
        v = hm_var(a, source.n1.to_numpy(), source.n0.to_numpy())
        mu, se, tau = t26.dersimonian_laird(a, v)
        np.testing.assert_allclose([mu, tau], [target.mu, target.tau2], atol=1e-10, rtol=0)
        proportion = source.n1.sum() / (source.n1.sum() + source.n0.sum())
        total = target.n1 + target.n0
        n1, n0 = group_counts(total, proportion)
        assert n1 + n0 == total and min(n1, n0) > 0
        sd = np.sqrt(tau + se ** 2 + hm_var(mu, n1, n0))
        record = dict(cohort=target.cohort, site=target.site, total=total, assumed_n1=n1, assumed_n0=n0,
                      source_case_fraction=proportion, actual=target.actual)
        for level in (80, 95):
            hw = norm.ppf(.5 + level / 200) * sd
            record.update({f"PI{level}_cover": abs(target.actual - mu) <= hw, f"PI{level}_width": 2 * hw})
        rows.append(record)
    sites = pd.DataFrame(rows)
    result = [dict(cohort=cohort, sites=len(block), cover80=block.PI80_cover.sum(), width80=block.PI80_width.mean(),
                   cover95=block.PI95_cover.sum(), width95=block.PI95_width.mean())
              for cohort, block in [*sites.groupby("cohort", sort=False), ("overall", sites)]]
    return pd.DataFrame(result), sites


def c7(tables):
    abide = pd.read_csv(F.ABIDE_SUBJECTS).rename(columns={"FILE_ID": "subject_id", "AGE_AT_SCAN": "age",
                                                         "SEX": "sex", "func_mean_fd": "mean_fd"})
    srpbs = pd.read_csv(F.SRPBS_SUBJECTS).rename(columns={"participant_id": "subject_id"})
    qc = pd.read_csv(F.SRPBS_SUBJECTS.parent / "qc.csv").set_index("participant_id")
    records = []
    for cohort, _ in t26.PANELS:
        table = tables[cohort]
        source = (abide if cohort == "ABIDE-I" else srpbs).set_index("subject_id").loc[table.subject_id].reset_index()
        np.testing.assert_array_equal(source.site, table.site)
        if cohort == "ABIDE-I":
            np.testing.assert_array_equal(source.DX_GROUP.eq(1), table.label)
            frames = source.n_timepoints.to_numpy()
        else:
            np.testing.assert_array_equal(source.diag.ne(0), table.label)
            frames = np.array([np.load(F.SRPBS_DERIVED / "ts_nogsr" / f"{person}.npy", mmap_mode="r").shape[0]
                               for person in table.subject_id])
            np.testing.assert_array_equal(frames, qc.loc[table.subject_id, "n_volumes"].to_numpy() - 4)
            np.testing.assert_array_equal(source.mean_fd, qc.loc[table.subject_id, "mean_fd"])
        assert source.sex.isin([1, 2]).all()
        values = table.assign(age=source.age.to_numpy(), female=source.sex.eq(2).to_numpy(),
                              mean_fd=source.mean_fd.to_numpy(), n_timepoints=frames)
        grouped = values.groupby(["site", "label"]).agg(n=("age", "size"), age_mean=("age", "mean"),
                   age_sd=("age", "std"), female_fraction=("female", "mean"), fd_n=("mean_fd", "count"),
                   mean_fd=("mean_fd", "mean"), timepoints_median=("n_timepoints", "median")).reset_index()
        records.append(grouped.assign(cohort=cohort))
    return pd.concat(records, ignore_index=True)[["cohort", "site", "label", "n", "age_mean", "age_sd",
                                                   "female_fraction", "mean_fd", "fd_n", "timepoints_median"]]


def c8():
    prior = pd.read_csv("outputs/T25/summary_A.csv")
    keys = prior.loc[prior.section.eq("units"), ["subject_id", "site"]].reset_index(drop=True)
    with np.load(travelers.CACHE / "A.npz") as archive:
        x = archive["units"]
    assert len(keys) == len(x) == 101
    _, subject = np.unique(keys.subject_id, return_inverse=True)
    _, site = np.unique(keys.site, return_inverse=True)
    total = energy(x - x.mean(0)).sum()
    after_subject = energy(x - np.stack([x[subject == i].mean(0) for i in subject])).sum()
    after_site = energy(x - np.stack([x[site == i].mean(0) for i in site])).sum()
    fit = travelers.additive(keys, x, "site")
    residual = energy(fit.residual).sum()
    old = pd.DataFrame(travelers.variance_rows(keys, x, "site"))
    wanted = prior.query("section == 'A0' and scope == 'site'")
    np.testing.assert_allclose(old.fraction, wanted.fraction, atol=1e-12)
    rows = [dict(order="T25", component=r.component, ss=r.ss, fraction=r.fraction) for r in old.itertuples(index=False)]
    for order, first, second, reduced in (("subject_then_site", "subject", "site", after_subject),
                                           ("site_then_subject", "site", "subject", after_site)):
        components = [(first, total-reduced), (second, reduced-residual), ("residual", residual)]
        rows.extend(dict(order=order, component=c, ss=ss, fraction=ss/total) for c, ss in components)
    return pd.DataFrame(rows)


def save(name, frame):
    frame.to_csv(OUT / f"summary_{name}.csv", index=False)


def table(frame):
    def cell(value):
        if pd.isna(value):
            return "—"
        return f"{value:.5g}" if isinstance(value, float) else str(value)
    return markdown(frame.columns, [[cell(v) for v in row] for row in frame.itertuples(index=False, name=None)])


def main():
    started = perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    print("T28 开始", flush=True)
    tables = {cohort: F.cohort_table(cohort) for cohort, _ in t26.PANELS}
    c3_power, c3_design = c3(tables)
    c6_summary, c6_sites = c6()
    c7_sites = c7(tables)
    c8_summary = c8()
    for name, result in [("power_sensitivity", c3_power), ("design_sensitivity", c3_design),
                         ("prediction_interval_counts", c6_summary), ("prediction_interval_count_sites", c6_sites),
                         ("site_demographics", c7_sites), ("traveler_sums_of_squares", c8_summary)]:
        save(name, result)
    print("T28 C3、C6、C7、C8 完成", flush=True)
    perturbation, mapping, sites, thresholds = [], [], [], []
    with threadpool_limits(limits=4), Parallel(n_jobs=JOBS) as pool:
        for cohort, variant in t26.PANELS:
            with threadpool_limits(limits=1):
                people, prep, _ = F.prepare_cohort(cohort, variant)
                pd.testing.assert_frame_equal(people, tables[cohort])
                x = F.tangent(prep["corr"], prep["log_corr"].mean(0)).astype(np.float32)
            y, s = people.label.to_numpy(), people.site.to_numpy()
            strata = t26.site_groups(y, s)
            coords = compact_coordinates(x)
            perturbation.extend(c1(cohort, site_blocks(x, strata), site_blocks(coords, strata)))
            mapping.extend(c4(cohort, coords, y, strata))
            print(f"T28 {cohort} C1、C4 完成", flush=True)
            direction, operating, n_fit = threshold.run_cohort(cohort, people, prep, pool)
            sites.extend(direction)
            thresholds.extend(operating)
            del prep
            print(f"T28 {cohort} C2、C5 完成 {n_fit} 次拟合", flush=True)
    c1_result, c4_rows, c2_sites = map(pd.DataFrame, (perturbation, mapping, sites))
    c2_summary = c2(c2_sites)
    c5_summary, c5_sites = threshold.compare_thresholds(pd.DataFrame(thresholds))
    for name, result in [("kappa_perturbation", c1_result), ("direction_sites", c2_sites), ("direction", c2_summary),
                         ("rho_mapping", c4_rows), ("threshold_comparison", c5_summary), ("threshold_sites", c5_sites)]:
        save(name, result)
    elapsed = perf_counter() - started
    report = [
        "# T28 第二轮修订的事后描述性计算",
        "## C1 κ 的近似标准误与分母信噪比",
        "符号翻转以各站点各组的原均值为中心，1,000 次扰动仅反映被试抽样。T26b 的模拟显示这种扰动偏保守。",
        table(c1_result),
        "## C2 分类器方向上的一维异质性",
        "用留站训练得到的切空间权重方向。tau2_lower 和 tau2_upper 为 Q-profile 95% 区间。",
        table(c2_summary),
        "## C3 功效和设计表的敏感性",
        "敏感性表以每类每站 50 人为准，按实测站点方差模拟 10,000 次。old_K 沿用两类合并相关，new_K 使用组内相关的两级等权均值。20、50、100 人的设计见 summary_design_sensitivity.csv。",
        table(c3_power),
        "## C4 注入 ρ 与实测矩比的对应",
        "每格 200 次。实测量为 Q/E[Q]−1。",
        table(c4_rows),
        "## C5 严格分层重算的阈值",
        "沿用 50 次本地对半。loss 为本地对半均衡准确率减去站外阈值的均衡准确率。"
        "逐站点的默认和站外阈值敏感度、特异度及分类别重抽百分位见 summary_threshold_sites.csv。",
        table(c5_summary),
        "## C6 只知总人数的预测区间",
        "目标站病例人数按其余站点合并病例比例四舍五入。区间用 AUC 尺度和正态分位数。",
        table(c6_summary),
        "## C7 站点 × 诊断描述",
        "ABIDE-I 用 T12A 被试表中的 AGE_AT_SCAN、SEX、func_mean_fd、n_timepoints。"
        "SRPBS 用 T21 被试表的 age、sex、mean_fd 和 nogsr 分析时间序列长度（去前 4 帧）。"
        "两套数据性别编码均为 1 男、2 女。诊断 label 0 为对照、1 为该队列病例。"
        "ABIDE-I 有 1 条 func_mean_fd 缺失，该组均值使用现有观测，fd_n 为实际人数。",
        "## C8 旅行被试的增量平方和",
        "使用 T25 的 101 个被试 × 站点单元。两种增量口径以去总均值后的总平方和为分母。T25 列沿用原分量归一化。",
        table(c8_summary),
        f"C1–C8 合计用时 {elapsed:.2f} 秒。",
    ]
    (OUT / "report.md").write_text("\n\n".join(report) + "\n")
    print(f"T28 完成，{elapsed:.2f} 秒", flush=True)


if __name__ == "__main__":
    main()
