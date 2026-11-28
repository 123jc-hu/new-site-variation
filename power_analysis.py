"""T26 留一站点评估的功效分析。"""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, t as student_t
from threadpoolctl import threadpool_limits

import representation_factorial as t22
from representation_factorial_report import markdown

OUT = Path("outputs/T26")
SPEC = Path("docs/tasks/T26_power_analysis.md")
E2 = Path("docs/theory_checks/e2_abide_heterogeneity.py")
T22_PRED = t22.OUT / "predictions.csv"
T23_PRED = Path("outputs/T23/predictions.csv")
PANELS = (("ABIDE-I", "pcp"), ("MDD", "nogsr"), ("SZ", "nogsr"))
PAIRS = (("R3+M0", "R1+M0"), ("R3+L1", "R3+M0"), ("R3+L3", "R3+M0"),
         ("R4+M0", "R3+M0"), ("R2+M0", "R3+M0"), ("BNT", "R3+M0"), ("BrainNetCNN", "R3+M0"))
RHO = (0., .03, .05, .1, .15, .2, .3)
DELTA = np.array([0., .005, .01, .02, .03, .05, .07, .10])
SEED, A_BOOT, A_REPEATS, B_REPEATS, THREADS = 0, 200, 200, 10000, 4
PILOT_RHO, PILOT_REPEATS, ALPHA, TARGET = .1, 10, .05, .8
Z_MAIN, Z_T22, DESIGN_REPEATS, DESIGN_AUC = 1.645, 1.960, 2000, .70
PER_CLASS = (20, 50, 100)
HIGH_CORRELATION = .95
# ρ 来自 T26 第二节，ABIDE-I 的 p 来自第一周 E2，MDD、SZ 来自 T25 B2a。
OBSERVED = {"ABIDE-I": (.028, .128), "MDD": (.150, 26 / 1001), "SZ": (.172, 73 / 1001)}


def cohort_features(cohort, variant):
    with threadpool_limits(limits=1):
        table, prep, _ = t22.prepare_cohort(cohort, variant)
        x = t22.tangent(prep["corr"], prep["log_corr"].mean(axis=0)).astype(np.float32)
    return table, x


def site_groups(labels, sites):
    return [(np.flatnonzero((sites == site) & (labels == 1)),
             np.flatnonzero((sites == site) & (labels == 0))) for site in sorted(set(sites))]


def residual_base(x, y, strata):
    residual = np.empty_like(x, dtype=np.float64)
    for group in strata:
        for idx in group:
            residual[idx] = x[idx].astype(np.float64) - x[idx].mean(axis=0, dtype=np.float64)
            np.testing.assert_allclose(residual[idx].mean(axis=0), 0, atol=1e-12)
    return residual, [x[y == label].mean(axis=0, dtype=np.float64) for label in (0, 1)]


def weights_for(counts):
    return counts.prod(axis=1) / counts.sum(axis=1)


def draw_groups(residual, means, labels, strata, rho, rng, trace=None):
    pools = [np.flatnonzero(labels == label) for label in (0, 1)]
    sampled = [(rng.choice(pools[1], len(a), replace=True), rng.choice(pools[0], len(b), replace=True))
               for a, b in strata]
    counts = np.array([[len(a), len(b)] for a, b in strata])
    if trace is None:
        trace = np.einsum("ij,ij->", residual, residual) / (len(residual) - 1)
    energy = rho * len(strata) * trace / weights_for(counts).sum()
    normal = rng.standard_normal((len(strata), len(residual)))
    direction = (normal @ residual) / np.sqrt(len(residual) - 1)
    shift = np.sqrt(energy) * direction / np.linalg.norm(direction, axis=1)[:, None]
    groups = [(residual[ca] + (means[1] + sh), residual[ct] + means[0]) for (ca, ct), sh in zip(sampled, shift)]
    assert [(len(a), len(b)) for a, b in groups] == [tuple(row) for row in counts]
    return sampled, groups


def heterogeneity_stats(groups):
    """E2 对站点差异的加权离差平方和与抽样噪声期望。"""
    delta = np.array([cases.mean(0) - controls.mean(0) for cases, controls in groups])
    counts = np.array([(len(cases), len(controls)) for cases, controls in groups])
    w = weights_for(counts)
    var = np.array([cases.var(0, ddof=1).sum() / len(cases)
                    + controls.var(0, ddof=1).sum() / len(controls) for cases, controls in groups])
    centered = delta - w @ delta / w.sum()
    return w @ (centered ** 2).sum(1), (w * var * (1 - w / w.sum())).sum(), w


def bootstrap_coefficients(counts):
    # 顺序与 E2 相同，且每个站点类别的系数和为零，等价于同质化后重抽。
    offsets = np.r_[0, np.cumsum(counts.ravel())]
    groups = [slice(a, b) for a, b in zip(offsets[:-1], offsets[1:])]
    rng = np.random.default_rng(SEED)
    coef = np.empty((A_BOOT, offsets[-1]))
    for row in coef:
        for j, block in enumerate(groups):
            n = block.stop - block.start
            counts = np.bincount(rng.integers(0, n, n), minlength=n)
            row[block] = ((counts - 1) / n) * (1 if j % 2 == 0 else -1)
    sites = [slice(a, b) for a, b in zip(offsets[:-2:2], offsets[2::2])]
    return coef, sites


def null_quadratics(gram, coef, sites, w):
    # Q = Σ w_s ||D_s||² − ||Σ w_s D_s||² / W，只用内积重算每次重抽。
    weighted = coef.copy()
    result = np.zeros(len(coef))
    for block, weight in zip(sites, w):
        local = coef[:, block]
        result += weight * np.einsum("ij,ij->i", local @ gram[block, block], local)
        weighted[:, block] *= weight
    result -= np.einsum("ij,ij->i", weighted @ gram, weighted) / w.sum()
    return result


def prepare_a(cohort, variant):
    table, x = cohort_features(cohort, variant)
    labels, sites = table.label.to_numpy(), table.site.to_numpy()
    strata = site_groups(labels, sites)
    residual, means = residual_base(x, labels, strata)
    gram = residual @ residual.T
    coef, by_site = bootstrap_coefficients(np.array([(len(a), len(b)) for a, b in strata]))
    trace = np.trace(gram) / (len(residual) - 1)
    return labels, strata, residual, means, gram, coef, by_site, trace


def a_repetition(base, rho, repeat):
    labels, strata, residual, means, gram, coef, by_site, trace = base
    sampled, groups = draw_groups(residual, means, labels, strata, rho, np.random.default_rng(repeat), trace)
    q, eq, w = heterogeneity_stats(groups)
    order = np.concatenate([block for pair in sampled for block in pair])
    boot = null_quadratics(gram[np.ix_(order, order)], coef, by_site, w)
    p = (1 + np.count_nonzero(boot >= q)) / (A_BOOT + 1)
    return q, eq, p


def read_predictions():
    columns = ["subject_id", "site", "label", "cohort", "method", "score"]
    return (pd.read_csv(T22_PRED, usecols=columns + ["representation", "variant"], float_precision="round_trip"),
            pd.read_csv(T23_PRED, usecols=columns + ["seed"], float_precision="round_trip"))


def aligned_column(rows, predictions):
    indexed = predictions.set_index("subject_id")
    assert indexed.index.is_unique and set(indexed.index) == set(rows.subject_id)
    values = indexed.loc[rows.subject_id]
    np.testing.assert_array_equal(values.label, rows.label)
    np.testing.assert_array_equal(values.site, rows.site)
    assert np.isfinite(values.score).all()
    return values.score.to_numpy()


def aligned_scores(cohort, variant, rows, t22_pred, t23_pred):
    classic = t22_pred.query("cohort == @cohort and variant == @variant")
    deep = t23_pred.query("cohort == @cohort")
    scores = {}
    for method in dict.fromkeys(method for pair in PAIRS for method in pair):
        if "+" in method:
            rep, model = method.split("+")
            scores[method] = aligned_column(rows, classic.query("representation == @rep and method == @model"))
        else:
            panel = deep[deep.method.eq(method)]
            assert set(panel.seed) == {0, 1, 2}
            scores[method] = np.stack([aligned_column(rows, panel[panel.seed.eq(seed)])
                                       for seed in (0, 1, 2)]).mean(axis=0)
    return scores


def paired_delong(cases, controls):
    a, b = cases[..., :, None, :], controls[..., None, :, :]
    wins = (a > b) + .5 * (a == b)
    contrast = wins[..., 0] - wins[..., 1]
    d = contrast.mean(axis=(-2, -1))
    v = (contrast.mean(axis=-2).var(axis=-1, ddof=1) / controls.shape[-2]
         + contrast.mean(axis=-1).var(axis=-1, ddof=1) / cases.shape[-2])
    return d, v


def dersimonian_laird(d, v):
    """最后一维为站点，支持对模拟重复同时估计。"""
    w = 1 / v
    fixed = (w * d).sum(axis=-1) / w.sum()
    q = (w * (d - fixed[..., None]) ** 2).sum(axis=-1)
    tau = np.maximum(0., (q - (len(v) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (v + tau[..., None])
    mean = (wr * d).sum(axis=-1) / wr.sum(axis=-1)
    return mean, (1 / wr.sum(axis=-1)) ** .5, tau


def estimate_method_variances(tables):
    t22_pred, t23_pred = read_predictions()
    records = []
    for cohort, variant in PANELS:
        rows = tables[cohort]
        labels, sites = rows.label.to_numpy(), rows.site.to_numpy()
        strata = site_groups(labels, sites)
        scores = aligned_scores(cohort, variant, rows, t22_pred, t23_pred)
        for a, b in PAIRS:
            pairs = np.column_stack((scores[a], scores[b]))
            d, v = np.array([paired_delong(pairs[i], pairs[j]) for i, j in strata]).T
            assert (v > 0).all(), (cohort, a, b)
            _, _, tau = dersimonian_laird(d, v)
            records.extend(dict(cohort=cohort, method=a, baseline=b, site=site, d=ds, v=vs, tau2=tau,
                                n_case=len(ca), n_control=len(ct), score_correlation=np.corrcoef(pairs[np.r_[ca, ct]].T)[0, 1])
                           for site, ds, vs, (ca, ct) in zip(sorted(set(sites)), d, v, strata))
    result = pd.DataFrame(records)
    plan = (result.drop_duplicates(["cohort", "method", "baseline"])
            .groupby("cohort").tau2.agg(tau2_plan="median", tau2_max="max"))
    return result.join(plan, on="cohort")


def cohort_sizes(tables):
    return {cohort: rows.groupby(["site", "label"]).size().unstack().rename(columns={0: "control", 1: "case"})
            for cohort, rows in tables.items()}


def configuration(tables):
    files = [SPEC, Path(__file__), Path("tests/test_power_analysis.py"), E2,
             Path("representation_factorial.py"), t22.ABIDE_SUBJECTS, t22.SRPBS_SUBJECTS, T22_PRED, T23_PRED]
    return dict(task="T26", seed=SEED, a_bootstrap_seed=SEED, a_bootstrap_repeats=A_BOOT, a_repeats=A_REPEATS,
                b_repeats=B_REPEATS, rho=RHO, delta=DELTA.tolist(), alpha=ALPHA, target=TARGET,
                z_main=Z_MAIN, z_t22_original=Z_T22, design_repeats=DESIGN_REPEATS, design_auc=DESIGN_AUC,
                design_per_class=PER_CLASS, design_high_correlation=HIGH_CORRELATION,
                observed_heterogeneity=OBSERVED,
                blas_threads=THREADS, panels=dict(PANELS), case_control_counts={c: n.to_dict("index")
                         for c, n in cohort_sizes(tables).items()},
                versions={"python": platform.python_version()} |
                    {pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "threadpoolctl")},
                sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})


def pilot_a():
    started = perf_counter()
    base = prepare_a("ABIDE-I", "pcp")
    preparation = perf_counter() - started
    print(f"A ABIDE-I 参照点、R3 与同质底座准备完成，{preparation:.3f} 秒", flush=True)
    elapsed = []
    for repeat in range(PILOT_REPEATS):
        started = perf_counter()
        q, eq, p = a_repetition(base, PILOT_RHO, repeat)
        assert q > 0 and eq > 0 and 0 < p <= 1
        elapsed.append(perf_counter() - started)
        print(f"A ABIDE-I rho={PILOT_RHO} 重复 {repeat} 完成，{elapsed[-1]:.3f} 秒", flush=True)
    full = 3 * preparation + len(PANELS) * len(RHO) * A_REPEATS * np.mean(elapsed)
    return dict(cohort="ABIDE-I", rho=PILOT_RHO, preparation_seconds=preparation, repeat_seconds=elapsed,
                full_estimate_seconds=float(full))


def full_a():
    records, timing = [], {}
    for cohort, variant in PANELS:
        started = perf_counter()
        base = prepare_a(cohort, variant)
        prep = perf_counter() - started
        timing[cohort] = dict(preparation_seconds=prep, combinations_seconds=[])
        print(f"A {cohort} 准备完成，{prep:.2f} 秒", flush=True)
        for rho in RHO:
            started = perf_counter()
            metrics = np.array([a_repetition(base, rho, repeat) for repeat in range(A_REPEATS)])
            assert np.isfinite(metrics).all() and (metrics[:, :2] > 0).all()
            rejected = int((metrics[:, 2] < ALPHA).sum())
            interval = binomtest(rejected, A_REPEATS).proportion_ci(method="exact")
            records.append(dict(cohort=cohort, rho=rho, n_repeats=A_REPEATS, n_reject=rejected,
                                rejection_rate=rejected / A_REPEATS, lower=interval.low, upper=interval.high))
            elapsed = perf_counter() - started
            timing[cohort]["combinations_seconds"].append(elapsed)
            print(f"A {cohort} rho={rho:g} 完成 {A_REPEATS} 次，{elapsed:.2f} 秒", flush=True)
        del base
    table = pd.DataFrame(records)
    reached = table.loc[table.rejection_rate.ge(TARGET)].groupby("cohort").rho.min()
    table["rho80"] = table.cohort.map(reached).map(lambda value: f"{value:g}" if pd.notna(value) else "> 0.3")
    return table, timing


def simulate_method(tau, v, deltas):
    k = len(v)
    noise = np.random.default_rng(SEED).normal(size=(B_REPEATS, k)) * np.sqrt(tau + v)
    records = []
    for delta in deltas:
        sample = noise + delta
        average = sample.mean(axis=1)
        mean, se, _ = dersimonian_laird(sample, v)
        test_statistics = {"site_t": (average / sample.std(axis=1, ddof=1)) * np.sqrt(k),
                           "random_effects_z": mean / se, "t22_within": average / (np.sqrt(v.sum()) / k)}
        critical = dict(site_t=student_t.isf(ALPHA, k - 1), random_effects_z=Z_MAIN, t22_within=Z_MAIN)
        for name, limit in critical.items():
            records.append(dict(test=name, delta=delta, critical=limit,
                                rejection_rate=np.mean(test_statistics[name] > limit),
                                rejection_rate_t22_original=np.mean(test_statistics[name] > Z_T22)
                                if name == "t22_within" else np.nan))
    return pd.DataFrame(records)


def mde(delta, power):
    reached = np.flatnonzero(power >= TARGET)
    if len(reached) == 0:
        return np.nan
    i = reached[0]
    if i == 0:
        return delta[0]
    return float(np.interp(TARGET, power[i - 1:i + 1], delta[i - 1:i + 1]))


def planning_rows(panel):
    a, b = PAIRS[0]
    return panel[panel.method.eq(a) & panel.baseline.eq(b)]


def method_power(variance_table):
    results = []
    for cohort, panel in variance_table.groupby("cohort", sort=False):
        base = planning_rows(panel)
        v = base.v.to_numpy()
        tau = base.tau2_plan.iloc[0]
        maximum = base.tau2_max.iloc[0]
        table = simulate_method(tau, v, DELTA).assign(cohort=cohort, n_sites=len(v), tau2=tau, tau_source="median")
        approximation = (norm.isf(ALPHA) + norm.ppf(TARGET)) * np.sqrt((tau + v.mean()) / len(v))
        table["mde"] = table.groupby("test")["rejection_rate"].transform(lambda p: mde(DELTA, p.to_numpy()))
        table["analytic_mde"] = table.test.map({"random_effects_z": approximation})
        sensitivity = simulate_method(maximum, v, [0.]).assign(cohort=cohort, n_sites=len(v),
                                                               tau2=maximum, tau_source="max")
        results.extend([table, sensitivity])
    return pd.concat(results, ignore_index=True)


def design_variance(n_case, n_control, correlation):
    rng = np.random.default_rng(SEED)
    cases = rng.standard_normal((DESIGN_REPEATS, n_case, 2))
    controls = rng.standard_normal((DESIGN_REPEATS, n_control, 2))
    for scores in (cases, controls):
        scores[..., 1] = correlation * scores[..., 0] + np.sqrt(1 - correlation ** 2) * scores[..., 1]
    cases += np.sqrt(2) * norm.ppf(DESIGN_AUC)
    variance = [paired_delong(cases[i:i+64], controls[i:i+64])[1] for i in range(0, DESIGN_REPEATS, 64)]
    return float(np.concatenate(variance).mean())


def design_table(variances):
    records, checks = [], []
    for cohort, panel in variances.groupby("cohort", sort=False):
        base = planning_rows(panel)
        rho = base.score_correlation.mean()
        tau = base.tau2_plan.iloc[0]
        approx = [design_variance(row.n_case, row.n_control, rho) for row in base.itertuples(index=False)]
        checks.append(base[["cohort", "site", "n_case", "n_control", "v"]].assign(
            correlation=rho, approx_v=approx, variance_ratio=np.asarray(approx) / base.v.to_numpy()))
        z_total = norm.isf(ALPHA) + norm.ppf(TARGET)
        for setting, correlation in (("observed", rho), ("0.95", HIGH_CORRELATION)):
            for n in PER_CLASS:
                value = design_variance(n, n, correlation)
                records.append(dict(cohort=cohort, correlation_source=setting, correlation=correlation, n_per_class=n,
                                    tau2_plan=tau, v=value,
                                    k_for_002=int(np.ceil(z_total ** 2 * (tau + value) / .02 ** 2)),
                                    k_for_001=int(np.ceil(z_total ** 2 * (tau + value) / .01 ** 2))))
    return pd.DataFrame(records), pd.concat(checks, ignore_index=True)


def timing_report(timing):
    sec = sum(timing["repeat_seconds"])
    return ("## A 计时\n\n"
            f"ABIDE-I 在 ρ = 0.1 下完成种子 0–9 的 10 次重复，每次零分布重抽 200 次。"
            f"R3 与同质底座准备耗时 {timing['preparation_seconds']:.2f} 秒，"
            f"10 次重复合计 {sec:.2f} 秒，平均 {sec / PILOT_REPEATS:.3f} 秒。"
            f"按相同速度估算 4,200 次重复及 3 次队列准备，预计 {timing['full_estimate_seconds'] / 60:.1f} 分钟。")


def basic_report(tables):
    counts = [(cohort, site, row["case"], row["control"]) for cohort, sizes in cohort_sizes(tables).items()
              for site, row in sizes.iterrows()]
    return "# T26 留一站点评估的功效分析\n\n## 真实站点规模\n\n" + markdown(
        ["队列", "站点", "病例数", "对照数"], counts)


def show_mde(value):
    return f"{value:.3f}" if np.isfinite(value) else "> 0.100"


def render_power(variances, power):
    plan = (variances.groupby("cohort", sort=False)[["tau2_plan", "tau2_max"]].first())
    rows = [(cohort, f"{entry.tau2_plan:.8f}", f"{entry.tau2_max:.8f}") for cohort, entry in plan.iterrows()]
    titles = {"site_t": "站点层 t", "random_effects_z": "随机效应 z", "t22_within": "T22 式站内区间"}
    values = []
    main = power[power.tau_source.eq("median")]
    for (cohort, name), g in main.groupby(["cohort", "test"], sort=False):
        first = g.iloc[0]
        values.append([cohort, titles[name], *[f"{v:.2%}" for v in g.rejection_rate], show_mde(first.mde),
                       f"{first.analytic_mde:.3f}" if np.isfinite(first.analytic_mde) else "—"])
    nulls = []
    for (cohort, source), g in power[power.delta.eq(0.)].groupby(["cohort", "tau_source"], sort=False):
        rates = g.set_index("test")
        nulls.append((cohort, "中位数" if source == "median" else "最大值", f"{g.tau2.iloc[0]:.8f}",
                      *[f"{rates.loc[key, 'rejection_rate']:.2%}" for key in titles],
                      f"{rates.loc['t22_within', 'rejection_rate_t22_original']:.2%}"))
    z = main[main.test.eq("random_effects_z")].drop_duplicates("cohort")
    mdes = "、".join(f"{g.cohort} {show_mde(g.mde)}" for g in z.itertuples(index=False))
    within = main[main.test.eq("t22_within") & main.delta.eq(0.)]
    flagged = within.loc[within.rejection_rate.gt(.10), "cohort"]
    if len(flagged):
        verdict = f"{'、'.join(flagged)} 超过 10%，只计测试被试抽样的区间在站点间存在真实差异时偏乐观。"
    else:
        verdict = "规划 τ² 下，三个队列的 T22 式假阳性率均在 10% 以内。最大 τ² 敏感性只作描述。"
    return "\n\n".join([
        "## B 方法差异",
        "每个队列用 7 对已有预测估计站点间方差。T23 分数为三个种子的 logit 均值。"
        "规划 τ² 取各方法对的中位数，站点抽样方差来自 R3+M0 对 R1+M0 的配对 DeLong。",
        markdown(["队列", "τ² 规划中位数", "τ² 最大值"], rows),
        markdown(["队列", "检验", *[f"δ={d:g}" for d in DELTA], "80% 最小差", "随机效应解析近似"], values),
        "δ=0 为假阳性率。最小差在首次达到 80% 的相邻网格点间线性插值。"
        "网格最高为 0.10，超出网格的项目记为 > 0.100。T22 原口径各 δ 的拒绝率另列于 summary_power_method.csv。",
        "### δ = 0 的假阳性率",
        markdown(["队列", "τ² 来源", "τ²", "站点层 t", "随机效应 z", "T22 式 1.645", "T22 原口径 1.960"], nulls),
        "### R3 方法差异",
        f"达到 80% 功效的随机效应检验最小站内 AUC 差为 {mdes}。{verdict}",
    ])


def render_design(design, checks):
    calibration = [(cohort, f"{g.correlation.iloc[0]:.3f}", f"{g.variance_ratio.median():.3f}")
                   for cohort, g in checks.groupby("cohort", sort=False)]
    rows = [(r.cohort, "实测" if r.correlation_source == "observed" else "0.95",
             f"{r.correlation:.3f}", r.n_per_class, f"{r.v:.7f}", r.k_for_002, r.k_for_001)
            for r in design.itertuples(index=False)]
    return "\n\n".join([
        "### B6 设计表",
        "两种方法的 AUC 均设为 0.70，病例与对照采用等方差双变量正态。"
        "类内相关设为队列内实测站点 Pearson 相关的等权均值，另设 0.95 一档。"
        "每行的配对 DeLong 方差由 2,000 次模拟取均值，站点数按随机效应解析式向上取整。",
        markdown(["队列", "相关档", "类内相关", "每类每站人数", "方差均值", "差 0.02 所需站点", "差 0.01 所需站点"], rows),
        markdown(["队列", "实测相关均值", "真实站点人数下近似／实测方差比中位数"], calibration),
    ])


def render_a(table, timing, elapsed):
    rows = [(r.cohort, f"{r.rho:g}", f"{r.n_reject}/{r.n_repeats}", f"{r.rejection_rate:.1%}",
             f"[{r.lower:.1%}, {r.upper:.1%}]") for r in table.itertuples(index=False)]
    bad = table.loc[table.rho.eq(0.) & ~table.rejection_rate.between(.02, .08), ["cohort", "rejection_rate"]]
    if bad.empty:
        r1 = "异质性检验的假阳性率正确。三个队列的 ρ = 0 拒绝率都在 2%–8% 内。"
    else:
        failures = "、".join(f"{r.cohort}（{r.rejection_rate:.1%}）" for r in bad.itertuples(index=False))
        r1 = f"{failures} 超出 2%–8% 的预设范围。解读 E2 与 T25 B2 的 p 值时应注明这项校准结果。"
    r2 = []
    for cohort, group in table.groupby("cohort", sort=False):
        observed, p = OBSERVED[cohort]
        rho80 = group.loc[group.rejection_rate.ge(TARGET), "rho"].min()
        label = group.rho80.iloc[0]
        if p < ALPHA:
            interpretation = "检出"
        elif rho80 <= .05:
            interpretation = f"站点间异质性小于 {label}"
        elif pd.isna(rho80) or observed < rho80:
            interpretation = "未检出可能源于功效不足"
        else:
            interpretation = "未检出，预设规则未覆盖此组合"
        r2.append((cohort, f"{observed:.3f}", f"{p:.4f}", label, interpretation))
    times = [(cohort, f"{v['preparation_seconds']:.2f}", f"{sum(v['combinations_seconds']):.2f}")
             for cohort, v in timing.items()]
    return "\n\n".join([
        "## A 异质性检验",
        f"全量 4,200 次重复完成，用时 {elapsed:.2f} 秒。每格 200 次重复，每次零分布重抽 200 次。"
        "区间为 Clopper–Pearson 精确二项 95% 区间。",
        markdown(["队列", "准备（秒）", "1,400 次模拟（秒）"], times),
        markdown(["队列", "ρ", "拒绝次数", "拒绝率", "二项 95% 区间"], rows),
        "### R1 检验有效性", r1, "### R2 异质性结论",
        markdown(["队列", "实测 ρ", "实测 p", "ρ₈₀", "判读"], r2),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("time-a", "full"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    tables = {cohort: t22.cohort_table(cohort) for cohort, _ in PANELS}
    cfg = configuration(tables)
    with threadpool_limits(limits=THREADS):
        if args.mode == "time-a":
            timing = pilot_a()
            timing["sha256"] = cfg["sha256"]
            t22.write_json(OUT / "config.json", cfg | {"a_timing": timing})
            (OUT / "report.md").write_text(basic_report(tables) + "\n\n" + timing_report(timing) + "\n")
            return
        previous = json.loads((OUT / "config.json").read_text())
        timing = previous["a_timing"]
        timing.setdefault("sha256", previous["sha256"])
        print("T26 开始全量 A 与修订后的 B", flush=True)
        started = perf_counter()
        variances = estimate_method_variances(tables)
        power = method_power(variances)
        design, checks = design_table(variances)
        design = design.join(checks.groupby("cohort").variance_ratio.median().rename("median_v_ratio_at_actual_n"),
                             on="cohort")
        checks["method"], checks["baseline"] = PAIRS[0]
        variances = variances.merge(checks[["cohort", "method", "baseline", "site", "approx_v", "variance_ratio"]],
                                    on=["cohort", "method", "baseline", "site"], how="left", validate="one_to_one")
        variances.to_csv(OUT / "summary_tau_diff.csv", index=False)
        power.to_csv(OUT / "summary_power_method.csv", index=False)
        design.to_csv(OUT / "summary_design.csv", index=False)
        b_seconds = perf_counter() - started
        print(f"B 已完成，{b_seconds:.2f} 秒", flush=True)
        started = perf_counter()
        a, a_times = full_a()
        a_seconds = perf_counter() - started
        a.to_csv(OUT / "summary_power_hetero.csv", index=False)
        t22.write_json(OUT / "config.json", cfg | {"a_timing": timing, "a_full_times": a_times,
                                                 "a_seconds": a_seconds, "b_seconds": b_seconds})
        parts = [basic_report(tables), timing_report(timing), render_a(a, a_times, a_seconds),
                 render_power(variances, power), render_design(design, checks), f"B 全量耗时 {b_seconds:.2f} 秒。"]
        (OUT / "report.md").write_text("\n\n".join(parts) + "\n")
        print(f"T26 全量完成，A {a_seconds:.2f} 秒，B {b_seconds:.2f} 秒", flush=True)


if __name__ == "__main__":
    main()
