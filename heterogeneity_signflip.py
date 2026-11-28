"""T26b 的符号翻转零分布与校准。"""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

import power_analysis as t26
from representation_factorial_report import markdown

OUT = Path("outputs/T26b")
SPEC = Path("docs/tasks/T26b_signflip_heterogeneity.md")
SIM_REPEATS, SIM_BOOT, REAL_BOOT, SEED = 200, 200, 1000, 0
ALPHA, MIN_FPR, MAX_FPR = .05, .02, .08
THREADS = t26.THREADS


def site_blocks(x, strata):
    return [(x[a], x[b]) for a, b in strata]


def q_stats(groups):
    """保持 E2 的 dtype、加权与计算次序。"""
    D, w, tv = [], [], []
    for x1, x0 in groups:
        D.append(x1.mean(0) - x0.mean(0))
        n1, n0 = len(x1), len(x0)
        w.append(n1 * n0 / (n1 + n0))
        tv.append(x1.var(0, ddof=1).sum() / n1 + x0.var(0, ddof=1).sum() / n0)
    D, w, tv = np.array(D), np.array(w), np.array(tv)
    W = w.sum()
    bar = w @ D / W
    return (w * ((D - bar) ** 2).sum(1)).sum(), (w * tv * (1 - w / W)).sum(), D, w, bar


def block_slices(counts):
    offsets = np.r_[0, np.cumsum(counts.ravel())]
    by_group = [slice(a, b) for a, b in zip(offsets[:-1], offsets[1:])]
    by_site = [slice(a, b) for a, b in zip(offsets[:-2:2], offsets[2::2])]
    return by_group, by_site


def sign_coefficients(counts, signs):
    by_group, by_site = block_slices(counts)
    coeff = np.empty_like(signs, dtype=np.float64)
    for j, group in enumerate(by_group):
        g = signs[:, group]
        n = group.stop - group.start
        direction = 1 if j % 2 == 0 else -1
        coeff[:, group] = (g - g.mean(axis=1, keepdims=True)) * (direction * np.sqrt(n / (n - 1)) / n)
    return coeff, by_site


def null_coefficients(counts, draws):
    signs = np.random.default_rng(SEED).choice([-1., 1.], size=(draws, counts.sum()))
    flip, sites = sign_coefficients(counts, signs)
    all_positive, _ = sign_coefficients(counts, np.ones((1, counts.sum())))
    assert (all_positive == 0).all()
    if draws == t26.A_BOOT:
        replace, _ = t26.bootstrap_coefficients(counts)
    else:
        # 沿用 E2 的逐次、逐站点、分类别整数重抽顺序。
        rng = np.random.default_rng(SEED)
        groups, _ = block_slices(counts)
        replace = np.empty_like(flip)
        for row in replace:
            for j, group in enumerate(groups):
                n = group.stop - group.start
                sampled = np.bincount(rng.integers(0, n, n), minlength=n)
                row[group] = ((sampled - 1) / n) * (1 if j % 2 == 0 else -1)
    max_sum = max(np.abs(flip[:, g].sum(axis=1)).max() for g in block_slices(counts)[0])
    assert max_sum < 1e-12
    return {"signflip": flip, "replacement": replace}, sites


def trace_by_group(groups):
    return np.array([[x.var(axis=0, ddof=1).sum() for x in pair] for pair in groups])


def gaussian_groups(residual, means, strata, rng):
    result = []
    for pair in strata:
        values = []
        for label, idx in zip((1, 0), pair):
            n = len(idx)
            values.append(means[label] + (rng.standard_normal((n, n)) @ residual[idx]) / np.sqrt(n - 1))
        result.append(tuple(values))
    assert [(len(a), len(b)) for a, b in result] == [(len(a), len(b)) for a, b in strata]
    return result


def flatten_groups(groups):
    return np.concatenate([block for pair in groups for block in pair])


def p_value(observed, null):
    return (1 + np.count_nonzero(null >= observed)) / (1 + len(null))


def calibration(cohort, variant):
    start = perf_counter()
    table, x = t26.cohort_features(cohort, variant)
    y, s = table.label.to_numpy(), table.site.to_numpy()
    strata = t26.site_groups(y, s)
    residual, means = t26.residual_base(x, y, strata)
    gram = residual @ residual.T
    trace = np.trace(gram) / (len(residual) - 1)
    counts = np.array([(len(a), len(b)) for a, b in strata])
    coeff, sites = null_coefficients(counts, SIM_BOOT)
    print(f"S1 {cohort} 准备完成，{perf_counter() - start:.2f} 秒", flush=True)

    # 完整 Gram 因子保留原始切空间的内积以及两类均值。
    original = x.astype(np.float64)
    values, vectors = eigh(original @ original.T, check_finite=False)
    del original
    assert values.min() >= -1e-10 * values.max()
    compact = vectors * np.sqrt(np.maximum(values, 0))
    compact_residual, compact_means = t26.residual_base(compact, y, strata)
    expected_traces = trace_by_group(site_blocks(residual, strata))
    np.testing.assert_allclose(trace_by_group(site_blocks(compact_residual, strata)), expected_traces, rtol=1e-10)
    records, gaussian_traces = [], []
    for base, grid in (("P", t26.RHO), ("G", (0.,))):
        for rho in grid:
            start_cell = perf_counter()
            rejected = dict.fromkeys(coeff, 0)
            for repeat in range(SIM_REPEATS):
                rng = np.random.default_rng(SEED + repeat)
                if base == "P":
                    sampled, groups = t26.draw_groups(residual, means, y, strata, rho, rng, trace)
                    order = flatten_groups(sampled)
                    sample_gram = gram[np.ix_(order, order)]
                else:
                    groups = gaussian_groups(compact_residual, compact_means, strata, rng)
                    stacked = flatten_groups(groups)
                    sample_gram = stacked @ stacked.T
                    gaussian_traces.append(trace_by_group(groups))
                observed, expected, _, w, _ = q_stats(groups)
                assert observed > 0 and expected > 0
                for test, c in coeff.items():
                    simulated = t26.null_quadratics(sample_gram, c, sites, w)
                    rejected[test] += p_value(observed, simulated) < ALPHA
            for test, n in rejected.items():
                ci = binomtest(n, SIM_REPEATS).proportion_ci(method="exact")
                records.append(dict(base=base, cohort=cohort, test=test, rho=rho,
                                    n_repeats=SIM_REPEATS, n_reject=int(n), rejection_rate=n / SIM_REPEATS,
                                    lower=ci.low, upper=ci.high))
            print(f"S1 {cohort} 底座 {base} rho={rho:g} 完成 {SIM_REPEATS} 次，"
                  f"{perf_counter() - start_cell:.2f} 秒", flush=True)
    average_traces = np.mean(gaussian_traces, axis=0)
    np.testing.assert_allclose(average_traces, expected_traces, rtol=.05)
    trace_error = np.max(np.abs(average_traces / expected_traces - 1))
    return records, float(trace_error), table


def percentile(observed, null):
    return 100 * np.mean(null <= observed)


def real_panel(cohort, variant, t25_results, descriptive=False):
    from ts_subspace import CACHE, SCANNER

    table, x = t26.cohort_features(cohort, variant)
    y, s = table.label.to_numpy(), table.site.to_numpy()
    names = sorted(set(s))
    strata = t26.site_groups(y, s)
    groups = site_blocks(x, strata)
    q, expected, _, weights, _ = q_stats(groups)
    counts = np.array([(len(a), len(b)) for a, b in strata])
    coeff, by_site = null_coefficients(counts, REAL_BOOT)
    rows = flatten_groups(groups).astype(np.float64)
    gram = rows @ rows.T
    reference = {method: t26.null_quadratics(gram, data, by_site, weights)
                 for method, data in coeff.items()}
    ratio = q / expected
    result = dict(cohort=cohort, Q=q, expected_Q=expected, Q_ratio=ratio, rho_q=ratio - 1,
                  rho_hs1=t26.OBSERVED[cohort][0])
    if descriptive:
        result.update({f"Q_percentile_{method}": percentile(q, dist) for method, dist in reference.items()})
    else:
        result.update({f"p_{method}": p_value(q, dist) for method, dist in reference.items()})
    if cohort in ("MDD", "SZ"):
        selected = [i for i, name in enumerate(names) if name in SCANNER]
        idx = np.concatenate([np.arange(by_site[i].start, by_site[i].stop) for i in selected])
        _, matched = block_slices(counts[selected])
        q_match, _, contrasts, mw, centre = q_stats([(a.astype(float), b.astype(float))
                                                     for i, (a, b) in enumerate(groups) if i in selected])
        with np.load(CACHE / f"B_{cohort}.npz") as data:
            v4 = data["V"][:, :4]
        assert v4.shape == (x.shape[1], 4)
        np.testing.assert_allclose(v4.T @ v4, np.eye(4), atol=1e-12)
        projected = rows[idx] @ v4
        vgram = projected @ projected.T
        source = t25_results.query("cohort == @cohort and section == 'B2b' and scope == 'matched' and r == 4").iloc[0]
        h = (mw @ np.sum(((contrasts - centre) @ v4) ** 2, axis=1)) / q_match
        np.testing.assert_allclose(h, source.h, rtol=1e-6)
        matched_gram = gram[np.ix_(idx, idx)]
        result["h"] = h
        for method, data in coeff.items():
            if method == "replacement" and not descriptive:
                result["h_percentile_replacement"] = source.percentile
                continue
            local = data[:, idx]
            boot_q = t26.null_quadratics(matched_gram, local, matched, mw)
            boot_h = t26.null_quadratics(vgram, local, matched, mw) / boot_q
            result[f"h_percentile_{method}"] = percentile(h, boot_h)
            if not descriptive:
                result["h_p95_signflip"] = np.percentile(boot_h, 95)
    return result


def display_rho(value):
    return f"{value:g}" if np.isfinite(value) else "> 0.3"


def render_real(real, power):
    outcomes = []
    for row in real.itertuples(index=False):
        rho80 = power[row.cohort]
        if row.p_signflip < ALPHA:
            verdict = "站点间差异超出抽样噪声"
        elif rho80 <= .05:
            verdict = f"站点间异质性小于 {display_rho(rho80)}"
        elif row.rho_q < rho80 and row.rho_hs1 < rho80:
            verdict = "未检出可能源于功效不足"
        else:
            verdict = "预设 R2 措辞未覆盖此组合"
        outcomes.append([row.cohort, f"{row.Q_ratio:.4f}", f"{row.rho_q:.4f}", f"{row.rho_hs1:.3f}",
                         f"{row.p_signflip:.4f}", f"{row.p_replacement:.4f}", display_rho(rho80), verdict])
    s3 = [[row.cohort, f"{row.h:.4f}", f"{row.h_percentile_signflip:.1f}",
           f"{row.h_percentile_replacement:.1f}", f"{row.h_p95_signflip:.4f}"]
          for row in real.dropna(subset=["h"]).itertuples(index=False)]
    return "\n\n".join([
        "## S2 真实队列",
        "此前已在真实数据上做过诊断，此次分析知悉那些结果。ρ₈₀ 取底座 P 符号翻转达到 80% 功效的最小网格值。",
        markdown(["队列", "Q/E[Q]", "ρ̂（Q/E[Q]−1）", "ρ̂（HS1）", "p（符号翻转）",
                  "p（有放回重抽）", "ρ₈₀", "判读"], outcomes),
        "## S3 匹配站点的扫描仪子空间",
        "沿用 T25 B2b 的秩 4 子空间与匹配站点，使用 S2 同一批符号在匹配站点上重算百分位。",
        markdown(["队列", "h", "符号翻转百分位", "原 T25 百分位", "符号翻转 P95"], s3),
        "文稿中，E2 与 T25 B2 的原 p 值作为有放回保守检验的补充结果。",
    ])


def render_calibration(table, trace_checks, elapsed, passed):
    display = []
    for (base, cohort), group in table[table.rho.eq(0.)].groupby(["base", "cohort"], sort=True):
        rates = group.set_index("test")
        display.append([base, cohort, f"{rates.loc['signflip', 'rejection_rate']:.1%}",
                        f"[{rates.loc['signflip', 'lower']:.1%}, {rates.loc['signflip', 'upper']:.1%}]",
                        f"{rates.loc['replacement', 'rejection_rate']:.1%}"])
    outside = table.loc[table.rho.eq(0.) & table.test.eq("signflip")
                        & ~table.rejection_rate.between(MIN_FPR, MAX_FPR)]
    failures = "、".join(f"底座 {r.base} 的 {r.cohort} 为 {r.n_reject}/{r.n_repeats}（{r.rejection_rate:.1%}）"
                        for r in outside.itertuples(index=False))
    verdict = ("新检验校准。六组符号翻转拒绝率均落在 2%–8%。" if passed else
               f"S1 未通过。{failures}，超出预设的 2%–8% 范围。第七节的真实队列结果仅作描述。")
    return "\n\n".join([
        "# T26b 异质性检验的零分布校正",
        "## S1 半合成校准",
        f"S1 用时 {elapsed:.2f} 秒。每个条件为 {SIM_REPEATS} 次模拟，两种方法每次均构造 {SIM_BOOT} 次零分布。"
        "表中区间为 Clopper–Pearson 精确二项 95% 区间。",
        markdown(["底座", "队列", "符号翻转拒绝率（ρ=0）", "95% 区间", "有放回重抽拒绝率（ρ=0）"], display),
        verdict,
        "底座 P 的完整功效网格及两种检验的区间见 summary_calibration.csv。G 底座只包含 ρ=0。",
        "底座 G 的 200 次平均样本协方差迹与真实协方差迹的最大相对误差分别为 " +
        "、".join(f"{c} {error:.2%}" for c, error in trace_checks.items()) + "。",
    ])


def describe_real():
    config = json.loads((OUT / "config.json").read_text())
    calibration = pd.read_csv(OUT / "summary_calibration.csv")
    report = render_calibration(calibration, config["gaussian_trace_max_relative_error"],
                                config["s1_seconds"], config["s1_passed"])
    t25 = pd.read_csv("outputs/T25/summary_B.csv")
    started = perf_counter()
    print("T26b 第七节描述量开始", flush=True)
    with threadpool_limits(limits=THREADS):
        records = [real_panel(cohort, variant, t25, descriptive=True) for cohort, variant in t26.PANELS]
    real = pd.DataFrame(records)
    real.to_csv(OUT / "summary_real.csv", index=False)
    q_rows = [(r.cohort, f"{r.Q_ratio:.4f}", f"{r.rho_q:.4f}", f"{r.rho_hs1:.3f}",
               f"{r.Q_percentile_signflip:.1f}", f"{r.Q_percentile_replacement:.1f}")
              for r in real.itertuples(index=False)]
    h_rows = [(r.cohort, f"{r.h:.4f}", f"{r.h_percentile_signflip:.1f}", f"{r.h_percentile_replacement:.1f}")
              for r in real.dropna(subset=["h"]).itertuples(index=False)]
    elapsed = perf_counter() - started
    parts = [
        report,
        "## 真实队列的异质性描述量",
        "两种零分布各重抽 1,000 次，种子为 0。百分位以零分布中小于或等于观测值的比例计算。",
        markdown(["队列", "Q/E[Q]", "ρ̂（Q/E[Q]−1）", "ρ̂（HS1）", "Q 符号翻转百分位",
                  "Q 有放回重抽百分位"], q_rows),
        "## S3 匹配站点的扫描仪子空间",
        "沿用 T25 B2b 的秩 4 子空间与匹配站点。两种零分布各取上述同批重抽在匹配站点上的结果。",
        markdown(["队列", "h", "h 符号翻转百分位", "h 有放回重抽百分位"], h_rows),
        f"第七节描述量计算用时 {elapsed:.2f} 秒。",
    ]
    (OUT / "report.md").write_text("\n\n".join(parts) + "\n")
    print(f"T26b 第七节描述量完成，{elapsed:.2f} 秒", flush=True)


def configuration(tables, trace_checks, passed, elapsed, real_seconds):
    paths = [SPEC, Path(__file__), Path("tests/test_heterogeneity_signflip.py"), Path(t26.__file__),
             t26.E2, Path("representation_factorial.py"), t26.t22.ABIDE_SUBJECTS, t26.t22.SRPBS_SUBJECTS]
    if passed:
        from ts_subspace import CACHE
        paths.extend([Path("ts_subspace.py"), Path("outputs/T25/summary_B.csv"),
                      *(CACHE / f"B_{cohort}.npz" for cohort in ("MDD", "SZ"))])
    return dict(task="T26b", seed=SEED, rho_P=t26.RHO, rho_G=[0.], sim_repeats=SIM_REPEATS,
                sim_bootstrap=SIM_BOOT, real_bootstrap=REAL_BOOT, alpha=ALPHA, s1_range=[MIN_FPR, MAX_FPR],
                case_control_counts={cohort: sizes.to_dict("index")
                                     for cohort, sizes in t26.cohort_sizes(tables).items()},
                s1_passed=passed, s1_seconds=elapsed, real_seconds=real_seconds,
                gaussian_trace_max_relative_error=trace_checks, blas_threads=THREADS,
                versions={"python": platform.python_version()} |
                         {p: version(p) for p in ("numpy", "scipy", "pandas", "threadpoolctl")},
                sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptive", action="store_true")
    if parser.parse_args().descriptive:
        describe_real()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    print("T26b 开始 S1", flush=True)
    start = perf_counter()
    rows, errors, tables = [], {}, {}
    with threadpool_limits(limits=THREADS):
        for cohort, variant in t26.PANELS:
            records, errors[cohort], tables[cohort] = calibration(cohort, variant)
            rows.extend(records)
        elapsed = perf_counter() - start
        table = pd.DataFrame(rows)
        null = table[table.rho.eq(0.) & table.test.eq("signflip")]
        assert len(null) == 6 and not null.duplicated(["base", "cohort"]).any()
        passed = bool(null.rejection_rate.between(MIN_FPR, MAX_FPR).all())
        table.to_csv(OUT / "summary_calibration.csv", index=False)
        report = render_calibration(table, errors, elapsed, passed)
        real_seconds = None
        if passed:
            print("S1 通过，开始 S2 和 S3", flush=True)
            started_real = perf_counter()
            old = pd.read_csv("outputs/T25/summary_B.csv")
            real = pd.DataFrame([real_panel(cohort, variant, old) for cohort, variant in t26.PANELS])
            real.to_csv(OUT / "summary_real.csv", index=False)
            power = {cohort: table.query("base == 'P' and test == 'signflip' and cohort == @cohort and rejection_rate >= .8")
                     .rho.min() for cohort, _ in t26.PANELS}
            power = {cohort: val if pd.notna(val) else np.inf for cohort, val in power.items()}
            real_seconds = perf_counter() - started_real
            report += "\n\n" + render_real(real, power) + f"\n\nS2 和 S3 合计用时 {real_seconds:.2f} 秒。"
        else:
            report += "\n\n## S2 与 S3\n\n按启动条件，停在 S1。"
        t26.t22.write_json(OUT / "config.json", configuration(tables, errors, passed, elapsed, real_seconds))
        (OUT / "report.md").write_text(report + "\n")
        print(f"T26b 完成，S1 {'通过' if passed else '未通过'}，校准 {elapsed:.2f} 秒", flush=True)


if __name__ == "__main__":
    main()
