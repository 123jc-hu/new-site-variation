"""T31 同站抽样参照与分数位置。"""
import hashlib
from pathlib import Path
from time import perf_counter

from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import paper_figures as figures
import power_analysis as power
import representation_factorial as F
import threshold_analysis as threshold
from representation_factorial_report import markdown

OUT = Path("outputs/T31")
SPEC = Path("docs/tasks/T31_sampling_null_and_location.md")
BASELINE = threshold.ORIGINAL / "summary_default_vs_oos.csv"
EXPECTED = {"ABIDE-I": (.757, .537, .876), "MDD": (.624, .552, .658), "SZ": (.799, .667, .969)}
ANCHOR = {"ABIDE-I": "NYU", "MDD": "UTO", "SZ": "KUT"}
SENSITIVITY = {"ABIDE-I": {"NYU", "UCLA", "UM"}, "MDD": {"COI", "HUH", "UTO"}, "SZ": {"KTT", "KUT", "UTO"}}
REPEATS, CONTROL_DRAWS, K, SEED, WORKERS = 2000, 50, 15, 0, 12


def a_inputs():
    data = pd.read_csv(power.T22_PRED, float_precision="round_trip")
    outputs = {}
    for cohort, variant in power.PANELS:
        rows = F.cohort_table(cohort)
        pred = data.query("cohort == @cohort and variant == @variant and representation == 'R3' and method == 'M0'")
        rows = rows.assign(score=power.aligned_column(rows, pred))
        sites = {site: (g.loc[g.label.eq(1), "score"].to_numpy(), g.loc[g.label.eq(0), "score"].to_numpy())
                 for site, g in rows.groupby("site", sort=True)}
        auc = np.array([auc_value(a, b) for a, b in sites.values()])
        found = tuple(float(f"{v:.3f}") for v in (auc.mean(), auc.min(), auc.max()))
        assert found == EXPECTED[cohort], f"A {cohort} 实测 {found}，正文 {EXPECTED[cohort]}"
        assert max(sites, key=lambda name: len(sites[name][0])) == ANCHOR[cohort]
        assert {site for site, group in sites.items() if min(map(len, group)) >= 30} == SENSITIVITY[cohort]
        outputs[cohort] = rows, sites, auc
    return outputs


def auc_value(cases, controls):
    labels = np.r_[np.ones(len(cases)), np.zeros(len(controls))]
    return roc_auc_score(labels, np.r_[cases, controls])


def resample_counts(rng, n1, n0, pool1, pool0):
    cases = rng.multinomial(n1, np.full(pool1, 1 / pool1), size=REPEATS)
    controls = rng.multinomial(n0, np.full(pool0, 1 / pool0), size=REPEATS)
    return cases, controls


def dispersion_draws(sites, anchor):
    a, b = sites[anchor]
    wins = (a[:, None] > b[None, :]) + .5 * (a[:, None] == b[None, :])
    rng = np.random.default_rng(SEED)
    sampled = []
    for cases, controls in sites.values():
        n1, n0 = len(cases), len(controls)
        r1, r0 = resample_counts(rng, n1, n0, len(a), len(b))
        sampled.append(np.einsum("ij,ij->i", r1 @ wins, r0) / (n1 * n0))
    sampled = np.array(sampled)
    return dict(sd=sampled.std(axis=0), range=np.ptp(sampled, axis=0))


def sampling_null(inputs):
    output, hist = [], {}
    for cohort, (_, sites, auc) in inputs.items():
        for reference in sorted(SENSITIVITY[cohort]):
            null = dispersion_draws(sites, reference)
            main = reference == ANCHOR[cohort]
            if main:
                hist[cohort] = null["sd"], auc.std()
            for statistic, observed in (("sd", auc.std()), ("range", np.ptp(auc))):
                draws = null[statistic]
                lo, mid, hi = np.percentile(draws, [2.5, 50, 97.5])
                output.append(dict(cohort=cohort, reference_site=reference, is_primary=main, statistic=statistic,
                                   reference_auc=auc_value(*sites[reference]), observed=observed,
                                   p025=lo, p50=mid, p975=hi, observed_percentile=100 * np.mean(draws <= observed)))
    return pd.DataFrame(output), hist


def draw_figure(hist):
    fig, panels = plt.subplots(1, 3, figsize=(7.2, 2.35), sharex=True, sharey=True, layout="constrained")
    maximum = max(max(value[0].max(), value[1]) for value in hist.values())
    edges = np.linspace(0, maximum * 1.01, 29)
    for i, ((cohort, name), ax) in enumerate(zip(figures.COHORTS, panels)):
        null, observed = hist[cohort]
        ax.hist(null, bins=edges, color=figures.BLUE_LIGHT, alpha=.92, label="Same-site resampling")
        ax.axvline(observed, color=figures.RED, linewidth=1.5, label="Observed")
        figures.panel_title(ax, chr(ord("a") + i), name)
        figures.tidy(ax)
        ax.set_xlabel("SD of within-site AUC")
    panels[0].set_ylabel("Replicates")
    panels[0].legend(frameon=False, loc="upper right")
    panels[0].set_xlim(0, edges[-1])
    fig.savefig(OUT / "fig_sampling_null.pdf")
    plt.close(fig)


def original_fold(cohort, prep, y, s, site):
    with threadpool_limits(1):
        train, target = np.flatnonzero(s != site), np.flatnonzero(s == site)
        # 图 6 的站外校准在同一个外层训练参照点上拟合。
        x = F.tangent(prep["corr"], prep["log_corr"][train].mean(0))

        def score(a, b):
            model = threshold.make_pipeline(threshold.StandardScaler(),
                         threshold.LogisticRegression(C=threshold.C, max_iter=3000))
            return model.fit(x[a], y[a]).decision_function(x[b])

        withheld = score(train, target)
        oos = np.empty(len(y))
        for other in sorted(set(s[train])):
            inner_target = np.flatnonzero(s == other)
            oos[inner_target] = score(np.setdiff1d(train, inner_target), inner_target)
        t = threshold.best_thr(y[train], oos[train])
    return dict(cohort=cohort, site=site, y_train=y[train], train_site=s[train], z_train=oos[train],
                y=y[target], z=withheld, threshold=t, ba_default=threshold.ba(y[target], withheld, 0.),
                ba_oos=threshold.ba(y[target], withheld, t))


def baseline_folds(inputs):
    results = []
    with Parallel(n_jobs=WORKERS) as pool:
        for cohort, variant in power.PANELS:
            with threadpool_limits(1):
                rows, prep, _ = F.prepare_cohort(cohort, variant)
            pd.testing.assert_frame_equal(rows, inputs[cohort][0].drop(columns=["score"]))
            y, s = rows.label.to_numpy(), rows.site.to_numpy()
            results.extend(pool(delayed(original_fold)(cohort, prep, y, s, site) for site in sorted(set(s))))
            del prep
            print(f"B {cohort} 完成 {len(set(s))} 个外层站点", flush=True)
    return results


def verify_b(result, reference):
    metrics = ["ba_default", "ba_oos"]
    keys = ["cohort", "site"]
    pd.testing.assert_frame_equal(result[keys].sort_values(keys).reset_index(drop=True),
                                  reference[keys].sort_values(keys).reset_index(drop=True))
    got = result.groupby("cohort")[metrics].mean()
    want = reference.groupby("cohort")[metrics].mean()
    np.testing.assert_allclose(got, want, atol=1e-12, rtol=0,
                               err_msg=f"B 与图 6 口径不一致。重算\n{got}\n原表\n{want}")
    return got


def control_splits(labels):
    rng = np.random.default_rng(SEED)
    controls = np.flatnonzero(labels == 0)
    for _ in range(CONTROL_DRAWS):
        calibration = rng.choice(controls, K, replace=False)
        evaluate = np.ones(len(labels), dtype=bool)
        evaluate[calibration] = False
        yield calibration, evaluate


def center_at_sites(labels, scores, sites, controls):
    aligned = scores.copy()
    for site in sorted(set(sites)):
        rows = sites == site
        selected = rows & (labels == 0) if controls else rows
        aligned[rows] -= scores[selected].mean()
    return aligned


def operating(y, z, t):
    sens = (z[y == 1] >= t).mean()
    spec = (z[y == 0] < t).mean()
    return (sens + spec) / 2, sens, spec


def location_row(fold):
    y, z, old = fold["y"], fold["z"], fold["threshold"]
    pos, neg = z[y == 1], z[y == 0]
    n1, n0 = len(pos), len(neg)
    sd = np.sqrt(((n1 - 1) * pos.var(ddof=1) + (n0 - 1) * neg.var(ddof=1)) / (n1 + n0 - 2))
    row = dict(cohort=fold["cohort"], site=fold["site"], n_case=n1, n_control=n0, case_mean=pos.mean(),
               control_mean=neg.mean(), within_pooled_sd=sd, oos_threshold=old,
               relative_location=(neg.mean() - old) / sd, auc=roc_auc_score(y, z))
    training = fold["y_train"], fold["z_train"], fold["train_site"]
    t_all = threshold.best_thr(training[0], center_at_sites(*training, controls=False))
    row["unlabeled_threshold"] = t_all
    points = {"oos": operating(y, z, old), "unlabeled": operating(y, z - z.mean(), t_all)}
    if n0 >= K + 5:
        t_ctrl = threshold.best_thr(training[0], center_at_sites(*training, controls=True))
        row["local_controls_threshold"] = t_ctrl
        draws = [operating(y[evaluate], z[evaluate] - z[calibration].mean(), t_ctrl)
                 for calibration, evaluate in control_splits(y)]
        points["local_controls"] = np.mean(draws, axis=0)
    for method, values in points.items():
        row.update({f"{metric}_{method}": value for metric, value in zip(("ba", "sensitivity", "specificity"), values)})
    return row


def statistic_row(panel, method):
    return dict(n_sites=len(panel), ba=panel[f"ba_{method}"].mean(),
                sensitivity=panel[f"sensitivity_{method}"].mean(), specificity=panel[f"specificity_{method}"].mean(),
                sd_sensitivity=panel[f"sensitivity_{method}"].std(ddof=0),
                sd_specificity=panel[f"specificity_{method}"].std(ddof=0))


def centering_summary(locations):
    rows = []
    for cohort, panel in locations.groupby("cohort", sort=False):
        rows.append(dict(cohort=cohort, method="oos", **statistic_row(panel, "oos")))
        for method in ("unlabeled", "local_controls"):
            matched = panel[panel[f"ba_{method}"].notna()]
            base = statistic_row(matched, "oos")
            new = statistic_row(matched, method)
            delta_ba = new["ba"] - base["ba"]
            drop_sens = 1 - new["sd_sensitivity"] / base["sd_sensitivity"]
            drop_spec = 1 - new["sd_specificity"] / base["sd_specificity"]
            rows.append(dict(cohort=cohort, method=method, **new, oos_matched_ba=base["ba"],
                             oos_matched_sd_sensitivity=base["sd_sensitivity"],
                             oos_matched_sd_specificity=base["sd_specificity"],
                             delta_ba=delta_ba, sensitivity_sd_reduction=drop_sens, specificity_sd_reduction=drop_spec,
                             improves=delta_ba >= -.01 and min(drop_sens, drop_spec) >= .30))
    return pd.DataFrame(rows)


def a_report(summary):
    main = summary[summary.is_primary]
    reading = []
    for row in main[main.statistic.eq("sd")].itertuples(index=False):
        verdict = ("超出同站抽样" if row.observed > row.p975 else "低于同站抽样" if row.observed < row.p025
                   else "站间离散与同站抽样相符")
        reading.append(f"{row.cohort} 为「{verdict}」")
    values = [[r.cohort, r.reference_site, r.statistic, f"{r.reference_auc:.3f}",
               f"{r.observed:.4f}", f"[{r.p025:.4f}, {r.p50:.4f}, {r.p975:.4f}]", f"{r.observed_percentile:.2f}"]
              for r in main.itertuples(index=False)]
    return "\n\n".join([
        "# T31 同站抽样参照与分数位置",
        "## A 同站重抽",
        "先从 T22 的主分析分数回算了平均站内 AUC 和站点范围，三队列均与正文一致。"
        "站点等权，标准差为对给定站点集合计算的总体标准差。参照百分位按小于或等于实测值的模拟比例计算。",
        markdown(["队列","参照站","统计量","参照站 AUC","实测","零分布 P2.5、P50、P97.5","实测百分位"], values),
        "第 4 节 A 判读为" + "，".join(reading) + "。合格参照站的敏感性结果作为描述列于 summary_sampling_null.csv。",
    ])


def b_report(locations, centered, checked):
    association = []
    for cohort, group in [("总体", locations), *locations.groupby("cohort", sort=False)]:
        ratio = (f"{group.control_mean.std(ddof=0)/group.within_pooled_sd.mean():.3f}" if cohort != "总体" else "—")
        association.append([cohort, len(group), ratio,
                            f"{spearmanr(group.relative_location, group.specificity_oos).statistic:.3f}",
                            f"{spearmanr(group.relative_location, group.sensitivity_oos).statistic:.3f}"])
    decisions = []
    names = {"oos": "原站外阈值", "unlabeled": "无标签居中", "local_controls": "本地对照居中"}
    for method in ("unlabeled", "local_controls"):
        group = centered[centered.method.eq(method)]
        qualifies = group.loc[group.improves.eq(True), "cohort"].tolist()
        label = "去掉位置可改善判定" if len(qualifies) >= 2 else "部分" if qualifies else "不改善"
        found = "、".join(qualifies) if qualifies else "0 个队列"
        decisions.append(f"{names[method]}满足条件的队列为 {found}，判读为「{label}」。")
    center_rows = []
    for r in centered.itertuples(index=False):
        center_rows.append([r.cohort, names[r.method], r.n_sites, *[f"{v:.3f}" for v in
                             (r.ba, r.sensitivity, r.specificity, r.sd_sensitivity, r.sd_specificity)]])
    changes = [[r.cohort, names[r.method], f"{r.delta_ba:+.3f}", f"{r.sensitivity_sd_reduction:.1%}",
                f"{r.specificity_sd_reduction:.1%}"]
               for r in centered[~centered.method.eq("oos")].itertuples(index=False)]
    huh = locations.query("cohort == 'MDD' and site == 'HUH'").iloc[0]
    return "\n\n".join([
        "## B 分数位置与判定",
        "图 6 口径的默认阈值和站外阈值的队列平均均衡准确率与原表一致。",
        markdown(["队列", "默认阈值", "站外阈值"], [[c, f"{r.ba_default:.4f}", f"{r.ba_oos:.4f}"] for c, r in checked.iterrows()]),
        "### B1 和 B2 位置离散及 Spearman 相关",
        "站内标准差以病例和对照的组内平方和合并后除以总组内自由度。组间标准差以站点等权计算。",
        markdown(["队列", "站点数", "对照均值站间 SD / 平均站内 SD", "相对位置与特异度", "相对位置与敏感度"], association),
        "### B3 居中与原站外阈值",
        markdown(["队列", "方案", "站点数", "均衡准确率", "敏感度", "特异度", "敏感度站间 SD", "特异度站间 SD"], center_rows),
        "本地对照居中的变化以同一批合格站点的原站外阈值结果为基准。每站的居中指标先对 50 次抽取取平均，再计算站间离散。"
        "无标签居中会受站点病例比例影响，MDD 的比例范围为 0.10–0.47。",
        markdown(["队列","方案","均衡准确率变化","敏感度 SD 降幅","特异度 SD 降幅"], changes),
        "".join(decisions),
        "### B4 MDD 的 HUH",
        markdown(["方案", "敏感度", "特异度"], [[label, f"{huh[f'sensitivity_{name}']:.3f}", f"{huh[f'specificity_{name}']:.3f}"]
                                                  for name, label in names.items()]),
    ])


def main():
    started = perf_counter()
    inputs = a_inputs()
    OUT.mkdir(exist_ok=True, parents=True)
    print("T31 A 的 T22 分数核对通过", flush=True)
    with threadpool_limits(4):
        summary, hist = sampling_null(inputs)
    summary.to_csv(OUT / "summary_sampling_null.csv", index=False)
    draw_figure(hist)
    report_a = a_report(summary)
    (OUT / "report.md").write_text(report_a + "\n")
    folds = baseline_folds(inputs)
    check = verify_b(pd.DataFrame(folds), pd.read_csv(BASELINE, float_precision="round_trip"))
    print("T31 B 的图 6 阈值核对通过", flush=True)
    locations = pd.DataFrame([location_row(f) for f in folds])
    assert locations.groupby("cohort").ba_local_controls.count().to_dict() == {"ABIDE-I": 12, "MDD": 5, "SZ": 4}
    centered = centering_summary(locations)
    locations.to_csv(OUT / "summary_location.csv", index=False)
    centered.to_csv(OUT / "summary_centering.csv", index=False)
    paths = (Path(__file__), SPEC, power.T22_PRED, BASELINE, Path(threshold.__file__), Path(figures.__file__),
             Path(F.__file__), Path("tests/test_sampling_null_and_location.py"), F.ABIDE_SUBJECTS, F.SRPBS_SUBJECTS)
    elapsed = perf_counter() - started
    config = dict(seed=SEED, repeats=REPEATS, control_draws=CONTROL_DRAWS, local_controls=K,
                  C=threshold.C, workers=WORKERS, primary_reference=ANCHOR,
                  sensitivity_references={c: sorted(s) for c, s in SENSITIVITY.items()},
                  a_baseline=EXPECTED, b_reference="outer training mean log_corr",
                  b_local_comparison="original threshold on eligible sites", runtime_seconds=elapsed,
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    F.write_json(OUT / "config.json", config)
    (OUT / "report.md").write_text("\n\n".join([report_a, b_report(locations, centered, check),
                                               f"合计用时 {elapsed:.2f} 秒。两部分均作事后分析。"]) + "\n")
    print(f"T31 完成，{elapsed:.2f} 秒", flush=True)


if __name__ == "__main__":
    main()
