"""T22 配对站点内自助法与 H1–H4 汇总。"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from representation_factorial import METHODS, OUT, PANELS, PRIMARY, REPRESENTATIONS, SEED, cohort_table

BOOTSTRAPS = 1000
CONFIGURATIONS = [(rep, method) for rep in REPRESENTATIONS for method in METHODS]


def bootstrap_plan(sites, label):
    rng = np.random.default_rng(SEED)
    result = {}
    for site in np.unique(sites):
        cases = np.flatnonzero((sites == site) & (label == 1))
        controls = np.flatnonzero((sites == site) & (label == 0))
        assert len(cases) and len(controls)
        case_draws = rng.multinomial(len(cases), np.full(len(cases), 1 / len(cases)), size=BOOTSTRAPS)
        control_draws = rng.multinomial(len(controls), np.full(len(controls), 1 / len(controls)), size=BOOTSTRAPS)
        result[site] = cases, controls, case_draws, control_draws
    return result


def bootstrap_aucs(scores, plan):
    result = []
    for cases, controls, case_draws, control_draws in plan.values():
        wins = scores[cases, None] - scores[controls]
        concordance = (wins > 0) + .5 * (wins == 0)
        sums = ((case_draws @ concordance) * control_draws).sum(axis=1)
        result.append(sums / (len(cases) * len(controls)))
    return np.stack(result)


def panel_summary(pred, cohort, variant):
    table = cohort_table(cohort)
    pivot = pred.pivot(index=["site", "subject_id", "label"], columns=["representation", "method"], values="score")
    expected = set(table[["site", "subject_id", "label"]].itertuples(index=False, name=None))
    assert set(pivot.index) == expected and set(pivot.columns) == set(CONFIGURATIONS)
    assert np.isfinite(pivot.to_numpy()).all()
    sites = pivot.index.get_level_values("site").to_numpy()
    labels = pivot.index.get_level_values("label").to_numpy()
    plan = bootstrap_plan(sites, labels)
    site_aucs, draws, rows = {}, {}, []
    case_fraction = np.array([len(c) / (len(c) + len(t)) for c, t, *_ in plan.values()])
    for rep, method in CONFIGURATIONS:
        scores = pivot[rep, method].to_numpy()
        within = []
        context = dict(cohort=cohort, variant=variant, representation=rep, method=method)
        centered = np.empty_like(scores)
        for site, (cases, controls, *_) in plan.items():
            idx = np.r_[cases, controls]
            auc = roc_auc_score(labels[idx], scores[idx])
            centered[idx] = scores[idx] - scores[idx].mean()
            within.append(auc)
            rows.append(context | dict(site=site, n_case=len(cases), n_control=len(controls), auc=auc))
        rows.append(context | dict(
            site="mean_within_site", n_case=int(labels.sum()), n_control=int((1 - labels).sum()),
            auc=float(np.mean(within))
        ))
        rows.append(context | dict(
            site="pooled", n_case=int(labels.sum()), n_control=int((1 - labels).sum()),
            auc=roc_auc_score(labels, scores), auc_centered=roc_auc_score(labels, centered),
            balanced_accuracy=balanced_accuracy_score(labels, scores >= 0) if method == "M0" else np.nan,
        ))
        site_aucs[rep, method] = np.array(within)
        draws[rep, method] = bootstrap_aucs(scores, plan)
    return rows, site_aucs, draws, case_fraction


def comparison(panel, hypothesis, a, b, with_spearman=False):
    rows, within, draws, fractions = panel
    diff = within[a] - within[b]
    simulated = (draws[a] - draws[b]).mean(axis=0)
    lo, hi = np.percentile(simulated, [2.5, 97.5])
    return dict(
        cohort=rows[0]["cohort"], variant=rows[0]["variant"], hypothesis=hypothesis,
        a_representation=a[0], a_method=a[1], b_representation=b[0], b_method=b[1],
        mean_diff=float(diff.mean()), p025=float(lo), p975=float(hi), site_win_rate=float((diff > 0).mean()),
        case_fraction_spearman=float(spearmanr(diff, fractions).statistic) if with_spearman else np.nan,
    )


def summarize(pred):
    assert set(pred[["cohort", "variant"]].itertuples(index=False, name=None)) == set(PANELS)
    panels = {key: panel_summary(pred[(pred.cohort == key[0]) & (pred.variant == key[1])], *key) for key in PANELS}
    mdd = panels["MDD", "nogsr"][1]
    r_star = max(("R3", "R4"), key=lambda rep: mdd[rep, "M0"].mean())
    pairs = []
    for panel in panels.values():
        pairs.append(comparison(panel, "H1", (r_star, "M0"), ("R1", "M0")))
        for rep in REPRESENTATIONS:
            for method in ("L1", "L3"):
                pairs.append(comparison(panel, "H2", (rep, method), (rep, "M0")))
        for method in ("M0", "L3"):
            pairs.append(comparison(panel, "H3", ("R4", method), ("R3", method), with_spearman=True))
    rows = [row for panel in panels.values() for row in panel[0]]
    return pd.DataFrame(rows), pd.DataFrame(pairs), r_star


def markdown(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *rows])


def diff_cell(row):
    return f"{row.mean_diff:+.4f} [{row.p025:+.4f}, {row.p975:+.4f}]"


def render(auc, comparisons, r_star):
    means = auc[auc.site.eq("mean_within_site")].set_index(["cohort", "variant", "representation", "method"])
    primary = comparisons.set_index(["cohort", "variant"]).loc[list(PRIMARY)].reset_index()
    h1 = primary[primary.hypothesis.eq("H1")]
    if h1.mean_diff.ge(.02).all() and h1.mean_diff.ge(.03).any() and h1.p025.gt(0).sum() >= 2:
        verdict = "表示层有空间"
    elif h1.mean_diff.lt(.01).all():
        verdict = "表示层也没有空间"
    else:
        verdict = "不确定"
    timing = json.loads((OUT / "timing.json").read_text())
    run = json.loads((OUT / "run_timing.json").read_text())
    lines = [
        "# T22 表示 × 站点处理",
        f"在 ABIDE-I {timing['site']} 站点计时 {timing['seconds']/60:.2f} 分钟，"
        f"预估全量 {timing['estimated_seconds']/3600:.2f} 小时。"
        f"正式拟合 {run['completed']} 个外层组合，用时 {run['seconds']/60:.2f} 分钟。",
        "区间为每个测试站点按类别分层重抽被试 1,000 次所得的第 2.5 和 97.5 百分位数。"
        "配对差共用同一重抽，先计算各站点 AUC 差，再取站点等权平均。"
        "区间只反映测试被试抽样波动，不反映站点抽样，不是置信区间。",
        "## 留一站点的站点内 AUC",
        markdown(["表示", "处理", *(f"{a} {b}" for a, b in PANELS)], [
            [rep, method, *(f"{means.loc[(cohort, variant, rep, method), 'auc']:.4f}" for cohort, variant in PANELS)]
            for rep, method in CONFIGURATIONS
        ]),
        "## H1 表示层有空间",
        f"{verdict}。以 MDD nogsr 上 M0 的站点内平均 AUC 选择 {r_star} 为 R*，三队列使用同一个表示。"
        "gsr 结果只作描述。",
        markdown(["队列", "版本", "R* + M0 − R1 + M0", "站点胜率"], [
            [r.cohort, r.variant, diff_cell(r), f"{r.site_win_rate:.1%}"]
            for r in comparisons[comparisons.hypothesis.eq("H1")].itertuples()
        ]),
        "## H2 站点处理",
    ]
    for cohort, variant in PANELS:
        sub = comparisons[(comparisons.hypothesis == "H2") & (comparisons.cohort == cohort) &
                          (comparisons.variant == variant)].set_index(["a_representation", "a_method"])
        lines.extend([f"### {cohort} {variant}", markdown(
            ["表示", "L1 − M0", "站点胜率", "L3 − M0", "站点胜率"],
            [[rep, *(item for method in ("L1", "L3")
                     for item in (diff_cell(sub.loc[rep, method]), f"{sub.loc[(rep, method), 'site_win_rate']:.1%}"))]
             for rep in REPRESENTATIONS],
        )])
    h2 = primary[(primary.hypothesis == "H2") & (primary.a_representation == r_star)]
    for method in ("L1", "L3"):
        values = h2[h2.a_method.eq(method)]
        if values.mean_diff.ge(.02).any() and values.p025.gt(0).sum() >= 2:
            lines.append(f"{r_star} 上 {method} 达到 H2 的单独报告条件。")

    lines.extend([
        "## H3 逐站点重中心化",
        "相关系数为各测试站点的 R4 − R3 AUC 差与该站病例比例之间的 Spearman 相关。",
        markdown(["队列", "版本", "站点处理", "R4 − R3", "站点胜率", "Spearman ρ"], [
            [r.cohort, r.variant, r.a_method, diff_cell(r), f"{r.site_win_rate:.1%}", f"{r.case_fraction_spearman:+.3f}"]
            for r in comparisons[comparisons.hypothesis.eq("H3")].itertuples()
        ]),
        "## H4 合并指标",
        "中心化在每个测试站点内从原始 logit 减去该站均值。M0 的平衡准确率使用原始预测概率的 0.5 阈值。",
    ])
    for cohort, variant in PANELS:
        pooled = auc[(auc.site == "pooled") & (auc.cohort == cohort) & (auc.variant == variant)]
        lines.extend([f"### {cohort} {variant}", markdown(
            ["表示", "站点处理", "原始合并 AUC", "站点中心化合并 AUC", "平衡准确率（M0）"],
            [[r.representation, r.method, f"{r.auc:.4f}", f"{r.auc_centered:.4f}",
              f"{r.balanced_accuracy:.4f}" if r.method == "M0" else "—"] for r in pooled.itertuples()],
        )])
    return "\n\n".join(lines) + "\n"


def main():
    predictions = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
    with threadpool_limits(limits=1):
        auc, comparisons, r_star = summarize(predictions)
    auc.to_csv(OUT / "summary_auc.csv", index=False)
    comparisons.to_csv(OUT / "summary_paired.csv", index=False)
    (OUT / "report.md").write_text(render(auc, comparisons, r_star))
    print(f"COMPLETE T22 report auc_rows={len(auc)} paired_rows={len(comparisons)} R*={r_star}", flush=True)


if __name__ == "__main__":
    main()
