"""Reanalyse the saved T32 outer scores with midpoint and matched-subset metrics."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import linregress
from sklearn.metrics import roc_auc_score

import location_checks as t32
import sampling_null_and_location as t31


OUT = Path("outputs/T33")
LOGITS = t32.OUT / "outer_logits.csv"
ARCHIVED_DRAWS = t32.OUT / "centering_draws.csv"
KEYS = ["cohort", "site", "draw"]
METRICS = ["ba", "sensitivity", "specificity"]
POSITIONS = ["midpoint_location", "dprime_half", "control_location"]


def replay_draws(logits):
    rows = []
    for (cohort, site), panel in logits.groupby(["cohort", "site"], sort=True):
        if panel.local_controls_threshold.isna().all():
            continue
        labels, scores = panel.label.to_numpy(), panel.logit.to_numpy()
        oos, local = (panel[column].unique().item() for column in ["oos_threshold", "local_controls_threshold"])
        for draw, (calibration, keep) in enumerate(t31.control_splits(labels)):
            assert len(calibration) == t31.K and not labels[calibration].any() and not keep[calibration].any()
            y, z = labels[keep], scores[keep]
            shift = scores[calibration].mean()
            for method, values in (("oos", t31.operating(y, z, oos)),
                                   ("centered", t31.operating(y, z - shift, local))):
                rows.append(dict(cohort=cohort, site=site, draw=draw, method=method, **dict(zip(METRICS, values))))
    return pd.DataFrame(rows)


def check_replay(draws, archived):
    actual = draws.loc[draws.method.eq("centered")].set_index(KEYS).sort_index()
    expected = archived.set_index(KEYS).sort_index()
    assert actual.index.is_unique
    pd.testing.assert_index_equal(actual.index, expected.index)
    metrics = ["sensitivity", "specificity"]
    difference = (actual[metrics] - expected[metrics]).abs().max(skipna=False)
    assert (difference < 1e-12).all(), f"T32 抽取核对未通过。最大绝对差 {difference.to_dict()}"
    return difference.to_dict()


def midpoint(logits):
    rows = []
    for (cohort, site), panel in logits.groupby(["cohort", "site"], sort=True):
        y, z = panel.label.to_numpy(), panel.logit.to_numpy()
        threshold = panel.oos_threshold.unique().item()
        case, control = z[y == 1], z[y == 0]
        s = t32.pooled_sd(case, control)
        middle = (case.mean() + control.mean()) / 2
        x = (middle - threshold) / s
        d_half = (case.mean() - control.mean()) / (2 * s)
        loss = ndtr(d_half) - (ndtr(d_half - x) + ndtr(d_half + x)) / 2
        ba, sensitivity, specificity = t31.operating(y, z, threshold)
        rows.append(dict(cohort=cohort, site=site, midpoint_location=x, dprime_half=d_half,
                         control_location=(control.mean() - threshold) / s, auc=roc_auc_score(y, z), ba=ba,
                         location_loss=loss, sensitivity=sensitivity, specificity=specificity))
    return pd.DataFrame(rows)


def midpoint_summary(sites):
    rows = []
    for cohort, panel in sites.groupby("cohort"):
        sample = panel[POSITIONS].std(ddof=1)
        population = panel[POSITIONS].std(ddof=0)
        rows.append(dict(cohort=cohort, n_sites=len(panel), mean_location_loss=panel.location_loss.mean(),
                         **{f"sample_sd_{name}": sample[name] for name in POSITIONS},
                         **{f"population_sd_{name}": population[name] for name in POSITIONS},
                         approx_centered_midpoint_sd=np.sqrt(sample.dprime_half ** 2 + 1 / t31.K)))
    return pd.DataFrame(rows)


def subset_summary(draws, sites):
    rows = []
    for cohort, panel in draws.groupby("cohort"):
        n_sites = panel.site.nunique()
        baseline_sites = sites.loc[sites.cohort.eq(cohort) & sites.site.isin(panel.site)]
        full = dict(**baseline_sites[METRICS].mean().to_dict(),
                    **{f"sd_{m}": baseline_sites[m].std(ddof=0) for m in METRICS})
        matched = {}
        for method, samples in panel.groupby("method"):
            by_draw = samples.groupby("draw")[METRICS]
            mean, sd = by_draw.mean().mean(), by_draw.std(ddof=0).mean()
            noise = samples.groupby("site").specificity.std(ddof=0).mean()
            matched[method] = dict(**mean.to_dict(), **{f"sd_{m}": sd[m] for m in METRICS},
                                   mean_site_specificity_draw_sd=noise)
        centered = matched["centered"]
        for comparison, baseline in (("same_subset", matched["oos"]), ("T32_C", full)):
            delta = centered["ba"] - baseline["ba"]
            drop_sens = 1 - centered["sd_sensitivity"] / baseline["sd_sensitivity"]
            drop_spec = 1 - centered["sd_specificity"] / baseline["sd_specificity"]
            rows.extend([
                dict(cohort=cohort, comparison=comparison, method="oos", n_sites=n_sites, **baseline),
                dict(cohort=cohort, comparison=comparison, method="centered", n_sites=n_sites, **centered,
                     delta_ba=delta, sensitivity_sd_reduction=drop_sens, specificity_sd_reduction=drop_spec,
                     improves=delta >= -.01 and min(drop_sens, drop_spec) >= .30),
            ])
    return pd.DataFrame(rows)


def verdict(comparison):
    passed = int(comparison.improves.eq(True).sum())
    if passed >= 2:
        result = "去掉位置可改善判定"
    elif passed:
        result = "部分"
    else:
        result = "不改善"
    return f"{passed} 个队列达标，判为「{result}」"


def report(sites, cohorts, subset, difference, n_draws):
    auc = linregress(sites.auc, sites.ba)
    location = linregress(sites.midpoint_location.abs(), sites.ba)
    residual = sites.ba - (auc.intercept + auc.slope * sites.auc)
    correlation = np.corrcoef(sites.location_loss, residual)[0, 1]
    changes = subset.loc[subset.method.eq("centered")]
    top = sites.nlargest(5, "location_loss")[["cohort", "site", "midpoint_location", "dprime_half", "location_loss"]]
    sections = [
        "# T33 中点位置、位置损失与同子集基线（事后分析）",
        "## 输入核对",
        f"按 T32 C 的种子、站内顺序和抽取顺序复现 {n_draws} 次站点抽取。"
        f"居中后敏感度和特异度相对 T32 存档的最大绝对差分别为 {difference['sensitivity']:.3g} 和 {difference['specificity']:.3g}。",
        "## A 中点位置与位置损失",
        "站内标准差按两类的组内自由度合并。下表列站间样本和总体标准差。"
        "居中后的近似标准差用 d′/2 的站间样本标准差和 k = 15 计算，与居中前的中点位置样本标准差并列。",
        t32.markdown(cohorts),
        f"27 次评估中，站外阈值 BA 对 |x| 的单变量回归 R² 为 {location.rvalue ** 2:.5f}，"
        f"对站内 AUC 的单变量回归 R² 为 {auc.rvalue ** 2:.5f}。"
        f"双正态位置损失与后一回归残差的 Pearson 相关为 {correlation:.5f}。",
        "双正态位置损失最大的五次站点评估如下。",
        t32.markdown(top),
        "## B 同子集基线下的居中比较",
        "每次抽取排除 15 名校准对照，两个阈值共用这一批剩余被试。每次先对合格站点计算均值和总体标准差，再对 50 次取平均。"
        "特异度的抽取间波动先按站取总体标准差，再对站点等权平均。T32 C 的站外阈值使用同批合格站点的全部被试。",
        f"按 T31/T32 的规则，同子集口径下有 {verdict(changes.loc[changes.comparison.eq('same_subset')])}。"
        f"T32 C 口径下有 {verdict(changes.loc[changes.comparison.eq('T32_C')])}。",
        t32.markdown(subset[["cohort", "comparison", "method", "n_sites", *METRICS, "sd_ba", "sd_sensitivity",
                             "sd_specificity", "mean_site_specificity_draw_sd"]]),
        t32.markdown(changes[["cohort", "comparison", "delta_ba", "sensitivity_sd_reduction",
                              "specificity_sd_reduction", "improves"]]),
    ]
    return "\n\n".join(sections) + "\n"


def main():
    started = perf_counter()
    print("T33 开始", flush=True)
    logits = pd.read_csv(LOGITS, float_precision="round_trip")
    assert not logits.duplicated(["cohort", "subject_id"]).any()
    assert logits.groupby(["cohort", "site"]).ngroups == 27
    archived = pd.read_csv(ARCHIVED_DRAWS, float_precision="round_trip")
    draws = replay_draws(logits)
    difference = check_replay(draws, archived)
    sites = midpoint(logits)
    cohorts, subset = midpoint_summary(sites), subset_summary(draws, sites)
    OUT.mkdir(exist_ok=True)
    sites.drop(columns=["sensitivity", "specificity"]).to_csv(OUT / "summary_midpoint.csv", index=False)
    cohorts.to_csv(OUT / "summary_midpoint_cohort.csv", index=False)
    subset.to_csv(OUT / "summary_same_subset.csv", index=False)
    (OUT / "report.md").write_text(report(sites, cohorts, subset, difference, len(archived)), encoding="utf-8")
    paths = (LOGITS, ARCHIVED_DRAWS, Path(__file__), Path(t32.__file__), Path(t31.__file__),
             Path("docs/tasks/T33_midpoint_and_same_subset.md"))
    config = dict(seed=t31.SEED, local_controls=t31.K, draws=t31.CONTROL_DRAWS, n_sites=len(sites),
                  checked_site_draws=len(archived), check_max_abs_difference=difference,
                  check_tolerance=1e-12, approximate_midpoint_sd_ddof=1, draw_sd_ddof=0, training_runs=0,
                  sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                  runtime_seconds=perf_counter() - started)
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"T33 完成，核对 {len(archived)} 次站点抽取，耗时 {config['runtime_seconds']:.2f} 秒。")


if __name__ == "__main__":
    main()
