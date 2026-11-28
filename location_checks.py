"""Run the T32 checks and the fixed-C fits authorized in section 7."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import sampling_null_and_location as t31
import threshold_analysis as threshold
import ts_subspace as ts


OUT = Path("outputs/T32")
T31 = Path("outputs/T31/summary_location.csv")
OOS = Path("outputs/thresholds/summary_default_vs_oos.csv")
P3 = Path("outputs/thresholds/summary_threshold_check.csv")
E3 = Path("outputs/E3/summary_prediction_interval.csv")
T25 = Path("outputs/T25/predictions.csv")
CENTERING_T31 = T31.with_name("summary_centering.csv")
METHODS = ("B", "TS-P", "SL-P", "SLc-P", "RND-P")
PAIRS = {"MDD": (("COI", "KUT"), ("COI", "UTO"), ("KUT", "UTO")),
         "SZ": (("KUT", "SWA"), ("KUT", "UTO"), ("SWA", "UTO"))}


def checked_location():
    location, reference, ceilings, e3 = (
        pd.read_csv(path, float_precision="round_trip").set_index(["cohort", "site"]).sort_index()
        for path in (T31, OOS, P3, E3)
    )
    assert location.index.is_unique
    assert location.groupby(level="cohort").size().to_dict() == {"ABIDE-I": 17, "MDD": 6, "SZ": 4}
    for other in (reference, ceilings, e3):
        pd.testing.assert_index_equal(location.index, other.index)
    difference = (location[["auc", "ba_oos"]] - reference[["auc", "ba_oos"]]).abs().max()
    np.testing.assert_allclose(difference, 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(location.auc, e3.actual, atol=1e-12, rtol=0)
    np.testing.assert_allclose(location.ba_oos, ceilings.ba_global, atol=1e-12, rtol=0)
    return location.join(ceilings[["ba_insample", "ba_localcv"]]).reset_index(), difference.to_dict()


def decomposition(location):
    rows = []
    for cohort, panel in (("overall", location), *location.groupby("cohort")):
        for source in ("ba_insample", "ba_localcv"):
            ba, ceiling = panel.ba_oos, panel[source]
            loss = ceiling - ba
            covariance = ((ceiling - ceiling.mean()) * (loss - loss.mean())).mean()
            variances = [values.var(ddof=0) for values in (ba, ceiling, loss)]
            var_ba, var_ceiling, var_loss = variances
            np.testing.assert_allclose(var_ba, var_ceiling + var_loss - 2 * covariance, atol=1e-14, rtol=0)
            rows.append(dict(cohort=cohort, n_sites=len(panel), ceiling=source,
                             sd_ba=np.sqrt(var_ba), sd_ceiling=np.sqrt(var_ceiling), sd_loss=np.sqrt(var_loss),
                             var_ba=var_ba, var_ceiling=var_ceiling, var_loss=var_loss,
                             cov_ceiling_loss=covariance, minus_two_cov=-2 * covariance))
    return pd.DataFrame(rows)


def r_squared(y, *predictors):
    design = np.column_stack((np.ones(len(y)), *predictors))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    return 1 - np.sum((y - design @ coefficients) ** 2) / np.sum((y - y.mean()) ** 2)


def regressions(location):
    rows = []
    for cohort, panel in (("overall", location), ("ABIDE-I", location.query("cohort == 'ABIDE-I'"))):
        for outcome in ("ba_oos", "specificity_oos", "sensitivity_oos"):
            x = panel.relative_location
            if outcome == "ba_oos":
                x = x.abs()
            y = panel[outcome].to_numpy()
            rows.append(dict(cohort=cohort, n_sites=len(panel), outcome=outcome,
                             r2_auc=r_squared(y, panel.auc), r2_location=r_squared(y, x),
                             r2_both=r_squared(y, panel.auc, x)))
    return pd.DataFrame(rows)


def projection_dispersion():
    predictions = pd.read_csv(T25, usecols=["cohort", "site", "subject_id", "label", "method", "seed", "score"])
    keys = ["site", "subject_id", "label"]
    rows = []
    for cohort in ("MDD", "SZ"):
        panel = predictions.loc[predictions.cohort.eq(cohort)]
        baseline = panel.loc[panel.method.eq("B")].set_index(keys).sort_index()
        assert baseline.index.is_unique
        for method in METHODS:
            group = panel.loc[panel.method.eq(method)]
            seeds = range(10) if method == "RND-P" else (0,)
            assert sorted(group.seed.unique()) == list(seeds)
            for _, scores in group.groupby("seed"):
                pd.testing.assert_index_equal(scores.set_index(keys).sort_index().index, baseline.index)
            scores = group.groupby(keys).score.mean()
            means, within = [], []
            for _, site in scores.groupby(level="site"):
                case, control = (site.xs(label, level="label") for label in (1, 0))
                means.append(control.mean())
                ss = np.sum((case - case.mean()) ** 2) + np.sum((control - control.mean()) ** 2)
                within.append(np.sqrt(ss / (len(case) + len(control) - 2)))
            sd, mean_within = np.std(means), np.mean(within)
            rows.append(dict(cohort=cohort, method=method, n_sites=len(means),
                             sd_control_means=sd, mean_within_pooled_sd=mean_within, ratio=sd / mean_within))
    result = pd.DataFrame(rows)
    baseline_ratios = result.loc[result.method.eq("B")].set_index("cohort").ratio
    result["relative_to_b"] = result.ratio / result.cohort.map(baseline_ratios)
    return result


def refit_outer(location):
    rows, logits, srpbs = [], [], {}
    with threadpool_limits(1), Parallel(n_jobs=t31.WORKERS) as pool:
        for cohort, variant in t31.power.PANELS:
            table, prep, _ = t31.F.prepare_cohort(cohort, variant)
            y, sites = table.label.to_numpy(), table.site.to_numpy()
            folds = pool(delayed(t31.original_fold)(cohort, prep, y, sites, site)
                         for site in sorted(set(sites)))
            for fold in folds:
                row = t31.location_row(fold)
                panel = table.loc[table.site.eq(fold["site"]), ["subject_id", "site", "label"]]
                np.testing.assert_array_equal(panel.label, fold["y"])
                logits.append(panel.assign(cohort=cohort, logit=fold["z"], oos_threshold=fold["threshold"],
                                           local_controls_threshold=row.get("local_controls_threshold", np.nan)))
                rows.append(row)
            if cohort in PAIRS:
                srpbs[cohort] = table, {key: prep[key] for key in ("corr", "log_corr")}
            del prep
            print(f"T32 {cohort} 重算 {len(folds)} 个外层站点", flush=True)
    keys = ["cohort", "site"]
    reference = location.set_index(keys).sort_index()
    actual = pd.DataFrame(rows).set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index, reference.index)
    columns = ["auc", "ba_oos", "oos_threshold", "relative_location", "local_controls_threshold",
               "n_case", "n_control"]
    np.testing.assert_allclose(actual[columns], reference[columns], atol=1e-12, rtol=0)
    difference = (actual[["auc", "ba_oos"]] - reference[["auc", "ba_oos"]]).abs().max().to_dict()
    return pd.concat(logits, ignore_index=True), srpbs, difference


def pooled_sd(case, control):
    dof = np.array([len(case) - 1, len(control) - 1])
    return np.sqrt(dof @ [case.var(ddof=1), control.var(ddof=1)] / dof.sum())


def pair_shifts(srpbs):
    primary, _ = ts.traveler_rows()
    kept_roi = np.load(ts.ROI)
    rows = []
    with threadpool_limits(1), Parallel(n_jobs=ts.WORKERS, prefer="threads") as pool:
        traveler_corr, _ = ts.prepare(primary.run_id, ts.TS_NOGSR, kept_roi, pool)
        for cohort, pairs in PAIRS.items():
            table, prep = srpbs[cohort]
            y, sites = table.label.to_numpy(), table.site.to_numpy()
            for first, second in pairs:
                held = first, second
                model, x, train, target = threshold.fit_layer(prep, y, sites, held)
                np.testing.assert_array_equal(train, np.flatnonzero(~np.isin(sites, held)))
                np.testing.assert_array_equal(target, np.flatnonzero(np.isin(sites, held)))
                ref = ts.reference(prep["log_corr"], train)
                keys, vectors, _ = ts.units(primary, ts.map_tangent(traveler_corr, ref, pool), "site")
                fit = ts.additive(keys, vectors, "site")
                effects = dict(zip(fit.sites, fit.site_effect))
                weight = model[-1].coef_.ravel() / model[0].scale_
                predicted = weight @ (effects[first] - effects[second])
                z = model.decision_function(x)
                blocks = [(z[(sites[target] == site) & (y[target] == 1)],
                           z[(sites[target] == site) & (y[target] == 0)]) for site in held]
                observed = blocks[0][1].mean() - blocks[1][1].mean()
                scale = np.mean([pooled_sd(case, control) for case, control in blocks])
                rows.append(dict(cohort=cohort, site_k=first, site_l=second,
                                 n_train=len(train), n_test_k=len(blocks[0][0]) + len(blocks[0][1]),
                                 n_test_l=len(blocks[1][0]) + len(blocks[1][1]),
                                 mean_within_pooled_sd=scale, predicted_shift=predicted / scale,
                                 observed_shift=observed / scale, ratio=predicted / observed,
                                 abs_ratio=abs(predicted / observed), same_sign=predicted * observed > 0))
                print(f"T32 B2 {cohort} {first}–{second} 完成", flush=True)
    return pd.DataFrame(rows)


def centering_draws(logits):
    rows = []
    for (cohort, site), scores in logits.groupby(["cohort", "site"]):
        if scores.local_controls_threshold.isna().all():
            continue
        y, z = scores.label.to_numpy(), scores.logit.to_numpy()
        cutoff = scores.local_controls_threshold.iloc[0]
        for draw, (calibration, evaluate) in enumerate(t31.control_splits(y)):
            assert y[calibration].size == t31.K and not y[calibration].any() and not evaluate[calibration].any()
            assert evaluate.sum() == len(y) - t31.K and evaluate[y == 1].all()
            evaluated_y, centered = y[evaluate], z[evaluate] - z[calibration].mean()
            ba, sensitivity, specificity = t31.operating(evaluated_y, centered, cutoff)
            case, control = centered[evaluated_y == 1], centered[evaluated_y == 0]
            rows.append(dict(cohort=cohort, site=site, draw=draw, ba=ba, sensitivity=sensitivity,
                             specificity=specificity, relative_location=(control.mean() - cutoff) / pooled_sd(case, control)))
    return pd.DataFrame(rows)


def centering_summary(location, draws):
    archived = pd.read_csv(CENTERING_T31).query("method == 'local_controls'").set_index("cohort")
    stats, positions = [], []
    metrics = ["ba", "sensitivity", "specificity"]
    for cohort, panel in location.groupby("cohort"):
        eligible = panel.loc[panel.local_controls_threshold.notna()]
        samples = draws.loc[draws.cohort.eq(cohort)]
        base = t31.statistic_row(eligible, "oos")
        old = archived.loc[cohort]
        expected = eligible.set_index("site")[[f"{m}_local_controls" for m in metrics]].sort_index()
        by_site = samples.groupby("site")[metrics].mean()
        pd.testing.assert_index_equal(by_site.index, expected.index)
        np.testing.assert_allclose(by_site, expected, rtol=0, atol=1e-12)
        n_sites = len(eligible)
        assert old.n_sites == n_sites and samples.groupby("draw").size().tolist() == [n_sites] * t31.CONTROL_DRAWS
        by_draw = samples.groupby("draw")
        avg = by_draw[metrics].mean().mean()
        sd = by_draw[metrics].std(ddof=0).mean()
        sd_ba_old = by_site.ba.std(ddof=0)
        sd_ba_oos = eligible.ba_oos.std(ddof=0)
        delta = avg.ba - base["ba"]
        drop_sens = 1 - sd.sensitivity / base["sd_sensitivity"]
        drop_spec = 1 - sd.specificity / base["sd_specificity"]
        noise = samples.groupby("site").specificity.std(ddof=0).mean()
        stats.extend([
            dict(cohort=cohort, method="oos_matched", **base, sd_ba=sd_ba_oos),
            dict(cohort=cohort, method="centered_T31", n_sites=n_sites, **old[metrics].to_dict(), sd_ba=sd_ba_old,
                 sd_sensitivity=old.sd_sensitivity, sd_specificity=old.sd_specificity),
            dict(cohort=cohort, method="centered_per_draw", n_sites=n_sites, **avg.to_dict(), sd_ba=sd.ba,
                 sd_sensitivity=sd.sensitivity, sd_specificity=sd.specificity, delta_ba=delta,
                 sensitivity_sd_reduction=drop_sens, specificity_sd_reduction=drop_spec,
                 mean_site_specificity_draw_sd=noise, improves=delta >= -.01 and min(drop_sens, drop_spec) >= .30),
        ])
        for method, data in (("oos_all", panel), ("oos_matched", eligible)):
            values = data.relative_location
            positions.append(dict(cohort=cohort, method=method, n_sites=len(data),
                                  sd=values.std(ddof=0), minimum=values.min(), maximum=values.max()))
        values = by_draw.relative_location
        positions.append(dict(cohort=cohort, method="centered_per_draw", n_sites=n_sites,
                              sd=values.std(ddof=0).mean(), minimum=values.min().mean(), maximum=values.max().mean()))
    return pd.DataFrame(stats), pd.DataFrame(positions)


def markdown(frame):
    header = "| " + " | ".join(frame.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    body = ["| " + " | ".join("—" if pd.isna(v) else f"{v:.5f}" if isinstance(v, float) else str(v)
                              for v in row) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *body])


def report(location, ba, regression, projections, positions, shifts, centered, difference):
    pooled_ba = ba.query("cohort == 'overall'")
    pooled_r2 = regression.query("cohort == 'overall' and outcome == 'ba_oos'").iloc[0]
    if pooled_r2.r2_location > pooled_r2.r2_auc and (pooled_ba.var_loss > pooled_ba.var_ceiling).all():
        a = "判定差异主要来自位置"
    elif pooled_r2.r2_location < pooled_r2.r2_auc and (pooled_ba.var_loss < pooled_ba.var_ceiling).all():
        a = "主要来自排序"
    else:
        a = "两者都有"
    same = shifts.same_sign.sum()
    median_ratio = shifts.abs_ratio.median()
    if same >= 5 and median_ratio >= .5:
        b2 = "旅行被试偏差能解释站点平移"
    elif same <= 3:
        b2 = "不能解释"
    else:
        b2 = "部分"
    per_draw = centered.loc[centered.method.eq("centered_per_draw")]
    improved = per_draw.loc[per_draw.improves.eq(True), "cohort"].tolist()
    c = "去掉位置可改善判定" if len(improved) >= 2 else "部分" if improved else "不改善"
    small_cohorts = location.query("cohort != 'ABIDE-I'")[[
        "cohort", "site", "auc", "relative_location", "ba_oos", "sensitivity_oos", "specificity_oos",
        "ba_insample", "ba_localcv",
    ]]
    sections = [
        "# T32 位置主线核查（事后分析）",
        "## 输入核对",
        f"用重算的外层 logit 和站外阈值逐站核对 T31 的 27 次评估。AUC 和站外阈值 BA 的最大绝对差分别为 "
        f"{difference['auc']:.3g} 和 {difference['ba_oos']:.3g}。",
        "## A 判定差异分解",
        f"按第 5 节判为「{a}」。全部 27 站的位置单变量、AUC 单变量及联合回归的站外 BA R² 分别为 "
        f"{pooled_r2.r2_location:.5f}、{pooled_r2.r2_auc:.5f}、{pooled_r2.r2_both:.5f}。"
        f"两种排序上限的方差分别为 {pooled_ba.var_ceiling.iloc[0]:.5f} 和 {pooled_ba.var_ceiling.iloc[1]:.5f}，"
        f"对应的位置损失方差为 {pooled_ba.var_loss.iloc[0]:.5f} 和 {pooled_ba.var_loss.iloc[1]:.5f}。",
        "站点等权，标准差和方差均使用总体口径。位置损失为排序上限减去站外 BA。方差分解的协方差项为 −2Cov。",
        markdown(ba),
        "站外 BA 的位置变量取绝对值。敏感度和特异度使用带符号的位置变量。",
        markdown(regression),
        "MDD 和 SZ 的逐站数值如下。",
        markdown(small_cohorts),
        "## A2 相对位置的站间离散",
        "相对位置为同一外层折内的对照均值减去该折阈值，再除以站内两类合并标准差。原始站外阈值分别列全站点与同批合格站点。"
        "本地对照居中使用每次抽取的评估被试计算对照均值和站内标准差。站间标准差取总体口径。"
        "居中后的最小值、最大值和标准差均先逐次在各站间计算，再对 50 次取平均。",
        markdown(positions),
        "## B1 扫描仪投影前后的位置离散",
        "按第 7 节仅作描述。各留出站点的 logit 来自不同的外层模型，模型的截距和尺度不同，跨站对照均值标准差混入了模型差异。"
        "T31 的跨折位置离散同样受此限制。",
        "RND-P 先对同一被试的 10 个种子分数取平均。"
        "比值以对照均值的站间总体标准差为分子，以站内两类合并标准差的站点等权均值为分母。",
        markdown(projections),
        "## B2 预测平移与实测平移",
        f"按第 5 节判为「{b2}」。6 对中 {same} 对同号，绝对比值中位数为 {median_ratio:.3f}。"
        "差值方向为站点 k 减站点 l，预测及实测平移均用同一对两站的平均站内合并标准差缩放。",
        markdown(shifts[["cohort", "site_k", "site_l", "predicted_shift", "observed_shift", "ratio", "abs_ratio", "same_sign"]]),
        "## C 居中结果逐次计算",
        f"按第 5 节判为「{c}」。达标队列为{'、'.join(improved) if improved else '无'}。"
        "每次抽取 15 名本地对照，评估排除这 15 人。以 T31 同批合格站点的站外阈值作基线。"
        "T31 先对每站的 50 次抽取取平均，再算站间标准差。逐次口径先算每次的站点平均和站间标准差，再对 50 次取平均。"
        "部署估计噪声为每站的特异度在 50 次抽取间的总体标准差，再对站点等权平均。",
        markdown(centered[["cohort", "method", "n_sites", "ba", "sensitivity", "specificity", "sd_ba", "sd_sensitivity", "sd_specificity"]]),
        markdown(per_draw[["cohort", "delta_ba", "sensitivity_sd_reduction", "specificity_sd_reduction", "mean_site_specificity_draw_sd"]]),
    ]
    return "\n\n".join(sections) + "\n"


def finish(location, logits, srpbs, difference, archived_difference, started, reused_logits=False):
    draws = centering_draws(logits)
    centered, positions = centering_summary(location, draws)
    shifts = pair_shifts(srpbs)
    ba, regression, projections = (pd.read_csv(OUT / f"summary_{name}.csv") for name in
                                    ("ba_decomposition", "regression", "projection_location"))
    paths = (T31, CENTERING_T31, OOS, P3, E3, T25, Path(__file__), Path(t31.__file__),
             Path(threshold.__file__), Path(ts.__file__), Path(t31.F.__file__), ts.TS_RUNS, ts.ROI,
             t31.F.ABIDE_SUBJECTS, t31.F.SRPBS_SUBJECTS, Path("docs/tasks/T32_location_checks.md"))
    config = dict(C=threshold.C, checked_sites=len(location), input_max_abs_difference=difference,
                  archived_max_abs_difference=archived_difference, completed=["A", "A2", "B1", "B2", "C"],
                  loso_outer_folds=len(location), double_held_fits=len(shifts), control_draws=t31.CONTROL_DRAWS,
                  resumed_from_checked_logits=reused_logits,
                  local_controls=t31.K, seed=t31.SEED, outer_workers=t31.WORKERS, traveler_workers=ts.WORKERS,
                  random_projection_seeds=list(range(10)), site_variance_ddof=0,
                  sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    for name, frame in (("relative_location", positions), ("pair_shift", shifts), ("centering_per_draw", centered)):
        frame.to_csv(OUT / f"summary_{name}.csv", index=False)
    draws.to_csv(OUT / "centering_draws.csv", index=False)
    (OUT / "report.md").write_text(report(location, ba, regression, projections, positions, shifts, centered, difference), encoding="utf-8")
    config["runtime_seconds"] = perf_counter() - started
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"T32 A2、B2、C 完成，耗时 {config['runtime_seconds']:.2f} 秒。")


def main():
    started = perf_counter()
    print("T32 开始", flush=True)
    location, archived_difference = checked_location()
    logits, srpbs, difference = refit_outer(location)
    OUT.mkdir(exist_ok=True)
    logits.to_csv(OUT / "outer_logits.csv", index=False)
    print("T32 重算的 27 个外层站点通过输入核对", flush=True)
    finish(location, logits, srpbs, difference, archived_difference, started)


if __name__ == "__main__":
    main()
