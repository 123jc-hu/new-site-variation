"""T47 按被试划分与留一站点：合并 AUC 的差来自哪类被试对（docs/tasks/T47_split_scheme_comparison.md）。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import harmonization_decomposition as H
import random_split_combat as T46
import representation_factorial as F
import representation_factorial_report as R

OUT = Path("outputs/T47")
SPEC = Path("docs/tasks/T47_split_scheme_comparison.md")
SPEC_SHA = "84abf6ae7849354c02828aef9e2c7362aed030b431a7e48f4acd8aec6e4ed9ce"  # 判据固定时的值，见开发日志
COHORTS = H.MAIN + H.REPLICATION
SCHEMES = ("R10", "RK")
SEEDS = T46.SEEDS
C, WORKERS = .001, 4
PARTS = ("pooled", "within_pairs", "pi_gap", "mean_within", "centered")


def folds(table, seed, scheme):
    if scheme == "R10":
        return T46.splits(table, seed)
    strata = table.site + ":" + table.label.astype(str)
    result = list(StratifiedKFold(table.site.nunique(), shuffle=True, random_state=seed).split(table, strata))
    assert np.array_equal(np.sort(np.concatenate([test for _, test in result])), np.arange(len(table)))
    assert all(not set(train) & set(test) for train, test in result)
    return result


def fit_fold(corr, log_corr, y, train, test):
    """T43 B0 / T46 N 的同一流程。"""
    started = perf_counter()
    with threadpool_limits(1):
        x = F.tangent(corr[np.r_[train, test]], log_corr[train].mean(axis=0))
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(x[:len(train)], y[train])
        z = model.decision_function(x[len(train):])
    return z, perf_counter() - started


def job(corr, log_corr, y, scheme, seed, k, train, test):
    return scheme, seed, k, test, *fit_fold(corr, log_corr, y, train, test)


def aligned(table, frame):
    frame = frame.set_index("subject_id").loc[table.subject_id]
    assert len(frame) == len(table)
    assert np.array_equal(frame.site, table.site) and np.array_equal(frame.label, table.label)
    return frame.score.to_numpy()


def stored_loso(cohort, table):
    path = H.OUT / ("predictions_abide2.csv" if cohort == "ABIDE-II" else "predictions.csv")
    saved = pd.read_csv(path, float_precision="round_trip")
    return aligned(table, saved[saved.cohort.eq(cohort) & saved.arm.eq("B0") & saved.kind.eq("loso")])


def stored_r10(table):
    saved = pd.read_csv(T46.OUT / "predictions.csv", float_precision="round_trip")
    return {seed: aligned(table, saved[saved.arm.eq("N") & saved.seed.eq(seed)]) for seed in SEEDS}


def metrics(y, z, s):
    row = H.decomposition(y, z, s)
    within = np.mean([roc_auc_score(y[s == a], z[s == a]) for a in np.unique(s)])
    return dict(**row, gap=row["cross_pairs_auc"] - row["within_pairs_auc"], mean_within_auc=within,
                centered_auc=roc_auc_score(y, H.center(z, s)))


def concordance(y, z):
    wins = z[y == 1][:, None] - z[y == 0][None, :]
    return (wins > 0) + .5 * (wins == 0)


def draw_weights(s, y):
    """每次重抽中每名被试出现的次数；各站两类人数不变，所以 π 不变。"""
    weights = np.zeros((R.BOOTSTRAPS, len(y)))
    for cases, controls, case_draws, control_draws in R.bootstrap_plan(s, y).values():
        weights[:, cases], weights[:, controls] = case_draws, control_draws
    return weights


def weighted_centered_auc(y, z, s, w):
    out = z.copy()
    for site in np.unique(s):
        rows = s == site
        out[rows] -= np.average(z[rows], weights=w[rows])
    return roc_auc_score(y, out, sample_weight=w)


def resampled_parts(y, s, d, weights):
    """d 为两种划分的一致性矩阵之差（已对种子平均）。AUC 对它是线性的，所以可以先平均再重抽。"""
    wa, wb = weights[:, y == 1], weights[:, y == 0]
    sa, sb = s[y == 1], s[y == 0]
    sums, pairs = [], []
    for site in np.unique(s):
        a, b = sa == site, sb == site
        sums.append(((wa[:, a] @ d[np.ix_(a, b)]) * wb[:, b]).sum(axis=1))
        pairs.append(a.sum() * b.sum())
    sums, pairs = np.stack(sums), np.array(pairs)
    pooled = ((wa @ d) * wb).sum(axis=1) / d.size
    within = sums.sum(axis=0) / pairs.sum()
    return dict(pooled=pooled, within_pairs=within, pi_gap=pooled - within,
                mean_within=(sums / pairs[:, None]).mean(axis=0))


def differences(cohort, y, s, loso, scores, rows, weights):
    """rows 为逐种子指标；差值一律为按被试减留一站点。"""
    base = rows[rows.scheme.eq("LOSO")].iloc[0]
    centered_loso = np.array([weighted_centered_auc(y, loso, s, w) for w in weights])
    out = []
    for scheme in SCHEMES:
        part = rows[rows.scheme.eq(scheme)]
        by_seed = dict(pooled=part.pooled_auc - base.pooled_auc, within_pairs=part.within_pairs_auc - base.within_pairs_auc,
                       pi_gap=base.pi * (part.gap - base.gap), mean_within=part.mean_within_auc - base.mean_within_auc,
                       centered=part.centered_auc - base.centered_auc)
        np.testing.assert_allclose(by_seed["pooled"], by_seed["within_pairs"] + by_seed["pi_gap"], atol=1e-12, rtol=0)
        d = np.mean([concordance(y, z) for z in scores[scheme].values()], axis=0) - concordance(y, loso)
        draws = resampled_parts(y, s, d, weights)
        draws["centered"] = np.mean([[weighted_centered_auc(y, z, s, w) for w in weights]
                                     for z in scores[scheme].values()], axis=0) - centered_loso
        for name in PARTS:
            low, high = np.percentile(draws[name], [2.5, 97.5])
            out.append(dict(cohort=cohort, scheme=scheme, quantity=name, diff=by_seed[name].mean(), p025=low, p975=high,
                            seed_min=by_seed[name].min(), seed_max=by_seed[name].max()))
    return out


def control_location(cohort, y, s, loso, scores):
    """各站对照平均分数与病例比例的 Spearman 相关（描述）。"""
    sites = np.unique(s)
    share = [y[s == a].mean() for a in sites]
    means = {"LOSO": loso, **{scheme: np.mean(list(scores[scheme].values()), axis=0) for scheme in SCHEMES}}
    return [dict(cohort=cohort, scheme=k, n_sites=len(sites),
                 spearman=spearmanr(share, [z[(s == a) & (y == 0)].mean() for a in sites]).statistic) for k, z in means.items()]


def raised(diff, cohort, scheme):
    row = diff[diff.cohort.eq(cohort) & diff.scheme.eq(scheme) & diff.quantity.eq("pooled")].iloc[0]
    return bool(row["diff"] >= .01 and row.p025 > 0)


def judge(summary, diff, scheme):
    value = diff[diff.cohort.eq("ABIDE-II") & diff.scheme.eq(scheme)].set_index("quantity")["diff"]
    d1 = raised(diff, "ABIDE-II", scheme)
    d2 = "不判" if not d1 else "满足" if value.pi_gap > value.within_pairs else "不满足"
    hits = int(summary[summary.cohort.eq("ABIDE-II") & summary.scheme.eq(scheme)].gap.gt(0).sum())
    d3 = "满足" if hits >= 8 else "不满足" if hits <= 2 else "部分满足"
    d4 = sum(raised(diff, cohort, scheme) for cohort in ("MDD", "SZ"))
    return dict(D1="满足" if d1 else "不满足", D2=d2, D3=f"{d3}（{hits}/10）", D4=("都不满足", "部分满足", "满足")[d4])


def report(summary, diff, location, seconds):
    levels = summary.groupby(["cohort", "scheme"], sort=False)[["pooled_auc", "pi", "within_pairs_auc", "cross_pairs_auc", "gap",
                                                               "mean_within_auc", "centered_auc"]].mean().reset_index()
    main, sensitivity = judge(summary, diff, "R10"), judge(summary, diff, "RK")
    return "\n".join([
        "# T47 结果：按被试划分与留一站点", "",
        f"判据见 `{SPEC}`（sha256 `{SPEC_SHA}`）。R10、RK 为 10 个种子的均值；LOSO 取自 T43 的 B0，ABIDE-I 的 R10 取自 T46 的 N。", "",
        H.table_md(levels), "",
        "## 差值（按被试减留一站点）", "",
        "p025、p975 为站点内重抽测试被试的第 2.5、97.5 百分位数，不是置信区间；seed_min、seed_max 为重复间范围。"
        "pooled = within_pairs + pi_gap。", "",
        H.table_md(diff), "",
        "## 判读", "",
        "| 判据 | R10（主要） | RK（敏感性） |", "|---|---|---|",
        *[f"| {key} | {main[key]} | {sensitivity[key]} |" for key in main], "",
        "## 描述：各站对照平均分数与病例比例的 Spearman 相关", "", H.table_md(location), "",
        f"用时 {seconds / 60:.1f} 分钟。", ""]), main


def config():
    files = [SPEC, Path("split_scheme_comparison.py"), Path("tests/test_split_scheme_comparison.py"), Path("random_split_combat.py"),
             Path("harmonization_decomposition.py"), Path("representation_factorial.py"), Path("representation_factorial_report.py"),
             H.OUT / "predictions.csv", H.OUT / "predictions_abide2.csv", T46.OUT / "predictions.csv"]
    return dict(spec_sha256=H.sha(SPEC), sources={str(p): H.sha(p) for p in files}, seeds=SEEDS, bootstraps=R.BOOTSTRAPS,
                bootstrap_seed=R.SEED, cohorts=[list(c) for c in COHORTS], workers=WORKERS,
                schemes=dict(LOSO="T43 B0, not refitted", R10="StratifiedKFold(10, shuffle=True) on site:label; ABIDE-I from T46 N",
                             RK="StratifiedKFold(number of sites, shuffle=True) on site:label"),
                classifier=f"R3 tangent, training-fold log-Euclidean reference; StandardScaler + LogisticRegression(C={C}, max_iter=3000)")


def cohort_jobs(cohort, table):
    schemes = ("RK",) if cohort == "ABIDE-I" else SCHEMES
    return [(scheme, seed, k, train, test) for scheme in schemes for seed in SEEDS
            for k, (train, test) in enumerate(folds(table, seed, scheme))]


def fit_cohort(pool, cohort, variant):
    table, prep, _ = F.prepare_cohort(cohort, variant)
    y, corr, log_corr = table.label.to_numpy(), prep["corr"], prep["log_corr"]
    scores = {scheme: {seed: np.full(len(y), np.nan) for seed in SEEDS} for scheme in SCHEMES}
    if cohort == "ABIDE-I":
        scores["R10"] = stored_r10(table)
        train, test = folds(table, 0, "R10")[0]
        np.testing.assert_allclose(fit_fold(corr, log_corr, y, train, test)[0], scores["R10"][0][test], atol=1e-8, rtol=0)
        print("REPRODUCED T46 N seed=0 fold=0", flush=True)
    for scheme, seed, k, test, z, used in pool(delayed(job)(corr, log_corr, y, *j) for j in cohort_jobs(cohort, table)):
        assert np.isnan(scores[scheme][seed][test]).all()
        scores[scheme][seed][test] = z
        print(f"TRAIN_DONE {cohort} {scheme} seed={seed} fold={k} seconds={used:.1f}", flush=True)
    assert all(np.isfinite(z).all() for d in scores.values() for z in d.values())
    return table, scores


def run():
    start = perf_counter()
    assert H.sha(SPEC) == SPEC_SHA
    print(f"START T47 workers={WORKERS}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(config(), ensure_ascii=False, indent=2) + "\n")
    summaries, diffs, locations, preds, subjects = [], [], [], [], []
    with parallel_config(backend="loky", inner_max_num_threads=1), \
            Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
        for cohort, variant in COHORTS:
            table, scores = fit_cohort(pool, cohort, variant)
            y, s, loso = table.label.to_numpy(), table.site.to_numpy(), stored_loso(cohort, table)
            base = table[["subject_id", "site", "label"]].assign(cohort=cohort)
            subjects.append(base)
            preds += [base.assign(scheme=scheme, seed=seed, score=z) for scheme in SCHEMES for seed, z in scores[scheme].items()]
            rows = pd.DataFrame([dict(cohort=cohort, scheme="LOSO", seed="-", **metrics(y, loso, s)),
                                 *[dict(cohort=cohort, scheme=scheme, seed=seed, **metrics(y, z, s))
                                   for scheme in SCHEMES for seed, z in scores[scheme].items()]])
            assert np.ptp(rows.pi) < 1e-12
            summaries.append(rows)
            diffs += differences(cohort, y, s, loso, scores, rows, draw_weights(s, y))
            locations += control_location(cohort, y, s, loso, scores)
    pd.concat(preds, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    pd.concat(subjects, ignore_index=True).to_csv(OUT / "subjects.csv", index=False)
    summary, diff, location = pd.concat(summaries, ignore_index=True), pd.DataFrame(diffs), pd.DataFrame(locations)
    summary.to_csv(OUT / "summary_split_scheme.csv", index=False)
    diff.to_csv(OUT / "summary_split_difference.csv", index=False)
    location.to_csv(OUT / "summary_control_location.csv", index=False)
    text, result = report(summary, diff, location, perf_counter() - start)
    (OUT / "report.md").write_text(text)
    print(f"COMPLETE T47 {result} seconds={perf_counter() - start:.0f}", flush=True)


def timing():
    """每个队列 1 折，只记秒数。"""
    print("START T47 timing", flush=True)
    record, total = {}, 0
    for cohort, variant in COHORTS:
        tick = perf_counter()
        table, prep, _ = F.prepare_cohort(cohort, variant)
        preparation = perf_counter() - tick
        train, test = folds(table, 0, "RK")[0]
        used = fit_fold(prep["corr"], prep["log_corr"], table.label.to_numpy(), train, test)[1]  # 不看分数
        fits = len(cohort_jobs(cohort, table))
        record[cohort] = dict(preparation_seconds=preparation, fold_seconds=used, fits=fits)
        total += preparation + fits * used / WORKERS
        print(f"TRAIN_DONE {cohort} seconds={used:.1f} fits={fits}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(dict(**record, workers=WORKERS, estimated_seconds=total), indent=2) + "\n")
    print(f"COMPLETE T47 timing estimated_minutes={total / 60:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "run"))
    phase = parser.parse_args().phase
    with threadpool_limits(limits=1):
        timing() if phase == "timing" else run()


if __name__ == "__main__":
    main()
