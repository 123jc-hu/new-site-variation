"""T43 站点校正的增益来自排序还是位置（docs/tasks/T43_harmonization_rank_location.md）。"""
import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from neuroCombat import neuroCombat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import representation_factorial as F
import representation_factorial_report as R
from threshold_analysis import best_thr

OUT = Path("outputs/T43")
SPEC = Path("docs/tasks/T43_harmonization_rank_location.md")
MAIN = (("ABIDE-I", "pcp"), ("MDD", "nogsr"), ("SZ", "nogsr"))
REPLICATION = (("ABIDE-II", "dcan"),)
FITTED = ("B0", "F2", "F1", "C1", "R4")
ARMS = ("B0", "S", "F2", "F1", "C1", "R4")
FEATURE_ARMS = ("F2", "F1", "C1", "R4")
C, SEED = .001, 0
WORKERS = 4  # 用户的其他任务占着 16 核；全量运行时再定


def pooled_sd(x, s):
    d = np.concatenate([x[s == a] - x[s == a].mean(axis=0) for a in np.unique(s)])
    return np.sqrt((d ** 2).sum(axis=0) / (len(x) - len(np.unique(s))))


def align(x, s, grand, pooled):
    """逐站把均值移到 grand；pooled 不为 None 时再把站内标准差缩放到 pooled。"""
    out = np.empty_like(x)
    for site in np.unique(s):
        rows = s == site
        d = x[rows] - x[rows].mean(axis=0)
        out[rows] = grand + (d if pooled is None else d / x[rows].std(axis=0, ddof=1) * pooled)
    return out


def harmonize_train(arm, x, s, y):
    """训练站点的校正；只有 C1 用标签（诊断作为保护协变量）。"""
    if arm == "C1":
        with redirect_stdout(io.StringIO()):
            h = neuroCombat(x.T, pd.DataFrame({"site": s, "dx": y}), "site", categorical_cols=["dx"])["data"].T
        return h, (h.mean(axis=0), pooled_sd(h, s))
    params = x.mean(axis=0), pooled_sd(x, s) if arm == "F1" else None
    return align(x, s, *params), params


def map_unseen(x, s, params):
    """未见站点只用本站无标签特征，签名里没有标签。"""
    return align(x, s, *params)


def fit_fold(prep, r4, y, s, held):
    """训练于 held 以外的站点；held 中每个站点都按未见站点校正和打分。"""
    started = perf_counter()
    with threadpool_limits(1):
        test = np.isin(s, held)
        train, target = np.flatnonzero(~test), np.flatnonzero(test)
        assert not set(s[train]) & set(held)
        x = F.tangent(prep["corr"][np.r_[train, target]], prep["log_corr"][train].mean(axis=0))
        seen, unseen = x[:len(train)], x[len(train):]
        z = {}
        for arm in FITTED:
            if arm == "B0":
                a, b = seen, unseen
            elif arm == "R4":
                a, b = r4[train], r4[target]
            else:
                a, params = harmonize_train(arm, seen, s[train], y[train])
                b = map_unseen(unseen, s[target], params)
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(a, y[train])
            z[arm] = model.decision_function(b)
            if arm == "F2":
                # 对固定模型，留出站点特征整体平移等于该站分数加同一个常数。
                shift = z[arm] - model.decision_function(unseen)
                assert all(np.ptp(shift[s[target] == site]) < 1e-8 for site in held)
    return held, target, z, perf_counter() - started


def cohort_inputs(cohort, variant):
    table, prep, _ = F.prepare_cohort(cohort, variant)
    s = table.site.to_numpy()
    # T22 R4 的外层折：每个站点（训练或留出）都以本站全部被试的 log-Euclidean 均值为参照点，与折无关。
    r4 = F.fold_features("R4", prep, s, np.arange(len(s)), np.array([], dtype=int))
    return table, prep, r4


def center(z, s):
    out = z.copy()
    for site in np.unique(s[np.isfinite(z)]):
        rows = s == site
        out[rows] -= z[rows].mean()
    return out


def assemble(table, results):
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(set(s))
    loso = {arm: np.full(len(s), np.nan) for arm in FITTED}
    oos = {arm: {h: np.full(len(s), np.nan) for h in sites} for arm in FITTED}
    for held, (target, z) in results.items():
        for arm, scores in z.items():
            if len(held) == 1:
                loso[arm][target] = scores
                continue
            for h, t in (held, held[::-1]):
                pick = s[target] == t
                oos[arm][h][target[pick]] = scores[pick]
    loso["S"] = center(loso["B0"], s)
    oos["S"] = {h: center(z, s) for h, z in oos["B0"].items()}
    for arm in ARMS:
        assert np.isfinite(loso[arm]).all()
        assert all(np.isnan(oos[arm][h][s == h]).all() and np.isfinite(oos[arm][h][s != h]).all() for h in sites)
    return loso, oos


def decomposition(y, z, s):
    """正文式 1：合并 AUC =（1−π）× 同站对 AUC + π × 跨站对 AUC。"""
    wins = z[y == 1][:, None] - z[y == 0][None, :]
    concordance = (wins > 0) + .5 * (wins == 0)
    same = s[y == 1][:, None] == s[y == 0][None, :]
    row = dict(pooled_auc=concordance.mean(), pi=1 - same.mean(),
               within_pairs_auc=concordance[same].mean(), cross_pairs_auc=concordance[~same].mean())
    assert np.isclose(row["pooled_auc"], roc_auc_score(y, z), atol=1e-12, rtol=0)
    assert np.isclose(row["pooled_auc"], (1 - row["pi"]) * row["within_pairs_auc"] + row["pi"] * row["cross_pairs_auc"],
                      atol=1e-12, rtol=0)
    return row


def summarize(cohort, table, loso, oos):
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(set(s))
    plan = R.bootstrap_plan(s, y)
    assert list(plan) == sites
    site_auc = {arm: np.array([roc_auc_score(y[s == a], loso[arm][s == a]) for a in sites]) for arm in ARMS}
    np.testing.assert_allclose(site_auc["S"], site_auc["B0"], atol=1e-12, rtol=0)
    draws = {arm: R.bootstrap_aucs(loso[arm], plan).mean(axis=0) for arm in ARMS}
    rows = []
    for arm in ARMS:
        operating = []
        for h in sites:
            train = s != h
            thr = best_thr(y[train], oos[arm][h][train])
            z, yt = loso[arm][s == h], y[s == h]
            sens, spec = (z[yt == 1] >= thr).mean(), (z[yt == 0] < thr).mean()
            operating.append(((sens + spec) / 2, sens, spec))
        ba, sens, spec = np.mean(operating, axis=0)
        diff = draws[arm] - draws["B0"]
        rows.append(dict(cohort=cohort, arm=arm, n_sites=len(sites), mean_within_auc=site_auc[arm].mean(),
                         diff_within_auc=site_auc[arm].mean() - site_auc["B0"].mean(),
                         diff_p025=np.percentile(diff, 2.5), diff_p975=np.percentile(diff, 97.5),
                         **decomposition(y, loso[arm], s), ba_oos=ba, sens_oos=sens, spec_oos=spec,
                         accuracy_default=np.mean((loso[arm] >= 0) == y)))
    out = pd.DataFrame(rows)
    for column in ("pooled_auc", "ba_oos"):
        out[f"diff_{column}"] = out[column] - out.loc[out.arm.eq("B0"), column].item()
        out[f"diff_{column}_vs_S"] = out[f"diff_{column}"] - out.loc[out.arm.eq("S"), f"diff_{column}"].item()
    return out, site_auc["B0"], sites


def predictions(cohort, table, loso, oos):
    frames = []
    base = table[["subject_id", "site", "label"]]
    for arm in ARMS:
        frames.append(base.assign(cohort=cohort, arm=arm, kind="loso", held_out_site=table.site, score=loso[arm]))
        for h, z in oos[arm].items():
            keep = np.isfinite(z)
            frames.append(base[keep].assign(cohort=cohort, arm=arm, kind="oos", held_out_site=h, score=z[keep]))
    return pd.concat(frames, ignore_index=True)


def fit_cohort(pool, cohort, variant):
    table, prep, r4 = cohort_inputs(cohort, variant)
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(set(s))
    folds = [(a,) for a in sites] + list(combinations(sites, 2))
    results = {}
    for held, target, z, used in pool(delayed(fit_fold)(prep, r4, y, s, h) for h in folds):
        results[held] = target, z
        print(f"TRAIN_DONE {cohort} {'+'.join(held)} seconds={used:.1f}", flush=True)
    return table, *assemble(table, results)


def verdict(count, good, bad):
    return "满足" if count >= good else "不满足" if count <= bad else "部分"


def judge(summary):
    cells = summary[summary.arm.isin(FEATURE_ARMS)]
    improved = (cells.diff_within_auc > .01) & (cells.diff_p025 > 0)
    strong = (cells.diff_within_auc >= .02) & (cells.diff_p025 > 0)
    h1 = "满足" if not improved.any() else "不满足" if strong.sum() >= 2 else "部分"
    h2 = cells.diff_pooled_auc_vs_S.abs().le(.02)
    h3 = cells.diff_ba_oos_vs_S.abs().le(.02)
    return dict(H1=(h1, int(improved.sum()), int(strong.sum())),
                H2=(verdict(h2.sum(), 10, 6), int(h2.sum())),
                H3=(verdict(h3.sum(), 10, 6), int(h3.sum())), cells=len(cells))


def report(summary, replication):
    columns = ["cohort", "arm", "mean_within_auc", "diff_within_auc", "diff_p025", "diff_p975", "pooled_auc",
               "diff_pooled_auc", "pi", "within_pairs_auc", "cross_pairs_auc", "ba_oos", "diff_ba_oos",
               "sens_oos", "spec_oos", "accuracy_default"]
    lines = ["# T43 结果：站点校正作用于位置还是排序", "",
             f"判读规则见 `{SPEC}`（sha256 `{sha(SPEC)}`）。区间为配对自助法重抽的第 2.5、97.5 百分位数，不是置信区间。", ""]
    if summary is not None:
        result = judge(summary)
        assert result["cells"] == 12
        lines += ["## 主分析（ABIDE-I、MDD、SZ）", "", table_md(summary[columns]), "",
                  f"- H1：{result['H1'][0]}（站内 AUC 高 0.01 以上且下限大于 0 的格子 {result['H1'][1]} 个；"
                  f"高至少 0.02 且下限大于 0 的格子 {result['H1'][2]} 个）",
                  f"- H2：{result['H2'][0]}（12 格中 {result['H2'][1]} 格满足 |Δ合并(做法) − Δ合并(S)| ≤ 0.02）",
                  f"- H3：{result['H3'][0]}（12 格中 {result['H3'][1]} 格满足 |ΔBA(做法) − ΔBA(S)| ≤ 0.02）", ""]
    if replication is not None:
        cells = replication[replication.arm.isin(FEATURE_ARMS)]
        lines += ["## 复现（ABIDE-II）", "", table_md(replication[columns]), ""]
        for row in cells.itertuples(index=False):
            lines.append(f"- {row.arm}：H1 单格 {'改善' if row.diff_within_auc > .01 and row.diff_p025 > 0 else '未改善'}；"
                         f"H2 单格 {'成立' if abs(row.diff_pooled_auc_vs_S) <= .02 else '不成立'}；"
                         f"H3 单格 {'成立' if abs(row.diff_ba_oos_vs_S) <= .02 else '不成立'}")
        lines.append("")
    return "\n".join(lines)


def table_md(frame):
    head = "| " + " | ".join(frame.columns) + " |\n|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([head, *body])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config(cohorts):
    files = [SPEC, Path("harmonization_decomposition.py"), Path("tests/test_harmonization_decomposition.py"),
             Path("representation_factorial.py"), Path("representation_factorial_report.py"), Path("threshold_analysis.py")]
    return dict(spec_sha256=sha(SPEC), sources={str(p): sha(p) for p in files}, seed=SEED, bootstraps=R.BOOTSTRAPS,
                cohorts=[list(c) for c in cohorts], workers=WORKERS,
                arms=dict(B0="R3 tangent, training log-Euclidean reference", S="B0 scores minus each site's mean score",
                          F2="per-site feature centering to training grand mean",
                          F1="per-site standardization to training grand mean and pooled within-site SD (ddof N-K)",
                          C1="neuroCombat eb=True parametric, dx protected; unseen sites mapped as F1 onto harmonized "
                             "training grand mean and pooled within-site SD",
                          R4="per-site Riemannian recentering, own site's log-Euclidean mean (T22 R4)"),
                classifier=f"StandardScaler + LogisticRegression(C={C}, max_iter=3000)")


def run(cohorts, suffix):
    start = perf_counter()
    print(f"START T43 {suffix} workers={WORKERS}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"config{suffix}.json").write_text(json.dumps(config(cohorts), indent=2) + "\n")
    e3 = pd.read_csv("outputs/E3/summary_prediction_interval.csv", float_precision="round_trip")
    summaries, preds, subjects = [], [], []
    with parallel_config(backend="loky", inner_max_num_threads=1), \
            Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
        for cohort, variant in cohorts:
            table, loso, oos = fit_cohort(pool, cohort, variant)
            summary, b0, sites = summarize(cohort, table, loso, oos)
            if cohort != "ABIDE-II":
                reference = e3[e3.cohort.eq(cohort)].set_index("site").loc[sites, "actual"].to_numpy()
                np.testing.assert_allclose(b0, reference, atol=1e-10, rtol=0)
            summaries.append(summary)
            preds.append(predictions(cohort, table, loso, oos))
            subjects.append(table[["subject_id", "site", "label"]].assign(cohort=cohort))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT / f"summary_rank_location{suffix}.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(OUT / f"predictions{suffix}.csv", index=False)
    pd.concat(subjects, ignore_index=True).to_csv(OUT / f"subjects{suffix}.csv", index=False)
    main_summary = pd.read_csv(OUT / "summary_rank_location.csv") if (OUT / "summary_rank_location.csv").exists() else None
    replication = summary if suffix else None
    (OUT / "report.md").write_text(report(main_summary, replication))
    print(f"COMPLETE T43 {suffix} seconds={perf_counter() - start:.0f}", flush=True)


def timing():
    """ABIDE-I 一折（留一站点及其 16 个配对折）跑全部做法，只记秒数；另计 ABIDE-II 一个留一站点折用于推算复现耗时。"""
    start = perf_counter()
    print(f"START T43 timing workers={WORKERS}", flush=True)
    record = dict(workers=WORKERS)
    with parallel_config(backend="loky", inner_max_num_threads=1), \
            Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
        for cohort, variant in (("ABIDE-I", "pcp"), ("ABIDE-II", "dcan")):
            tick = perf_counter()
            table, prep, r4 = cohort_inputs(cohort, variant)
            y, s = table.label.to_numpy(), table.site.to_numpy()
            sites = sorted(set(s))
            preparation = perf_counter() - tick
            h = sites[0]
            folds = [(h,)] + ([tuple(sorted((h, t))) for t in sites[1:]] if cohort == "ABIDE-I" else [])
            tick, seconds = perf_counter(), []
            for held, _, _, used in pool(delayed(fit_fold)(prep, r4, y, s, f) for f in folds):  # 不看分数
                seconds.append(used)
                print(f"TRAIN_DONE {cohort} {'+'.join(held)} seconds={used:.1f}", flush=True)
            n_folds = len(sites) * (len(sites) + 1) // 2
            record[cohort] = dict(preparation_seconds=preparation, fits=len(seconds), fit_seconds=seconds,
                                  wall_seconds=perf_counter() - tick, folds_full=n_folds,
                                  estimated_seconds=preparation + n_folds * np.mean(seconds) / WORKERS)
    OUT.mkdir(exist_ok=True)
    record["seconds"] = perf_counter() - start
    (OUT / "timing.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"COMPLETE T43 timing seconds={record['seconds']:.0f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "run", "replication"))
    phase = parser.parse_args().phase
    with threadpool_limits(limits=1):
        if phase == "timing":
            timing()
        else:
            run(*{"run": (MAIN, ""), "replication": (REPLICATION, "_abide2")}[phase])


if __name__ == "__main__":
    main()
