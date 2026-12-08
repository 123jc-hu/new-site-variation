"""T45 RBF-SVM 下站点校正是否改善站内排序（docs/tasks/T45_harmonization_rbf_svm.md）。"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import harmonization_decomposition as H
import representation_factorial as F
import representation_factorial_report as R
import ts_subspace as TS

OUT = Path("outputs/T45")
SPEC = Path("docs/tasks/T45_harmonization_rbf_svm.md")
COHORTS = (("ABIDE-I", "pcp"), ("MDD", "nogsr"), ("SZ", "nogsr"), ("ABIDE-II", "dcan"))
TS_COHORTS = ("MDD", "SZ")
C_GRID = (.1, 1, 10, 100)
GAMMA_FACTORS = (.1, 1, 10)  # 乘以 1/P
GRID = [(C, g) for C in C_GRID for g in GAMMA_FACTORS]
FEATURE_ARMS = ("F2", "F1", "C1", "R4")
SEED = 0
WORKERS = 4  # 用户的其他任务占着大部分核


def distances(a, b):
    """训练部分上标准化后的平方欧氏距离；同一距离供全部 γ 复用。"""
    scaler = StandardScaler().fit(a)
    a, b = scaler.transform(a), scaler.transform(b)
    norm_a, norm_b = (a ** 2).sum(axis=1), (b ** 2).sum(axis=1)
    return (np.maximum(norm_a[:, None] + norm_a[None] - 2 * a @ a.T, 0),
            np.maximum(norm_b[:, None] + norm_a[None] - 2 * b @ a.T, 0))


def svm_scores(d_train, d_test, y, C, gamma):
    """等价于 StandardScaler + SVC(kernel="rbf", C, gamma) 的 decision_function（测试核对）。"""
    model = SVC(C=C, kernel="precomputed").fit(np.exp(-gamma * d_train), y)
    return model.decision_function(np.exp(-gamma * d_test))


def arm_features(arm, seen, unseen, r4, train, test, s, y, layer_basis):
    if arm == "B0":
        return seen, unseen
    if arm == "R4":
        return r4[train], r4[test]
    if arm == "TS":
        return TS.project(seen, layer_basis), TS.project(unseen, layer_basis)
    a, params = H.harmonize_train(arm, seen, s[train], y[train])
    return a, H.map_unseen(unseen, s[test], params)


def fit_fold(cohort, table, prep, r4, travelers, held, check):
    """一个留一站点外层折：校正只在外层训练集上估计一次，内层折只选 C 与 γ。"""
    started = perf_counter()
    y, s = table.label.to_numpy(), table.site.to_numpy()
    with threadpool_limits(1):
        train, test, inner = F.site_folds(table, held)
        assert not set(s[train]) & {held} and set(s[test]) == {held}
        positions = [(np.searchsorted(train, a), np.searchsorted(train, b)) for a, b in inner]
        assert all(np.array_equal(train[i], a) and np.array_equal(train[j], b) for (i, j), (a, b) in zip(positions, inner))
        x = F.tangent(prep["corr"][np.r_[train, test]], prep["log_corr"][train].mean(axis=0))
        seen, unseen = x[:len(train)], x[len(train):]
        arms, basis = ("B0", *FEATURE_ARMS), None
        if cohort in TS_COHORTS:
            primary, ts_corr = travelers
            serial = lambda jobs: [f(*a, **k) for f, a, k in jobs]
            layer, _ = TS.make_layer(table, prep["corr"], prep["log_corr"], train, test, primary, ts_corr, serial)
            np.testing.assert_allclose(layer.x, x, atol=1e-12, rtol=0)
            allowed = TS.allowed_scanners(primary, table, train)
            assert TS.SCANNER.get(held) not in set(primary.site.to_numpy()[allowed])
            arms, basis = (*arms, "TS"), layer.bases["TS-P"]
        z, chosen, extra = {}, {}, None
        for arm in arms:
            a, b = arm_features(arm, seen, unseen, r4, train, test, s, y, basis)
            P = a.shape[1]
            cv = np.empty((len(positions), len(GRID)))
            for i, (fit, valid) in enumerate(positions):
                d_fit, d_valid = distances(a[fit], a[valid])
                for k, (C, g) in enumerate(GRID):
                    cv[i, k] = F.mean_site_auc(table.iloc[train[valid]], svm_scores(d_fit, d_valid, y[train[fit]], C, g / P))
            C, g = GRID[int(np.argmax(cv.mean(axis=0)))]
            d_train, d_test = distances(a, b)
            z[arm] = svm_scores(d_train, d_test, y[train], C, g / P)
            chosen[arm] = C, g
            if arm == "B0" and check:
                # 把留出站点特征整体平移到训练均值，用同一个模型重新打分。
                shifted = distances(a, b - b.mean(axis=0) + a.mean(axis=0))[1]
                after = svm_scores(d_train, shifted, y[train], C, g / P)
                extra = dict(cohort=cohort, held=held, auc_before=roc_auc_score(y[test], z[arm]),
                             auc_after=roc_auc_score(y[test], after))
    return held, test, z, chosen, extra, perf_counter() - started


def travelers():
    primary, kept = TS.traveler_rows()
    keep = np.load(TS.ROI)
    serial = lambda jobs: [f(*a, **k) for f, a, k in jobs]
    ts_corr, _ = TS.prepare(kept.run_id, TS.TS_NOGSR, keep, serial)
    return primary, ts_corr


def check_fold(table):
    """训练集最大的留一站点折。"""
    sizes = table.site.value_counts()
    return sorted(sizes[sizes.eq(sizes.min())].index)[0]


def fit_cohort(pool, cohort, variant, ts_inputs):
    table, prep, r4 = H.cohort_inputs(cohort, variant)
    s = table.site.to_numpy()
    sites = sorted(set(s))
    check = check_fold(table) if cohort == "ABIDE-I" else None
    loso, chosen, extra = {}, [], None
    jobs = (delayed(fit_fold)(cohort, table, prep, r4, ts_inputs if cohort in TS_COHORTS else None, h, h == check)
            for h in sites)
    for held, test, z, params, info, used in pool(jobs):
        for arm, scores in z.items():
            loso.setdefault(arm, np.full(len(s), np.nan))[test] = scores
        chosen += [dict(cohort=cohort, held_out_site=held, arm=arm, C=C, gamma_factor=g) for arm, (C, g) in params.items()]
        extra = info or extra
        print(f"TRAIN_DONE {cohort} {held} seconds={used:.1f}", flush=True)
    loso["S"] = H.center(loso["B0"], s)
    assert all(np.isfinite(v).all() for v in loso.values())
    return table, loso, pd.DataFrame(chosen), extra


def summarize(cohort, table, loso, chosen):
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(set(s))
    plan = R.bootstrap_plan(s, y)
    assert list(plan) == sites
    arms = [arm for arm in ("B0", "S", *FEATURE_ARMS, "TS") if arm in loso]
    site_auc = {arm: np.array([roc_auc_score(y[s == a], loso[arm][s == a]) for a in sites]) for arm in arms}
    np.testing.assert_allclose(site_auc["S"], site_auc["B0"], atol=1e-12, rtol=0)
    draws = {arm: R.bootstrap_aucs(loso[arm], plan).mean(axis=0) for arm in arms}
    rows = []
    for arm in arms:
        diff = draws[arm] - draws["B0"]
        picked = chosen[chosen.arm.eq("B0" if arm == "S" else arm)]
        counts = picked.groupby(["C", "gamma_factor"]).size()
        rows.append(dict(cohort=cohort, arm=arm, n_sites=len(sites), mean_within_auc=site_auc[arm].mean(),
                         diff_within_auc=site_auc[arm].mean() - site_auc["B0"].mean(),
                         diff_p025=np.percentile(diff, 2.5), diff_p975=np.percentile(diff, 97.5),
                         **H.decomposition(y, loso[arm], s),
                         selected="; ".join(f"C={C:g},γ={g:g}/P:{n}" for (C, g), n in counts.items())))
    out = pd.DataFrame(rows)
    out["diff_pooled_auc"] = out.pooled_auc - out.loc[out.arm.eq("B0"), "pooled_auc"].item()
    out["diff_pooled_auc_vs_S"] = out.diff_pooled_auc - out.loc[out.arm.eq("S"), "diff_pooled_auc"].item()
    return out


def verdict(count, good, bad):
    return "满足" if count >= good else "不满足" if count <= bad else "部分"


def judge(summary, linear):
    cells = summary[summary.arm.isin((*FEATURE_ARMS, "TS"))]
    assert len(cells) == 18
    improved = (cells.diff_within_auc > .01) & (cells.diff_p025 > 0)
    strong = (cells.diff_within_auc >= .02) & (cells.diff_p025 > 0)
    g1 = "满足" if not improved.any() else "不满足" if strong.sum() >= 2 else "部分"
    g2 = cells.diff_pooled_auc_vs_S.lt(0)
    b0 = summary[summary.arm.eq("B0")].set_index("cohort").mean_within_auc
    g0 = {cohort: (b0[cohort], linear[cohort], b0[cohort] >= linear[cohort] - .05) for cohort in b0.index}
    return dict(G1=(g1, int(improved.sum()), int(strong.sum())), G2=(verdict(g2.sum(), 15, 12), int(g2.sum())), G0=g0)


def table_md(frame):
    head = "| " + " | ".join(frame.columns) + " |\n|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([head, *body])


def report(summary, linear, extra, seconds):
    result = judge(summary, linear)
    columns = ["cohort", "arm", "mean_within_auc", "diff_within_auc", "diff_p025", "diff_p975", "pooled_auc",
               "diff_pooled_auc", "diff_pooled_auc_vs_S", "pi", "within_pairs_auc", "cross_pairs_auc", "selected"]
    g0 = [f"{c} SVM {v[0]:.3f} 对线性 {v[1]:.3f}（{'满足' if v[2] else '不满足'}）" for c, v in result["G0"].items()]
    lines = ["# T45 结果：RBF-SVM 下站点校正是否改善站内排序", "",
             f"判读规则见 `{SPEC}`（sha256 `{sha(SPEC)}`）。区间为留出站点内病人、对照分别有放回重抽 1,000 次的"
             "第 2.5、97.5 百分位数，不是置信区间。", "",
             table_md(summary[columns]), "",
             "- G0（SVM 可用）：" + "；".join(g0),
             f"- G1：{result['G1'][0]}（站内 AUC 高 0.01 以上且下限大于 0 的格子 {result['G1'][1]} 个；"
             f"高至少 0.02 且下限大于 0 的格子 {result['G1'][2]} 个）",
             f"- G2：{result['G2'][0]}（18 格中 {result['G2'][1]} 格满足 Δ合并(做法) < Δ合并(S)）",
             f"- 非线性核对（{extra['cohort']} 留出 {extra['held']}，训练集最大的一折）：B0 模型不变，把留出站点特征整体平移到"
             f"训练均值，站内 AUC 由 {extra['auc_before']:.4f} 变为 {extra['auc_after']:.4f}"
             f"（差 {extra['auc_after'] - extra['auc_before']:+.4f}）。",
             "- C1 在外层训练集上拟合 ComBat 时用到了内层验证被试的标签，内层验证 AUC 略偏乐观；不涉及留出站点。",
             "- RBF 核由标准化后的平方距离显式计算，以 precomputed 核传给 SVC，与 SVC(kernel=\"rbf\") 等价"
             "（`tests/test_harmonization_svm.py`）。", "", f"用时 {seconds / 60:.0f} 分钟。", ""]
    return "\n".join(lines), result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():
    files = [SPEC, Path("harmonization_svm.py"), Path("tests/test_harmonization_svm.py"), Path("harmonization_decomposition.py"),
             Path("representation_factorial.py"), Path("representation_factorial_report.py"), Path("ts_subspace.py")]
    return dict(spec_sha256=sha(SPEC), sources={str(p): sha(p) for p in files}, seed=SEED, bootstraps=R.BOOTSTRAPS,
                cohorts=[list(c) for c in COHORTS], workers=WORKERS, C_grid=C_GRID, gamma_grid="factor/P",
                gamma_factors=GAMMA_FACTORS, inner_folds="representation_factorial.site_folds (T22, seed 0)",
                selection="max mean inner within-site AUC; first grid entry on ties; refit on outer training set",
                classifier="StandardScaler + SVC(kernel=rbf) via explicit precomputed kernel",
                ts="ts_subspace.make_layer TS-P basis (strict scanners), all directions projected out")


def run():
    start = perf_counter()
    print(f"START T45 workers={WORKERS}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(config(), ensure_ascii=False, indent=2) + "\n")
    ts_inputs = travelers()
    summaries, preds, subjects, chosen_all, extra = [], [], [], [], None
    with parallel_config(backend="loky", inner_max_num_threads=1), \
            Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
        for cohort, variant in COHORTS:
            table, loso, chosen, info = fit_cohort(pool, cohort, variant, ts_inputs)
            extra = info or extra
            summaries.append(summarize(cohort, table, loso, chosen))
            base = table[["subject_id", "site", "label"]]
            preds += [base.assign(cohort=cohort, arm=arm, score=z) for arm, z in loso.items()]
            subjects.append(base.assign(cohort=cohort))
            chosen_all.append(chosen)
            pd.concat(preds, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT / "summary_svm.csv", index=False)
    pd.concat(subjects, ignore_index=True).to_csv(OUT / "subjects.csv", index=False)
    pd.concat(chosen_all, ignore_index=True).to_csv(OUT / "selected_params.csv", index=False)
    t43 = pd.concat([pd.read_csv(OUT.parent / "T43" / f"summary_rank_location{x}.csv") for x in ("", "_abide2")])
    linear = t43[t43.arm.eq("B0")].set_index("cohort").mean_within_auc
    text, result = report(summary, linear, extra, perf_counter() - start)
    (OUT / "report.md").write_text(text)
    print(f"COMPLETE T45 G1={result['G1'][0]} G2={result['G2'][0]} seconds={perf_counter() - start:.0f}", flush=True)


def timing():
    """ABIDE-I 与 MDD 各一个训练集最大的外层折跑全部做法，只记秒数。"""
    start = perf_counter()
    print(f"START T45 timing workers={WORKERS}", flush=True)
    record = dict(workers=WORKERS)
    ts_inputs = travelers()
    record["traveler_seconds"] = perf_counter() - start
    for cohort, variant in (("ABIDE-I", "pcp"), ("MDD", "nogsr")):
        tick = perf_counter()
        table, prep, r4 = H.cohort_inputs(cohort, variant)
        preparation = perf_counter() - tick
        held = check_fold(table)
        used = fit_fold(cohort, table, prep, r4, ts_inputs, held, False)[-1]  # 不看分数
        print(f"TRAIN_DONE {cohort} {held} seconds={used:.1f}", flush=True)
        record[cohort] = dict(preparation_seconds=preparation, held=held, n_train=int(table.site.ne(held).sum()),
                              dim=int(r4.shape[1]), fold_seconds=used)
    OUT.mkdir(exist_ok=True)
    record["seconds"] = perf_counter() - start
    (OUT / "timing.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"COMPLETE T45 timing seconds={record['seconds']:.0f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "run"))
    phase = parser.parse_args().phase
    with threadpool_limits(limits=1):
        timing() if phase == "timing" else run()


if __name__ == "__main__":
    main()
