"""T46 随机划分下 ComBat 的增益来自哪类被试对（docs/tasks/T46_random_split_combat.md）。"""
import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from neuroCombat import neuroCombat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import harmonization_decomposition as H
import representation_factorial as F

OUT = Path("outputs/T46")
SPEC = Path("docs/tasks/T46_random_split_combat.md")
ARMS = ("N", "CT", "CA", "CA0")
COMBAT_ARMS = ("CT", "CA", "CA0")
SEEDS = tuple(range(10))
FOLDS, C = 10, .001
WORKERS = 4  # 用户的其他任务占着大部分核


def splits(table, seed):
    strata = table.site + ":" + table.label.astype(str)
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(table, strata))
    assert np.array_equal(np.sort(np.concatenate([test for _, test in folds])), np.arange(len(table)))
    assert all(not set(train) & set(test) for train, test in folds)
    return folds


def combat(x, s, y):
    """y 为 None 时不加协变量。返回校正后的数据与估计；屏蔽 neuroCombat 的打印。"""
    covars = pd.DataFrame({"site": s} if y is None else {"site": s, "dx": y})
    assert list(covars.columns) == (["site"] if y is None else ["site", "dx"])
    with redirect_stdout(io.StringIO()):
        fit = neuroCombat(x.T, covars, "site", categorical_cols=None if y is None else ["dx"])
    return fit["data"].T, fit["estimates"]


def map_test(x, s, estimates):
    """neuroCombatFromTraining 的同一计算（该函数第 482 行在 numpy 2 下报 TypeError）。
    测试折只用训练折的估计和本折站点，签名里没有标签；协变量效应取训练折平均。"""
    levels = [str(level) for level in estimates["batches"]]
    rows = [levels.index(str(site)) for site in s]
    scale = np.sqrt(estimates["var.pooled"])
    stand = (estimates["stand.mean"][:, 0] + estimates["mod.mean"].mean(axis=1))[:, None]
    data = ((x.T - stand) / scale - estimates["gamma.star"][rows].T) / np.sqrt(estimates["delta.star"][rows].T)
    return (data * scale + stand).T


def fit_fold(prep, y, s, seed, k, train, test):
    started = perf_counter()
    with threadpool_limits(1):
        x = F.tangent(prep["corr"][np.r_[train, test]], prep["log_corr"][train].mean(axis=0))
        n = len(train)
        seen, unseen = x[:n], x[n:]
        features = dict(N=(seen, unseen))
        fitted, estimates = combat(seen, s[train], y[train])
        features["CT"] = fitted, map_test(unseen, s[test], estimates)
        both = np.r_[train, test]
        everything = combat(x, s[both], y[both])[0]
        features["CA"] = everything[:n], everything[n:]
        everything = combat(x, s[both], None)[0]
        features["CA0"] = everything[:n], everything[n:]
        z = {}
        for arm, (a, b) in features.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(a, y[train])
            z[arm] = model.decision_function(b)
    return seed, k, test, z, perf_counter() - started


def metrics(y, z, s):
    within = np.mean([roc_auc_score(y[s == a], z[s == a]) for a in np.unique(s)])
    return dict(**H.decomposition(y, z, s), mean_within_auc=within)


def summarize(table, scores):
    y, s = table.label.to_numpy(), table.site.to_numpy()
    rows = [dict(seed=seed, arm=arm, **metrics(y, scores[seed][arm], s)) for seed in SEEDS for arm in ARMS]
    out = pd.DataFrame(rows)
    base = out[out.arm.eq("N")].set_index("seed")
    for column in ("pooled_auc", "within_pairs_auc", "cross_pairs_auc", "mean_within_auc"):
        out[f"diff_{column}"] = out[column] - base.loc[out.seed, column].to_numpy()
    return out


def k1(pooled, w, x):
    if pooled < .01:
        return "合并 AUC 下降" if pooled <= -.01 else "无增益"
    if x - w >= .01 and abs(w) < .01:
        return "位置为主"
    if w >= .01 and abs(x - w) < .01:
        return "排序为主"
    return "两者都有"


def judge(summary):
    mean = summary.groupby("arm")[["diff_pooled_auc", "diff_within_pairs_auc", "diff_cross_pairs_auc"]].mean()
    result = {arm: k1(*mean.loc[arm]) for arm in COMBAT_ARMS}
    pooled = summary.pivot(index="seed", columns="arm", values="pooled_auc")
    hits = int((pooled.CA - pooled.CT).ge(.01).sum())
    result["K2"] = ("成立" if hits >= 8 else "不成立" if hits <= 2 else "部分"), hits
    return result


def table_md(frame):
    head = "| " + " | ".join(frame.columns) + " |\n|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([head, *body])


def report(summary, seconds):
    result = judge(summary)
    columns = ["pooled_auc", "pi", "within_pairs_auc", "cross_pairs_auc", "mean_within_auc", "diff_pooled_auc",
               "diff_within_pairs_auc", "diff_cross_pairs_auc", "diff_mean_within_auc"]
    rows = []
    for arm in ARMS:
        part = summary[summary.arm.eq(arm)]
        rows.append(dict(arm=arm, **{c: part[c].mean() for c in columns},
                         **{f"{c}_min": part[c].min() for c in columns[5:]},
                         **{f"{c}_max": part[c].max() for c in columns[5:]}))
    pooled = summary.pivot(index="seed", columns="arm", values="pooled_auc")
    gap = pooled.CA0 - pooled.CT
    lines = ["# T46 结果：随机划分下 ComBat 的增益来自哪类被试对", "",
             f"判读规则见 `{SPEC}`（sha256 `{sha(SPEC)}`）。ABIDE-I，按站点 × 诊断分层的 10 折，重复 10 次（种子 0 至 9）。"
             "下表为 10 次重复的均值；_min、_max 为重复间范围，不是置信区间。", "",
             table_md(pd.DataFrame(rows)), "",
             *[f"- K1 {arm}：{result[arm]}" for arm in COMBAT_ARMS],
             f"- K2：{result['K2'][0]}（10 次重复中 {result['K2'][1]} 次 CA 的合并 AUC 比 CT 高至少 0.01）",
             f"- 描述：CA0 减 CT 的合并 AUC，均值 {gap.mean():+.4f}，范围 {gap.min():+.4f} 至 {gap.max():+.4f}。",
             "", f"用时 {seconds / 60:.1f} 分钟。", ""]
    return "\n".join(lines), result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():
    files = [SPEC, Path("random_split_combat.py"), Path("tests/test_random_split_combat.py"),
             Path("harmonization_decomposition.py"), Path("representation_factorial.py")]
    return dict(spec_sha256=sha(SPEC), sources={str(p): sha(p) for p in files}, seeds=SEEDS, folds=FOLDS,
                cohort=["ABIDE-I", "pcp"], workers=WORKERS,
                split="StratifiedKFold(10, shuffle=True) on site:label",
                features="R3 tangent, training-fold log-Euclidean reference",
                arms=dict(N="none", CT="neuroCombat on training fold (eb, parametric, dx protected); test fold mapped as "
                                       "neuroCombatFromTraining (reimplemented, numpy 2), site only",
                          CA="neuroCombat on all subjects, dx protected (uses test labels)",
                          CA0="neuroCombat on all subjects, no covariates (transductive, no labels)"),
                classifier=f"StandardScaler + LogisticRegression(C={C}, max_iter=3000)")


def run():
    start = perf_counter()
    print(f"START T46 workers={WORKERS}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(config(), ensure_ascii=False, indent=2) + "\n")
    table, prep, _ = F.prepare_cohort("ABIDE-I", "pcp")
    y, s = table.label.to_numpy(), table.site.to_numpy()
    scores = {seed: {arm: np.full(len(y), np.nan) for arm in ARMS} for seed in SEEDS}
    jobs = [(seed, k, train, test) for seed in SEEDS for k, (train, test) in enumerate(splits(table, seed))]
    with parallel_config(backend="loky", inner_max_num_threads=1), \
            Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
        for seed, k, test, z, used in pool(delayed(fit_fold)(prep, y, s, *job) for job in jobs):
            for arm in ARMS:
                assert np.isnan(scores[seed][arm][test]).all()
                scores[seed][arm][test] = z[arm]
            print(f"TRAIN_DONE seed={seed} fold={k} seconds={used:.1f}", flush=True)
    assert all(np.isfinite(v).all() for d in scores.values() for v in d.values())
    base = table[["subject_id", "site", "label"]]
    pd.concat([base.assign(seed=seed, arm=arm, score=scores[seed][arm]) for seed in SEEDS for arm in ARMS],
              ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    base.to_csv(OUT / "subjects.csv", index=False)
    summary = summarize(table, scores)
    summary.to_csv(OUT / "summary_random_split.csv", index=False)
    text, result = report(summary, perf_counter() - start)
    (OUT / "report.md").write_text(text)
    print(f"COMPLETE T46 CT={result['CT']} K2={result['K2'][0]} seconds={perf_counter() - start:.0f}", flush=True)


def timing():
    """1 次重复中的 1 折，只记秒数。"""
    start = perf_counter()
    print("START T46 timing", flush=True)
    table, prep, _ = F.prepare_cohort("ABIDE-I", "pcp")
    preparation = perf_counter() - start
    train, test = splits(table, SEEDS[0])[0]
    used = fit_fold(prep, table.label.to_numpy(), table.site.to_numpy(), 0, 0, train, test)[-1]  # 不看分数
    record = dict(preparation_seconds=preparation, fold_seconds=used, folds=len(SEEDS) * FOLDS, workers=WORKERS,
                  estimated_seconds=preparation + len(SEEDS) * FOLDS * used / WORKERS)
    OUT.mkdir(exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"COMPLETE T46 timing fold_seconds={used:.1f} estimated_minutes={record['estimated_seconds'] / 60:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "run"))
    phase = parser.parse_args().phase
    with threadpool_limits(limits=1):
        timing() if phase == "timing" else run()


if __name__ == "__main__":
    main()
