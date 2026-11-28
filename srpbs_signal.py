"""T21 留一站点、随机分折、混杂变量与站点可识别度。"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from abide_class_pure_sites import select_model
from srpbs_features import VERSIONS, load_feature_rows
from srpbs_preprocess import DERIVED, OUT, SEED

TASKS = {
    "MDD": (2, ("COI", "HKH", "HRC", "HUH", "KUT", "UTO")),
    "SZ": (4, ("KTT", "KUT", "SWA", "UTO")),
}
CONFOUNDS = ("mean_fd", "age", "sex")
MIN_AUC = {"MDD": .60, "SZ": .65}


def task_indices(rows, task):
    diagnosis, sites = TASKS[task]
    eligible = rows.site.isin(sites) & rows.diag.isin([0, diagnosis]) & rows.exclude_reason.eq("")
    selected = np.flatnonzero(eligible)
    labels = rows.diag.eq(diagnosis).to_numpy(dtype=int)
    return selected, labels[selected]


def evaluation_folds(rows, indices, label, method):
    sites = rows.iloc[indices].site.to_numpy()
    if method == "loso":
        for site in sorted(set(sites)):
            held = sites == site
            yield indices[~held], indices[held]
    else:
        strata = rows.iloc[indices].site.to_numpy() + ":" + label.astype(str)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        for train, test in cv.split(indices, strata):
            yield indices[train], indices[test]


def score_task(rows, x, indices, label, method):
    full_labels = np.zeros(len(rows), dtype=int)
    full_labels[indices] = label
    probability = np.full(len(rows), np.nan)
    fold_index = np.full(len(rows), -1, dtype=int)
    for i, (train, test) in enumerate(evaluation_folds(rows, indices, label, method)):
        assert set(train).isdisjoint(test)
        if method == "loso":
            assert set(rows.iloc[test].site).isdisjoint(rows.iloc[train].site)
        fit = select_model(x, full_labels, train, SEED)
        assert np.isnan(probability[test]).all()
        probability[test] = fit.predict_proba(x[test])[:, 1]
        fold_index[test] = i
    assert np.isfinite(probability[indices]).all()
    return rows.iloc[indices][["participant_id", "site"]].assign(
        label=label, score=probability[indices], fold=fold_index[indices]
    )


def auc_summary(rows, task, version, method):
    results = []
    for site, group in rows.groupby("site", sort=True):
        results.append(dict(task=task, version=version, method=method, site=site, n=len(group),
                            n_case=int(group.label.sum()), auc=roc_auc_score(group.label, group.score)))
    mean_auc = float(np.mean([row["auc"] for row in results]))
    context = dict(task=task, version=version, method=method, n=len(rows), n_case=int(rows.label.sum()))
    results.append(context | dict(site="mean_within_site", auc=mean_auc))
    if method in ("loso", "subject_cv"):
        results.append(context | dict(site="pooled", auc=roc_auc_score(rows.label, rows.score),
                                      balanced_accuracy=balanced_accuracy_score(rows.label, rows.score.ge(.5))))
    return results


def site_identification(rows, x, version):
    hc = rows[rows.diag.eq(0) & rows.exclude_reason.eq("")]
    counts = hc.site.value_counts()
    hc = hc[hc.site.isin(counts.index[counts.ge(20)])]
    indices = hc.index.to_numpy()
    label = hc.site.to_numpy()
    predicted = np.empty(len(hc), dtype=object)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for train, test in cv.split(indices, label):
        fit = make_pipeline(StandardScaler(), LogisticRegression(C=1)).fit(x[indices[train]], label[train])
        predicted[test] = fit.predict(x[indices[test]])
    return dict(task="HC", version=version, method="site_id", site="pooled", n=len(hc),
                balanced_accuracy=balanced_accuracy_score(label, predicted)), hc[["participant_id", "site"]].assign(
        task="HC", version=version, method="site_id", label=label, predicted_site=predicted
    )


def markdown(frame):
    headers = list(frame.columns)
    cells = [headers, ["---"] * len(headers)]
    for row in frame.itertuples(index=False, name=None):
        cells.append(["—" if pd.isna(value) else f"{value:.4f}" if isinstance(value, float) else str(value)
                      for value in row])
    return "\n".join("| " + " | ".join(row) + " |" for row in cells)


def report(results, aggregate):
    qc = pd.read_csv(OUT / "qc.csv", keep_default_na=False)
    suspect = qc.loc[qc.registration_suspect, ["participant_id", "site", "protocol", "epi_corr", "registration_review"]]
    pilot = json.loads((DERIVED / "pilot/preprocess_timing.json").read_text())
    full = json.loads((DERIVED / "preprocess_timing.json").read_text())
    reused = full.get("reused", 0)
    full_time = (
        f"全量 {full['n']} 人，复用首轮完成的 {reused} 人，剩余 {full['n'] - reused} 人续跑用时 "
        f"{full['wall_seconds']/3600:.2f} 小时。"
        if reused else f"全量 {full['n']} 人，同阶段用时 {full['wall_seconds']/3600:.2f} 小时。"
    )
    metrics = results.loc[results.site.isin(["mean_within_site", "pooled"])].set_index(
        ["task", "version", "site", "method"]
    ).auc.sort_index()
    lines = [
        "# T21 SRPBS 预处理与跨站点信号",
        f"试点 {pilot['n']} 人，预处理至 ROI 时间序列用时 {pilot['wall_seconds']/60:.1f} 分钟。"
        f"{full_time}",
        "## 质控与保留人数",
        markdown(aggregate.rename(columns={"site": "站点", "diag": "诊断", "total": "原始人数",
                                           "excluded": "排除", "kept": "保留"})),
        "## 可疑配准",
        markdown(suspect) if len(suspect) else "未发现低于协议阈值的被试。",
        "## R1–R3",
    ]
    usable = []
    verdicts = []
    for task in TASKS:
        main = metrics.loc[(task, "nogsr", "mean_within_site")]
        accepted = main.loso >= MIN_AUC[task]
        if accepted:
            usable.append(task)
        r2 = []
        for field, desc in zip(CONFOUNDS, ("头动", "年龄", "性别")):
            value = main[field]
            status = ""
            if accepted:
                status = "（符合 R2 界限）" if .4 < value < .6 else f"（{desc}可能解释部分差异）"
            r2.append(f"{desc} AUC {value:.4f}{status}")
        r3 = []
        for mode in VERSIONS:
            for aggregation in ("mean_within_site", "pooled"):
                cv = metrics.loc[(task, mode, aggregation)]
                r3.append(f"{cv.subject_cv - cv.loso:+.4f}")
        verdicts.append([task, f"{main.loso:.4f}", f"{task} 可用" if accepted else f"{task} 未达门槛",
                         "，".join(r2), *r3])
    headers = ["任务", "LOSO 主 AUC", "R1", "R2",
               "R3 nogsr 站点内", "R3 nogsr 合并", "R3 gsr 站点内", "R3 gsr 合并"]
    lines.append(markdown(pd.DataFrame(verdicts, columns=headers)))
    if not usable:
        lines.append("SRPBS 在本流程下信号不足。")

    for task in TASKS:
        model = results.loc[results.task.eq(task)]
        lines.extend([f"## {task} 各站点及合并指标",
                      markdown(model[["version", "method", "site", "n", "n_case", "auc", "balanced_accuracy"]])])
    lines.extend(["## 站点可识别度", markdown(results.loc[results.method.eq("site_id"),
                                                         ["version", "n", "balanced_accuracy"]]),
                  "性别分数使用原始编码，1 为男性，2 为女性。",
                  "局限包括各站点协议和场图格式不一，本流程未做层间时间校正和场图畸变校正。"
                  "CIN 协议 14 有 62 人的左右方向无法核实。这些被试仅纳入站点可识别度分析的候选样本。"])
    (OUT / "report.md").write_text("\n\n".join(lines) + "\n")


def run():
    aggregate = pd.read_csv(OUT / "summary_qc_by_site.csv")
    prediction_parts, summaries = [], []
    print("START T21 signal", flush=True)
    with threadpool_limits(limits=1):
        for version in VERSIONS:
            rows, x = load_feature_rows(OUT, DERIVED, version)
            for task, (diagnosis, sites) in TASKS.items():
                indices, label = task_indices(rows, task)
                chosen = rows.iloc[indices].groupby(["site", "diag"]).size()
                expected = (aggregate.loc[aggregate.site.isin(sites) & aggregate.diag.isin([0, diagnosis])]
                            .set_index(["site", "diag"]).kept.sort_index())
                assert chosen.to_dict() == expected.to_dict() and len(expected) == 2 * len(sites)
                for method in ("loso", "subject_cv"):
                    predictions = score_task(rows, x, indices, label, method)
                    prediction_parts.append(predictions.assign(task=task, version=version, method=method))
                    summaries.extend(auc_summary(predictions, task, version, method))
                    print(f"TRAIN_DONE task={task} version={version} method={method}", flush=True)
                for field in CONFOUNDS:
                    predictions = rows.iloc[indices][["participant_id", "site"]].assign(
                        label=label, score=rows.iloc[indices][field].to_numpy(dtype=float)
                    )
                    summaries.extend(auc_summary(predictions, task, version, field))
            summary, pred = site_identification(rows, x, version)
            summaries.append(summary)
            prediction_parts.append(pred)
            print(f"TRAIN_DONE task=HC version={version} method=site_id", flush=True)
    results = pd.DataFrame(summaries)
    pd.concat(prediction_parts, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    results.to_csv(OUT / "summary_signal.csv", index=False)
    report(results, aggregate)
    print("COMPLETE T21 signal", flush=True)


if __name__ == "__main__":
    run()
