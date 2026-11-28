"""T23 原文对照与本地配对自助汇总的入口。"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from published_methods_benchmark import (
    COHORTS, OUT, PADDED_SITES, REPOSITORIES, SEEDS, STAGE1_SEEDS, STAGE2_BUDGET_SECONDS, STAGE2_ORDER,
    benchmark_rows, loso_split, t22_reference,
)
from representation_factorial_report import bootstrap_aucs, bootstrap_plan, markdown

# Stage 1 compares each codebase with the corresponding published evaluation.
PAPER_METRICS = {
    "BrainNetCNN": (.749, .024, "BNT (NeurIPS 2022), Table 1"),
    "BNT": (.802, .010, "BNT (NeurIPS 2022), Table 1"),
    "BrainGNN": (.624, .035, "BNT (NeurIPS 2022), Table 1"),
    "BrainOOD": (.6352, .0428, "BrainOOD (ICLR 2025), Table 3"),
    "DeCI": (.6372, .0133, "DeCI (TMI 2026), Table IV, ABIDE-120"),
}
STAGE1_FOLDS = {"BrainOOD": 10, "DeCI": 5}


def stage1_summary():
    records = []
    experiments = [(method, "local") for method in REPOSITORIES] + [("BNT", "author")]
    for method, dataset in experiments:
        published, paper_sd, source = PAPER_METRICS[method]
        seed_scores, seed_accuracy, train_diagnostics, seconds = [], [], [], []
        seeds = (0,) if method == "BrainOOD" else STAGE1_SEEDS
        fold_scores = []
        for seed in seeds:
            stem = f"stage1r1_{method}_{dataset}_s{seed}"
            folds = [OUT / f"{stem}_f{fold}.json" for fold in range(STAGE1_FOLDS[method])] if method in STAGE1_FOLDS else [OUT / f"{stem}.json"]
            if method == "BrainNetCNN" and seed == 0:
                folds = [OUT / "stage1_BrainNetCNN.json"]
            finished = [json.loads(path.read_text()) for path in folds if path.is_file()]
            seconds.extend(fold["seconds"] for fold in finished)
            if method == "BrainOOD":
                fold_scores = [fold["auc"] for fold in finished]
            if len(finished) == len(folds):
                seed_scores.append(float(np.mean([fold["auc"] for fold in finished])))
                if method == "BrainGNN":
                    seed_accuracy.append(finished[0]["accuracy"])
                    trace = pd.read_csv(OUT / f"{stem}_epochs.csv")
                    train_diagnostics.append([trace.train_loss.iloc[0], trace.train_loss.iloc[-1],
                                              trace.train_auc.iloc[0], trace.train_auc.iloc[-1]])
        n_seeds = len(seed_scores)
        complete = n_seeds == len(seeds)
        observed = float(np.mean(seed_scores)) if complete else np.nan
        observed_sd = float(np.std(seed_scores, ddof=1)) if complete and n_seeds > 1 else np.nan
        gap = observed - published
        eligible = None
        status = "待完成种子 0 的十折" if method == "BrainOOD" else "待完成五种子"
        if complete:
            if method == "BrainOOD":
                eligible = observed >= .60
                status = "适配，通过" if eligible else "适配，低于 0.60"
            elif method == "DeCI":
                eligible = True
                status = "适配，原文只作参照"
            elif method == "BrainGNN":
                eligible = False
                status = "未能复现"
            else:
                eligible = True
                status = "复现成功" if abs(gap) <= .03 else "超出 0.03，见来源核对"
        records.append(dict(method=method, dataset=dataset, metric="AUROC", published=published, published_sd=paper_sd,
                            n_seeds=n_seeds, n_fits=len(seconds), expected_fits=len(seeds) * STAGE1_FOLDS.get(method, 1),
                            seed_scores=json.dumps(seed_scores), observed=observed, observed_sd=observed_sd,
                            difference=gap, status=status, source=source, seconds=sum(seconds), eligible=eligible,
                            accuracy_mean=float(np.mean(seed_accuracy)) if seed_accuracy else np.nan,
                            accuracy_sd=float(np.std(seed_accuracy, ddof=1)) if len(seed_accuracy)>1 else np.nan,
                            train_diagnostics=json.dumps(train_diagnostics), fold_scores=json.dumps(fold_scores)))
    return pd.DataFrame(records)


def aligned_run(panel, rows, method, seed):
    run = panel.loc[panel.method.eq(method) & panel.seed.eq(seed)].set_index("subject_id")
    ids = rows.subject_id.to_numpy()
    assert run.index.is_unique and set(run.index) == set(ids)
    run = run.loc[ids]
    np.testing.assert_array_equal(run.site, rows.site)
    np.testing.assert_array_equal(run.label, rows.label)
    assert run.groupby("site").seconds.nunique().eq(1).all() and np.isfinite(run.score).all()
    return run


def publish_method(method):
    files = sorted(OUT.glob(f"loso_{method}_*_predictions.csv"))
    predictions = pd.concat([pd.read_csv(path, float_precision="round_trip") for path in files], ignore_index=True)
    assert set(predictions.method) == {method} and set(predictions.cohort) == set(COHORTS)
    assert set(predictions.seed) == set(SEEDS)
    n_folds = 0
    for cohort in COHORTS:
        rows = benchmark_rows(cohort)
        panel = predictions.loc[predictions.cohort.eq(cohort)]
        n_folds += rows.site.nunique()
        for seed in SEEDS:
            aligned_run(panel, rows, method, seed)
    assert len(files) == n_folds * len(SEEDS)
    destination = OUT / f"predictions_{method}.csv"
    temporary = OUT / f"predictions_{method}.pending.csv"
    predictions.to_csv(temporary, index=False)
    temporary.replace(destination)


def stage2_summary(predictions, methods=None):
    methods = tuple(REPOSITORIES) if methods is None else methods
    assert set(predictions.cohort) == set(COHORTS)
    results, pairs = [], []
    for cohort in COHORTS:
        rows = benchmark_rows(cohort)
        ids, labels, sites = (rows[key].to_numpy() for key in ("subject_id", "label", "site"))
        panel = predictions.loc[predictions.cohort.eq(cohort)]
        assert set(panel[["method", "seed"]].itertuples(index=False, name=None)) == {
            (method, seed) for method in methods for seed in SEEDS
        }
        plan = bootstrap_plan(sites, labels)
        baselines = {f"{rep}+M0": t22_reference(cohort, rep).set_index("subject_id").loc[ids, "score"].to_numpy()
                     for rep in ("R1", "R3")}
        estimates = {method: bootstrap_aucs(scores, plan) for method, scores in baselines.items()}
        scores_by_run = {(method, "基线"): (scores, {}) for method, scores in baselines.items()}
        for method in methods:
            logits = []
            for seed in SEEDS:
                run = aligned_run(panel, rows, method, seed)
                score = run.score.to_numpy()
                scores_by_run[method, seed] = score, run.groupby("site").seconds.first().to_dict()
                logits.append(score)
            scores_by_run[method, "集成"] = np.mean(logits, axis=0), {}

        site_aucs = {}
        for (method, seed), (score, time_by_site) in scores_by_run.items():
            assert np.isfinite(score).all()
            context = dict(cohort=cohort, method=method, seed=seed)
            centered = np.empty_like(score)
            within = []
            for site, (cases, controls, *_draws) in plan.items():
                indices = np.r_[cases, controls]
                y, s = labels[indices], score[indices]
                centered[indices] = s - s.mean()
                within.append(roc_auc_score(y, s))
                results.append(context | dict(site=site, auc=within[-1], seconds=time_by_site.get(site),
                                              balanced_accuracy=balanced_accuracy_score(y, s >= 0)))
            site_aucs[method, seed] = np.array(within)
            results.extend([
                context | dict(site="mean_within_site", auc=float(np.mean(within))),
                context | dict(site="pooled", auc=roc_auc_score(labels, score),
                               auc_centered=roc_auc_score(labels, centered),
                               balanced_accuracy=balanced_accuracy_score(labels, score >= 0)),
            ])
            if seed == "集成":
                sampled = bootstrap_aucs(score, plan)
                for baseline in baselines:
                    difference = np.array(within) - site_aucs[baseline, "基线"]
                    lo, hi = np.percentile((sampled - estimates[baseline]).mean(axis=0), [2.5, 97.5])
                    pairs.append(dict(cohort=cohort, method=method, baseline=baseline, mean_diff=difference.mean(),
                                      p025=lo, p975=hi, site_win_rate=np.mean(difference > 0)))
    return pd.DataFrame(results), pd.DataFrame(pairs)


def stage2_report(auc, paired, stage1, methods):
    average = auc.loc[auc.site.eq("mean_within_site")]
    combined = auc.loc[auc.site.eq("pooled")]
    primary = paired.loc[paired.baseline.eq("R3+M0")]
    decisions, winners = [], []
    for method, group in primary.groupby("method"):
        strong = group.mean_diff.ge(.02) & group.p025.gt(0)
        if strong.sum() >= 2 and group.loc[~strong, "mean_diff"].gt(-.01).all():
            verdict = "优于 R3+M0"
            winners.append((group.mean_diff.mean(), method))
        elif group.mean_diff.le(-.02).sum() >= 2:
            verdict = "不如 R3+M0"
        else:
            verdict = "与 R3+M0 相当"
        decisions.append([method, verdict])

    def value(table, cohort, method, seed, metric):
        match = table.cohort.eq(cohort) & table.method.eq(method) & table.seed.eq(seed)
        return float(table.loc[match, metric].item())

    results = []
    for cohort in COHORTS:
        for method in (*methods, "R1+M0", "R3+M0"):
            seed = "集成" if method in methods else "基线"
            scores = [value(average, cohort, method, s, "auc") for s in SEEDS] if method in methods else []
            results.append([cohort, method, f"{value(average, cohort, method, seed, 'auc'):.4f}",
                            f"{np.mean(scores):.4f} [{min(scores):.4f}, {max(scores):.4f}]" if scores else "—",
                            f"{value(combined, cohort, method, seed, 'auc'):.4f}",
                            f"{value(combined, cohort, method, seed, 'auc_centered'):.4f}",
                            f"{value(combined, cohort, method, seed, 'balanced_accuracy'):.4f}"])
    differences = []
    for rec in stage1.loc[stage1.dataset.eq("local") & stage1.method.isin(methods)].itertuples():
        score = rec.observed
        loso = value(average, "ABIDE-I", rec.method, "集成", "auc")
        differences.append([rec.method, f"{score:.4f}", f"{loso:.4f}", f"{score - loso:+.4f}"])
    winner_text = "；".join(f"{method}（{gain:+.4f}）" for gain, method in sorted(winners, reverse=True))
    sensitivity = []
    for cohort in COHORTS:
        kept = auc.loc[auc.cohort.eq(cohort) & ~auc.site.isin((*PADDED_SITES[cohort], "pooled", "mean_within_site"))]
        deci = kept.loc[kept.method.eq("DeCI") & kept.seed.eq("集成")].set_index("site").auc
        control = kept.loc[kept.method.eq("R3+M0")].set_index("site").auc
        assert set(deci.index) == set(control.index)
        sensitivity.append([cohort, "、".join(PADDED_SITES[cohort]) or "—", len(deci), f"{deci.mean():.4f}",
                            f"{control.mean():.4f}", f"{(deci - control).mean():+.4f}"])
    return [
        "## 阶段 2 留一站点比较（含 B4）",
        markdown(["队列", "方法", "站点内 AUC", "单种子平均 [范围]", "合并 AUC", "中心化合并 AUC", "平衡准确率"], results),
        "## 配对差",
        "区间为 1,000 次站点内、分诊断自助重抽的第 2.5 和 97.5 百分位数，反映测试被试抽样波动，不能作置信区间使用。",
        markdown(["队列", "方法", "对照", "AUC 差", "区间", "站点胜率"], [
            [r.cohort, r.method, r.baseline, f"{r.mean_diff:+.4f}", f"[{r.p025:+.4f}, {r.p975:+.4f}]",
             f"{r.site_win_rate:.1%}"] for r in paired.itertuples()]),
        "## B1 和 B2",
        markdown(["方法", "B1 判读"], decisions),
        f"B2 按三个队列平均差排序为 {winner_text}。" if winners else "B2 在本设定下 R3+M0 是第一梯队。",
        "## B3 ABIDE-I 原文划分与留一站点",
        "阶段 1 为原文划分下的测试 AUROC，阶段 2 为集成预测的站点内 AUROC 平均。分数差同时涉及划分、汇总口径和集成。",
        markdown(["方法", "阶段 1", "阶段 2", "阶段 1 − 阶段 2"], differences),
        "## DeCI 补零站点敏感性分析",
        markdown(["队列", "排除的测试站点", "保留站点", "DeCI AUC", "R3+M0 AUC", "配对差"], sensitivity),
        f"阶段 2 各折训练耗时之和为 {auc.seconds.sum():.1f} 秒。各折详见 `summary_auc.csv`。",
    ]


def timing_summary(methods):
    runs = [json.loads(path.read_text()) for path in sorted(OUT.glob("timing_*.json"))]
    wave_paths = {method: OUT / f"throughput_{method}.json" for method in methods}
    if {r["method"] for r in runs} != set(methods) or not all(path.is_file() for path in wave_paths.values()):
        return None
    assert len(runs) == len(methods) and len({r["site"] for r in runs}) == 1
    pools = []
    for cohort in COHORTS:
        rows = benchmark_rows(cohort)
        for site in sorted(rows.site.unique()):
            train, valid, _ = loso_split(rows, site)
            pools.append(len(train) + len(valid))
    folds = len(pools)
    seconds = sum(r["wall_seconds"] for r in runs)
    assert all(r["n_train"] + r["n_valid"] == max(pools) for r in runs)
    wave_records = {method: json.loads(path.read_text()) for method, path in wave_paths.items()}
    selected_workers = {}
    parallel_seconds = 0.0
    scale = len(SEEDS) * sum(pools) / max(pools)
    for run in runs:
        method = run["method"]
        waves = wave_records[method]
        assert [wave["workers"] for wave in waves] == [1, 2, 3] and waves[0]["status"] == "完成"
        for wave in waves:
            if wave["status"] == "完成":
                wave["speedup"] = wave["epochs_per_second"] / waves[0]["epochs_per_second"]
        best = max((wave for wave in waves if wave["status"] == "完成"), key=lambda wave: wave["speedup"])
        selected_workers[method] = best["workers"]
        run["projected_serial_seconds"] = run["wall_seconds"] * scale
        run["projected_parallel_seconds"] = run["projected_serial_seconds"] / best["speedup"]
        parallel_seconds += run["projected_parallel_seconds"]
    timing = dict(site=runs[0]["site"], runs=runs, n_folds=folds,
                  n_trainings=folds * len(SEEDS) * len(runs),
                  serial_estimated_seconds=seconds * scale, estimated_seconds=parallel_seconds,
                  parallel_all_folds_at_max_seconds=parallel_seconds * folds * max(pools) / sum(pools),
                  throughput=wave_records, selected_workers=selected_workers, budget_seconds=STAGE2_BUDGET_SECONDS)
    (OUT / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    return timing


def display_mean(mean, sd):
    if pd.isna(mean):
        return "—"
    return f"{mean:.4f}" if pd.isna(sd) else f"{mean:.4f} ± {sd:.4f}"


def main():
    stage1 = stage1_summary()
    stage1.to_csv(OUT / "summary_stage1.csv", index=False)
    report = [
        "# T23 已发表方法复现与留一站点比较（修订 2）",
        "## 阶段 1 ABIDE-I",
        "BrainOOD 按修订 2 仅用种子 0 的十折 AUROC 均值判定。其余方法报告种子 0–4 的 AUROC 均值和样本标准差。"
        "DeCI 每个种子先平均五折。"
        "BrainNetCNN 的种子 0 沿用初版同配置运行，保持发布模型测试时的 dropout。",
        markdown(["方法", "数据", "完成种子", "完成训练", "原文", "本次", "本次 − 原文", "判定", "训练秒数"], [
            [r.method, "作者" if r.dataset == "author" else "本地", r.n_seeds,
             f"{r.n_fits}/{r.expected_fits}",
             display_mean(r.published, r.published_sd), display_mean(r.observed, r.observed_sd),
             format_number(r.difference, "+.4f"), r.status, f"{r.seconds:.1f}"]
            for r in stage1.itertuples()
        ]),
        "### BNT 数据对照",
        "两组均用发布实现、同样的 64 批量、200 epoch、70%／10%／20% 实际比例、验证 AUROC 与种子 0–4。"
        "本地输入为 1,035 人（505 例）的 CC200 相关矩阵，作者文件为 1,009 人（516 例）的 200×200 相关矩阵。"
        "作者文件的原始站点字段有 19 个取值，发布代码将该字段用于分层。两组在相同设置下的差反映数据与其分层的合并影响，"
        "作者数据上与论文的剩余差距还可能包含软件版本和论文未给出原始种子带来的波动。"
        " [BNT 论文第 4.1 节及表 1](https://papers.nips.cc/paper_files/paper/2022/file/a408234a9b80604a9cf6ca518e474550-Paper-Conference.pdf)"
        " [作者数据指引](https://github.com/Wayfear/BrainNetworkTransformer/blob/8a588aadad0166209269fa114e5df4e42209e207/readme.md#dataset)",
        "阶段 2 的 SRPBS 有 178 个 ROI。BNT 发布版要求输入宽度能被注意力头数 4 整除。"
        "保留 178 个真实节点和 4 个注意力头，在特征末尾补两个恒零列，使输入宽度为 180。",
        "### BrainGNN 排查",
        "从同一被试的时间序列独立计算 Nilearn 收缩相关和偏相关。节点特征取 Fisher z，非自环边权取绝对值。"
        "验证了图和 T22 标签逐行一致。固定发布版第 0 折，轮级训练损失和训练 AUC 存入 CSV。"
        " [发布版 ABIDE 示例](https://github.com/xxlya/BrainGNN_Pytorch/tree/1e337e7a13af5e4374343fda81ce11b62c5ce566)",
        "### BrainOOD 与 DeCI 的本地适配",
        "BrainOOD 用本地样本量最小的 10 个站点分配 OOD 测试折，其余被试按站点×诊断补足各折。"
        "验证折沿用作者分折文件记录的站点排名配对规则。CC200 相关矩阵按发布版的逐图阈值稀疏化。"
        "本次以连续分数计算 pooled AUROC。发布版的二分类 ROC-AUC 函数对分数取整，论文值按修订只作参照。"
        " [BrainOOD 补充材料 C.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/9379ea6ba7a61a402c7750833848b99f-Supplemental-Conference.pdf)",
        "DeCI 在本地取前 120 帧，短序列末尾补零，再由模型逐被试归一化。"
        "数据适配器给每个被试一个形状为 (1,) 的目标，与模型输出对齐，避免发布训练中不同被试的标签发生广播。"
        "保留发布程序的梯度累积行为。阶段 1 沿用发布版在 CV 留出折按准确率选检查点的做法。"
        "阶段 2 仅用训练站点验证集选检查点。"
        " [DeCI 论文第 V-A 节和表 IV](https://arxiv.org/html/2602.08262v1#S5.SS1)",
    ]
    bnt = stage1.loc[stage1.method.eq("BNT")].set_index("dataset").observed
    if bnt.notna().all():
        report.insert(report.index("### BrainGNN 排查"),
                      f"作者数据减本地数据的 AUROC 均值差为 {bnt['author'] - bnt['local']:+.4f}。"
                      f"作者数据与论文差 {bnt['author'] - PAPER_METRICS['BNT'][0]:+.4f}，"
                      "更换数据后仍低于论文值，按修订保留 BNT 进入阶段 2。")
    gnn = stage1.loc[stage1.method.eq("BrainGNN")].iloc[0]
    diagnostics = json.loads(gnn.train_diagnostics)
    if diagnostics:
        summary = np.mean(diagnostics, axis=0)
        report.extend([f"已完成 BrainGNN 种子的平均训练损失从 {summary[0]:.4f} 变为 {summary[1]:.4f}，"
                       f"训练 AUROC 从 {summary[2]:.4f} 变为 {summary[3]:.4f}。"
                       f"测试准确率为 {display_mean(gnn.accuracy_mean, gnn.accuracy_sd)}。"
                       "修订 2 确认 BrainGNN 未能复现，阶段 2 排除。"])
    if stage1.n_fits.eq(stage1.expected_fits).all():
        passed = set(stage1.loc[stage1.dataset.eq("local") & stage1.eligible.eq(True), "method"])
        methods = [method for method in STAGE2_ORDER if method in passed]
        (OUT / "stage1_r2_complete.json").write_text(json.dumps({"eligible_methods": methods}, indent=2) + "\n")
        timing = timing_summary(methods)
        if timing is not None:
            report.extend([
                "## 阶段 2 实测计时",
                f"计时留出 {timing['site']}，为 ABIDE-I 训练人数最大的折。"
                f"按各折训练及验证人数换算 {timing['n_trainings']} 次训练。"
                f"估计顺序墙钟 {timing['serial_estimated_seconds'] / 3600:.2f} 小时，"
                f"按各方法实测最快的进程数运行估计 {timing['estimated_seconds'] / 3600:.2f} 小时。"
                f"若各折都按最大折计算，并行估计 {timing['parallel_all_folds_at_max_seconds'] / 3600:.2f} 小时。"
                f"正式运行墙钟上限为 {timing['budget_seconds'] / 3600:.0f} 小时。",
                markdown(["方法", "训练人数", "验证人数", "单进程整折秒数", "CUDA 设备", "进程数", "预计墙钟小时"], [
                    [r["method"], r["n_train"], r["n_valid"], f"{r['wall_seconds']:.1f}", r["gpu"],
                     timing["selected_workers"][r["method"]], f"{r['projected_parallel_seconds'] / 3600:.2f}"]
                    for r in timing["runs"]
                ]),
                "并行短窗用同一个最大折。各进程在数据就绪且 CUDA 上下文初始化后同时起跑。"
                "吞吐为总训练轮数除以首个开始至最后结束的时间，包含模型初始化。",
                "显存为约每 0.25 秒采样的整卡用量，包含当时的背景占用。各并行短窗只用于估计吞吐。",
                markdown(["方法", "进程数", "完成轮数", "总轮／秒", "相对单进程", "背景 MiB", "整卡峰值 MiB", "状态"], [
                    [method, w["workers"], w.get("epochs", "—"), format_number(w.get("epochs_per_second"), ".3f"),
                     format_number(w.get("speedup"), ".2f"), w["device_baseline_mib"], w["device_peak_mib"], w["status"]]
                    for method, waves in timing["throughput"].items() for w in waves
                ]),
            ])
        outputs = [OUT / f"predictions_{method}.csv" for method in methods]
        if timing is not None and all(output.is_file() for output in outputs):
            predictions = pd.concat([pd.read_csv(p, float_precision="round_trip") for p in outputs], ignore_index=True)
            auc, paired = stage2_summary(predictions, methods)
            predictions.to_csv(OUT / "predictions.csv", index=False)
            auc.to_csv(OUT / "summary_auc.csv", index=False)
            paired.to_csv(OUT / "summary_paired.csv", index=False)
            report.extend(stage2_report(auc, paired, stage1, methods))
            if (OUT / "run_wall.json").is_file():
                wall = json.loads((OUT / "run_wall.json").read_text())
                report.append(f"正式运行实测墙钟 {wall['total_seconds'] / 3600:.2f} 小时，包含各方法间的写盘与核验。")
        elif timing is not None and timing["estimated_seconds"] > timing["budget_seconds"]:
            report.append(f"预计墙钟超过 {timing['budget_seconds'] / 3600:.0f} 小时，停在计时门槛。")
        else:
            report.append("阶段 2 正式结果待齐备。")
    else:
        report.extend(["## 阶段 2 状态", "等待 BrainOOD 种子 0 的十折检查完成。"])
        brainood = stage1.loc[stage1.method.eq("BrainOOD")].iloc[0]
        if 0 < brainood.n_fits < brainood.expected_fits:
            per_fit = brainood.seconds / brainood.n_fits
            remaining = (brainood.expected_fits - brainood.n_fits) * per_fit / 3600
            report.append(f"BrainOOD 已完成 {brainood.n_fits}/{brainood.expected_fits} 折，"
                          f"每折实测平均 {per_fit:.1f} 秒，预计剩余 {remaining:.2f} 小时。")
    report.extend([
        "## 环境与兼容补丁",
        "代码提交、包版本、随机种子和补丁哈希见 `config.json`，补丁在 `patches/`。"
        "发布模型和优化器在本地运行，受试者数据留在本地。",
        "- `BrainNetworkTransformer.patch` 为新版 PyTorch 传递注意力接口的 `is_causal`，"
        "并将注意力输入宽度与 ROI 节点数分别读取。",
        "- `BrainGNN_Pytorch.patch` 从新版 PyG 的 `TopKPooling.select.weight` 读取原池化权重。",
        "- `BrainOOD.patch` 关闭未使用的数据和日志入口。邻接矩阵、掩码与重建按实际 ROI 数建形，"
        "高通层采用发布的隐藏输入接口，隐藏宽度仍为 100。"
        "通过新版 PyG 的公开接口启用 Bernoulli 采样掩码。已用三节点图验证全零掩码与清除行为。",
    ])
    (OUT / "report.md").write_text("\n\n".join(report) + "\n")


def format_number(value, spec=".4f"):
    return "—" if pd.isna(value) else format(value, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-method", choices=STAGE2_ORDER)
    args = parser.parse_args()
    if args.publish_method:
        publish_method(args.publish_method)
    else:
        main()
