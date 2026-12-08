"""T44 三项快速核对（docs/tasks/T44_offsets_ranking_reference_location.md）：只读已保存的分数。"""
import hashlib
import json
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import abide2_replication as A
import harmonization_decomposition as H
import power_analysis as power
import representation_factorial as F
from threshold_analysis import best_thr

OUT = Path("outputs/T44")
SPEC = Path("docs/tasks/T44_offsets_ranking_reference_location.md")
T43 = Path("outputs/T43")
CELLS = A.CELL_NAMES
OBSERVED_TAU = -7 / 15  # T42 H13 实测 −0.467（六格 15 对中 4 对同序、11 对反序）
DRAWS, PERMUTATIONS, SEED = 10000, 10000, 0


def metrics(y, s, z, oos):
    sites = sorted(set(s))
    ba = []
    for h in sites:
        thr = best_thr(y[s != h], oos[h][s != h])
        zt, yt = z[s == h], y[s == h]
        ba.append(((zt[yt == 1] >= thr).mean() + (zt[yt == 0] < thr).mean()) / 2)
    within = [roc_auc_score(y[s == a], z[s == a]) for a in sites]
    return dict(mean_within_auc=np.mean(within), **H.decomposition(y, z, s), ba_oos=np.mean(ba)), np.array(within)


def offsets():
    rows = []
    for name, summary_name in (("predictions.csv", "summary_rank_location.csv"),
                               ("predictions_abide2.csv", "summary_rank_location_abide2.csv")):
        pred = pd.read_csv(T43 / name, dtype={"subject_id": str}, float_precision="round_trip")
        archived = pd.read_csv(T43 / summary_name, float_precision="round_trip").set_index(["cohort", "arm"])
        for cohort, panel in pred.groupby("cohort", sort=False):
            base = panel[panel.arm.eq("B0") & panel.kind.eq("loso")].reset_index(drop=True)
            y, s = base.label.to_numpy(), base.site.to_numpy()
            index = pd.Series(np.arange(len(base)), index=base.subject_id)
            results, within = {}, {}
            for arm in H.ARMS:
                loso = panel[panel.arm.eq(arm) & panel.kind.eq("loso")]
                assert loso.subject_id.tolist() == base.subject_id.tolist()
                oos = {h: np.full(len(base), np.nan) for h in sorted(set(s))}
                for h, group in panel[panel.arm.eq(arm) & panel.kind.eq("oos")].groupby("held_out_site"):
                    oos[h][index[group.subject_id].to_numpy()] = group.score.to_numpy()
                z = loso.score.to_numpy()
                results[arm], within[arm] = metrics(y, s, z, oos)
                old = archived.loc[(cohort, arm)]
                np.testing.assert_allclose([results[arm][k] for k in ("mean_within_auc", "pooled_auc", "ba_oos")],
                                           [old.mean_within_auc, old.pooled_auc, old.ba_oos], atol=1e-12, rtol=0)
                if arm in H.FEATURE_ARMS:
                    plus = f"{arm}+S"
                    results[plus], within[plus] = metrics(y, s, H.center(z, s), {h: H.center(v, s) for h, v in oos.items()})
                    np.testing.assert_array_equal(within[plus], within[arm])
            for arm, values in results.items():
                rows.append(dict(cohort=cohort, arm=arm, **values,
                                 diff_pooled_auc=values["pooled_auc"] - results["B0"]["pooled_auc"],
                                 diff_within_auc=values["mean_within_auc"] - results["B0"]["mean_within_auc"],
                                 diff_ba_oos=values["ba_oos"] - results["B0"]["ba_oos"]))
    out = pd.DataFrame(rows)
    plus = out[out.arm.str.endswith("+S")].copy()
    s_rows = out[out.arm.eq("S")].set_index("cohort")
    plus["pooled_minus_S"] = plus.pooled_auc - plus.cohort.map(s_rows.pooled_auc)
    plus["within_minus_S"] = plus.mean_within_auc - plus.cohort.map(s_rows.mean_within_auc)
    plus["ba_minus_S"] = plus.ba_oos - plus.cohort.map(s_rows.ba_oos)
    met = int(plus.pooled_minus_S.abs().le(.02).sum())
    same_sign = int((np.sign(plus.pooled_minus_S) == np.sign(plus.within_minus_S)).sum())
    assert len(plus) == 16
    verdict = "成立" if met >= 13 else "不成立" if met <= 10 else "部分"
    return out, plus, verdict, met, same_sign


def delong_cov(scores, labels):
    """六个方法 AUC 的 DeLong 协方差：病例、对照结构分量的样本协方差除以各自人数之和。"""
    cases, controls = scores[labels == 1], scores[labels == 0]
    wins = (cases[:, None, :] > controls[None, :, :]) + .5 * (cases[:, None, :] == controls[None, :, :])
    v10, v01 = wins.mean(axis=1), wins.mean(axis=0)
    return v10.mean(axis=0), np.cov(v10, rowvar=False) / len(cases) + np.cov(v01, rowvar=False) / len(controls)


def cohort_cells(cohort, pred):
    table = F.cohort_table(cohort)
    scores = np.column_stack([power.aligned_column(table, pred[(pred.representation + "+" + pred.method).eq(c)])
                              for c in CELLS])
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(set(s))
    pairs = [delong_cov(scores[s == a], y[s == a]) for a in sites]
    return np.array([p[0] for p in pairs]), [p[1] for p in pairs], sites


def kendall(a, b):
    """逐行 Kendall τ（六个方法、无并列）。"""
    i, j = np.triu_indices(a.shape[1], k=1)
    return (np.sign(a[:, i] - a[:, j]) * np.sign(b[:, i] - b[:, j])).sum(axis=1) / len(i)


def ranking_reference():
    t22 = pd.read_csv(F.OUT / "predictions.csv", dtype={"subject_id": str}, float_precision="round_trip")
    t22 = t22[t22.cohort.eq("ABIDE-I") & t22.variant.eq("pcp")]
    t42 = pd.read_csv(A.OUT / "predictions.csv", dtype={"subject_id": str}, float_precision="round_trip")
    first, cov_first, sites = cohort_cells("ABIDE-I", t22)
    second, cov_second, _ = cohort_cells("ABIDE-II", t42)
    old = pd.read_csv("outputs/T26/summary_tau_diff.csv", float_precision="round_trip")
    old = old[old.cohort.eq("ABIDE-I") & old.method.eq("R3+M0") & old.baseline.eq("R1+M0")].set_index("site").loc[sites]
    contrast = np.zeros(len(CELLS))
    contrast[[0, 1]] = 1, -1
    np.testing.assert_allclose([contrast @ c @ contrast for c in cov_first], old.v, atol=1e-12, rtol=0)
    observed = kendall(first.mean(axis=0)[None], second.mean(axis=0)[None])[0]
    assert np.isclose(observed, OBSERVED_TAU)
    rng = np.random.default_rng(SEED)
    error = [np.mean([rng.multivariate_normal(np.zeros(len(CELLS)), c, size=DRAWS, method="eigh") for c in covs], axis=0)
             for covs in (cov_first, cov_second)]
    truth = {"a_equal": np.zeros(len(CELLS)), "b_abide1": first.mean(axis=0)}
    rows = []
    for scenario, mu in truth.items():
        tau = kendall(mu + error[0], mu + error[1])
        ranks = (-(mu + error[1])).argsort(axis=1).argsort(axis=1) + 1
        top_two_low = ((ranks[:, CELLS.index("R3+L1")] >= 4) & (ranks[:, CELLS.index("R3+M0")] >= 4)).mean()
        rows.append(dict(scenario=scenario, draws=DRAWS, tau_mean=tau.mean(),
                         **dict(zip(("tau_p025", "tau_p50", "tau_p975"), np.percentile(tau, [2.5, 50, 97.5]))),
                         p_tau_le_observed=np.mean(tau <= OBSERVED_TAU + 1e-9), p_top_two_rank4_or_lower=top_two_low,
                         observed_tau=observed))
    out = pd.DataFrame(rows)
    p = out.set_index("scenario").at["b_abide1", "p_tau_le_observed"]
    verdict = ("按 ABIDE-I 的估计差异为真，这样的翻转在现有站点数下不意外" if p >= .05 else
               "翻转超出两队列测试抽样能解释的范围；真实差异可能随队列改变")
    return out, verdict


def abide2_motion(table):
    values = []
    for row in table.itertuples(index=False):
        base = f"{row.subject_id}_{row.session}"
        item = loadmat(A.RAW / row.subject_id / row.session / "func" / (base + A.MASK_SUFFIX),
                       simplify_cells=True)["motion_data"][-1]
        assert np.isclose(item["FD_threshold"], .5)
        values.append(float(item["remaining_frame_mean_FD"]))
    return np.array(values)


def covariates():
    abide = pd.read_csv(F.ABIDE_SUBJECTS).rename(columns={"FILE_ID": "subject_id", "AGE_AT_SCAN": "age",
                                                          "func_mean_fd": "fd"})
    srpbs = pd.read_csv(F.SRPBS_SUBJECTS, keep_default_na=False).rename(columns={"participant_id": "subject_id",
                                                                                 "mean_fd": "fd"})
    abide2 = pd.read_csv(F.ABIDE2_SUBJECTS, dtype={"subject_id": str})
    abide2["fd"] = abide2_motion(abide2)
    sources = {"ABIDE-I": abide, "MDD": srpbs, "SZ": srpbs, "ABIDE-II": abide2}
    locations = pd.concat([pd.read_csv("outputs/T31/summary_location.csv"), pd.read_csv(A.OUT / "summary_location.csv")])
    rows = []
    for cohort, source in sources.items():
        table = F.cohort_table(cohort).merge(source[["subject_id", "age", "fd"]].astype({"subject_id": str}),
                                             on="subject_id", how="left", validate="one_to_one")
        assert table[["age", "fd"]].notna().all().all() or cohort == "ABIDE-I"
        site = table.groupby("site").agg(n_case=("label", "sum"), n=("label", "size"), age=("age", "mean"),
                                         fd=("fd", "mean"))
        place = locations[locations.cohort.eq(cohort)].set_index("site").loc[site.index]
        np.testing.assert_array_equal(site.n_case, place.n_case)
        np.testing.assert_array_equal(site.n - site.n_case, place.n_control)
        site["case_fraction"] = site.n_case / site.n
        x = place.relative_location.to_numpy()
        for name in ("case_fraction", "age", "fd"):
            v = site[name].to_numpy()
            rho = spearmanr(x, v).statistic
            if len(x) <= 8:
                null = np.array([spearmanr(x[list(p)], v).statistic for p in permutations(range(len(x)))])
            else:
                rng = np.random.default_rng(SEED)
                null = np.array([spearmanr(rng.permutation(x), v).statistic for _ in range(PERMUTATIONS)])
            rows.append(dict(cohort=cohort, covariate=name, n_sites=len(x), spearman=rho, n_permutations=len(null),
                             p_permutation=np.mean(np.abs(null) >= abs(rho) - 1e-12),
                             missing_subjects=int(table[name].isna().sum()) if name != "case_fraction" else 0))
    return pd.DataFrame(rows)


def markdown(frame, digits=3):
    head = "| " + " | ".join(frame.columns) + " |\n|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([head, *body])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = perf_counter()
    print("START T44", flush=True)
    OUT.mkdir(exist_ok=True)
    files = [SPEC, Path("offsets_ranking_location.py"), Path("tests/test_offsets_ranking_location.py"), Path("harmonization_decomposition.py"),
             Path("abide2_replication.py"), Path("power_analysis.py")]
    (OUT / "config.json").write_text(json.dumps(dict(spec_sha256=sha(SPEC), sources={str(p): sha(p) for p in files},
                                                     seed=SEED, draws=DRAWS, permutations=PERMUTATIONS), indent=2) + "\n")
    with threadpool_limits(1):
        table, plus, a_verdict, met, same_sign = offsets()
        print("DONE A", flush=True)
        reference, b_verdict = ranking_reference()
        print("DONE B", flush=True)
        location = covariates()
        print("DONE C", flush=True)
    table.to_csv(OUT / "summary_offsets.csv", index=False)
    reference.to_csv(OUT / "summary_tau_reference.csv", index=False)
    location.to_csv(OUT / "summary_location_covariates.csv", index=False)
    report = [
        "# T44 三项快速核对", "",
        f"判读规则见 `{SPEC}`（sha256 `{sha(SPEC)}`）。三项都是事后分析。", "",
        f"## A 特征层校正之后再居中：A1 {a_verdict}", "",
        f"16 格中 {met} 格满足 |Δ合并(做法+S) − Δ合并(S)| ≤ 0.02；"
        f"做法+S 与 S 的合并 AUC 差同其平均站内 AUC 差同号的有 {same_sign} 格。", "",
        markdown(plus[["cohort", "arm", "mean_within_auc", "pooled_auc", "pooled_minus_S", "within_minus_S",
                       "ba_oos", "ba_minus_S"]]), "",
        "全部做法：", "", markdown(table[["cohort", "arm", "mean_within_auc", "pooled_auc", "within_pairs_auc",
                                       "cross_pairs_auc", "diff_pooled_auc", "ba_oos", "diff_ba_oos"]]), "",
        f"## B 排名翻转的抽样参照：{b_verdict}", "", markdown(reference), "",
        "DeLong 协方差只计测试被试的抽样，不计训练集与嵌套选 C 的变化，模拟的 τ 分布偏窄。", "",
        "## C 整站位置与站点特征（只作描述）", "", markdown(location), "",
        f"用时 {perf_counter() - started:.0f} 秒。", ""]
    (OUT / "report.md").write_text("\n".join(report))
    print(f"COMPLETE T44 A1={a_verdict} B1={b_verdict}", flush=True)


if __name__ == "__main__":
    main()
