"""T42 ABIDE-II 预先登记复现（docs/tasks/T42_abide2_replication.md）。"""
import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.io import loadmat
from scipy.optimize import brentq
from scipy.stats import chi2, kendalltau, norm
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import abide_class_pure_sites as abide
import harmonization_decomposition as H
import location_checks as t32
import midpoint_and_same_subset as t33
import power_analysis as power
import representation_factorial as F
import sampling_null_and_location as t31
import threshold_analysis as threshold

PAPER_A = Path.home() / "class-pure-sites/outputs/T14B/stage1/completed.csv"
RAW = Path.home() / "datasets_cache/ABIDE2_DCAN/Derivatives/DCAN"
OUT = Path("outputs/T42")
SPEC = Path("docs/tasks/T42_abide2_replication.md")
TS_SUFFIX = "_task-rest_bold_atlas-Gordon2014FreeSurferSubcortical_desc-filtered_timeseries.ptseries.nii"
MASK_SUFFIX = "_task-rest_desc-filtered_motion_mask.mat"
# 任务说明第一节的站点表（病例，对照），核对来源：论文 A T14B completed.csv 中 status == included 的被试。
SITES = {"BNI": (9, 8), "EMC": (6, 8), "GU": (11, 17), "IP": (17, 28), "IU": (15, 15), "KKI": (15, 87),
         "NYU": (51, 22), "OHSU": (36, 55), "ONRC": (17, 30), "SDSU": (22, 17), "TCD": (8, 12),
         "UCD": (9, 9), "USM": (10, 12)}
CELLS = {"R3": ("M0", "L1", "L3"), "R1": ("M0",), "R2": ("M0",), "R4": ("M0",)}
CELL_NAMES = ["R3+M0", "R1+M0", "R2+M0", "R4+M0", "R3+L1", "R3+L3"]
COHORT, VARIANT, SEED = "ABIDE-II", "dcan", 0
ANCHOR, SENSITIVITY = "NYU", "OHSU"  # 病人最多的站点；两类都至少 30 人的站点
ELIGIBLE = {"KKI", "OHSU", "ONRC", "IP", "NYU"}  # 对照至少 20 人（15 + 5），任务说明第三节 B3
SAMPLING_SD = .257  # 任务说明 H4：sqrt(mean(1/n0))，单位为站内标准差
QUANTILE_RANK = 13  # 15 名对照中第 13 低的分数，目标特异度 0.8
RANK_DRAWS = 2000
ABIDE1_MDE = .039  # T28 C3：ABIDE-I 随机效应 z 检验、τ²_d = 0 的最小可检测差
GSR = ("DCAN filtered 时间序列含全脑信号回归：dcan_bold_processing 的说明写明对运动、脑室、白质信号回归，"
       "并做 mean signal regression；关闭全脑信号回归的 --no-gsr 选项在 abcd-hcp-pipeline v0.2.0rc1"
       "（2025-04-11）才加入。ABIDE-I（pcp）与 SRPBS 主分析不回归全脑信号。")
WORKERS = 4  # 用户的其他任务占着 16 核；全量运行时再定


def subjects():
    d = pd.read_csv(PAPER_A, dtype={"DCAN_ID": str, "participant_id": str})
    d = d[d.status.eq("included")].copy()
    # 同一机构的批次合并（NYU_1、NYU_2）；KUL 只有病例、UCLA 只有 1 名病例，不是两类都有的站点。
    d["site"] = d.collection.str.replace("ABIDEII-", "", regex=False).str.replace(r"_\d$", "", regex=True)
    d = d[~d.site.isin(["KUL", "UCLA"])].copy()
    assert set(d.dx_group) == {1, 2}
    d["label"] = d.dx_group.eq(1).astype(int)
    counts = {s: (int(g.label.sum()), int(g.label.eq(0).sum())) for s, g in d.groupby("site")}
    assert counts == SITES, counts
    d["session"] = d.selected_session.str.rstrip("/").str.rsplit("/", n=1).str[1]
    d = d.rename(columns={"DCAN_ID": "subject_id", "n_zero_parcels": "n_zero_roi"})
    d["n_kept"] = d.n_kept.astype(int)
    d["n_zero_roi"] = d.n_zero_roi.astype(int)
    columns = ["subject_id", "site", "label", "collection", "session", "TR", "n_kept", "n_zero_roi", "age", "sex"]
    return d[columns].sort_values(["site", "subject_id"]).reset_index(drop=True)


def timeseries(row):
    """论文 A 的删帧：DCAN 运动掩码第 21 项（FD 0.2 mm）中 frame_removal == 1 的帧去掉。"""
    base = f"{row.subject_id}_{row.session}"
    folder = RAW / row.subject_id / row.session / "func"
    x = np.asarray(nib.load(folder / (base + TS_SUFFIX)).dataobj, dtype=np.float64)
    item = loadmat(folder / (base + MASK_SUFFIX), simplify_cells=True)["motion_data"][20]
    assert np.isclose(item["FD_threshold"], .2) and len(item["frame_removal"]) == len(x) and x.shape[1] == 352
    kept = x[np.asarray(item["frame_removal"]) == 0]
    assert len(kept) == row.n_kept
    return kept


def prepare():
    start = perf_counter()
    print("START T42 prepare", flush=True)
    table = subjects()
    OUT.mkdir(exist_ok=True)
    F.ABIDE2_TS.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for row in table.itertuples(index=False):
        ts = timeseries(row)
        np.save(F.ABIDE2_TS / f"{row.subject_id}.npy", ts)
        digest.update(ts.tobytes())
    table.to_csv(F.ABIDE2_SUBJECTS, index=False)
    record = dict(subjects=len(table), cases=int(table.label.sum()), sites=table.site.nunique(),
                  timeseries_sha256=digest.hexdigest(), seconds=perf_counter() - start)
    (OUT / "prepare.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"COMPLETE T42 prepare {json.dumps(record)}", flush=True)


def fit_cells(table, prepared, site, partitions, representation):
    """T22 的 fit_representation，只跑本任务六格需要的方法（R1、R2、R4 只有 M0）。"""
    train, test, inner = partitions
    methods = CELLS[representation]
    started = perf_counter()
    cv = np.empty((len(inner), len(methods), len(abide.GRID)))
    for i, (fit, valid) in enumerate(inner):
        fold = F.fold_design(representation, prepared, table, fit, valid)
        for j, method in enumerate(methods):
            for k, C in enumerate(abide.GRID):
                cv[i, j, k] = F.mean_site_auc(table.iloc[valid], F.score(fold, method, C))
    fold = F.fold_design(representation, prepared, table, train, test)
    rows = table.iloc[test]
    result = []
    for method, validation in zip(methods, cv.mean(axis=0)):
        best = int(np.argmax(validation))
        raw = F.score(fold, method, abide.GRID[best])
        assert np.isfinite(raw).all()
        result.append(rows[["subject_id", "site", "label"]].assign(
            representation=representation, method=method, score=raw, C=abide.GRID[best], validation_auc=validation[best]))
    return site, representation, perf_counter() - started, pd.concat(result, ignore_index=True)


def held_out_partitions(table, site):
    partitions = F.site_folds(table, site)
    train, test, _ = partitions
    # 留出站点的被试不进入训练和内层选 C。
    assert not set(table.subject_id.iloc[train]) & set(table.subject_id.iloc[test])
    assert set(table.site.iloc[test]) == {site} and site not in set(table.site.iloc[train])
    return partitions


def timing():
    start = perf_counter()
    print(f"START T42 timing workers={WORKERS}", flush=True)
    tick = perf_counter()
    table, prepared, zero = F.prepare_cohort("ABIDE-II", "dcan")
    preparation = perf_counter() - tick
    assert zero == int(table.n_zero_roi.gt(0).sum())
    site = "KKI"
    seconds = {}
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
        jobs = pool(delayed(fit_cells)(table, prepared, site, held_out_partitions(table, site), r) for r in CELLS)
        for _, representation, used, _ in jobs:  # 计时只记录秒数，不看任何分数或 AUC
            seconds[representation] = used
            print(f"TRAIN_DONE ABIDE-II {site} {representation} seconds={used:.1f}", flush=True)
    # KKI 留出时训练集最小（444 人）；按各折训练人数与 KKI 之比放大。
    n = table.site.value_counts()
    ratio = float(((len(table) - n) / (len(table) - n[site])).mean())
    estimate = 1.3 * (len(n) * ratio * sum(seconds.values()) / WORKERS + preparation)
    record = dict(site=site, preparation_seconds=preparation, seconds_by_representation=seconds, workers=WORKERS,
                  training_size_ratio=ratio, safety_multiplier=1.3, estimated_seconds_six_cells=estimate,
                  seconds=perf_counter() - start)
    OUT.mkdir(exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"COMPLETE T42 timing estimate_seconds={estimate:.0f}", flush=True)


def pair_auc(prep, y, s, held):
    """E3 的双站留出：参照点和模型只用其余站点，返回两个留出站点各自的站内 AUC。"""
    with threadpool_limits(1):
        model, x, _, target = threshold.fit_layer(prep, y, s, held)
        z, st, yt = model.decision_function(x), s[target], y[target]
        return held, {site: roc_auc_score(yt[st == site], z[st == site]) for site in held}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():
    files = [SPEC, Path("abide2_replication.py"), Path("tests/test_abide2_replication.py"), Path("representation_factorial.py"),
             Path("threshold_analysis.py"), Path("sampling_null_and_location.py"), Path("location_checks.py"),
             Path("midpoint_and_same_subset.py"), Path("power_analysis.py"), Path("harmonization_decomposition.py"),
             Path("abide_class_pure_sites.py"), Path("within_site_pair_model.py"), PAPER_A, F.ABIDE2_SUBJECTS]
    return dict(spec_sha256=sha(SPEC), sources={str(p): sha(p) for p in files}, seed=SEED, sites=SITES,
                cells=CELL_NAMES, grid=abide.GRID, fixed_C=threshold.C, anchor=ANCHOR, sensitivity=SENSITIVITY,
                local_control_sites=sorted(ELIGIBLE), quantile_rank=QUANTILE_RANK, rank_draws=RANK_DRAWS,
                global_signal_regression=GSR, workers=WORKERS,
                prepare=json.loads((OUT / "prepare.json").read_text()))


def run():
    start = perf_counter()
    print(f"START T42 run workers={WORKERS}", flush=True)
    F.write_json(OUT / "config.json", config())
    table, prepared, zero = F.prepare_cohort(COHORT, VARIANT)
    assert zero == int(table.n_zero_roi.gt(0).sum())
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(SITES)
    partitions = {site: held_out_partitions(table, site) for site in sites}
    with (OUT / "splits.jsonl").open("w") as stream:
        for site in sites:
            F.write_split(stream, table, COHORT, VARIANT, site, partitions[site])
    nested, folds, pairs = [], [], []
    with parallel_config(backend="loky", inner_max_num_threads=1), \
            Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
        jobs = (delayed(fit_cells)(table, prepared, site, partitions[site], r) for site in sites for r in CELLS)
        for site, representation, used, pred in pool(jobs):
            nested.append(pred)
            print(f"TRAIN_DONE nested {site} {representation} seconds={used:.0f}", flush=True)
        pd.concat(nested, ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
        for fold in pool(delayed(t31.original_fold)(COHORT, prepared, y, s, site) for site in sites):
            folds.append(fold)
            print(f"TRAIN_DONE fixed_C outer {fold['site']}", flush=True)
        for (h, t), auc in pool(delayed(pair_auc)(prepared, y, s, held) for held in combinations(sites, 2)):
            n = {a: (int(y[(s == a)].sum()), int((s == a).sum() - y[s == a].sum())) for a in (h, t)}
            pairs.extend([dict(target_site=h, other_site=t, auc=auc[t], n1=n[t][0], n0=n[t][1]),
                          dict(target_site=t, other_site=h, auc=auc[h], n1=n[h][0], n0=n[h][1])])
            print(f"TRAIN_DONE fixed_C pair {h}+{t}", flush=True)
    logits, oos = [], []
    for fold in sorted(folds, key=lambda f: f["site"]):
        site = fold["site"]
        held, train = table[s == site], table[s != site]
        np.testing.assert_array_equal(held.label, fold["y"])
        np.testing.assert_array_equal(train.site, fold["train_site"])
        logits.append(held[["subject_id", "site", "label"]].assign(logit=fold["z"], oos_threshold=fold["threshold"]))
        oos.append(train[["subject_id", "site", "label"]].assign(held_out_site=site, score=fold["z_train"]))
    pd.concat(logits, ignore_index=True).to_csv(OUT / "outer_logits.csv", index=False)
    pd.concat(oos, ignore_index=True).to_csv(OUT / "oos_scores.csv", index=False)
    pd.DataFrame(pairs).sort_values(["target_site", "other_site"]).to_csv(OUT / "pairs.csv", index=False)
    F.write_json(OUT / "run_timing.json", dict(fit_seconds=perf_counter() - start))
    analyze()


def site_aucs(y, s, z):
    return np.array([roc_auc_score(y[s == a], z[s == a]) for a in sorted(set(s))])


def hm_var(a, n1, n0):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)


def dersimonian_laird(a, v):
    """同 prediction_interval.py（顶层脚本，不能导入）。"""
    w = 1 / v
    mu = w @ a / w.sum()
    q = w @ (a - mu) ** 2
    tau2 = max(0., (q - (len(a) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2)
    return ws @ a / ws.sum(), tau2, 1 / ws.sum()


def qprofile(y, v, level=.95):
    """同 docs/theory_checks/tau_interval_check.py（Viechtbauer 2007）。"""
    def gen_q(t2):
        w = 1 / (v + t2)
        mu = w @ y / w.sum()
        return w @ (y - mu) ** 2
    lo_t, hi_t = chi2.ppf(1 - (1 - level) / 2, len(y) - 1), chi2.ppf((1 - level) / 2, len(y) - 1)
    lo = 0. if gen_q(0) < lo_t else brentq(lambda t2: gen_q(t2) - lo_t, 0, 1e3)
    hi = 0. if gen_q(0) < hi_t else brentq(lambda t2: gen_q(t2) - hi_t, 0, 1e3)
    return lo, hi


def counts(logits):
    g = logits.groupby("site").label
    return g.sum().to_numpy(), (g.size() - g.sum()).to_numpy()


def a1(logits):
    a = np.array([roc_auc_score(p.label, p.logit) for _, p in logits.groupby("site")])
    n1, n0 = counts(logits)
    v = hm_var(a, n1, n0)
    rows = []
    for scale, y, vv in (("AUC", a, v), ("logit", np.log(a / (1 - a)), v / (a * (1 - a)) ** 2)):
        lo, hi = qprofile(y, vv)
        rows.append(dict(scale=scale, sites=len(a), tau2_dl=dersimonian_laird(y, vv)[1], tau2_lo=lo, tau2_hi=hi,
                         median_sampling_var=np.median(vv)))
    out = pd.DataFrame(rows)
    r = out.iloc[0]
    verdict = ("满足" if r.tau2_lo == 0 and r.tau2_dl < r.median_sampling_var else
               "不满足" if r.tau2_lo > 0 and r.tau2_dl >= r.median_sampling_var else "部分")
    return out, verdict


def a2(y, s, z):
    groups = {a: (z[(s == a) & (y == 1)], z[(s == a) & (y == 0)]) for a in sorted(set(s))}
    auc = np.array([t31.auc_value(*g) for g in groups.values()])
    assert max(groups, key=lambda a: len(groups[a][0])) == ANCHOR
    assert {a for a, g in groups.items() if min(map(len, g)) >= 30} == {SENSITIVITY}
    rows = []
    for reference in (ANCHOR, SENSITIVITY):
        null = t31.dispersion_draws(groups, reference)
        for statistic, observed in (("sd", auc.std()), ("range", np.ptp(auc))):
            lo, mid, hi = np.percentile(null[statistic], [2.5, 50, 97.5])
            rows.append(dict(reference_site=reference, is_primary=reference == ANCHOR, statistic=statistic,
                             reference_auc=t31.auc_value(*groups[reference]), observed=observed, p025=lo, p50=mid,
                             p975=hi, observed_percentile=100 * np.mean(null[statistic] <= observed)))
    out = pd.DataFrame(rows)
    r = out[out.is_primary & out.statistic.eq("sd")].iloc[0]
    verdict = "不满足" if r.observed > r.p975 else "低于同站抽样" if r.observed < r.p025 else "满足"
    return out, verdict


def a3(logits, pairs):
    n1, n0 = counts(logits)
    n = dict(zip(sorted(SITES), zip(n1, n0)))
    rows = []
    for site, panel in logits.groupby("site"):
        others = pairs[pairs.target_site.eq(site)]
        assert len(others) == len(SITES) - 1 and site not in set(others.other_site)
        a = others.auc.to_numpy()
        mu, tau2, se_mu2 = dersimonian_laird(a, hm_var(a, others.n1.to_numpy(), others.n0.to_numpy()))
        actual = roc_auc_score(panel.label, panel.logit)
        row = dict(site=site, n1=n[site][0], n0=n[site][1], actual=actual, mu=mu, tau2=tau2)
        for level in (.8, .95):
            zq = norm.ppf(.5 + level / 2)
            for name, var in (("PI", tau2 + se_mu2 + hm_var(mu, *n[site])), ("naive", se_mu2 + hm_var(mu, *n[site]))):
                half = zq * np.sqrt(var)
                row[f"{name}{int(level * 100)}_cover"] = abs(actual - mu) <= half
                row[f"{name}{int(level * 100)}_width"] = 2 * half
        rows.append(row)
    out = pd.DataFrame(rows)
    c80, c95 = int(out.PI80_cover.sum()), int(out.PI95_cover.sum())
    verdict = ("满足" if 8 <= c80 <= 12 and c95 >= 11 else "不满足" if c80 <= 6 or c95 <= 9 else "不确定")
    return out, verdict, (c80, c95)


def a4(table, prepared, boot=1000):
    """同 docs/theory_checks/e2_abide_heterogeneity.py 的 heterogeneity（顶层脚本，不能导入）；只作描述。"""
    x = F.tangent(prepared["corr"], prepared["log_corr"].mean(0)).astype(np.float32)
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(set(s))

    def q_stats(groups):
        d = np.array([a.mean(0) - b.mean(0) for a, b in groups])
        bar = w @ d / w.sum()
        return (w * ((d - bar) ** 2).sum(1)).sum(), d, bar

    groups = [(x[(s == a) & (y == 1)], x[(s == a) & (y == 0)]) for a in sites]
    n = np.array([(len(a), len(b)) for a, b in groups])
    w = n[:, 0] * n[:, 1] / n.sum(1)
    tv = np.array([a.var(0, ddof=1).sum() / len(a) + b.var(0, ddof=1).sum() / len(b) for a, b in groups])
    q, d, bar = q_stats(groups)
    expected = (w * tv * (1 - w / w.sum())).sum()
    shifted = [(a + (bar - di), b) for (a, b), di in zip(groups, d)]
    rng = np.random.default_rng(0)
    null = np.empty(boot)
    for i in range(boot):
        null[i] = q_stats([(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))])
                           for a, b in shifted])[0]
    return pd.DataFrame([dict(sites=len(sites), Q=q, EQ=expected, rho_hat=q / expected - 1,
                              null_percentile=100 * np.mean(null <= q), p=(1 + (null >= q).sum()) / (boot + 1))])


def outer_folds(logits, oos):
    folds = []
    for site, panel in logits.groupby("site"):
        train = oos[oos.held_out_site.eq(site)]
        folds.append(dict(cohort=COHORT, site=site, y=panel.label.to_numpy(), z=panel.logit.to_numpy(),
                          threshold=panel.oos_threshold.iloc[0], y_train=train.label.to_numpy(),
                          train_site=train.site.to_numpy(), z_train=train.score.to_numpy()))
    return folds


def b1(y, s, folds):
    """threshold_analysis.threshold_row 读的是逐折的站外分数；这里填入正文图 6 口径（外层参照点）的分数。"""
    scores = defaultdict(dict)
    for f in folds:
        scores[(f["site"],)][f["site"]] = f["z"]
        for other in sorted(set(f["train_site"])):
            scores[tuple(sorted((f["site"], other)))][other] = f["z_train"][f["train_site"] == other]
    rows = [threshold.threshold_row(COHORT, f["site"], y, s, scores) for f in folds]
    assert all(r["oos_threshold"] == f["threshold"] for r, f in zip(rows, folds))
    return pd.DataFrame(rows)


def b2(folds, logits):
    locations = pd.DataFrame([t31.location_row(f) for f in folds])
    assert set(locations.loc[locations.ba_local_controls.notna(), "site"]) == ELIGIBLE
    spread = locations.relative_location.std(ddof=0)
    sigma = np.sqrt((1 / locations.n_control).mean())
    assert round(sigma, 3) == SAMPLING_SD
    excess = np.sqrt(max(0., spread ** 2 - sigma ** 2))
    regression = [dict(outcome=outcome, r2_auc=t32.r_squared(locations[outcome].to_numpy(), locations.auc),
                       r2_location=t32.r_squared(locations[outcome].to_numpy(), x))
                  for outcome, x in (("specificity_oos", locations.relative_location),
                                     ("sensitivity_oos", locations.relative_location),
                                     ("ba_oos", locations.relative_location.abs()))]
    regression = pd.DataFrame(regression)
    middle = t33.midpoint(logits.assign(cohort=COHORT))
    r2_auc = t32.r_squared(middle.ba.to_numpy(), middle.auc)
    r2_middle = t32.r_squared(middle.ba.to_numpy(), middle.midpoint_location.abs())
    r2_spec = regression.set_index("outcome").at["specificity_oos", "r2_location"]
    position = pd.DataFrame([dict(sites=len(locations), sd_relative_location=spread, sampling_sd=sigma,
                                  excess_sd=excess, r2_spec_location=r2_spec, r2_ba_auc=r2_auc,
                                  r2_ba_abs_midpoint=r2_middle)])
    verdicts = dict(H4="满足" if excess >= .25 else "不满足" if excess == 0 else "部分",
                    H5="满足" if r2_spec >= .5 else "不满足" if r2_spec < .25 else "部分",
                    H6="满足" if r2_auc > r2_middle else "不满足")
    return locations, regression, middle, t33.midpoint_summary(middle), position, verdicts


def b3(locations, logits):
    centered = t31.centering_summary(locations)
    eligible = locations[locations.site.isin(ELIGIBLE)]
    base = t31.statistic_row(eligible, "oos")
    cutoffs = locations.set_index("site").local_controls_threshold
    draws = t32.centering_draws(logits.assign(cohort=COHORT, local_controls_threshold=logits.site.map(cutoffs)))
    metrics = ["ba", "sensitivity", "specificity"]
    by_draw = draws.groupby("draw")[metrics]
    average, sd = by_draw.mean().mean(), by_draw.std(ddof=0).mean()
    delta = average.ba - base["ba"]
    drops = 1 - sd.sensitivity / base["sd_sensitivity"], 1 - sd.specificity / base["sd_specificity"]
    per_draw = dict(cohort=COHORT, method="centered_per_draw", n_sites=len(eligible), **average.to_dict(),
                    sd_sensitivity=sd.sensitivity, sd_specificity=sd.specificity, delta_ba=delta,
                    sensitivity_sd_reduction=drops[0], specificity_sd_reduction=drops[1],
                    improves=delta >= -.01 and min(drops) >= .30)
    centered = pd.concat([centered, pd.DataFrame([per_draw])], ignore_index=True)
    quantile = []
    for site, panel in logits[logits.site.isin(ELIGIBLE)].groupby("site"):
        y, z = panel.label.to_numpy(), panel.logit.to_numpy()
        spec, sens = [], []
        for calibration, evaluate in t31.control_splits(y):
            assert not y[calibration].any() and not evaluate[calibration].any()
            cut = np.sort(z[calibration])[QUANTILE_RANK - 1]
            spec.append((z[evaluate & (y == 0)] <= cut).mean())
            sens.append((z[y == 1] > cut).mean())
        quantile.append(dict(site=site, specificity=np.mean(spec), sensitivity=np.mean(sens)))
    quantile = pd.DataFrame(quantile)
    improves = centered.query("method == 'local_controls'").improves.item()
    mean_spec = quantile.specificity.mean()
    verdicts = dict(H7="不满足" if improves else "满足",
                    H8="满足" if .74 <= mean_spec <= .88 else "不满足" if not .70 <= mean_spec <= .92 else "部分")
    return centered, quantile, verdicts


def c1(y, s, scores):
    strata = power.site_groups(y, s)
    records = []
    for a, b in power.PAIRS[:5]:
        pairs = np.column_stack((scores[a], scores[b]))
        d, v = np.array([power.paired_delong(pairs[i], pairs[j]) for i, j in strata]).T
        assert (v > 0).all()
        tau = power.dersimonian_laird(d, v)[2]
        records.extend(dict(method=a, baseline=b, site=site, d=ds, v=vs, tau2=tau, n_case=len(ca), n_control=len(ct),
                            score_correlation=np.corrcoef(pairs[np.r_[ca, ct]].T)[0, 1],
                            in_class_correlation=np.mean([np.corrcoef(pairs[i].T)[0, 1] for i in (ca, ct)]))
                       for site, ds, vs, (ca, ct) in zip(sorted(set(s)), d, v, strata))
    out = pd.DataFrame(records)
    taus = out.drop_duplicates(["method", "baseline"]).tau2
    return out.assign(tau2_plan=taus.median(), tau2_max=taus.max())


def c2(variances):
    base = power.planning_rows(variances)
    v, tau = base.v.to_numpy(), base.tau2_plan.iloc[0]
    table = power.simulate_method(tau, v, power.DELTA).assign(tau2=tau, tau_source="median")
    table["mde"] = table.groupby("test").rejection_rate.transform(lambda p: power.mde(power.DELTA, p.to_numpy()))
    out = pd.concat([table, power.simulate_method(base.tau2_max.iloc[0], v, [0.]).assign(tau2=base.tau2_max.iloc[0], tau_source="max"),
                     power.simulate_method(0., v, [0.]).assign(tau2=0., tau_source="zero")], ignore_index=True)
    mde = table.query("test == 'random_effects_z'").mde.iloc[0]
    means = variances.groupby(["method", "baseline"], sort=False).d.mean()
    below = int((means.abs() < mde).sum())
    null = table.query("delta == 0").set_index("test").rejection_rate
    zero = out.query("tau_source == 'zero' and test == 't22_within'").rejection_rate.item()
    calibrated = all(.03 <= r <= .07 for r in (null["site_t"], null["random_effects_z"], zero))
    verdicts = dict(H9="满足" if below >= 4 else "不满足" if below <= 2 else "部分",
                    H10="满足" if mde >= ABIDE1_MDE else "不满足", H12="满足" if calibrated else "不满足")
    return out, means.rename("mean_d").reset_index(), mde, below, verdicts


def c3(variances):
    base = power.planning_rows(variances)
    r = base.in_class_correlation.mean()
    z_sum = (norm.ppf(.95) + norm.ppf(.8)) ** 2
    v50 = power.design_variance(50, 50, r)
    design = pd.DataFrame([dict(tau2_d=tau, correlation=r, n_per_class=50, v=v50,
                                K002=int(np.ceil(z_sum * (tau + v50) / .02 ** 2)),
                                K001=int(np.ceil(z_sum * (tau + v50) / .01 ** 2))) for tau in (0., .0005)])
    ratio = np.array([power.design_variance(row.n_case, row.n_control, r) / row.v for row in base.itertuples()])
    calibration = pd.DataFrame([dict(correlation=r, median=np.median(ratio), min=ratio.min(), max=ratio.max())])
    k = design.K002.iloc[0]
    return design, calibration, "满足" if 30 <= k <= 55 else "不满足" if k < 25 or k > 70 else "部分"


def h13(y, s, scores):
    t22 = pd.read_csv("outputs/T22/summary_auc.csv", float_precision="round_trip")
    t22 = t22[t22.cohort.eq("ABIDE-I") & t22.variant.eq("pcp")]
    cell = t22.representation + "+" + t22.method
    first = np.array([t22[cell.eq(c) & ~t22.site.isin(["mean_within_site", "pooled"])].sort_values("site").auc
                      for c in CELL_NAMES])
    reference = np.array([t22[cell.eq(c) & t22.site.eq("mean_within_site")].auc.item() for c in CELL_NAMES])
    np.testing.assert_allclose(first.mean(axis=1), reference, atol=1e-12, rtol=0)
    second = np.array([site_aucs(y, s, scores[c]) for c in CELL_NAMES])
    assert first.shape == (6, 17) and second.shape == (6, 13)
    rows = []
    for cohort, matrix in (("ABIDE-I", first), ("ABIDE-II", second)):
        draws = np.random.default_rng(SEED).integers(matrix.shape[1], size=(RANK_DRAWS, matrix.shape[1]))
        winners = matrix[:, draws].mean(axis=2).argmax(axis=0)
        p1 = np.bincount(winners, minlength=len(CELL_NAMES)) / RANK_DRAWS
        means = matrix.mean(axis=1)
        rows.extend(dict(cohort=cohort, cell=c, mean_within_auc=m, rank=int((means > m).sum()) + 1, p_first=p)
                    for c, m, p in zip(CELL_NAMES, means, p1))
    out = pd.DataFrame(rows)
    tau = kendalltau(first.mean(axis=1), second.mean(axis=1)).statistic
    p_max = out[out.cohort.eq(COHORT)].p_first.max()
    verdict = "满足" if p_max < .8 and tau < .6 else "不满足" if p_max >= .8 and tau >= .6 else "部分"
    return out, tau, p_max, verdict


def markdown(frame, digits=3):
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([head, *body])


def analyze():
    started = perf_counter()
    table = pd.read_csv(F.ABIDE2_SUBJECTS, dtype={"subject_id": str})
    y, s = table.label.to_numpy(), table.site.to_numpy()

    def read(name):
        return pd.read_csv(OUT / name, dtype={"subject_id": str}, float_precision="round_trip")

    pred, logits, oos = read("predictions.csv"), read("outer_logits.csv"), read("oos_scores.csv")
    pairs = pd.read_csv(OUT / "pairs.csv", float_precision="round_trip")
    scores = {}
    for c in CELL_NAMES:
        representation, method = c.split("+")
        scores[c] = power.aligned_column(table, pred[pred.representation.eq(representation) & pred.method.eq(method)])
    cells = []
    for c in CELL_NAMES:
        auc = site_aucs(y, s, scores[c])
        cells.append(dict(cell=c, mean_within_auc=auc.mean(), min_auc=auc.min(), max_auc=auc.max(),
                          **H.decomposition(y, scores[c], s), pooled_auc_centered=roc_auc_score(y, H.center(scores[c], s))))
    cells = pd.DataFrame(cells)
    base = cells.set_index("cell").at["R3+M0", "mean_within_auc"]
    verdicts = dict(K0="满足" if base >= .60 else "不满足")
    tau, verdicts["H1"] = a1(logits)
    null, verdicts["H2"] = a2(y, s, scores["R3+M0"])
    interval, verdicts["H3"], coverage = a3(logits, pairs)
    prepared = F.prepare_cohort(COHORT, VARIANT)[1]
    heterogeneity = a4(table, prepared)
    del prepared
    folds = outer_folds(logits, oos)
    thresholds = b1(y, s, folds)
    locations, regression, middle, middle_summary, position, found = b2(folds, logits)
    verdicts |= found
    centered, quantile, found = b3(locations, logits)
    verdicts |= found
    variances = c1(y, s, scores)
    power_table, mean_d, mde, below, found = c2(variances)
    verdicts |= found
    design, calibration, verdicts["H11"] = c3(variances)
    ranking, kendall, p_max, verdicts["H13"] = h13(y, s, scores)
    outputs = dict(cells=cells, tau=tau, sampling_null=null, prediction_interval=interval,
                   heterogeneity=heterogeneity, thresholds=thresholds, location=locations, regression=regression,
                   midpoint=middle, midpoint_cohort=middle_summary, position=position, centering=centered,
                   quantile=quantile, tau_diff=variances, power_method=power_table, mean_diff=mean_d,
                   design=design, calibration=calibration, ranking=ranking)
    for name, frame in outputs.items():
        frame.to_csv(OUT / f"summary_{name}.csv", index=False)
    order = ["K0"] + [f"H{i}" for i in range(1, 14)]
    criteria = pd.DataFrame([dict(criterion=k, verdict=verdicts[k]) for k in order])
    criteria.to_csv(OUT / "summary_criteria.csv", index=False)
    timing = json.loads((OUT / "run_timing.json").read_text())
    r3 = cells.set_index("cell").loc["R3+M0"]
    diff = cells.set_index("cell").mean_within_auc
    report = [
        "# T42 ABIDE-II 预先登记复现：结果", "",
        f"判读规则见 `{SPEC}`（修订 1，sha256 `{sha(SPEC)}`）。区间为重抽的第 2.5、97.5 百分位数，不是置信区间。",
        f"全脑信号：{GSR}", "",
        "## 判读", "", markdown(criteria), "",
        "## A0 参照表现与六个格子（嵌套选 C）", "", markdown(cells), "",
        f"R3+M0 平均站内 AUC {r3.mean_within_auc:.3f}（{r3.min_auc:.3f} 至 {r3.max_auc:.3f}），合并 AUC {r3.pooled_auc:.3f}，"
        f"跨站对占比 {r3.pi:.3f}，减去各站均分后的合并 AUC {r3.pooled_auc_centered:.3f}。", "",
        "## RQ1", "", "### A1 站间方差（固定 C = 0.001）", "", markdown(tau, 5), "",
        "### A2 同站重抽（R3+M0，嵌套选 C）", "", markdown(null, 4), "",
        f"### A3 预测区间：80% 覆盖 {coverage[0]}/13，95% 覆盖 {coverage[1]}/13", "", markdown(interval), "",
        "### A4 特征空间异质性（只作描述）", "", markdown(heterogeneity, 4), "",
        "## RQ2", "", "### B1 默认阈值与站外阈值", "",
        markdown(thresholds[["site", "n1", "n0", "auc", "ba_default", "sens_default", "spec_default", "ba_oos",
                             "sens_oos", "spec_oos", "ba_localcv", "loss"]]), "",
        "### B2 位置", "", markdown(position), "", markdown(regression), "", markdown(middle_summary), "",
        "### B3 本地对照居中与分位数阈值（KKI、OHSU、ONRC、IP、NYU，各 50 次抽取）", "", markdown(centered), "",
        markdown(quantile), "",
        "## RQ3", "", f"### C1 五个线性比较（τ²_d 规划值取五对的中位数）", "", markdown(mean_d, 4), "",
        f"### C2 功效：随机效应 z 检验的最小可检测差 {mde:.3f}，|平均差| 小于它的比较 {below}/5", "",
        markdown(power_table.query("delta == 0 or tau_source == 'median'")
                 .drop_duplicates(["test", "tau_source"])[["test", "tau_source", "tau2", "rejection_rate", "mde"]], 4), "",
        "### C3 设计表与方差校准", "", markdown(design, 5), "", markdown(calibration), "",
        "## H13 方法排名", "", markdown(ranking), "",
        f"Kendall τ（ABIDE-I 对 ABIDE-II，六格）= {kendall:.3f}；ABIDE-II 最大的排第一概率 {p_max:.3f}。"
        f"描述：R3+M0 减 R1+M0 在 ABIDE-II 为 {diff['R3+M0'] - diff['R1+M0']:+.3f}"
        "（ABIDE-I +0.011，MDD +0.012，SZ +0.013）。", "",
        f"拟合用时 {timing['fit_seconds']:.0f} 秒，分析用时 {perf_counter() - started:.0f} 秒。", ""]
    (OUT / "report.md").write_text("\n".join(report))
    print(f"COMPLETE T42 {' '.join(f'{k}={verdicts[k]}' for k in order)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "timing", "run", "analyze"))
    with threadpool_limits(limits=1):
        {"prepare": prepare, "timing": timing, "run": run, "analyze": analyze}[parser.parse_args().phase]()


if __name__ == "__main__":
    main()
