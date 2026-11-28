"""T25 旅行被试扫描仪子空间。"""
import argparse
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations, permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import representation_factorial as t22
from representation_factorial_report import bootstrap_aucs, bootstrap_plan, markdown as t22_report_markdown
from within_site_pair_model import decision, fit_model

OUT = Path("outputs/T25")
SPEC = Path("docs/tasks/T25_ts_scanner_subspace.md")
CACHE = Path.home() / "datasets_cache/SRPBS_derived/T25"
TS_RUNS = Path("outputs/T24/runs.csv")
TS_NOGSR = CACHE.parent / "T24/ts_nogsr"
ROI = t22.SRPBS_DERIVED / "kept_roi.npy"
T22_PRED = t22.OUT / "predictions.csv"
CONFORMAL = Path("docs/theory_checks/conformal_site_plan.md")
COHORTS = ("MDD", "SZ")
# 对应关系核对见 T24 第三节与 T25 第一节。
SCANNER = {site: site for site in ("COI", "KUT", "UTO", "SWA", "HUH", "HKH")}
PROTOCOL = {"MDD": ("COI", "KUT", "UTO"), "SZ": ("KUT", "SWA", "UTO")}
C_GRID = (.0003, .001, .003, .01, .1, 1)
R_GRID = (1, 2, 4, 8, 10)
METHODS = ("B", "TS-P", "SL-P", "SLc-P", "TS-Pa")
SEED, BOOTSTRAPS, HALF_SPLITS, WORKERS, DIM = 0, 1000, 200, 8, 15931
RANDOM_SEEDS = tuple(range(10))
ALPHA, UNDER_COVERAGE = .1, .8


def traveler_rows():
    rows = pd.read_csv(TS_RUNS, keep_default_na=False)
    kept = rows[rows.exclude_reason.eq("")].reset_index(drop=True)
    removed = kept.site.eq("ATT") & kept.day.ne(1)
    assert rows.run_id.is_unique and len(kept) == 385 and removed.sum() == 105
    primary = kept.loc[~removed]
    assert len(primary) == 280 and len(primary[["subject_id", "site"]].drop_duplicates()) == 101
    assert primary.site.nunique() == 12 and primary.groupby(["site", "subject_id"]).size().between(1, 3).all()
    return primary, kept


def verified_cohort(cohort):
    table = t22.cohort_table(cohort)
    golden = pd.read_csv(T22_PRED, usecols=["cohort", "variant", "representation", "method", "subject_id", "site", "label"])
    golden = golden.query("cohort == @cohort and variant == 'nogsr' and representation == 'R3' and method == 'M0'")
    keys = ["subject_id", "site", "label"]
    pd.testing.assert_frame_equal(table[keys].sort_values(keys).reset_index(drop=True),
                                  golden[keys].sort_values(keys).reset_index(drop=True))
    return table


def matrix_pair(path, keep):
    series = np.load(path)[:, keep].astype(np.float64)
    corr = t22.shrink_corr(series)
    return corr, t22.spectral(corr, np.log)


def prepare(ids, directory, keep, pool):
    pairs = pool(delayed(matrix_pair)(directory / f"{name}.npy", keep) for name in ids)
    corr, logs = (np.stack(block) for block in zip(*pairs))
    assert np.isfinite(logs).all() and corr.shape[-1] == 178
    return corr, logs


def map_tangent(corr, ref, pool):
    return np.concatenate(pool(delayed(t22.tangent)(batch, ref)
                               for batch in np.array_split(corr, min(len(corr), WORKERS))))


def units(rows, vectors, axis):
    groups = rows.groupby(["subject_id", axis], sort=True).indices
    keys = pd.DataFrame(groups.keys(), columns=["subject_id", axis])
    counts = np.array([len(idx) for idx in groups.values()])
    means = np.stack([vectors[idx].mean(axis=0) for idx in groups.values()])
    return keys, means, counts


@dataclass
class Additive:
    subjects: np.ndarray
    sites: np.ndarray
    subject_effect: np.ndarray
    site_effect: np.ndarray
    residual: np.ndarray
    subject_index: np.ndarray
    site_index: np.ndarray


def additive(keys, values, axis):
    subjects, i = np.unique(keys.subject_id, return_inverse=True)
    sites, k = np.unique(keys[axis], return_inverse=True)
    dummies = np.eye(len(sites))[k]
    # 参数化最后一个站点，确保缺失单元下仍是站点等权的零和约束。
    design = np.column_stack((np.eye(len(subjects))[i], dummies[:, :-1] - dummies[:, [-1]]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    assert rank == design.shape[1]
    a = coefficients[:len(subjects)]
    u = coefficients[len(subjects):]
    u = np.vstack((u, -u.sum(axis=0)))
    return Additive(subjects, sites, a, u, values - a[i] - u[k], i, k)


def basis(effects, rank=None):
    _, singular, right = np.linalg.svd(effects, full_matrices=False)
    actual = np.sum(singular > np.finfo(float).eps * max(effects.shape) * singular[0])
    return right[:actual if rank is None else min(rank, actual)].T.copy()


def project(x, vectors):
    return x - (x @ vectors) @ vectors.T


def energy(values):
    return np.einsum("...j,...j->...", values, values)


def save_scanner(name, values, fit, vectors):
    np.savez(CACHE / f"{name}.npz", units=values, U=fit.site_effect, V=vectors, scanners=fit.sites)


def half_splits(keys):
    rng = np.random.default_rng(SEED)
    subjects = np.unique(keys.subject_id)
    accepted = 0
    while accepted < HALF_SPLITS:
        half = keys.subject_id.isin(rng.choice(subjects, 4, replace=False)).to_numpy()
        counts = pd.crosstab(keys.site, half)
        if counts.to_numpy().min() >= 2:
            accepted += 1
            yield half


def variance_rows(keys, values, axis):
    fit = additive(keys, values, axis)
    parts = np.array([energy(fit.subject_effect[fit.subject_index]).sum(),
                      energy(fit.site_effect[fit.site_index]).sum(), energy(fit.residual).sum()])
    return [dict(section="A0", scope=axis, component=name, ss=ss, fraction=ss / parts.sum())
            for name, ss in zip(("subject", axis, "residual"), parts)]


def analysis_a(primary, kept, corr, logs, pool):
    _, cell_log, _ = units(primary, logs[primary.index], "site")
    vectors = map_tangent(corr, cell_log.mean(axis=0), pool)
    assert vectors.shape == (385, DIM)
    keys, x, counts = units(primary, vectors[primary.index], "site")
    main = additive(keys, x, "site")
    save_scanner("A", x, main, basis(main.site_effect, 11))

    rows = [dict(section="units", **row, n_sequences=int(n)) for row, n in zip(keys.to_dict("records"), counts)]
    rows.extend(variance_rows(keys, x, "site"))
    att = kept[kept.site.eq("ATT")]
    days, day_x, day_counts = units(att, vectors[att.index], "day")
    rows.extend(dict(section="ATT_days", site="ATT", **row, n_sequences=int(n))
                for row, n in zip(days.to_dict("records"), day_counts))
    rows.extend(variance_rows(days, day_x, "day"))
    correlations = []
    for half in half_splits(keys):
        left, right = [additive(keys[mask], x[mask], "site") for mask in (half, ~half)]
        assert np.array_equal(left.sites, main.sites) and np.array_equal(right.sites, main.sites)
        correlations.append(pearsonr(left.site_effect, right.site_effect, axis=1).statistic)
    correlations = np.array(correlations)
    names = [*main.sites, "overall"]
    medians = np.r_[np.median(correlations, axis=0), np.median(correlations.mean(axis=1))]
    rows.extend(dict(section="A1", site=site, r_half=r, rho=2 * r / (1 + r))
                for site, r in zip(names, medians))

    for site in main.sites:
        held = keys.site.eq(site).to_numpy()
        fit = additive(keys[~held], x[~held], "site")
        v = basis(fit.site_effect, 10)
        subject_idx = np.searchsorted(fit.subjects, keys.loc[held, "subject_id"])
        offset = x[held] - fit.subject_effect[subject_idx]
        held_u = offset.mean(axis=0)
        residual = offset - held_u
        n = len(residual)
        u_total, e_total = energy(held_u), energy(residual)
        u_cum, e_cum = np.cumsum((held_u @ v) ** 2), np.cumsum((residual @ v) ** 2, axis=1)
        denom = u_total - e_total.sum() / (n * (n - 1))
        f = u_cum / u_total
        g = (e_cum / e_total[:, None]).mean(axis=0)
        fstar = (u_cum - e_cum.sum(axis=0) / (n * (n - 1))) / denom if denom > 0 else np.full(10, np.nan)
        rows.extend(dict(section="A2", site=site, r=r, f=f[r - 1], g=g[r - 1], q=f[r - 1] / g[r - 1],
                         fstar=fstar[r - 1], denoised_energy=denom) for r in range(1, 11))
        np.savez(CACHE / f"A_held_{site}.npz", U=fit.site_effect, V=v, held_u=held_u, residual=residual)
    return pd.DataFrame(rows)


def b1_rows(cohort, table, x, fit):
    controls = table.label.eq(0).to_numpy()
    means = {site: x[controls & table.site.eq(site).to_numpy()].mean(axis=0) for site in table.site.unique()}
    pairs = list(permutations(fit.sites, 2))
    scanner = dict(zip(fit.sites, fit.site_effect))
    contrasts = np.stack([scanner[a] - scanner[b] for a, b in pairs])
    norms = np.sqrt(energy(contrasts))
    matched = list(combinations(sorted(PROTOCOL[cohort]), 2))
    different = [pair for pair in combinations(sorted(set(table.site) & SCANNER.keys()), 2)
                 if not set(pair).isdisjoint(("HUH", "HKH"))]
    for pair in matched + different:
        a, b = pair
        contrast = means[a] - means[b]
        cosines = (contrasts @ contrast) / (norms * np.linalg.norm(contrast))
        cos = cosines[pairs.index((SCANNER[a], SCANNER[b]))]
        yield dict(section="B1", cohort=cohort, site_a=a, site_b=b,
                   scope="matched_protocol" if pair in matched else "different_protocol",
                   cosine=cos, rank=1 + int(np.sum(cosines > cos)), cosine_sq=cos ** 2)


def null_cases(cases, controls, target):
    shifted = cases + (target - (cases.mean(axis=0) - controls.mean(axis=0)))
    np.testing.assert_allclose(shifted.mean(axis=0) - controls.mean(axis=0), target, atol=1e-12, rtol=0)
    return shifted


def resample_counts(rng, n):
    draws = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    assert (draws.sum(axis=1) == n).all()
    return draws


def b2_pool(cohort, blocks, scope, vectors):
    weights = np.array([len(ca) * len(ct) / (len(ca) + len(ct)) for ca, ct in blocks])
    delta = np.stack([ca.mean(axis=0) - ct.mean(axis=0) for ca, ct in blocks])
    W = weights.sum()
    target = weights @ delta / W
    d = delta - target
    Q = weights @ energy(d)
    rank_energy = weights @ np.cumsum((d @ vectors) ** 2, axis=1)
    weighted_boot = np.zeros((BOOTSTRAPS, len(target)))
    sum_boot = np.zeros(BOOTSTRAPS)
    weighted_projected = np.zeros((BOOTSTRAPS, vectors.shape[1]))
    sum_projected = np.zeros_like(weighted_projected)
    expected = 0.
    rng = np.random.default_rng(SEED)
    for w, (cases, controls) in zip(weights, blocks):
        shifted = null_cases(cases, controls, target)
        boot = (resample_counts(rng, len(cases)) / len(cases)) @ shifted
        boot -= (resample_counts(rng, len(controls)) / len(controls)) @ controls
        boot -= target
        weighted_boot += w * boot
        sum_boot += w * energy(boot)
        proj = boot @ vectors
        weighted_projected += w * proj
        sum_projected += w * proj ** 2
        expected += w * (1 - w / W) * (cov_trace(cases) / len(cases) + cov_trace(controls) / len(controls))
    boot_Q = sum_boot - energy(weighted_boot) / W
    boot_h = np.cumsum(sum_projected - weighted_projected ** 2 / W, axis=1) / boot_Q[:, None]
    assert (boot_Q > 0).all()
    result = dict(cohort=cohort, scope=scope, Q=Q, expected_Q=expected, Q_ratio=Q / expected)
    yield dict(section="B2a" if scope == "all" else "B2_matched", **result,
               p=(1 + np.count_nonzero(boot_Q >= Q)) / (BOOTSTRAPS + 1))
    for r in (1, 2, 4, 8, 11):
        h = rank_energy[r - 1] / Q
        yield dict(section="B2b", **result, r=r, h=h, p95=np.percentile(boot_h[:, r - 1], 95),
                   percentile=100 * np.mean(boot_h[:, r - 1] <= h))


def cov_trace(x):
    return energy(x - x.mean(axis=0)).sum() / (len(x) - 1)


def analysis_b(primary, ts_corr, cohort, table, corr, logs, pool):
    ref = logs.mean(axis=0)
    keys, units_b, _ = units(primary, map_tangent(ts_corr[primary.index], ref, pool), "site")
    fit = additive(keys, units_b, "site")
    v = basis(fit.site_effect, 11)
    save_scanner(f"B_{cohort}", units_b, fit, v)
    x = map_tangent(corr, ref, pool)
    assert x.shape == (len(table), DIM)
    rows = list(b1_rows(cohort, table, x, fit))
    labels, sites = table.label.to_numpy(), table.site.to_numpy()
    blocks = {site: tuple(x[(sites == site) & (labels == c)] for c in (1, 0)) for site in sorted(set(sites))}
    for site, (cases, controls) in blocks.items():
        rows.append(dict(section="B2_traces", cohort=cohort, site=site, trace_ratio=cov_trace(cases) / cov_trace(controls),
                         n_case=len(cases), n_control=len(controls)))
    rows.extend(b2_pool(cohort, list(blocks.values()), "all", v))
    rows.extend(b2_pool(cohort, [block for site, block in blocks.items() if site in SCANNER], "matched", v))
    return pd.DataFrame(rows)


def c_partitions(cohort, held, table=None):
    if table is None:
        table = verified_cohort(cohort)
    sites = table.site.to_numpy()
    train, test = np.flatnonzero(sites != held), np.flatnonzero(sites == held)
    assert len(test)
    train_sites = np.unique(sites[train])
    group_folds = GroupKFold(min(4, len(train_sites)))
    inner = [(train[a], train[b]) for a, b in group_folds.split(train, groups=sites[train])]
    calibration = [(train[sites[train] != site], train[sites[train] == site]) for site in train_sites]
    for a, b in [(train, test), *inner, *calibration]:
        assert not set(sites[a]) & set(sites[b])
    assert np.array_equal(np.sort(np.concatenate([b for _, b in inner])), train)
    assert np.array_equal(np.sort(np.concatenate([b for _, b in calibration])), train)
    return table, train, test, dict(inner=inner, calibration=calibration)


def reference(logs, train):
    return logs[train].mean(axis=0)


def allowed_scanners(primary, table, train):
    withheld = set(table.site) - set(table.site.iloc[train])
    return ~primary.site.isin({SCANNER[site] for site in withheld if site in SCANNER}).to_numpy()


def label_basis(x, sites, labels, control_only):
    if control_only:
        use = labels == 0
        x, sites = x[use], sites[use]
    keys = np.unique(sites)
    centered = np.stack([x[sites == site].mean(axis=0) for site in keys]) - x.mean(axis=0)
    return basis(centered, len(keys) - 1)


@dataclass
class Layer:
    score_table: pd.DataFrame
    x: np.ndarray
    train: np.ndarray
    target: np.ndarray
    bases: dict


def make_layer(table, corr, logs, train, target, primary, ts_corr, pool):
    ref = reference(logs, train)
    ts_features = map_tangent(ts_corr[primary.index], ref, pool)
    strict = allowed_scanners(primary, table, train)
    fits = []
    for use in (strict, np.ones(len(primary), dtype=bool)):
        keys, u, _ = units(primary.iloc[use], ts_features[use], "site")
        fit = additive(keys, u, "site")
        fits.append((fit, u, basis(fit.site_effect, len(fit.sites) - 1)))
    x = map_tangent(corr[np.r_[train, target]], ref, pool)
    rows = table.iloc[np.r_[train, target]].reset_index(drop=True)
    train_idx, target_idx = np.arange(len(train)), np.arange(len(train), len(rows))
    train_sites, train_labels = rows.site.to_numpy()[train_idx], rows.label.to_numpy()[train_idx]
    bases = {
        "B": np.empty((DIM, 0)),
        "TS-P": fits[0][2],
        "SL-P": label_basis(x[train_idx], train_sites, train_labels, False),
        "SLc-P": label_basis(x[train_idx], train_sites, train_labels, True),
        "TS-Pa": fits[1][2],
    }
    assert bases["SL-P"].shape[1] == bases["SLc-P"].shape[1] == len(np.unique(train_sites)) - 1
    return Layer(rows, x, train_idx, target_idx, bases), fits


def fit_score(layer, features, C):
    fit = fit_model(features, layer.score_table, layer.train, "L0", C)
    scores = decision(fit, features, layer.score_table, layer.target)
    return scores, fit


def rank_for(layer, method, requested):
    available = layer.bases[method].shape[1]
    return available if requested is None else min(requested, available)


def tune(layer, pool):
    rows = layer.score_table.iloc[layer.target]
    scores = {}
    caps = []
    for method in METHODS:
        cache = {}
        for requested in (R_GRID if method in ("TS-P", "TS-Pa") else (None,)):
            r = rank_for(layer, method, requested)
            if requested is not None and r < requested:
                caps.append(dict(method=method, requested=requested, used=r))
            if r not in cache:
                x = project(layer.x, layer.bases[method][:, :r]) if r else layer.x
                vectors = pool(delayed(fit_score)(layer, x, C) for C in C_GRID)
                cache[r] = [t22.mean_site_auc(rows, s) for s, _ in vectors]
            scores.update({(method, requested, C): auc for C, auc in zip(C_GRID, cache[r])})
    return scores, caps


def fit_selected(layer, method, requested, C):
    r = rank_for(layer, method, requested)
    x = project(layer.x, layer.bases[method][:, :r]) if r else layer.x
    scores, fit = fit_score(layer, x, C)
    return scores, fit, r


def random_scores(layer, r, C, seed):
    vectors = np.linalg.qr(np.random.default_rng(seed).normal(size=(DIM, r)))[0]
    return fit_score(layer, project(layer.x, vectors), C)[0]


def conformal_q(nonconformity):
    k = int(np.ceil((1 - ALPHA) * (len(nonconformity) + 1)))
    return np.inf if k > len(nonconformity) else np.sort(nonconformity)[k - 1]


def operating(y_cal, cal, y_test, score):
    fpr, tpr, thresholds = roc_curve(y_cal, cal, drop_intermediate=False)
    threshold = thresholds[np.argmax(tpr - fpr)]
    prediction = score >= threshold
    nc = np.where(y_cal == 1, -cal, cal)
    q0, q1 = (conformal_q(nc[y_cal == label]) for label in (0, 1))
    in0, in1 = score <= q0, -score <= q1
    result = dict(threshold=float(threshold), sensitivity=prediction[y_test == 1].mean(),
                  specificity=(~prediction[y_test == 0]).mean(), q_control=q0, q_case=q1,
                  coverage_control=in0[y_test == 0].mean(), coverage_case=in1[y_test == 1].mean())
    return result, prediction, in0, in1


def c_fold(cohort, held, table, corr, logs, primary, ts_corr, pool):
    started = perf_counter()
    table, train, test, layers = c_partitions(cohort, held, table)
    ids, y = table.subject_id.to_numpy(), table.label.to_numpy()
    split = dict(cohort=cohort, held_site=held, seed=SEED, train=ids[train].tolist(), test=ids[test].tolist())
    for name, pairs in layers.items():
        split[name] = [dict(train=ids[a].tolist(), target=ids[b].tolist(),
                            scanners=sorted(set(primary.iloc[allowed_scanners(primary, table, a)].site))) for a, b in pairs]
    caps = []
    cv = []
    for i, (a, b) in enumerate(layers["inner"]):
        layer, _ = make_layer(table, corr, logs, a, b, primary, ts_corr, pool)
        values, capped = tune(layer, pool)
        cv.append(values)
        caps.extend(dict(layer="inner", split=i, **row) for row in capped)
    mean_cv = {key: float(np.mean([result[key] for result in cv])) for key in cv[0]}
    best = {method: max((key for key in mean_cv if key[0] == method), key=mean_cv.get) for method in METHODS}
    cal = {method: np.full(len(table), np.nan) for method in METHODS}
    for i, (a, b) in enumerate(layers["calibration"]):
        layer, _ = make_layer(table, corr, logs, a, b, primary, ts_corr, pool)
        selected = pool(delayed(fit_selected)(layer, *key) for key in best.values())
        for key, (scores, _, r) in zip(best.values(), selected):
            method, requested, _ = key
            cal[method][b] = scores
            if requested is not None and r < requested:
                caps.append(dict(layer="calibration", split=i, method=method, requested=requested, used=r))
    outer, fits = make_layer(table, corr, logs, train, test, primary, ts_corr, pool)
    split["scanners"] = fits[0][0].sites.tolist()
    for name, (fit, u, v) in zip(("strict", "all"), fits):
        save_scanner(f"C_{cohort}_{held}_{name}", u, fit, v)
    outer_fits = pool(delayed(fit_selected)(outer, *key) for key in best.values())
    frame = table.iloc[test].assign(cohort=cohort)
    auc_rows, operating_rows, predictions = [], [], []
    for key, (scores, fit, r) in zip(best.values(), outer_fits):
        method, requested, C = key
        if requested is not None and r < requested:
            caps.append(dict(layer="outer", split=0, method=method, requested=requested, used=r))
        assert np.isfinite(cal[method][train]).all() and np.isnan(cal[method][test]).all()
        metrics, predicted, in0, in1 = operating(y[train], cal[method][train], y[test], scores)
        context = dict(cohort=cohort, site=held, method=method, C=C, r=r, requested_r=requested)
        auc_rows.append(dict(**context, auc=roc_auc_score(y[test], scores), validation_auc=mean_cv[key]))
        operating_rows.append(dict(**context, **metrics))
        predictions.append(frame.assign(method=method, seed=SEED, score=scores, predicted=predicted,
                                        include_control=in0, include_case=in1))
        if method == "B":
            effective = fit["w"] / fit["scale"].scale_
            for k in (4, 10):
                v = outer.bases["TS-P"][:, :k]
                auc_rows[-1][f"w_energy_r{k}"] = energy(effective @ v) / energy(effective)
                auc_rows[-1][f"random_energy_r{k}"] = v.shape[1] / DIM
    _, requested, C = best["TS-P"]
    r = rank_for(outer, "TS-P", requested)
    random = pool(delayed(random_scores)(outer, r, C, seed) for seed in RANDOM_SEEDS)
    auc_rows.append(dict(cohort=cohort, site=held, method="RND-P", C=C, r=r, requested_r=requested,
                         auc=float(np.mean([roc_auc_score(y[test], scores) for scores in random]))))
    predictions.extend(frame.assign(method="RND-P", seed=seed, score=scores)
                       for seed, scores in zip(RANDOM_SEEDS, random))
    split["rank_caps"] = caps
    print(f"C {cohort} {held} 完成，{perf_counter() - started:.2f} 秒", flush=True)
    return auc_rows, operating_rows, pd.concat(predictions, ignore_index=True), split


def c_summary(auc, predictions):
    extra, paired = [], []
    for cohort in COHORTS:
        panel = predictions[predictions.cohort.eq(cohort)]
        if set(panel.site) != set(t22.cohort_table(cohort).site):
            continue
        methods = auc[auc.cohort.eq(cohort)]
        keys = ["site", "subject_id", "label"]
        pivot = panel.pivot(index=keys, columns=["method", "seed"], values="score")
        assert not pivot.isna().any().any()
        y = pivot.index.get_level_values("label").to_numpy()
        s = pivot.index.get_level_values("site").to_numpy()
        plan = bootstrap_plan(s, y)
        for method in methods.method.unique():
            scores = pivot[method].to_numpy()
            centered = scores - pd.DataFrame(scores).groupby(s).transform("mean").to_numpy()
            extra.append(dict(cohort=cohort, method=method, site="mean_within_site",
                              auc=methods.loc[methods.method.eq(method), "auc"].mean()))
            extra.append(dict(cohort=cohort, method=method, site="pooled",
                              auc=np.mean([roc_auc_score(y, z) for z in scores.T]),
                              auc_centered=np.mean([roc_auc_score(y, z) for z in centered.T])))
        averages = methods.groupby("method").auc.mean()
        comparator = averages.loc[["SL-P", "SLc-P"]].idxmax()
        ts = methods[methods.method.eq("TS-P")].set_index("site").auc
        draws = bootstrap_aucs(pivot["TS-P", SEED].to_numpy(), plan)
        for criterion, other in [("C1", "B"), ("C2", comparator)]:
            diff = ts - methods[methods.method.eq(other)].set_index("site").auc
            simulated = (draws - bootstrap_aucs(pivot[other, SEED].to_numpy(), plan)).mean(axis=0)
            lo, hi = np.percentile(simulated, [2.5, 97.5])
            paired.append(dict(cohort=cohort, criterion=criterion, a="TS-P", b=other, mean_diff=diff.mean(),
                               p025=lo, p975=hi, site_win_rate=(diff > 0).mean()))
    return pd.concat([auc, pd.DataFrame(extra)], ignore_index=True), pd.DataFrame(paired)


def operating_summary(op):
    rows = []
    for (cohort, method), group in op.groupby(["cohort", "method"], sort=False):
        coverage = group[["coverage_control", "coverage_case"]].to_numpy()
        rows.append(dict(cohort=cohort, method=method, site="summary",
                         sensitivity=group.sensitivity.mean(), specificity=group.specificity.mean(),
                         sensitivity_sd=group.sensitivity.std(ddof=0), specificity_sd=group.specificity.std(ddof=0),
                         min_site_sens_spec=group[["sensitivity", "specificity"]].to_numpy().min(),
                         under=int((coverage < UNDER_COVERAGE).sum()), under_fraction=(coverage < UNDER_COVERAGE).mean()))
    return pd.concat([op, pd.DataFrame(rows)], ignore_index=True)


def markdown(headers, rows):
    return t22_report_markdown(headers, [[f"{v:.4f}" if isinstance(v, (float, np.floating)) else v
                                         for v in row] for row in rows])


def render_ab(a, b):
    rho = a.query("section == 'A1' and site == 'overall'").iloc[0].rho
    a1 = "可靠" if rho >= .6 else "不可靠" if rho < .3 else "部分可靠"
    a2 = a.query("section == 'A2'")
    r4 = a2[a2.r.eq(4)]
    q, fstar = r4.q.median(), r4.fstar.median()
    a2_verdict = ("共享低维子空间" if q >= 2 and fstar >= .2
                  else "无共享子空间" if q < 1.2 or fstar < .05 else "不确定")
    matched = b.query("section == 'B1' and scope == 'matched_protocol'")
    tops = ((matched.cosine > 0) & (matched["rank"] <= 7)).groupby(matched.cohort).sum()
    bottom = (matched["rank"] > 33).groupby(matched.cohort).sum()
    b1 = "可见" if tops.eq(3).all() else "不可见" if bottom.ge(2).all() else "部分可见"
    missing = "、".join(r4.loc[r4.fstar.isna(), "site"]) or "无"
    count_table = a.query("section == 'units'").pivot(index="site", columns="subject_id", values="n_sequences")
    count_labels = count_table.columns.tolist()
    count_values = [[site, *["—" if pd.isna(n) else int(n) for n in values]] for site, values in count_table.iterrows()]
    a0_rows = a.query("section == 'A0'")[["scope", "component", "ss", "fraction"]].values.tolist()
    a1_rows = a.query("section == 'A1'")[["site", "r_half", "rho"]].values.tolist()
    a2_curves = a2.groupby("r")[["f", "fstar", "g", "q"]].median().reset_index()
    a2_curves.r = a2_curves.r.astype(int)
    a2_rows = [[site, f, fs, g, q_] for site, f, fs, g, q_ in r4[["site", "f", "fstar", "g", "q"]].itertuples(index=False, name=None)]
    b1_columns = ["cohort", "site_a", "site_b", "cosine", "rank", "cosine_sq"]
    b1_values = lambda rows: [(c, f"{a}–{b}", cos, int(rank), frac) for c, a, b, cos, rank, frac in rows[b1_columns].itertuples(index=False, name=None)]
    b2a = b.query("section == 'B2a'").set_index("cohort")
    b2b = b.query("section == 'B2b' and scope == 'matched' and r == 4").set_index("cohort")
    findings = []
    for cohort in COHORTS:
        first, second = b2a.loc[cohort], b2b.loc[cohort]
        hetero = "站点间差异超出抽样噪声" if first.p < .05 else "判据未达到"
        concentration = ("集中在扫描仪子空间" if second.h > second.p95 else "判据未达到") if first.p < .05 else "B2a 未通过"
        findings.append((cohort, first.Q, first.Q_ratio, first.p, hetero, second.h, second.p95, second.percentile, concentration))
    h = b.query("section == 'B2b'")[["cohort", "scope", "r", "h", "p95", "percentile"]].copy()
    h.r = h.r.astype(int)
    return "\n\n".join([
        "# T25 扫描仪子空间（修订 1）",
        "## A 旅行被试",
        "主分析纳入 280 个保留序列、101 个被试 × 站点单元。下表为每个单元的序列数。",
        markdown(["站点", *count_labels], count_values),
        "### A0 平方和占比",
        "按观测单元对各拟合项和残差的平方和跨维相加，再除以三项平方和之和。被试项沿用以 A 的切空间参照点为原点的拟合系数。缺失单元下被试项与站点项可以不正交。ATT 按观测到的被试 × 天单元等权拟合。",
        markdown(["范围", "成分", "平方和", "占比"], a0_rows),
        f"### A1 可靠性判定为{a1}",
        f"200 次有效半分的站点平均相关中位数为 {a.query('section == \"A1\" and site == \"overall\"').iloc[0].r_half:.4f}，校正后为 {rho:.4f}。4 人与 5 人半分的 Spearman–Brown 校正是近似。",
        markdown(["站点", "半分相关中位数", "校正后"], a1_rows),
        f"### A2 判定为{a2_verdict}",
        f"r = 4 时，富集比中位数为 {q:.4f}，去噪捕获比例中位数为 {fstar:.4f}。去噪分母非正的站点为{missing}。A 的参照点包含留出站点，留站点时保持固定。残差也可能沿扫描仪方向富集，使富集比偏小。",
        markdown(["秩", "f 中位数", "f* 中位数", "g 中位数", "q 中位数"], a2_curves.itertuples(index=False, name=None)),
        markdown(["站点（r = 4）", "f", "f*", "g", "q"], a2_rows),
        "逐站点、逐秩数值见 summary_A.csv。",
        f"## B1 对照组站点差异判定为{b1}",
        "### 协议一致",
        markdown(["队列", "站点对", "余弦", "名次", "余弦平方"], b1_values(matched)),
        "### 同扫描仪、协议不同",
        markdown(["队列", "站点对", "余弦", "名次", "余弦平方"], b1_values(b.query("section == 'B1' and scope == 'different_protocol'"))),
        "132 个有序对对应 66 个方向，共享端点的配对也可能得到较高正相关，名次判据偏严。两队列在 KUT、UTO 共用对照，因此 6 对里有 5 对独立。两侧抽样噪声使余弦平方的份额估计偏低。",
        "## B2 病例–对照差异的站点异质性",
        markdown(["队列", "Q", "Q/E[Q]", "p", "B2a", "匹配站点 h（r=4）", "零分布 P95", "百分位", "B2b"], findings),
        markdown(["队列", "站点范围", "秩", "h", "零分布 P95", "百分位"], h.itertuples(index=False, name=None)),
        markdown(["队列", "站点", "病例／对照协方差迹比"],
                 b.query("section == 'B2_traces'")[["cohort", "site", "trace_ratio"]].itertuples(index=False, name=None)),
        "旅行被试的时间序列长度固定，无法测得队列站点间扫描长度不同带来的收缩差异。",
    ])


def render_c(auc, paired, op, fold_seconds, prep_seconds, ab_seconds, full):
    sections = ["## C 留一站点方法检验",
                f"本轮输入准备 {prep_seconds:.2f} 秒，A、B 合计 {ab_seconds:.2f} 秒。"]
    sites = auc[~auc.site.isin(("mean_within_site", "pooled"))]
    sections.append(markdown(["队列", "留出站点", "方法", "站点内 AUC", "C", "秩"],
                             sites[["cohort", "site", "method", "auc", "C", "r"]].itertuples(index=False, name=None)))
    lo = sites.C.eq(C_GRID[0]).groupby([sites.cohort, sites.method]).sum()
    hi = sites.C.eq(C_GRID[-1]).groupby([sites.cohort, sites.method]).sum()
    sections.append(markdown(["队列", "方法", "选中 C 下限次数", "选中 C 上限次数"],
                             [(c, m, int(lo[c, m]), int(hi[c, m])) for c, m in lo.index if m != "RND-P"]))
    cap_sections = []
    for line in (OUT / "splits.jsonl").read_text().splitlines():
        fold = json.loads(line)
        cap_sections.extend((fold["cohort"], fold["held_site"], row["layer"], row["method"], row["requested"], row["used"])
                            for row in fold["rank_caps"])
    counts = pd.Series(cap_sections, dtype=object).value_counts(sort=False)
    sections.append("降秩按每个内层折的候选秩及外层、训练站外打分的入选秩分别计数。")
    sections.append(markdown(["队列", "站点", "层", "方法", "候选秩", "实际秩", "次数"],
                             [(*key, int(n)) for key, n in counts.items()]) if len(counts) else "各层均无降秩。")
    sections.append("平衡准确率并列时选较高阈值。RND-P 汇总 10 个种子的各自 AUC。")
    if not full:
        huh = fold_seconds["MDD/HUH"]
        sections.append(f"完整 MDD HUH 折用时 {huh:.2f} 秒。以该折等速外推 10 折并计入输入准备，预计 {(10 * huh + prep_seconds) / 60:.1f} 分钟。C1–C3 留待全量运行后判读。")
        return "\n\n".join(sections)
    c1 = paired[paired.criterion.eq("C1")]
    d1 = c1.mean_diff
    d2 = paired.loc[paired.criterion.eq("C2"), "mean_diff"]
    s = op[op.site.eq("summary")].set_index(["cohort", "method"])
    c3 = all(s.loc[(c, "B"), "under"] - s.loc[(c, "TS-P"), "under"] >= 1 and
             s.loc[(c, "TS-P"), "min_site_sens_spec"] - s.loc[(c, "B"), "min_site_sens_spec"] >= .03
             for c in COHORTS)
    sections.append("C1 " + ("支持" if d1.ge(.01).all() and d1.ge(.02).any() and c1.p025.gt(0).any()
                             else "不支持" if d1.le(.005).all() or d1.lt(-.01).any() else "不确定"))
    sections.append("C2 " + ("必要" if d2.ge(.01).all() else "站点标签足够" if d2.le(0).all() else "不确定"))
    sections.append("C3 " + ("改善" if c3 else "未改善"))
    sections.append(markdown(["队列", "判据", "方法", "对照", "平均差", "P2.5", "P97.5", "站点胜率"],
                             paired.itertuples(index=False, name=None)))
    sections.append("区间为按站点和类别配对重抽的第 2.5 与 97.5 百分位数，不是置信区间。")
    sections.append(markdown(["队列", "方法", "敏感度均值", "特异度均值", "敏感度标准差", "特异度标准差",
                              "最差站点的 min", "覆盖不足数", " coverage < 0.8 比例"],
                             s.reset_index()[["cohort", "method", "sensitivity", "specificity", "sensitivity_sd",
                                              "specificity_sd", "min_site_sens_spec", "under", "under_fraction"]]
                             .itertuples(index=False, name=None)))
    sections.append(markdown(["折", "耗时（秒）"], list(fold_seconds.items())))
    return "\n\n".join(sections)


def config():
    paths = (SPEC, TS_RUNS, T22_PRED, ROI, CONFORMAL, Path(__file__), Path("tests/test_ts_subspace.py"),
             Path("representation_factorial.py"), Path("representation_factorial_report.py"),
             Path("within_site_pair_model.py"), t22.SRPBS_SUBJECTS, Path("srpbs_signal.py"))
    return dict(task="T25 修订 1", versions={"python": platform.python_version()} |
                {name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl")},
                sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                seed=SEED, random_seeds=RANDOM_SEEDS, bootstrap_resamples=BOOTSTRAPS, a1_splits=HALF_SPLITS, C=C_GRID,
                r=R_GRID, scanner=SCANNER, protocol=PROTOCOL, alpha=ALPHA, workers=WORKERS, blas_threads=1,
                variant="nogsr", dimensions=DIM, under_coverage=UNDER_COVERAGE)


def run(full, pool):
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    cfg = config()
    t22.write_json(OUT / "config.json", cfg)
    primary, kept = traveler_rows()
    keep = np.load(ROI)
    assert keep.dtype == bool and keep.shape == (190,) and keep.sum() == 178
    ts_corr, ts_logs = prepare(kept.run_id, TS_NOGSR, keep, pool)
    tables = {cohort: verified_cohort(cohort) for cohort in COHORTS}
    prepared = {cohort: prepare(table.subject_id, t22.SRPBS_DERIVED / "ts_nogsr", keep, pool)
                for cohort, table in tables.items()}
    prep_seconds = perf_counter() - start
    print(f"输入核对与准备完成，{prep_seconds:.2f} 秒", flush=True)
    start = perf_counter()
    if full:
        a, b = (pd.read_csv(OUT / f"summary_{name}.csv") for name in ("A", "B"))
    else:
        a = analysis_a(primary, kept, ts_corr, ts_logs, pool)
        a.to_csv(OUT / "summary_A.csv", index=False)
        print("A 完成", flush=True)
        b = pd.concat([analysis_b(primary, ts_corr, cohort, tables[cohort], *prepared[cohort], pool)
                       for cohort in COHORTS], ignore_index=True)
        b.to_csv(OUT / "summary_B.csv", index=False)
        print("B 完成", flush=True)
    ab_seconds = perf_counter() - start
    ab_report = render_ab(a, b)
    (OUT / "report.md").write_text(ab_report + "\n")
    folds = [(cohort, site) for cohort in COHORTS for site in sorted(tables[cohort].site.unique())] if full else [("MDD", "HUH")]
    fold_seconds, auc_rows, op_rows, predictions = {}, [], [], []
    with (OUT / "splits.jsonl").open("w") as stream:
        for cohort, site in folds:
            start = perf_counter()
            auc, op, pred, split = c_fold(cohort, site, tables[cohort], *prepared[cohort], primary, ts_corr, pool)
            auc_rows.extend(auc)
            op_rows.extend(op)
            predictions.append(pred)
            stream.write(json.dumps(split) + "\n")
            stream.flush()
            fold_seconds[f"{cohort}/{site}"] = perf_counter() - start
    predictions = pd.concat(predictions, ignore_index=True)
    auc, paired = c_summary(pd.DataFrame(auc_rows), predictions)
    op = operating_summary(pd.DataFrame(op_rows))
    auc.to_csv(OUT / "summary_auc.csv", index=False)
    op.to_csv(OUT / "summary_operating.csv", index=False)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    if full:
        paired.to_csv(OUT / "summary_paired.csv", index=False)
    c_report = render_c(auc, paired, op, fold_seconds, prep_seconds, ab_seconds, full)
    (OUT / "report.md").write_text(ab_report + "\n\n" + c_report + "\n")
    print("T25 " + ("全量 C" if full else "A、B 与 C 的 HUH 计时") + "完成", flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full-c", action="store_true")
    args = parser.parse_args()
    print("T25 修订 1 开始", flush=True)
    with threadpool_limits(limits=1), Parallel(n_jobs=WORKERS, prefer="threads") as pool:
        run(args.full_c, pool)


if __name__ == "__main__":
    main()
