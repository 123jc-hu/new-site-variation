"""T22 表示与站点处理的留一站点析因比较。"""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy import special
from scipy.linalg import eigh
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import abide_class_pure_sites as abide
import within_site_pair_model as within
from srpbs_features import fisher_z
from srpbs_signal import TASKS, task_indices

OUT = Path("outputs/T22")
SPEC = Path("docs/tasks/T22_representation_site_factorial.md")
SRPBS_SUBJECTS = Path("outputs/T21/subjects.csv")
SRPBS_DERIVED = Path.home() / "datasets_cache/SRPBS_derived/T21"
ABIDE_SUBJECTS = abide.OUT / "subjects.csv"
ABIDE_TIMESERIES = abide.ROOT / "rois_cc200"
# T42：ABIDE-II 被试表与删帧后的 Gordon+皮下 352 区时间序列（abide2_replication.py prepare 写出）。
ABIDE2_SUBJECTS = Path("outputs/T42/subjects.csv")
ABIDE2_TS = Path.home() / "datasets_cache/ABIDE_derived/T42/ts"
PANELS = (("MDD", "nogsr"), ("MDD", "gsr"), ("SZ", "nogsr"), ("SZ", "gsr"), ("ABIDE-I", "pcp"))
PRIMARY = (("MDD", "nogsr"), ("SZ", "nogsr"), ("ABIDE-I", "pcp"))
REPRESENTATIONS = ("R1", "R2", "R3", "R4")
METHODS = ("M0", "L1", "L3")
SEED = 0
WORKERS = 8


def cohort_table(cohort):
    if cohort == "ABIDE-II":
        table = pd.read_csv(ABIDE2_SUBJECTS, dtype={"subject_id": str})[["subject_id", "site", "label", "n_zero_roi"]]
    elif cohort == "ABIDE-I":
        source = pd.read_csv(ABIDE_SUBJECTS)
        label = source.DX_GROUP.eq(1).astype(int)
        assert set(source.DX_GROUP) == {1, 2} and source.label.eq(label).all()
        table = source.rename(columns={"FILE_ID": "subject_id"})[["subject_id", "site", "label", "n_zero_roi"]]
    else:
        source = pd.read_csv(SRPBS_SUBJECTS, keep_default_na=False)
        index, label = task_indices(source, cohort)
        table = source.iloc[index].rename(columns={"participant_id": "subject_id"})[["subject_id", "site"]].copy()
        table["label"] = label
        assert np.all(source.iloc[index].diag.to_numpy() == label * TASKS[cohort][0])
    assert table.subject_id.is_unique
    return table.reset_index(drop=True)


def spectral(matrix, operator):
    values, basis = eigh(matrix, check_finite=False, driver="evd")
    return (basis * operator(values)) @ basis.T


def shrink_corr(ts):
    active = np.ptp(ts, axis=0) != 0
    z = np.zeros(ts.shape, dtype=np.float64)
    centered = ts[:, active] - ts[:, active].mean(axis=0)
    z[:, active] = centered / centered.std(axis=0)
    # Constant columns have zero cross-correlation. Shrinkage supplies their diagonal for SPD.
    cov = LedoitWolf(assume_centered=True).fit(z).covariance_
    norm = np.sqrt(cov.diagonal())
    return cov / norm[:, None] / norm[None, :]


def prepare_cohort(cohort, variant):
    table = cohort_table(cohort)
    if cohort in TASKS:
        keep = np.load(SRPBS_DERIVED / "kept_roi.npy")
    r1, correlations, logs = [], [], []
    zero = 0
    for row in table.itertuples(index=False):
        if cohort == "ABIDE-I":
            ts = np.loadtxt(ABIDE_TIMESERIES / f"{row.subject_id}_rois_cc200.1D", skiprows=1)
            corr_z, n_zero = abide.fisher_features(ts)
            assert n_zero == row.n_zero_roi
            zero += n_zero > 0
        elif cohort == "ABIDE-II":
            ts = np.load(ABIDE2_TS / f"{row.subject_id}.npy")
            corr_z, n_zero = abide.fisher_features(ts)
            assert n_zero == row.n_zero_roi
            zero += n_zero > 0
        else:
            ts = np.load(SRPBS_DERIVED / f"ts_{variant}" / f"{row.subject_id}.npy")[:, keep].astype(np.float64)
            corr_z = fisher_z(ts, np.ones(ts.shape[1], dtype=bool))
        corr = shrink_corr(ts)
        log = spectral(corr, np.log)
        r1.append(corr_z)
        correlations.append(corr)
        logs.append(log)
    corr = np.stack(correlations)
    edge = np.triu_indices(corr.shape[-1], k=1)
    r2 = np.arctanh(np.clip(corr[:, edge[0], edge[1]], -.999999, .999999))
    values = {"R1": np.stack(r1), "R2": r2, "corr": corr, "log_corr": np.stack(logs)}
    assert all(np.isfinite(block).all() for block in values.values())
    return table, values, zero


def site_folds(table, site):
    is_test = table.site.eq(site).to_numpy()
    train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    folds = within.inner_folds(table, train, SEED)
    assert all(len(a) + len(b) == len(train) and np.array_equal(np.sort(np.r_[a, b]), train) for a, b in folds)
    return train, test, folds


def tangent(correlations, mean_log):
    half_inverse = spectral(mean_log, lambda value: np.exp(-value / 2))
    triangle = np.triu_indices(correlations.shape[-1])
    weight = np.where(triangle[0] == triangle[1], 1, np.sqrt(2))
    white = half_inverse @ correlations @ half_inverse
    return np.stack([spectral(matrix, np.log)[triangle] * weight for matrix in white])


def fold_features(representation, prepared, sites, train, target):
    indices = np.r_[train, target]
    if representation in ("R1", "R2"):
        return prepared[representation][indices]

    if representation == "R3":
        return tangent(prepared["corr"][indices], prepared["log_corr"][train].mean(axis=0))

    dim = prepared["corr"].shape[-1]
    out = np.empty((len(indices), dim * (dim + 1) // 2))
    for site in np.unique(sites[indices]):
        selected = sites[indices] == site
        reference = train[sites[train] == site]
        # A new site uses its own unlabelled cohort reference.
        if not len(reference):
            reference = target[sites[target] == site]
        out[selected] = tangent(prepared["corr"][indices[selected]], prepared["log_corr"][reference].mean(axis=0))
    return out


def fold_design(representation, prepared, table, train, target):
    features = fold_features(representation, prepared, table.site.to_numpy(), train, target)
    assert np.isfinite(features).all()
    rows = table.iloc[np.r_[train, target]].reset_index(drop=True)
    return features, rows, np.arange(len(train)), np.arange(len(train), len(rows))


def score(fold, method, C):
    features, rows, train, target = fold
    fit = within.fit_model(features, rows, train, "L0" if method == "M0" else method, C)
    return within.decision(fit, features, rows, target)


def mean_site_auc(table, scores):
    values = []
    for _, rows in table.assign(score=scores).groupby("site"):
        assert rows.label.nunique() == 2
        values.append(roc_auc_score(rows.label, rows.score))
    return float(np.mean(values))


def fit_representation(cohort, variant, representation, table, prepared, site, partitions):
    train, test, inner = partitions
    started = perf_counter()
    cv = np.empty((len(inner), len(METHODS), len(abide.GRID)))
    for i, (fit, valid) in enumerate(inner):
        fold = fold_design(representation, prepared, table, fit, valid)
        for j, method in enumerate(METHODS):
            for k, C in enumerate(abide.GRID):
                cv[i, j, k] = mean_site_auc(table.iloc[valid], score(fold, method, C))
    fold = fold_design(representation, prepared, table, train, test)
    rows = table.iloc[test]
    result = []
    for method, validation in zip(METHODS, cv.mean(axis=0)):
        best = int(np.argmax(validation))
        C = abide.GRID[best]
        raw = score(fold, method, C)
        assert np.isfinite(raw).all()
        result.append(rows[["subject_id", "site", "label"]].assign(
            cohort=cohort, variant=variant, representation=representation, method=method,
            score=raw, probability=special.expit(raw), C=C, validation_auc=validation[best],
        ))
    return site, representation, perf_counter() - started, pd.concat(result, ignore_index=True)


def config():
    paths = [SPEC, Path("representation_factorial.py"), Path("representation_factorial_report.py"),
             Path("tests/test_representation_factorial.py"), Path("srpbs_features.py"), Path("srpbs_signal.py"),
             Path("abide_class_pure_sites.py"), Path("within_site_pair_model.py"),
             SRPBS_SUBJECTS, SRPBS_DERIVED / "kept_roi.npy", ABIDE_SUBJECTS]
    panels = []
    for cohort, variant in PANELS:
        table = cohort_table(cohort)
        counts = pd.crosstab(table.site, table.label)
        assert counts.min().min() >= 5
        panels.append(dict(cohort=cohort, variant=variant, n=len(table), sites=len(counts),
                           site_class_counts=counts.rename(columns={0: "control", 1: "case"}).to_dict("index")))
    assert sum(row["sites"] for row in panels) == 37
    return dict(
        task="T22", seed=SEED, bootstrap_resamples=1000, C=abide.GRID,
        representations=list(REPRESENTATIONS), methods=list(METHODS), panels=panels, job_workers=WORKERS, blas_threads=1,
        abide_zero_roi_subjects=int(cohort_table("ABIDE-I").n_zero_roi.gt(0).sum()),
        inner_site_auc="equally weighted sites within folds, then equally weighted folds",
        r4="inner validation uses same-site training reference; held-out site uses its own unlabelled reference",
        scores="raw logits for all AUCs and centering; M0 probability 0.5 is logit 0",
        sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        versions={"python": platform.python_version()} | {
            name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")
        },
    )


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_split(stream, table, cohort, variant, held, folds):
    train, test, inner = folds
    ids = table.subject_id.to_numpy()
    record = dict(cohort=cohort, variant=variant, held_site=held, seed=SEED, train=ids[train].tolist(),
                  test=ids[test].tolist(), inner=[dict(train=ids[a].tolist(), valid=ids[b].tolist()) for a, b in inner])
    stream.write(json.dumps(record) + "\n")


def fit_panel(pool, table, arrays, cohort, variant, held_sites):
    jobs = [(site, site_folds(table, site)) for site in held_sites]
    results = pool(delayed(fit_representation)(cohort, variant, representation, table, arrays, site, folds)
                   for site, folds in jobs for representation in REPRESENTATIONS)
    for site, representation, seconds, predictions in results:
        yield site, representation, seconds, predictions


def timing():
    start = perf_counter()
    cfg = config()
    OUT.mkdir()
    write_json(OUT / "config.json", cfg)
    print(f"START T22 timing workers={WORKERS}", flush=True)
    cohort, variant = "ABIDE-I", "pcp"
    prep = perf_counter()
    table, arrays, zero = prepare_cohort(cohort, variant)
    preparation = perf_counter() - prep
    assert zero == cfg["abide_zero_roi_subjects"]
    site = table.site.value_counts(sort=False).idxmin()
    durations = {}
    with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(
        n_jobs=WORKERS, return_as="generator_unordered"
    ) as pool:
        for held, representation, seconds, _ in fit_panel(pool, table, arrays, cohort, variant, [site]):
            durations[representation] = seconds
            print(f"TRAIN_DONE {cohort} {variant} {held} {representation} methods=3 seconds={seconds:.2f}", flush=True)
    # All other panels have no more training subjects or ROI than this timing panel.
    estimate = 1.30 * (37 * sum(durations.values()) / WORKERS + len(PANELS) * preparation)
    record = dict(cohort=cohort, variant=variant, site=site, seconds=perf_counter() - start,
                  preparation_seconds=preparation, seconds_by_representation=durations,
                  estimated_seconds=estimate, workers=WORKERS, site_folds=37, safety_multiplier=1.30)
    write_json(OUT / "timing.json", record)
    print(f"COMPLETE T22 timing site={site} estimate_seconds={estimate:.1f}", flush=True)


def run():
    start = perf_counter()
    cfg = config()
    assert cfg == json.loads((OUT / "config.json").read_text())
    point = json.loads((OUT / "timing.json").read_text())["estimated_seconds"]
    assert point <= 4 * 3600
    print(f"START T22 full outer_cells=444 workers={WORKERS}", flush=True)
    completed = 0
    with (OUT / "splits.jsonl").open("x") as splits, (OUT / "predictions.csv").open("x") as handle:
        with parallel_config(backend="loky", inner_max_num_threads=1), Parallel(
            n_jobs=WORKERS, return_as="generator_unordered"
        ) as pool:
            for cohort, variant in PANELS:
                table, arrays, zero = prepare_cohort(cohort, variant)
                if cohort == "ABIDE-I":
                    assert zero == cfg["abide_zero_roi_subjects"]
                held_sites = sorted(table.site.unique())
                for site in held_sites:
                    write_split(splits, table, cohort, variant, site, site_folds(table, site))
                splits.flush()
                for site, representation, seconds, predictions in fit_panel(
                    pool, table, arrays, cohort, variant, held_sites
                ):
                    predictions.to_csv(handle, index=False, header=completed == 0)
                    handle.flush()
                    for method in METHODS:
                        print(f"TRAIN_DONE {cohort} {variant} {site} {representation} {method}", flush=True)
                    completed += len(METHODS)
    assert completed == 444
    seconds = perf_counter() - start
    write_json(OUT / "run_timing.json", dict(seconds=seconds, completed=completed))
    print(f"COMPLETE T22 full cells={completed} seconds={seconds:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "full"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (timing if args.phase == "timing" else run)()


if __name__ == "__main__":
    main()
