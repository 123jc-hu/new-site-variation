"""P3 与默认阈值的严格分层参照点重算。"""
from itertools import combinations
from pathlib import Path
import zlib

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import representation_factorial as F

C, SPLITS, BOOTSTRAPS, SEED = .001, 50, 1000, 0
ORIGINAL = Path("outputs/thresholds")


def ba(y, z, thr):
    return ((z[y == 1] >= thr).mean() + (z[y == 0] < thr).mean()) / 2


def best_thr(y, z):
    cand = np.unique(z)
    v = np.array([ba(y, z, c) for c in cand])
    return np.median(cand[v == v.max()])


def fit_layer(prep, y, s, held):
    test = np.isin(s, held)
    train, target = np.flatnonzero(~test), np.flatnonzero(test)
    x = F.tangent(prep["corr"][np.r_[train, target]], prep["log_corr"][train].mean(0))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(x[:len(train)], y[train])
    return model, x[len(train):], train, target


def effective_direction(model):
    w = model[-1].coef_.ravel() / model[0].scale_
    return w / np.linalg.norm(w)


def fit_fold(prep, y, s, held):
    with threadpool_limits(1):
        model, x, _, target = fit_layer(prep, y, s, held)
        scores = model.decision_function(x)
        z = {name: scores[s[target] == name] for name in held}
        direction = None
        if len(held) == 1:
            labels = y[target]
            w = effective_direction(model)
            a, b = x[labels == 1], x[labels == 0]
            p, n = a @ w, b @ w
            delta = a.mean(0) - b.mean(0)
            direction = dict(n1=len(a), n0=len(b), d=p.mean() - n.mean(),
                             variance=p.var(ddof=1) / len(a) + n.var(ddof=1) / len(b),
                             energy_fraction=(w @ delta) ** 2 / (delta @ delta))
        return held, z, direction


def threshold_row(cohort, site, y, s, scores):
    yt = y[s == site]
    z = scores[(site,)][site]
    train = s != site
    oos = np.empty(len(y))
    for other in sorted(set(s[train])):
        oos[s == other] = scores[tuple(sorted((site, other)))][other]
    thr = best_thr(y[train], oos[train])
    rng = np.random.default_rng(zlib.crc32(f"split{cohort}{site}".encode()))
    cv = []
    for _ in range(SPLITS):
        h = np.zeros(len(z), bool)
        for c in (0, 1):
            j = np.flatnonzero(yt == c)
            h[rng.choice(j, len(j) // 2, replace=False)] = True
        cv.append((ba(yt[~h], z[~h], best_thr(yt[h], z[h])) +
                   ba(yt[h], z[h], best_thr(yt[~h], z[~h]))) / 2)
    pos, neg = z[yt == 1], z[yt == 0]
    row = dict(cohort=cohort, site=site, n1=len(pos), n0=len(neg), auc=roc_auc_score(yt, z),
               oos_threshold=thr, ba_localcv=np.mean(cv),
               ba_insample=max(ba(yt, z, c) for c in np.unique(z)),
               scale=z.std() / np.median([oos[s == a].std() for a in np.unique(s[train])]))
    rng = np.random.default_rng(SEED)
    pdraw = rng.integers(len(pos), size=(BOOTSTRAPS, len(pos)))
    ndraw = rng.integers(len(neg), size=(BOOTSTRAPS, len(neg)))
    for name, limit in (("default", 0.), ("oos", thr)):
        row[f"ba_{name}"] = ba(yt, z, limit)
        for metric, hits, draw in (("sens", pos >= limit, pdraw), ("spec", neg < limit, ndraw)):
            prefix = f"{metric}_{name}"
            row[prefix] = hits.mean()
            row[f"{prefix}_p025"], row[f"{prefix}_p975"] = np.percentile(hits[draw].mean(axis=1), [2.5, 97.5])
    row["loss"] = row["ba_localcv"] - row["ba_oos"]
    return row


def run_cohort(cohort, table, prep, pool):
    y, s = table.label.to_numpy(), table.site.to_numpy()
    sites = sorted(set(s))
    folds = [(name,) for name in sites] + list(combinations(sites, 2))
    results = pool(delayed(fit_fold)(prep, y, s, held) for held in folds)
    scores = {held: z for held, z, _ in results}
    direction = [dict(cohort=cohort, site=held[0], **result)
                 for held, _, result in results if result is not None]
    threshold = [threshold_row(cohort, site, y, s, scores) for site in sites]
    return direction, threshold, len(folds)


def compare_thresholds(table):
    cols = ["ba_default", "sens_default", "spec_default", "ba_oos", "sens_oos", "spec_oos",
            "ba_localcv", "ba_insample", "loss", "scale"]
    old = pd.read_csv(ORIGINAL / "summary_default_vs_oos.csv")
    p3 = pd.read_csv(ORIGINAL / "summary_threshold_check.csv")
    old = old.merge(p3[["cohort", "site", "ba_global", "ba_localcv", "ba_insample", "scale"]],
                    on=["cohort", "site"], validate="one_to_one")
    np.testing.assert_allclose(old.ba_global, old.ba_oos, atol=1e-12, rtol=0)
    old["loss"] = old.ba_localcv - old.ba_oos
    joined = table.merge(old, on=["cohort", "site"], suffixes=("", "_old"), validate="one_to_one")
    assert len(joined) == len(table) == len(old) == 27
    invariant = ["auc", "ba_default", "sens_default", "spec_default", "ba_localcv", "ba_insample"]
    np.testing.assert_allclose(joined[invariant], joined[[f"{c}_old" for c in invariant]], atol=1e-12, rtol=0)
    summary = []
    for cohort, rows in joined.groupby("cohort", sort=False):
        for metric in cols:
            new, previous = rows[metric].mean(), rows[f"{metric}_old"].mean()
            summary.append(dict(cohort=cohort, metric=metric, previous=previous, current=new, difference=new - previous))
    return pd.DataFrame(summary), joined
