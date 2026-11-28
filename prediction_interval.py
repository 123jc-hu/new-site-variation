"""week1_plan.md E3: pre-deployment prediction interval for a new site's within-site AUC (random-effects meta-analysis of nested LOSO AUCs)."""
import sys; sys.path.insert(0, ".")
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import representation_factorial as F

C = 0.001
OUT = Path("outputs/E3")


def fit_eval(prep, y, s, held):
    """Train on all sites except `held`; return within-site AUC of each held site."""
    with threadpool_limits(1):
        tr = np.flatnonzero(~np.isin(s, held)); te = np.flatnonzero(np.isin(s, held))
        X = F.tangent(prep["corr"][np.r_[tr, te]], prep["log_corr"][tr].mean(0))
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[:len(tr)], y[tr])
        z = m.decision_function(X[len(tr):]); st, yt = s[te], y[te]
        return {(tuple(sorted(held)), a): roc_auc_score(yt[st == a], z[st == a]) for a in held}


def hm_var(a, n1, n0):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)


def dersimonian_laird(a, v):
    w = 1 / v; mu = w @ a / w.sum(); Qh = w @ (a - mu) ** 2
    tau2 = max(0.0, (Qh - (len(a) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v + tau2); mu = ws @ a / ws.sum()
    return mu, tau2, 1 / ws.sum()


rows, pair_rows = [], []
for cohort, variant in [("MDD", "nogsr"), ("SZ", "nogsr"), ("ABIDE-I", "pcp")]:
    t, prep, _ = F.prepare_cohort(cohort, variant)
    y, s = t.label.to_numpy(), t.site.to_numpy()
    sites = [a for a in sorted(set(s)) if len(set(y[s == a])) == 2]
    assert len(sites) == len(set(s))
    jobs = [[a] for a in sites] + [list(p) for p in combinations(sites, 2)]
    res = {}
    for r in Parallel(n_jobs=12)(delayed(fit_eval)(prep, y, s, h) for h in jobs):
        res.update(r)
    n = {a: ((y[s == a] == 1).sum(), (y[s == a] == 0).sum()) for a in sites}
    for o in sites:
        others = [t_ for t_ in sites if t_ != o]
        a = np.array([res[(tuple(sorted([o, t_])), t_)] for t_ in others])
        pair_rows.extend(dict(cohort=cohort, target_site=o, other_site=t_, auc=x,
                              n1=n[t_][0], n0=n[t_][1]) for t_, x in zip(others, a))
        v = np.array([hm_var(x, *n[t_]) for x, t_ in zip(a, others)])
        mu, tau2, se_mu2 = dersimonian_laird(a, v)
        se_o2 = hm_var(mu, *n[o]); actual = res[((o,), o)]
        row = dict(cohort=cohort, site=o, n1=n[o][0], n0=n[o][1], actual=actual, mu=mu, tau2=tau2)
        for lvl in (0.8, 0.95):
            zq = norm.ppf(0.5 + lvl / 2)
            for name, var in (("PI", tau2 + se_mu2 + se_o2), ("naive", se_mu2 + se_o2)):
                hw = zq * np.sqrt(var)
                row[f"{name}{int(lvl * 100)}_cover"] = abs(actual - mu) <= hw; row[f"{name}{int(lvl * 100)}_width"] = 2 * hw
        rows.append(row)
    print(cohort, "done", flush=True)

r = pd.DataFrame(rows)
reference = pd.read_csv(OUT / "summary_prediction_interval.csv", float_precision="round_trip")
pd.testing.assert_frame_equal(r[["cohort", "site", "n1", "n0"]], reference[["cohort", "site", "n1", "n0"]])
columns = ["actual", "mu", "tau2"]
np.testing.assert_allclose(r[columns], reference[columns], atol=1e-10, rtol=0)
r.to_csv(OUT / "e3_prediction_interval.csv", index=False)
pd.DataFrame(pair_rows).to_csv(OUT / "pairs.csv", index=False)
pd.set_option("display.width", 250)
print(r.round(3).to_string(index=False))
cols = [c for c in r.columns if c.endswith(("_cover", "_width"))]
print(r.groupby("cohort")[cols + ["tau2"]].mean().round(3).T.to_string())
c80, c95 = r.PI80_cover.sum(), r.PI95_cover.sum()
print(f"PI80 covers {c80}/{len(r)}, PI95 covers {c95}/{len(r)}; naive80 {r.naive80_cover.sum()}, naive95 {r.naive95_cover.sum()}")
print("E3:", "support" if 19 <= c80 <= 25 and c95 >= 24 else "not supported" if c80 < 17 or c80 > 26 else "uncertain")
