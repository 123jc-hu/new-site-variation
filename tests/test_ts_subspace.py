import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import ts_subspace as ts


def test_travelers_primary_units():
    raw = pd.read_csv(ts.TS_RUNS, keep_default_na=False)
    primary, all_kept = ts.traveler_rows()
    expected = raw.exclude_reason.eq("") & (~raw.site.eq("ATT") | raw.day.eq(1))
    assert set(primary.run_id) == set(raw.loc[expected, "run_id"])
    assert len(all_kept) == 385 and len(primary) == 280
    keys, values, counts = ts.units(primary, np.ones((280, 1)), "site")
    assert len(keys) == 101 and counts.sum() == 280
    assert np.all(values == 1)
    missing = {(site, subject) for site in raw.site.unique() for subject in raw.subject_id.unique()} - set(
        keys[["site", "subject_id"]].itertuples(index=False, name=None)
    )
    assert missing == {(s, f"sub-{i:02}") for s, ids in {
        "YC1": (1, 4, 5), "YC2": (1, 2, 9), "UTO": (3,)
    }.items() for i in ids}


def test_additive_fit_recovers_effects_with_actual_missing_cells():
    primary, _ = ts.traveler_rows()
    keys = primary[["subject_id", "site"]].drop_duplicates()
    subjects, i = np.unique(keys.subject_id, return_inverse=True)
    sites, k = np.unique(keys.site, return_inverse=True)
    rng = np.random.default_rng(91)
    subject_effect = rng.normal(size=(len(subjects), 5))
    site_effect = rng.normal(size=(len(sites), 5))
    site_effect -= site_effect.mean(axis=0)
    fit = ts.additive(keys, subject_effect[i] + site_effect[k], "site")
    np.testing.assert_allclose(fit.subject_effect, subject_effect, atol=1e-12)
    np.testing.assert_allclose(fit.site_effect, site_effect, atol=1e-12)
    np.testing.assert_allclose(fit.residual, 0, atol=1e-12)


def test_projected_scores_invariant_to_arbitrary_scanner_shift():
    rng = np.random.default_rng(3)
    basis = ts.basis(rng.normal(size=(3, 17)))
    x = rng.normal(size=(80, 17))
    training = ts.project(x[:60], basis)
    scale = StandardScaler().fit(training)
    model = LogisticRegression().fit(scale.transform(training), np.arange(60) % 2)
    aligned = x[60:] + rng.normal(0, 500, size=(20, 3)) @ basis.T
    scores = [model.decision_function(scale.transform(ts.project(z, basis))) for z in (x[60:], aligned)]
    np.testing.assert_allclose(*scores, atol=1e-11)
    effective = ts.project(model.coef_ / scale.scale_, basis)
    np.testing.assert_allclose(effective @ basis, 0, atol=1e-12)


def test_each_layer_excludes_nontraining_rows_and_scanners():
    primary, _ = ts.traveler_rows()
    table, outer, test, layers = ts.c_partitions("MDD", "HUH")
    assert set(table.iloc[test].site) == {"HUH"}
    assert len(layers["inner"]) == 4 and len(layers["calibration"]) == 5
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in layers["calibration"]])), outer)
    logs = np.arange(len(table), dtype=float)[:, None, None]
    for train, target in [(outer, test), *layers["inner"], *layers["calibration"]]:
        assert not set(table.iloc[train].site) & set(table.iloc[target].site)
        np.testing.assert_array_equal(ts.reference(logs, train), logs[train].mean(axis=0))
        altered = logs.copy()
        altered[np.setdiff1d(np.arange(len(table)), train)] += 10000
        np.testing.assert_array_equal(ts.reference(altered, train), ts.reference(logs, train))
        included = ts.allowed_scanners(primary, table, train)
        withheld = set(table.site) - set(table.iloc[train].site)
        assert set(primary.loc[~included, "site"]) == {ts.SCANNER[s] for s in withheld if s in ts.SCANNER}


def test_label_subspaces_ignore_validation_rows_and_controls_only_ignore_cases():
    rng = np.random.default_rng(4)
    sites = np.repeat(["a", "b", "c"], 8)
    labels = np.tile([0, 1], 12)
    data = rng.normal(size=(24, 12))
    train = np.arange(16)
    for control_only in (False, True):
        use = train[labels[train] == 0] if control_only else train
        v = ts.label_basis(data[train], sites[train], labels[train], control_only)
        dif = data[use[sites[use] == "a"]].mean(axis=0) - data[use[sites[use] == "b"]].mean(axis=0)
        assert v.shape == (12, 1)
        np.testing.assert_allclose(ts.project(dif[None], v), 0, atol=1e-12)


def test_a1_half_splits_both_cover_every_scanner():
    rows, _ = ts.traveler_rows()
    keys = rows[["site", "subject_id"]].drop_duplicates(ignore_index=True)
    halves = list(ts.half_splits(keys))
    assert len(halves) == 200
    for half in halves:
        for members, n in ((half, 4), (~half, 5)):
            assert keys.loc[members, "subject_id"].nunique() == n
            assert keys.loc[members].groupby("site").size().reindex(keys.site.unique()).min() >= 2


def test_b2_null_has_homogeneous_means_and_preserves_class_counts():
    rng = np.random.default_rng(5)
    cases = rng.normal(size=(13, 5)) + 2
    controls = rng.normal(size=(8, 5))
    target = rng.normal(size=5)
    shifted = ts.null_cases(cases, controls, target)
    np.testing.assert_allclose(shifted.mean(axis=0) - controls.mean(axis=0), target)
    for values in (shifted, controls):
        weights = ts.resample_counts(rng, len(values))
        assert weights.shape == (1000, len(values))
        assert np.issubdtype(weights.dtype, np.integer)
        assert (weights.sum(axis=1) == len(values)).all()


def test_cohort_identity_with_t22():
    for cohort, n, k in (("MDD", 649, 6), ("SZ", 508, 4)):
        table = ts.verified_cohort(cohort)
        assert len(table) == n and table.site.nunique() == k
