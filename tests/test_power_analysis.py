import ast

import numpy as np
from sklearn.metrics import roc_auc_score

import power_analysis as p
import representation_factorial as t22


def test_residual_strata_and_simulated_counts():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(36, 8))
    labels = np.tile(np.r_[np.zeros(5), np.ones(7)], 3).astype(int)
    sites = np.repeat(["a", "b", "c"], 12)
    strata = p.site_groups(labels, sites)
    x[:12] += 10
    residual, means = p.residual_base(x, labels, strata)
    for group in strata:
        for idx in group:
            np.testing.assert_allclose(residual[idx].mean(axis=0), 0, atol=1e-12)
    sampled, groups = p.draw_groups(residual, means, labels, strata, .1, rng)
    for (cases, controls), (ca, ct), (ca_idx, ct_idx) in zip(groups, strata, sampled):
        assert cases.shape == x[ca].shape and controls.shape == x[ct].shape
        assert np.all(labels[ca_idx] == 1) and np.all(labels[ct_idx] == 0)


def test_e2_q_and_expected_on_actual_abide():
    table, features = p.cohort_features("ABIDE-I", "pcp")
    labels, sites = table.label.to_numpy(), table.site.to_numpy()
    groups = p.site_groups(labels, sites)
    actual = p.heterogeneity_stats([(features[ca], features[ct]) for ca, ct in groups])
    tree = ast.parse(p.E2.read_text(), filename=str(p.E2))
    q_stats = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "q_stats")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[q_stats], type_ignores=[]), str(p.E2), "exec"), namespace)
    from_e2 = namespace["q_stats"](features, labels, sites, sorted(set(sites)))
    np.testing.assert_allclose(actual[:2], from_e2[:2], rtol=1e-12)
    np.testing.assert_allclose(actual[2], from_e2[3], rtol=1e-12)


def test_e2_homogeneous_bootstrap_matches_direct_class_resampling():
    rng = np.random.default_rng(18)
    groups = [(rng.normal(size=(m, 8)) + i, rng.normal(size=(n, 8)))
              for i, (m, n) in enumerate([(7, 5), (3, 5), (3, 13)])]
    q, _, w = p.heterogeneity_stats(groups)
    ds = np.array([a.mean(axis=0) - b.mean(axis=0) for a, b in groups])
    common = w @ ds / w.sum()
    centered = np.concatenate([g - g.mean(axis=0) for pair in groups for g in pair])
    lengths = np.array([(len(a), len(b)) for a, b in groups])
    coef, site_slices = p.bootstrap_coefficients(lengths)
    actual = p.null_quadratics(centered @ centered.T, coef, site_slices, w)
    rng = np.random.default_rng(0)
    shifted = [(a + common - d, b) for (a, b), d in zip(groups, ds)]
    expected = []
    for _ in range(p.A_BOOT):
        delta = np.array([a[rng.integers(0, len(a), len(a))].mean(axis=0)
                          - b[rng.integers(0, len(b), len(b))].mean(axis=0) for a, b in shifted])
        expected.append(np.sum(w[:, None] * (delta - w @ delta / w.sum()) ** 2))
    np.testing.assert_allclose(actual, expected, atol=1e-11)


def test_paired_delong_matches_bootstrap():
    rng = np.random.default_rng(4)
    cases = rng.normal(size=(70, 2)) @ np.array([[1., .8], [0., .6]]) + [.6, .35]
    controls = rng.normal(size=(65, 2)) @ np.array([[1., .8], [0., .6]])
    d, v = p.paired_delong(cases, controls)
    scores = np.r_[cases, controls]
    sign = np.r_[np.ones(len(cases)), np.zeros(len(controls))]
    expected = roc_auc_score(sign, scores[:, 0]) - roc_auc_score(sign, scores[:, 1])
    np.testing.assert_allclose(d, expected)
    rng = np.random.default_rng(0)
    a = rng.integers(len(cases), size=(2000, len(cases)))
    b = rng.integers(len(controls), size=(2000, len(controls)))
    wins = cases[:, None, :] > controls[None, :, :]
    diffs = (wins[:, :, 0].astype(float) - wins[:, :, 1])[a[:, :, None], b[:, None, :]].mean(axis=(1, 2))
    assert abs(diffs.var(ddof=1) / v - 1) < .10


def test_prediction_alignment_uses_t22_subjects_labels_and_sites():
    t22_pred, t23_pred = p.read_predictions()
    for cohort, variant in p.PANELS:
        rows = t22.cohort_table(cohort)
        score = p.aligned_scores(cohort, variant, rows, t22_pred, t23_pred)
        assert set(score) == {method for pair in p.PAIRS for method in pair}
        ref = t22_pred.query("cohort == @cohort and variant == @variant and representation == 'R3' and method == 'M0'")
        expected = rows[["subject_id"]].merge(ref[["subject_id", "score"]], on="subject_id", validate="1:1")
        np.testing.assert_array_equal(score["R3+M0"], expected.score)
