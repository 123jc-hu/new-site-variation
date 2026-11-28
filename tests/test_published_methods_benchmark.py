import numpy as np
import pandas as pd

import published_methods_benchmark as benchmark
from published_methods_report import bootstrap_plan


def test_t22_ids_labels_and_site_assignments_exact():
    for cohort, expected in (("ABIDE-I", 1035), ("MDD", 649), ("SZ", 508)):
        rows = benchmark.benchmark_rows(cohort)
        assert len(rows) == expected
        assert rows.subject_id.is_unique
        refs = benchmark.t22_reference(cohort, "R3").set_index("subject_id")
        np.testing.assert_array_equal(rows.site, refs.loc[rows.subject_id, "site"])
        np.testing.assert_array_equal(rows.label, refs.loc[rows.subject_id, "label"])


def test_input_arrays_follow_file_id_order_and_leave_zero_roi_edges_at_zero(tmp_path, monkeypatch):
    t = np.arange(30.)
    for file_id, data in (("two", np.column_stack([t, -t, t * 0])),
                          ("one", np.column_stack([t, t, t * 0]))):
        np.savetxt(tmp_path / f"{file_id}_rois_cc200.1D", data, header="a b c")
    monkeypatch.setattr(benchmark, "ABIDE_TIMESERIES", tmp_path)
    rows = pd.DataFrame({"subject_id": ["two", "one"], "label": [1, 0]})
    series = benchmark.read_series("ABIDE-I", rows)
    np.testing.assert_array_equal(series[0][:, 1], -t)
    np.testing.assert_array_equal(series[1][:, 1], t)
    matrices = [benchmark.pearson(series[k]) for k in range(2)]
    np.testing.assert_allclose([m[0, 1] for m in matrices], [-1, 1])
    np.testing.assert_array_equal([m[2] for m in matrices], np.zeros((2, 3)))


def test_loso_has_fixed_held_site_and_stratified_validation():
    for cohort in ("ABIDE-I", "MDD", "SZ"):
        rows = benchmark.benchmark_rows(cohort)
        for site in rows.site.unique():
            train, valid, test = benchmark.loso_split(rows, site)
            assert set(train).isdisjoint(valid)
            assert set(train).union(valid).isdisjoint(test)
            assert set(np.r_[train, valid, test]) == set(rows.index)
            assert set(rows.loc[test, "site"]) == {site}
            assert len(valid) == int(np.ceil(.2 * (len(train) + len(valid))))
            counts = rows.loc[np.r_[train, valid]].groupby(["site", "label"]).size()
            validation = rows.loc[valid].groupby(["site", "label"]).size()
            assert counts.index.equals(validation.index)
            assert abs(validation - counts * .2).max() < 1.1


def test_bootstrap_keeps_label_counts_inside_each_site():
    sites = np.array(["a", "b", "b", "a", "a", "b", "b"])
    labels = np.array([1, 0, 1, 0, 0, 1, 1])
    for site, (cases, controls, positive_draws, negative_draws) in bootstrap_plan(sites, labels).items():
        np.testing.assert_array_equal(cases, np.flatnonzero((sites == site) & (labels == 1)))
        np.testing.assert_array_equal(controls, np.flatnonzero((sites == site) & (labels == 0)))
        np.testing.assert_array_equal(positive_draws.sum(axis=1), np.full(1000, len(cases)))
        np.testing.assert_array_equal(negative_draws.sum(axis=1), np.full(1000, len(controls)))


def test_stage1_paper_split_uses_actual_70_10_20_roles():
    rows = benchmark.benchmark_rows("ABIDE-I")
    for seed in range(5):
        train, valid, test = benchmark.paper_bnt_split(rows, seed)
        benchmark.validate_split(rows, train, valid, test)
        assert [len(part) for part in (train, valid, test)] == [724, 103, 208]
        assert set(rows.site.iloc[valid]) == set(rows.site.iloc[test]) == set(rows.site)


def test_braingnn_node_features_use_released_shrinkage_and_label_order():
    from nilearn.connectome import ConnectivityMeasure

    rng = np.random.default_rng(4)
    ts = rng.normal(size=(31, 7))
    ts[:, 1] += ts[:, 0]
    rows = pd.DataFrame({"label": [1, 0]})
    graphs = benchmark.braingnn_graphs(rows, [ts, ts[::-1]])
    expected = ConnectivityMeasure(kind="correlation").fit_transform([ts])[0]
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(graphs[0].x.numpy(), np.arctanh(expected), atol=1e-6)
    assert [int(graph.y.item()) for graph in graphs] == [1, 0]


def test_deci_feature_rows_keep_subject_order_and_pad_only_trailing_frames():
    short = np.ones((110, 3)) * 2
    long = np.arange(360).reshape(120, 3)
    features = benchmark.deci_input([short, np.r_[long, short]])
    np.testing.assert_array_equal(features[0, :110], short)
    np.testing.assert_array_equal(features[0, 110:], np.zeros((10, 3)))
    np.testing.assert_array_equal(features[1], long)


def test_brainood_keeps_ood_site_out_of_training_and_tests_every_subject_once():
    rows = benchmark.benchmark_rows("ABIDE-I")
    folds = list(benchmark.brainood_splits(rows, 0))
    ood = rows.groupby("site", sort=True).size().sort_values(kind="stable").index[:10]
    np.testing.assert_array_equal(np.sort(np.concatenate([fold[2] for fold in folds])), rows.index)
    for test_site, (train, valid, test, valid_site) in zip(ood, folds, strict=True):
        benchmark.validate_split(rows, train, valid, test)
        assert set(rows.index[rows.site.eq(test_site)]) <= set(test)
        assert set(rows.index[rows.site.eq(valid_site)]) <= set(valid)


def test_bnt_srpbs_padding_preserves_all_subjects_nodes_and_edges():
    matrices = np.arange(2 * 178 * 178, dtype=np.float32).reshape(2, 178, 178)
    features = benchmark.bnt_features(matrices)
    assert features.shape == (2, 178, 180)
    np.testing.assert_array_equal(features[..., :178], matrices)
    assert not features[..., 178:].any()
    abide = np.zeros((2, 200, 200), dtype=np.float32)
    assert benchmark.bnt_features(abide) is abide
