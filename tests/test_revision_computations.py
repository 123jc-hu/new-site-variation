import numpy as np
import pytest

import revision_computations as t28
import threshold_analysis as threshold


def toy_data():
    rng = np.random.default_rng(0)
    sites = np.repeat(["a", "b", "c", "d"], 8)
    labels = np.tile([0, 1], 16)
    draws = rng.normal(size=(32, 3, 3))
    corr = draws @ draws.transpose(0, 2, 1) + np.eye(3)
    logs = np.stack([threshold.F.spectral(x, np.log) for x in corr])
    return {"corr": corr, "log_corr": logs}, labels, sites


def test_c2_effective_direction_excludes_target_subjects():
    prepared, labels, sites = toy_data()
    model, _, _, _ = threshold.fit_layer(prepared, labels, sites, ("a",))
    altered = {key: value.copy() for key, value in prepared.items()}
    altered["corr"][sites == "a"] *= 20
    altered["log_corr"][sites == "a"] += np.eye(3)
    modified = labels.copy()
    modified[sites == "a"] = 1 - modified[sites == "a"]
    changed, _, _, _ = threshold.fit_layer(altered, modified, sites, ("a",))
    np.testing.assert_allclose(threshold.effective_direction(model), threshold.effective_direction(changed),
                               atol=1e-14, rtol=0)


@pytest.mark.parametrize("held", [("a",), ("a", "b")], ids=["outer", "calibration"])
def test_c5_reference_is_the_mean_of_that_layers_training_subjects(monkeypatch, held):
    prepared, y, sites = toy_data()
    original = threshold.F.tangent
    references = []

    def capture(corr, reference):
        references.append(reference.copy())
        return original(corr, reference)

    monkeypatch.setattr(threshold.F, "tangent", capture)
    _, _, train, target = threshold.fit_layer(prepared, y, sites, held)
    assert not np.isin(sites[train], held).any()
    assert np.isin(sites[target], held).all()
    np.testing.assert_array_equal(references, [prepared["log_corr"][~np.isin(sites, held)].mean(axis=0)])


def test_c6_estimated_class_counts_preserve_target_total():
    for total, proportion, cases in [(5, .5, 3), (20, .2, 4), (100, .001, 1)]:
        n1, n0 = t28.group_counts(total, proportion)
        assert n1 + n0 == total and n1 == cases
