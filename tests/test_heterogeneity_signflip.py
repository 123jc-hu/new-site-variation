import ast

import numpy as np

import heterogeneity_signflip as sf
import power_analysis as t26


def test_e2_q_and_expected_match_bit_for_bit_on_real_r3():
    table, x = t26.cohort_features("ABIDE-I", "pcp")
    y, s = table.label.to_numpy(), table.site.to_numpy()
    groups = sf.site_blocks(x, t26.site_groups(y, s))
    tree = ast.parse(t26.E2.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "q_stats")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[original], type_ignores=[]), str(t26.E2), "exec"), namespace)
    expected = namespace["q_stats"](x, y, s, sorted(set(s)))
    actual = sf.q_stats(groups)
    for found, wanted in zip(actual, expected):
        np.testing.assert_array_equal(found, wanted)


def test_sign_flip_keeps_rows_and_full_positive_draw_has_common_mean():
    rng = np.random.default_rng(12)
    counts = np.array([[5, 8], [7, 6], [6, 9]])
    blocks = [(rng.normal(size=(n1, 4)), rng.normal(size=(n0, 4))) for n1, n0 in counts]
    signs = rng.choice([-1., 1.], size=(6, counts.sum()))
    signs[0] = 1
    coefficients, slices = sf.sign_coefficients(counts, signs)
    assert coefficients.shape == signs.shape
    _, _, _, _, common = sf.q_stats(blocks)
    for (cases, controls), slc in zip(blocks, slices):
        assert slc.stop - slc.start == len(cases) + len(controls)
        vectors = np.concatenate((cases, controls), axis=0)
        n1, n0 = len(cases), len(controls)
        local = signs[:, slc]
        case_scale, control_scale = np.sqrt(n1 / (n1 - 1)), np.sqrt(n0 / (n0 - 1))
        direct = (local[:, :n1] @ (case_scale * (cases - cases.mean(0))) / n1
                  - local[:, n1:] @ (control_scale * (controls - controls.mean(0))) / n0)
        obtained = common + coefficients[:, slc] @ vectors
        np.testing.assert_allclose(obtained, common + direct, atol=1e-12)
        np.testing.assert_allclose(obtained[0], common, atol=1e-12)


def test_gaussian_base_preserves_counts_and_expected_covariance_traces():
    rng = np.random.default_rng(6)
    y = np.tile(np.r_[np.ones(18, dtype=int), np.zeros(19, dtype=int)], 3)
    s = np.repeat(np.arange(3), 37)
    x = rng.normal(size=(len(y), 12))
    groups = t26.site_groups(y, s)
    residual, means = t26.residual_base(x, y, groups)
    square = sf.trace_by_group(sf.site_blocks(residual, groups))
    generated = []
    for repeat in range(200):
        result = sf.gaussian_groups(residual, means, groups, np.random.default_rng(repeat))
        assert all(len(a) == len(ia) and len(b) == len(ib) for (a, b), (ia, ib) in zip(result, groups))
        generated.append(sf.trace_by_group(result))
    np.testing.assert_allclose(np.mean(generated, axis=0), square, rtol=.05)
