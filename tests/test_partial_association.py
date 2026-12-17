"""Tests for the partial rank-correlation confound-adjustment analysis."""
import pytest

from ttsbench.stats import partial_spearman, partial_spearman_permutation

from partial_association import analyse, render_markdown


def test_no_controls_is_ordinary_spearman():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 1.0, 4.0, 3.0, 5.0]
    from ttsbench.stats import _pearson, _rank
    assert partial_spearman(x, y, []) == pytest.approx(_pearson(_rank(x), _rank(y)))


def test_controlling_for_the_true_cause_removes_the_association():
    # z drives both x and y; given z, x and y are conditionally unrelated.
    z = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    x = [v + 0.01 for v in z]
    y = [2 * v - 0.01 for v in z]
    assert partial_spearman(x, y, [z]) == pytest.approx(0.0, abs=1e-6)


def test_direct_association_survives_an_unrelated_control():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    y = [1.0, 3.0, 2.0, 4.0, 6.0, 5.0, 8.0, 7.0]   # strong but not perfect
    z = [3.0, 1.0, 4.0, 1.5, 5.0, 9.0, 2.0, 6.0]   # unrelated
    assert partial_spearman(x, y, [z]) > 0.8


def test_permutation_flags_a_real_partial_association():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    y = [1.0, 3.0, 2.0, 4.0, 6.0, 5.0, 8.0, 7.0, 10.0, 9.0]
    z = [9.0, 1.0, 3.0, 2.0, 8.0, 4.0, 6.0, 5.0, 7.0, 10.0]
    out = partial_spearman_permutation(x, y, [z], n_perm=2000, seed=0)
    assert out["p"] < 0.05 and out["r"] > 0.8


def test_degenerate_inputs():
    out = partial_spearman_permutation([1.0, 2.0], [1.0, 2.0], [], n_perm=10)
    assert out["p"] == 1.0 and out["n_perm"] == 0
    # a constant control column (singular matrix) returns 0, not a crash.
    assert partial_spearman([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [[5.0, 5.0, 5.0]]) == 0.0


def test_analyse_and_prose_on_synthetic_rows():
    # origin drives CER; length/markers are noise unrelated to CER.
    rows = []
    for i in range(20):
        rows.append({"id": f"e{i}", "language": "english", "cer": 0.0,
                     "origin": 0, "len": 5 + i % 3, "markers": i % 2})
    for i in range(20):
        rows.append({"id": f"a{i}", "language": "yoruba", "cer": 0.3 + 0.01 * i,
                     "origin": 1, "len": 5 + i % 3, "markers": i % 2})
    res = analyse(rows, n_perm=2000)
    assert res["n"] == 40
    # Adjusting for the unrelated confounds barely changes the association.
    assert abs(res["partial_both"] - res["zero_order"]) < 0.1
    assert res["p_both"] < 0.05
    md = render_markdown(res)
    assert "partial" in md.lower() and "not** a causal claim" in md
