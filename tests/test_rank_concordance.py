"""Tests for the cross-engine rank-concordance (Kendall's W) analysis."""
import pytest

from ttsbench.stats import kendalls_w, kendalls_w_test

from rank_concordance import analyse, render_markdown


def test_w_is_one_for_identical_rankings():
    v = [0.1, 0.5, 0.2, 0.9, 0.3]
    assert kendalls_w([v, list(v), list(v)]) == pytest.approx(1.0)


def test_w_is_one_under_monotone_rescaling():
    # Same ordering, different scales -> perfect concordance (it is rank-based).
    a = [0.1, 0.2, 0.3, 0.4, 0.5]
    b = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert kendalls_w([a, b]) == pytest.approx(1.0)


def test_w_is_near_zero_for_reversed_pair():
    a = [1, 2, 3, 4, 5]
    b = [5, 4, 3, 2, 1]
    assert kendalls_w([a, b]) == pytest.approx(0.0, abs=1e-9)


def test_perm_test_flags_strong_agreement_as_significant():
    v = [0.1, 0.5, 0.2, 0.9, 0.3, 0.7, 0.4, 0.8]
    res = kendalls_w_test([v, list(v), list(v)], n_perm=500, seed=0)
    assert res["W"] == pytest.approx(1.0)
    assert res["p"] < 0.05 and res["k"] == 3 and res["n"] == 8


def test_perm_test_degenerate_inputs():
    assert kendalls_w_test([[0.1, 0.2]], n_perm=100)["p"] == 1.0       # k < 2
    assert kendalls_w_test([[0.1], [0.2]], n_perm=100)["p"] == 1.0     # n < 2


def test_analyse_separates_overall_and_african_rankings():
    runs = {
        "e1": [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(3)]
              + [{"name": f"A{i}", "language": "yoruba", "cer": 0.1 * i}
                 for i in range(1, 5)],
        "e2": [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(3)]
              + [{"name": f"A{i}", "language": "yoruba", "cer": 0.1 * i}
                 for i in range(1, 5)],
    }
    res = analyse(runs, n_perm=200)
    assert res["n_african"] == 4 and res["n_all"] == 7
    assert res["overall"]["W"] > 0 and res["african"]["W"] == pytest.approx(1.0)
    md = render_markdown(res)
    assert "Kendall's W" in md and "group-level disparity is reproducible" in md
