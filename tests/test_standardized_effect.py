"""Tests for the Hedges' g standardized-effect cross-walk."""
import pytest

from ttsbench.stats import hedges_g, hedges_g_ci

from standardized_effect import analyse, render_markdown


def test_g_is_bias_corrected_below_d():
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [0.0, 1.0, 2.0, 3.0, 4.0]               # shifted down by 1
    ci = hedges_g_ci(a, b)
    # correction factor J < 1, so |g| < |d|
    assert abs(ci["g"]) < abs(ci["d"])
    assert ci["lo"] < ci["g"] < ci["hi"]


def test_zero_effect_for_identical_groups():
    v = [1.0, 2.0, 3.0, 4.0]
    assert hedges_g(v, list(v)) == pytest.approx(0.0)


def test_degenerate_inputs():
    assert hedges_g([1.0], [2.0, 3.0]) == 0.0           # n < 2
    assert hedges_g([5.0, 5.0], [5.0, 5.0]) == 0.0      # pooled sd 0


def test_sign_follows_direction():
    assert hedges_g([5.0, 6.0, 7.0], [1.0, 2.0, 3.0]) > 0
    assert hedges_g([1.0, 2.0, 3.0], [5.0, 6.0, 7.0]) < 0


def test_analyse_large_effect_and_prose():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0 if i % 10 else 0.02}
         for i in range(20)]
        + [{"name": f"A{i}", "language": "yoruba", "cer": 0.2 + 0.01 * i}
           for i in range(40)]
    )
    res = analyse(rows)
    assert res["n_african"] == 40 and res["n_english"] == 20
    assert res["g_ci"]["g"] > 0.8                       # large
    md = render_markdown(res)
    assert "cross-walk" in md and "rank-based estimates remain primary" in md
