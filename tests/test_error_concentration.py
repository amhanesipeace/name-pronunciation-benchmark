"""Tests for the error-concentration (Lorenz/Gini) analysis."""
import pytest

from ttsbench.stats import gini, lorenz_curve

from error_concentration import analyse, render_markdown


def test_gini_is_zero_for_equal_values():
    assert gini([0.4, 0.4, 0.4, 0.4]) == pytest.approx(0.0)


def test_gini_is_high_when_one_value_dominates():
    # All the mass on a single observation -> approaches (n-1)/n.
    g = gini([0.0, 0.0, 0.0, 1.0])
    assert g == pytest.approx(0.75, abs=1e-9)


def test_gini_handles_degenerate_inputs():
    assert gini([]) == 0.0
    assert gini([0.5]) == 0.0              # n < 2
    assert gini([0.0, 0.0, 0.0]) == 0.0    # total zero


def test_lorenz_curve_runs_corner_to_corner_and_sags_below_equality():
    pts = lorenz_curve([0.0, 0.0, 0.0, 1.0])
    assert pts[0] == (0.0, 0.0)
    assert pts[-1] == pytest.approx((1.0, 1.0))
    # Strictly below the diagonal at every interior point (concentration).
    assert all(y <= x + 1e-12 for x, y in pts)
    assert any(y < x - 1e-9 for x, y in pts)


def test_lorenz_curve_total_zero_returns_origin_only():
    assert lorenz_curve([0.0, 0.0]) == [(0.0, 0.0)]


def test_analyse_attributes_error_share_to_groups():
    rows = ([{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(3)]
            + [{"name": f"A{i}", "language": "yoruba", "cer": 0.5} for i in range(3)])
    res = analyse(rows)
    assert res["n"] == 6 and res["n_african"] == 3
    # English contributes no error; African carries all of it.
    assert res["english_share"] == pytest.approx(0.0)
    assert res["african_share"] == pytest.approx(1.0)
    assert res["gini"] > 0.0
    md = render_markdown(res)
    assert "Gini coefficient" in md and "of all the error" in md
