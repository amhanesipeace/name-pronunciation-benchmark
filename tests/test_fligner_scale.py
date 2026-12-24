"""Tests for the Fligner–Killeen scale test (matched against SciPy)."""
import pytest
from scipy.stats import fligner

from ttsbench.stats import fligner_killeen_test

from fligner_scale import analyse, render_markdown


def test_matches_scipy():
    a = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
    b = [0.1, 0.11, 0.1, 0.09, 0.1, 0.12]
    got = fligner_killeen_test(a, b)
    stat, p = fligner(a, b)
    assert got["statistic"] == pytest.approx(float(stat), rel=1e-9)
    assert got["p"] == pytest.approx(float(p), rel=1e-9)


def test_unequal_spread_is_significant():
    wide = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1]
    tight = [0.49, 0.5, 0.51, 0.5, 0.49, 0.5, 0.51, 0.5]
    got = fligner_killeen_test(wide, tight)
    assert got["p"] < 0.05


def test_equal_spread_is_not_significant():
    a = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    b = [5.0, 5.2, 5.4, 5.6, 5.8, 6.0]     # same spread, shifted location
    got = fligner_killeen_test(a, b)
    assert got["p"] > 0.05


def test_degenerate_small_group_returns_safely():
    got = fligner_killeen_test([0.5], [0.1, 0.2, 0.3])
    assert got["p"] == 1.0 and got["statistic"] == 0.0


def test_analyse_reports_sd_ratio_and_prose():
    rows = (
        [{"language": "english", "cer": round(0.002 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.03 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.02 * i, 3)} for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["sd_ratio"] > 1.0
    md = render_markdown(res)
    assert "Fligner" in md and "not a causal claim" in md
