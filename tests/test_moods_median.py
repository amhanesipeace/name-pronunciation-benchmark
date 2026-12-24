"""Tests for Mood's median test (matched against SciPy)."""
import pytest
from scipy.stats import median_test

from ttsbench.stats import moods_median_test

from moods_median import analyse, render_markdown


def test_matches_scipy():
    a = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    b = [0.0, 0.05, 0.1, 0.15, 0.2]
    got = moods_median_test(a, b)
    stat, p, grand, _ = median_test(a, b)
    assert got["statistic"] == pytest.approx(float(stat), rel=1e-9)
    assert got["p"] == pytest.approx(float(p), rel=1e-9)
    assert got["grand_median"] == pytest.approx(float(grand), abs=1e-12)


def test_counts_sum_to_group_sizes():
    a = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    b = [0.0, 0.05, 0.1, 0.15, 0.2]
    got = moods_median_test(a, b)
    assert got["a_above"] + got["a_at_or_below"] == len(a)
    assert got["b_above"] + got["b_at_or_below"] == len(b)


def test_separated_groups_are_significant():
    a = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7]
    b = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
    got = moods_median_test(a, b)
    assert got["p"] < 0.05
    assert got["b_above"] == 0          # no reference value above the grand median


def test_empty_group_returns_safely():
    got = moods_median_test([], [0.1, 0.2, 0.3])
    assert got["p"] == 1.0 and got["statistic"] == 0.0


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": round(0.005 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.2 + 0.02 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.25 + 0.02 * i, 3)} for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["b_above"] == 0 and res["a_above"] > 0
    md = render_markdown(res)
    assert "grand median" in md.lower() and "not a causal claim" in md
