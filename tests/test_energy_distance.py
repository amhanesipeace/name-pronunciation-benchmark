"""Tests for the two-sample energy-distance test (statistic matched to SciPy)."""
import pytest
from scipy.stats import energy_distance

from ttsbench.stats import energy_distance_test

from energy_distance import analyse, render_markdown


def test_statistic_matches_scipy():
    a = [0.0, 0.1, 0.3, 0.5, 0.9, 1.0]
    b = [0.0, 0.0, 0.05, 0.1, 0.2]
    got = energy_distance_test(a, b, n_perm=200)
    assert got["statistic"] == pytest.approx(float(energy_distance(a, b)), abs=1e-12)


def test_identical_samples_give_zero_distance_and_large_p():
    a = [0.1, 0.2, 0.3, 0.4, 0.5]
    got = energy_distance_test(a, list(a), n_perm=500)
    assert got["statistic"] == pytest.approx(0.0, abs=1e-12)
    assert got["p"] > 0.5


def test_separated_samples_are_significant():
    a = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    b = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
    got = energy_distance_test(a, b, n_perm=2000)
    assert got["statistic"] > 0.5
    assert got["p"] < 0.05


def test_p_is_never_zero_and_is_seeded():
    a = [0.2, 0.4, 0.6, 0.8]
    b = [0.0, 0.1, 0.2, 0.3]
    r1 = energy_distance_test(a, b, n_perm=500, seed=0)
    r2 = energy_distance_test(a, b, n_perm=500, seed=0)
    assert r1["p"] == r2["p"]           # seeded -> reproducible
    assert 0.0 < r1["p"] <= 1.0         # (b+1)/(n+1) can never be exactly 0


def test_degenerate_small_group_returns_safely():
    got = energy_distance_test([0.5], [0.1, 0.2, 0.3])
    assert got["p"] == 1.0 and got["n_perm"] == 0


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": round(0.01 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.3 + 0.01 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.4 + 0.01 * i, 3)} for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["statistic"] > 0.0
    md = render_markdown(res)
    assert "energy distance" in md and "not a causal claim" in md
