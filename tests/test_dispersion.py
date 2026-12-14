"""Tests for the permutation Brown-Forsythe dispersion test."""
import pytest

from ttsbench.stats import dispersion_test

from dispersion import analyse, render_markdown


def test_equal_spread_is_not_significant():
    # Same spread, different location -> a scale test should NOT fire.
    a = [10.0, 11.0, 12.0, 13.0, 14.0]
    b = [0.0, 1.0, 2.0, 3.0, 4.0]
    t = dispersion_test(a, b, n_perm=2000, seed=0)
    assert t["p"] > 0.2
    assert t["sd_ratio"] == pytest.approx(1.0, abs=1e-9)


def test_unequal_spread_is_detected():
    tight = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
    wide = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    t = dispersion_test(wide, tight, n_perm=5000, seed=0)
    assert t["sd_a"] > t["sd_b"]
    assert t["sd_ratio"] > 1.0
    assert t["p"] < 0.05


def test_statistic_is_symmetric_in_argument_order():
    a = [0.0, 1.0, 5.0, 9.0]
    b = [2.0, 2.0, 3.0, 3.0]
    t1 = dispersion_test(a, b, n_perm=1000, seed=1)
    t2 = dispersion_test(b, a, n_perm=1000, seed=1)
    assert t1["stat"] == pytest.approx(t2["stat"])
    assert t1["sd_ratio"] == pytest.approx(t2["sd_ratio"])


def test_degenerate_inputs():
    t = dispersion_test([1.0], [2.0, 3.0], n_perm=100, seed=0)
    assert t["p"] == 1.0 and t["stat"] == 0.0 and t["n_perm"] == 0


def test_analyse_and_prose_on_synthetic_gap():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0 if i % 10 else 0.02}
         for i in range(20)]
        + [{"name": f"A{i}", "language": "yoruba", "cer": (i % 7) * 0.12}
           for i in range(40)]
    )
    res = analyse(rows, n_perm=3000)
    assert res["n_african"] == 40 and res["n_english"] == 20
    # African arm is far more spread out than the near-constant English arm.
    assert res["test"]["sd_a"] > res["test"]["sd_b"]
    assert res["test"]["p"] < 0.05
    md = render_markdown(res)
    assert "guardrail" in md and "spread" in md
