"""Tests for the first-order stochastic dominance analysis."""
import pytest

from ttsbench.stats import first_order_dominance

from stochastic_dominance import analyse, render_markdown


def test_clean_dominance_no_crossing():
    worse = [3, 4, 5, 6, 7]
    better = [0, 1, 2, 3, 4]
    d = first_order_dominance(worse, better)
    assert d["dominates"]
    assert d["max_violation"] <= 1e-9
    assert d["sup_gap"] > 0


def test_crossing_breaks_dominance():
    # Distributions that cross: neither dominates.
    worse = [0, 0, 5, 5]
    better = [1, 1, 1, 1]
    d = first_order_dominance(worse, better)
    assert not d["dominates"]
    assert d["max_violation"] > 0


def test_identical_samples_weakly_dominate():
    v = [1, 2, 3, 4]
    d = first_order_dominance(v, list(v))
    assert d["dominates"]                         # F_worse == F_better everywhere
    assert d["sup_gap"] == pytest.approx(0.0)


def test_empty_inputs():
    assert not first_order_dominance([], [1, 2])["dominates"]
    assert not first_order_dominance([1, 2], [])["dominates"]


def test_analyse_on_separated_groups():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(10)]
        + [{"name": f"A{i}", "language": "yoruba", "cer": 0.2 + 0.05 * i}
           for i in range(10)]
    )
    res = analyse(rows)
    assert res["n_african"] == 10 and res["n_english"] == 10
    assert res["dominance"]["dominates"]
    md = render_markdown(res)
    assert "stochastic dominance" in md and "uniform, not just" in md
