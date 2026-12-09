"""Tests for the tail-severity / expected-shortfall analysis."""
import pytest

from ttsbench.stats import expected_shortfall

from tail_severity import analyse, render_markdown


def test_es_is_mean_of_worst_fraction():
    vals = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # worst 20% of 10 = 2 largest -> mean(0.9, 0.8) = 0.85
    assert expected_shortfall(vals, 0.80) == pytest.approx(0.85)


def test_es_at_least_one_value_and_handles_empty():
    assert expected_shortfall([0.3, 0.9], 0.99) == pytest.approx(0.9)  # k>=1
    assert expected_shortfall([], 0.9) == 0.0


def test_es_is_at_least_the_quantile_region_mean():
    vals = [0.2] * 8 + [2.0, 2.0]
    # The worst-10% mean sees only the extreme values.
    assert expected_shortfall(vals, 0.90) == pytest.approx(2.0)


def test_analyse_reports_increasing_severity_into_the_tail():
    rows = ([{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(10)]
            + [{"name": f"A{i}", "language": "yoruba", "cer": c}
               for i, c in enumerate([0.0, 0.1, 0.2, 0.3, 0.4,
                                       0.6, 0.8, 1.0, 1.3, 1.6])])
    res = analyse(rows, n_boot=200, seed=0)
    assert res["n_african"] == 10 and res["n_english"] == 10
    worst5 = next(t for t in res["tail"] if t["worst_pct"] == 5)
    worst25 = next(t for t in res["tail"] if t["worst_pct"] == 25)
    # The narrower the tail, the more severe the African mean.
    assert worst5["african"] >= worst25["african"] > 0
    assert worst25["gap"] > 0
    md = render_markdown(res)
    assert "expected shortfall" in md and "above 1.0" in md


def test_analyse_empty_without_both_groups():
    assert analyse([{"name": "A", "language": "yoruba", "cer": 0.5}]) == {}
