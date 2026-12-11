"""Tests for the distribution-free prediction-interval analysis."""
import math

import pytest

from ttsbench.stats import prediction_interval, upper_prediction_bound

from predictive_range import analyse, render_markdown


def test_upper_bound_picks_the_right_order_statistic():
    vals = [i / 100 for i in range(100)]          # n = 100, sorted 0.00..0.99
    b = upper_prediction_bound(vals, coverage=0.90)
    # u = ceil(0.9 * 101) = 91 -> 91st smallest = index 90 = 0.90
    assert b["rank"] == 91 and b["exact"]
    assert b["bound"] == pytest.approx(0.90)
    assert b["achieved"] == pytest.approx(91 / 101)


def test_upper_bound_small_sample_not_certifiable():
    b = upper_prediction_bound([0.1, 0.2, 0.3], coverage=0.95)
    # ceil(0.95 * 4) = 4 > n=3 -> cannot certify distribution-free
    assert not b["exact"] and math.isinf(b["bound"])
    assert b["achieved"] == pytest.approx(3 / 4)


def test_upper_bound_coverage_is_at_least_requested_when_exact():
    vals = list(range(1, 21))                     # n = 20
    for cov in (0.80, 0.90, 0.95):
        b = upper_prediction_bound(vals, coverage=cov)
        if b["exact"]:
            assert b["achieved"] >= cov


def test_central_interval_brackets_and_orders():
    vals = [i / 100 for i in range(100)]
    pi = prediction_interval(vals, coverage=0.90)
    assert pi["lo"] < pi["hi"]
    assert pi["achieved"] >= 0.85                 # close to target
    assert 0.0 <= pi["lo"] and pi["hi"] <= 0.99


def test_empty_inputs():
    assert upper_prediction_bound([], coverage=0.9)["bound"] == math.inf
    assert prediction_interval([], coverage=0.9)["n"] == 0


def test_analyse_contrasts_english_and_african():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(20)]
        + [{"name": f"A{i}", "language": "yoruba", "cer": i / 30}
           for i in range(30)]
    )
    res = analyse(rows)
    assert res["english"]["n"] == 20 and res["african"]["n"] == 30
    # The African upper bound is far above the English one.
    assert res["african"]["upper90"]["bound"] > res["english"]["upper90"]["bound"]
    md = render_markdown(res)
    assert "prediction" in md.lower() and "predictive spread" in md
