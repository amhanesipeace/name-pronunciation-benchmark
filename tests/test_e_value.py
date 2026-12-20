"""Tests for the E-value sensitivity analysis."""
import math

import pytest

from ttsbench.stats import e_value, smd_to_risk_ratio

from e_value import analyse, render_markdown


def test_no_association_has_unit_e_value():
    assert e_value(1.0) == pytest.approx(1.0)


def test_known_value():
    # VanderWeele & Ding worked example: RR = 3.9 -> E-value ~ 7.26.
    assert e_value(3.9) == pytest.approx(3.9 + math.sqrt(3.9 * 2.9), abs=1e-9)


def test_protective_and_harmful_are_symmetric():
    assert e_value(0.25) == pytest.approx(e_value(4.0), abs=1e-9)


def test_grows_with_the_ratio():
    assert e_value(2.0) < e_value(3.0) < e_value(5.0)


def test_degenerate_ratio_is_infinite():
    assert e_value(0.0) == math.inf
    assert e_value(float("inf")) == math.inf


def test_smd_conversion_monotone_and_unit_at_zero():
    assert smd_to_risk_ratio(0.0) == pytest.approx(1.0)
    assert smd_to_risk_ratio(1.25) > smd_to_risk_ratio(0.7) > 1.0


def test_analyse_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": round(0.01 * i, 3), "exact_match": "1"}
         for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.3 + 0.01 * i, 3), "exact_match": "0"}
           for i in range(30)]
        + [{"language": "igbo", "cer": round(0.2 + 0.01 * i, 3), "exact_match": "0"}
           for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # Large standardized effect -> E-value well above 1; CI bound gives a smaller one.
    assert res["e_point"] > res["e_bound"] > 1.0
    assert res["rr_point"] == pytest.approx(smd_to_risk_ratio(res["g"]), abs=1e-9)
    md = render_markdown(res)
    assert "E-value" in md and "not a causal claim" in md
