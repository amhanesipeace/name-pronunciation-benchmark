"""Tests for the nonparametric / normal tolerance bounds."""
import math

import pytest

from ttsbench.stats import (nonparametric_upper_tolerance, normal_upper_tolerance)

from tolerance_interval import analyse, render_markdown


def test_bound_is_an_order_statistic():
    xs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    out = nonparametric_upper_tolerance(xs, content=0.50, confidence=0.80)
    assert out["certifiable"] is True
    assert out["bound"] in xs
    assert 1 <= out["rank"] <= len(xs)


def test_small_sample_cannot_certify_high_content():
    # n=20 cannot certify 90% content at 95% confidence distribution-free.
    xs = [i / 100 for i in range(20)]
    out = nonparametric_upper_tolerance(xs, content=0.90, confidence=0.95)
    assert out["certifiable"] is False
    assert out["bound"] == math.inf
    assert 0.8 < out["achieved_confidence"] < 0.95


def test_more_confidence_never_lowers_the_bound():
    xs = [i / 60 for i in range(60)]
    lo = nonparametric_upper_tolerance(xs, content=0.80, confidence=0.80)
    hi = nonparametric_upper_tolerance(xs, content=0.80, confidence=0.99)
    assert hi["rank"] >= lo["rank"]
    assert hi["bound"] >= lo["bound"]


def test_normal_bound_is_finite_and_above_mean():
    xs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    out = normal_upper_tolerance(xs, content=0.90, confidence=0.95)
    assert math.isfinite(out["bound"])
    assert out["bound"] > out["mean"]
    assert out["k"] > 0


def test_normal_bound_needs_two_values():
    out = normal_upper_tolerance([0.5], content=0.90, confidence=0.95)
    assert out["bound"] == math.inf


def test_analyse_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": 0.0} for _ in range(20)]
        + [{"language": "yoruba", "cer": 0.5} for _ in range(30)]
        + [{"language": "igbo", "cer": 0.9} for _ in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # English all-zero: normal ceiling near zero, far below the African one.
    assert res["english"]["normal_90"]["bound"] < res["african"]["normal_90"]["bound"]
    # African bound is certifiable at 90% content (n=60) and well above zero.
    afr90 = res["african"]["nonparametric"][0.90]
    assert afr90["certifiable"] is True and afr90["bound"] > 0.3
    md = render_markdown(res)
    assert "tolerance" in md and "not a causal claim" in md


def test_prose_reports_english_not_certifiable():
    rows = (
        [{"language": "english", "cer": 0.0} for _ in range(20)]
        + [{"language": "yoruba", "cer": 0.5} for _ in range(60)]
    )
    md = render_markdown(analyse(rows))
    assert "not certifiable" in md
