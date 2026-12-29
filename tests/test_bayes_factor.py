"""Tests for the 2x2 recovery Bayes factor."""
import math

import pytest
from scipy.special import betaln

from ttsbench.stats import bayes_factor_2x2

from bayes_factor import analyse, render_markdown


def test_matches_closed_form():
    ar, af, br, bf = 20, 0, 17, 43
    got = bayes_factor_2x2(ar, af, br, bf)
    ln = (betaln(ar + 1, af + 1) + betaln(br + 1, bf + 1)
          - betaln(ar + br + 1, af + bf + 1))
    assert got["ln_bf10"] == pytest.approx(float(ln), abs=1e-9)
    assert got["bf10"] == pytest.approx(math.exp(float(ln)), rel=1e-9)


def test_identical_rates_give_bf_below_one():
    # same observed rate in both groups -> evidence favours H0, BF10 < 1
    got = bayes_factor_2x2(10, 10, 10, 10)
    assert got["bf10"] < 1.0
    assert got["interpretation"] in ("no evidence", "anecdotal")


def test_strong_difference_is_decisive():
    got = bayes_factor_2x2(20, 0, 17, 43)
    assert got["bf10"] > 100
    assert got["interpretation"] == "decisive"
    assert got["log10_bf10"] > 5


def test_empty_group_is_neutral():
    got = bayes_factor_2x2(0, 0, 5, 5)
    assert got["bf10"] == 1.0 and got["interpretation"] == "no evidence"


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": "0.0", "exact_match": "1"} for _ in range(20)]
        + [{"language": "yoruba", "cer": "0.9", "exact_match": "0"} for _ in range(40)]
        + [{"language": "igbo", "cer": "0.0", "exact_match": "1"} for _ in range(20)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["bf10"] > 1.0
    md = render_markdown(res)
    assert "Bayes factor" in md and "not a causal claim" in md
