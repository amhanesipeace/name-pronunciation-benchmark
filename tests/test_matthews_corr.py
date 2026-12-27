"""Tests for the Matthews / phi coefficient of a 2x2 table."""
import math

import pytest

from ttsbench.stats import matthews_phi_2x2

from matthews_corr import analyse, render_markdown


def test_matches_manual_formula():
    a, b, c, d = 20, 0, 17, 43
    got = matthews_phi_2x2(a, b, c, d)
    expected = (a * d - b * c) / math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    assert got["phi"] == pytest.approx(expected, abs=1e-12)
    assert got["mcc"] == got["phi"]
    assert got["cramers_v"] == pytest.approx(abs(expected), abs=1e-12)


def test_perfect_association_is_one():
    got = matthews_phi_2x2(10, 0, 0, 10)
    assert got["phi"] == pytest.approx(1.0, abs=1e-12)


def test_finite_with_empty_inner_cell():
    # the real recovery table: raw OR would be infinite, phi stays finite.
    got = matthews_phi_2x2(20, 0, 17, 43)
    assert math.isfinite(got["phi"]) and 0.5 < got["phi"] < 0.7


def test_zero_margin_returns_zero():
    got = matthews_phi_2x2(0, 0, 5, 10)   # top row empty -> undefined margin
    assert got["phi"] == 0.0 and got["cramers_v"] == 0.0


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": "0.0", "exact_match": "1"} for _ in range(20)]
        + [{"language": "yoruba", "cer": "0.9", "exact_match": "0"} for _ in range(40)]
        + [{"language": "igbo", "cer": "0.0", "exact_match": "1"} for _ in range(20)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["phi"] > 0.0
    md = render_markdown(res)
    assert "Matthews" in md and "not a causal claim" in md
