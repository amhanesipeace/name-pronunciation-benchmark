"""Tests for the DKW simultaneous confidence band."""
import math

import pytest

from ttsbench.stats import dkw_band, dkw_separation

from ecdf_band import analyse, render_markdown


def test_band_width_matches_dkw_formula():
    b = dkw_band([0.0] * 50, alpha=0.05)
    assert b["n"] == 50
    assert b["eps"] == pytest.approx(math.sqrt(math.log(2 / 0.05) / (2 * 50)))


def test_band_shrinks_with_n():
    assert dkw_band([0.0] * 20)["eps"] > dkw_band([0.0] * 200)["eps"]


def test_empty_band_is_maximally_wide():
    assert dkw_band([])["eps"] == 1.0


def test_separated_when_distributions_are_far_apart():
    worse = [1.0 + 0.001 * i for i in range(100)]      # all near 1
    better = [0.0 + 0.001 * i for i in range(100)]     # all near 0
    sep = dkw_separation(worse, better, alpha=0.05)
    assert sep["sup_gap"] > 0.9
    assert sep["separated"] and sep["margin"] > 0


def test_not_separated_when_identical():
    v = [0.1 * i for i in range(30)]
    sep = dkw_separation(list(v), list(v), alpha=0.05)
    assert sep["sup_gap"] == pytest.approx(0.0, abs=1e-9)
    assert not sep["separated"] and sep["margin"] < 0


def test_analyse_and_prose():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(40)]
        + [{"name": f"A{i}", "language": "yoruba", "cer": 0.6 + 0.005 * i}
           for i in range(60)]
    )
    res = analyse(rows)
    sep = res["separation"]
    assert sep["separated"] and sep["margin"] > 0
    assert res["english_band"]["n"] == 40 and res["african_band"]["n"] == 60
    md = render_markdown(res)
    assert "DKW" in md and "separate" in md and "ecdf_band.png" in md
