"""Tests for the Fisher's-exact recovery 2×2 analysis."""
import math

import pytest
from scipy.stats import fisher_exact

from ttsbench.stats import fisher_exact_2x2

from fisher_recovery import analyse, render_markdown


def test_matches_scipy_on_a_generic_table():
    a, b, c, d = 8, 2, 1, 9
    got = fisher_exact_2x2(a, b, c, d)
    _, p = fisher_exact([[a, b], [c, d]])
    assert got["p_two_sided"] == pytest.approx(p, abs=1e-9)


def test_matches_scipy_with_a_zero_cell():
    # The committed-shape table: a zero cell where scipy still has an exact answer.
    a, b, c, d = 20, 0, 17, 43
    got = fisher_exact_2x2(a, b, c, d)
    _, p = fisher_exact([[a, b], [c, d]])
    assert got["p_two_sided"] == pytest.approx(p, abs=1e-12)
    assert got["zero_cell"] is True
    # Raw OR is infinite; the Haldane companion is large and finite with a CI.
    assert got["odds_ratio"] > 20 and math.isfinite(got["odds_ratio"])
    assert got["or_lo"] > 1 and got["or_hi"] > got["or_lo"]


def test_independent_table_is_not_significant():
    got = fisher_exact_2x2(10, 10, 10, 10)
    assert got["p_two_sided"] == pytest.approx(1.0, abs=1e-9)
    assert got["odds_ratio"] == pytest.approx(1.0, abs=0.01)


def test_degenerate_margin_returns_safely():
    got = fisher_exact_2x2(0, 0, 5, 5)
    assert got["p_two_sided"] == 1.0


def test_analyse_counts_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": 0.0, "exact_match": "1"} for _ in range(20)]
        + [{"language": "yoruba", "cer": 0.5, "exact_match": "0"} for _ in range(43)]
        + [{"language": "igbo", "cer": 0.05, "exact_match": "0"} for _ in range(17)]
    )
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["n_english"] == 20
    assert res["rec_african"] == 17 and res["n_african"] == 60
    assert res["p_two_sided"] < 1e-6
    assert res["zero_cell"] is True
    md = render_markdown(res)
    assert "Fisher's exact" in md and "not a causal claim" in md
