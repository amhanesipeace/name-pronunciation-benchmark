"""Tests for Cohen's h (arcsine proportion effect size)."""
import math

import pytest

from ttsbench.stats import cohens_h

from cohens_h import analyse, render_markdown


def test_zero_difference_is_zero():
    got = cohens_h(0.4, 0.4)
    assert got["h"] == pytest.approx(0.0, abs=1e-12)
    assert got["magnitude"] == pytest.approx(0.0, abs=1e-12)


def test_matches_manual_formula():
    p1, p2 = 1.0, 17 / 60
    got = cohens_h(p1, p2)
    expected = 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))
    assert got["h"] == pytest.approx(expected, abs=1e-12)
    assert got["magnitude"] == pytest.approx(abs(expected), abs=1e-12)


def test_ceiling_rate_has_no_blowup():
    got = cohens_h(1.0, 0.0)
    assert math.isfinite(got["h"])
    assert got["h"] == pytest.approx(math.pi, abs=1e-12)   # 2*(pi/2 - 0)


def test_rates_are_clamped():
    got = cohens_h(1.5, -0.2)       # clamp to [1.0, 0.0]
    assert got["h"] == pytest.approx(math.pi, abs=1e-12)


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": "0.0", "exact_match": "1"} for _ in range(20)]
        + [{"language": "yoruba", "cer": "0.9", "exact_match": "0"} for _ in range(40)]
        + [{"language": "igbo", "cer": "0.0", "exact_match": "1"} for _ in range(20)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["h"] > 0.8          # a large effect
    md = render_markdown(res)
    assert "Cohen's h" in md and "not a causal\nclaim" not in md and "causal claim" in md
