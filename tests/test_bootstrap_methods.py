"""Tests for the bootstrap-method robustness check.

The point of the module is to show the reported percentile CIs are not an
artefact of the method, so the tests assert the agreement property (the two
methods stay close and never flip a significance call), not any one number.
"""
from pathlib import Path

from bootstrap_methods import compare, max_shift, render_markdown

ROOT = Path(__file__).resolve().parent.parent


def _results(n_boot=1200):
    return compare(ROOT, n_boot=n_boot, seed=0)


def test_covers_the_three_engines_and_statistics():
    results = _results()
    assert {r["engine"] for r in results} == {"gTTS", "eSpeak", "MMS"}
    stats = {r["statistic"] for r in results}
    assert stats == {"mean-CER gap", "Cliff's delta", "prob. of superiority"}


def test_percentile_and_bca_stay_close():
    # The whole claim: the interval method does not materially move the bounds.
    assert max_shift(_results()) < 0.06


def test_no_bound_crosses_its_no_effect_line_between_methods():
    # gap and delta use 0; probability of superiority uses 0.5.
    for r in _results():
        null = 0.5 if r["statistic"].startswith("prob") else 0.0
        pct_excludes = r["pct_lo"] > null or r["pct_hi"] < null
        bca_excludes = r["bca_lo"] > null or r["bca_hi"] < null
        assert pct_excludes == bca_excludes, r


def test_markdown_reports_the_worst_shift_and_both_intervals():
    results = _results()
    md = render_markdown(results, n_boot=1200, seed=0)
    assert "BCa" in md and "percentile" in md
    assert f"{max_shift(results):.3f}" in md
