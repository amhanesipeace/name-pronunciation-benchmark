"""Tests for the TOST equivalence analysis.

The analysis exists to make one honest point precise: a non-significant gap is
not evidence of fairness. So the load-bearing test is that MMS in isolation —
whose gap is not significant — comes back *inconclusive*, never *equivalent*.
"""
from pathlib import Path

from ttsbench.stats import effect_label
from equivalence import (CONFIDENCE, SESOI, classify, equivalence_test,
                         render_figure, render_markdown, sweep)

ROOT = Path(__file__).resolve().parent.parent


def test_sesoi_is_the_negligible_small_boundary():
    # The equivalence bound must be the same negligible/small cut the rest of the
    # benchmark reports with, or the two would silently drift apart.
    assert effect_label(SESOI * 0.999) == "negligible"
    assert effect_label(SESOI) == "small"


def test_classify_three_ways():
    assert classify(0.5, 0.9) == "biased"            # CI wholly above the band
    assert classify(-0.05, 0.10) == "equivalent"     # CI wholly inside the band
    assert classify(-0.05, 0.40) == "inconclusive"   # CI crosses the upper bound
    assert classify(-0.20, 0.10) == "inconclusive"   # CI crosses the lower bound


def test_identical_groups_are_equivalent():
    # Zero true effect with a degenerate (zero-width) interval -> affirmatively fair.
    res = equivalence_test([0.2, 0.2, 0.2], [0.2, 0.2, 0.2])
    assert res["delta"] == 0.0
    assert res["verdict"] == "equivalent"
    assert res["equivalent"] is True


def test_empty_group_returns_none():
    assert equivalence_test([], [0.1, 0.2]) is None
    assert equivalence_test([0.1, 0.2], []) is None


def test_mms_isolated_is_inconclusive_not_equivalent():
    rows = list(__import__("csv").DictReader(
        open(ROOT / "outputs_mms" / "scores.csv", encoding="utf-8")))
    from equivalence import _groups
    african, english = _groups(rows)
    res = equivalence_test(african, english)
    # The gap is not significant, but the interval is too wide to call it fair.
    assert res["verdict"] == "inconclusive"
    assert res["equivalent"] is False
    assert res["lo"] < SESOI < res["hi"]


def test_gtts_isolated_is_biased():
    from equivalence import _groups, _load
    african, english = _groups(_load(ROOT / "outputs"))
    res = equivalence_test(african, english)
    assert res["verdict"] == "biased"
    assert res["lo"] > SESOI


def test_sweep_and_markdown_cover_the_engines():
    results = sweep(root=ROOT)
    assert {r["engine"] for r in results} >= {"gTTS", "MMS"}
    md = render_markdown(results)
    assert "non-significant" in md.lower()
    for v in {r["verdict"] for r in results}:
        assert v in md


def test_render_figure_writes_a_file(tmp_path):
    results = sweep(root=ROOT)
    out = render_figure(results, str(tmp_path / "eq.png"))
    assert Path(out).exists() and Path(out).stat().st_size > 0


def test_confidence_is_the_tost_interval():
    # TOST at alpha=0.05 uses the 1 - 2*alpha = 90% interval.
    assert CONFIDENCE == 0.90
