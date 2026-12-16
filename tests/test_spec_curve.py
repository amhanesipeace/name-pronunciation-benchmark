"""Tests for the specification-curve / multiverse analysis."""
import pytest

from spec_curve import LANGS, METRICS, analyse, build_grid, render_markdown


def _engine_rows(english_cer, african_cer):
    rows = [{"name": f"E{i}", "language": "english", "cer": c}
            for i, c in enumerate(english_cer)]
    for li, lang in enumerate(LANGS):
        rows += [{"name": f"{lang}{i}", "language": lang, "cer": c}
                 for i, c in enumerate(african_cer)]
    return rows


def _clean_runs():
    # One engine, African clearly worse across every language.
    english = [0.0] * 6
    african = [0.4, 0.5, 0.6]
    return {"solo": _engine_rows(english, african)}


def test_grid_has_expected_shape():
    specs = build_grid(_clean_runs())
    # 1 engine × (all + 3 langs) × 2 trims × 4 metrics = 32.
    assert len(specs) == (1 + len(LANGS)) * 2 * len(METRICS)
    assert {s["metric"] for s in specs} == set(METRICS)


def test_clean_gap_is_adverse_everywhere():
    res = analyse(_clean_runs(), n_perm=200)
    s = res["summary"]
    assert s["n_adverse"] == s["n"]
    assert s["all_delta_nonneg"] and s["delta_min"] > 0
    assert res["joint"]["p"] < 0.05


def test_no_gap_is_not_significant():
    rows = _engine_rows([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2])
    res = analyse({"solo": rows}, n_perm=200)
    # Identical distributions -> median delta 0, nothing adverse.
    assert res["summary"]["delta_median"] == pytest.approx(0.0)
    assert res["joint"]["p"] > 0.05


def test_trimming_is_actually_applied():
    specs = build_grid(_clean_runs())
    trims = {s["trim"] for s in specs}
    assert trims == {False, True}


def test_adverse_direction_matches_effect_sign():
    for sp in build_grid(_clean_runs()):
        assert sp["adverse"] == (sp["effect"] > 0)


def test_empty_runs():
    assert analyse({}) == {}


def test_prose_mentions_robustness():
    md = render_markdown(analyse(_clean_runs(), n_perm=200))
    assert "specification" in md.lower()
    assert "robust" in md.lower()
