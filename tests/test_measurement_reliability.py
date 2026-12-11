"""Tests for the inter-engine reliability (ICC) analysis."""
import pytest

from ttsbench.stats import intraclass_correlation

from measurement_reliability import analyse, render_markdown


def test_icc_is_one_for_identical_raters():
    v = [0.1, 0.5, 0.2, 0.9, 0.3]
    res = intraclass_correlation([v, list(v), list(v)])
    assert res["icc_a1"] == pytest.approx(1.0)
    assert res["icc_c1"] == pytest.approx(1.0)


def test_consistency_high_but_absolute_low_under_constant_offset():
    # Same ranking, shifted level: consistency stays ~1, absolute agreement drops.
    a = [0.1, 0.2, 0.3, 0.4, 0.5]
    b = [x + 0.5 for x in a]           # a constant per-rater offset
    res = intraclass_correlation([a, b])
    assert res["icc_c1"] == pytest.approx(1.0)
    assert res["icc_a1"] < res["icc_c1"]


def test_icc_near_zero_for_reversed_pair():
    a = [1, 2, 3, 4, 5]
    b = [5, 4, 3, 2, 1]
    res = intraclass_correlation([a, b])
    assert res["icc_a1"] < 0.0 or res["icc_a1"] == pytest.approx(0.0, abs=0.3)


def test_degenerate_inputs():
    assert intraclass_correlation([[0.1, 0.2]])["icc_a1"] == 0.0       # k < 2
    assert intraclass_correlation([[0.1], [0.2]])["icc_a1"] == 0.0     # n < 2


def test_analyse_separates_overall_and_african():
    runs = {
        "e1": [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(3)]
              + [{"name": f"A{i}", "language": "yoruba", "cer": 0.1 * i}
                 for i in range(1, 5)],
        "e2": [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(3)]
              + [{"name": f"A{i}", "language": "yoruba", "cer": 0.1 * i}
                 for i in range(1, 5)],
    }
    res = analyse(runs)
    assert res["n_african"] == 4 and res["n_all"] == 7
    # Identical engines -> perfect agreement on both scopes.
    assert res["overall"]["icc_a1"] == pytest.approx(1.0)
    md = render_markdown(res)
    assert "intraclass correlation" in md and "guardrail, not a result" in md
