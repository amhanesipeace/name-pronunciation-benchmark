"""Tests for the origin variance-explained (rank-ANOVA effect size) analysis."""
import pytest

from ttsbench.stats import effect_size_label, kruskal_effect_size

from origin_variance import analyse, render_markdown


def test_identical_groups_give_zero_effect():
    groups = {"a": [0.1, 0.2, 0.3, 0.4], "b": [0.1, 0.2, 0.3, 0.4]}
    es = kruskal_effect_size(groups)
    assert es["epsilon_sq"] == pytest.approx(0.0, abs=0.05)
    assert effect_size_label(es["epsilon_sq"]) == "negligible"


def test_separated_groups_give_large_effect():
    groups = {"low": [0.0] * 10, "high": [1.0] * 10}
    es = kruskal_effect_size(groups)
    assert es["epsilon_sq"] > 0.5
    assert effect_size_label(es["epsilon_sq"]) == "large"
    assert 0.0 <= es["eta_sq"] <= 1.0


def test_degenerate_inputs():
    assert kruskal_effect_size({"only": [1.0, 2.0]})["epsilon_sq"] == 0.0
    assert kruskal_effect_size({})["epsilon_sq"] == 0.0


def test_labels_cover_the_bands():
    assert effect_size_label(0.005) == "negligible"
    assert effect_size_label(0.05) == "small"
    assert effect_size_label(0.15) == "medium"
    assert effect_size_label(0.40) == "large"


def test_analyse_reports_all_four_groups():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(5)]
        + [{"name": f"Y{i}", "language": "yoruba", "cer": 0.4} for i in range(5)]
        + [{"name": f"I{i}", "language": "igbo", "cer": 0.5} for i in range(5)]
        + [{"name": f"H{i}", "language": "hausa", "cer": 0.6} for i in range(5)]
    )
    res = analyse(rows)
    assert res["effect"]["k"] == 4 and res["effect"]["n"] == 20
    assert res["effect"]["epsilon_sq"] > 0.26          # large, well-separated
    md = render_markdown(res)
    assert "variance-explained" in md and "Descriptive, not causal" in md
