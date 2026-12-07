"""Tests for the African-language homogeneity / poolability check."""
from ttsbench.stats import kruskal_test

from language_homogeneity import analyse, render_markdown


def test_kruskal_is_non_significant_for_similar_groups():
    groups = {"a": [0.3, 0.4, 0.5, 0.35, 0.45],
              "b": [0.32, 0.42, 0.48, 0.38, 0.4],
              "c": [0.31, 0.39, 0.5, 0.36, 0.44]}
    kw = kruskal_test(groups)
    assert kw["k"] == 3 and kw["df"] == 2
    assert kw["p"] > 0.05            # indistinguishable -> poolable


def test_kruskal_is_significant_for_clearly_different_groups():
    groups = {"low": [0.0, 0.05, 0.1, 0.02],
              "mid": [0.4, 0.45, 0.5, 0.42],
              "high": [0.8, 0.85, 0.9, 0.88]}
    assert kruskal_test(groups)["p"] < 0.05


def test_kruskal_handles_empty_and_single_groups():
    assert kruskal_test({})["p"] == 1.0
    assert kruskal_test({"a": [0.1, 0.2]})["p"] == 1.0          # one usable group
    one = kruskal_test({"a": [0.1, 0.2], "b": []})
    assert one["k"] == 1 and one["p"] == 1.0                    # empty dropped


def test_analyse_reports_pairwise_and_pooling_verdict():
    rows = []
    for lang, base in (("yoruba", 0.4), ("igbo", 0.42), ("hausa", 0.38)):
        rows += [{"language": lang, "cer": base + d}
                 for d in (-0.1, -0.05, 0.0, 0.05, 0.1)]
    res = analyse(rows)
    assert res["kruskal"]["k"] == 3
    assert len(res["pairwise"]) == 3
    assert res["kruskal"]["p"] > 0.05
    md = render_markdown(res)
    assert "Kruskal-Wallis" in md and "pooling is justified" in md


def test_render_flags_significant_difference():
    rows = []
    for lang, base in (("yoruba", 0.05), ("igbo", 0.5), ("hausa", 0.9)):
        rows += [{"language": lang, "cer": base + d}
                 for d in (-0.02, 0.0, 0.02, 0.01)]
    md = render_markdown(analyse(rows))
    assert "do** differ significantly" in md or "hide real" in md
