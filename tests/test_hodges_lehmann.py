"""Tests for the Hodges-Lehmann shift estimate and its distribution-free CI."""
import pytest

from ttsbench.stats import hodges_lehmann, hodges_lehmann_ci

from hodges_lehmann import analyse, render_markdown


def test_hl_is_median_of_pairwise_differences():
    a = [2.0, 4.0]
    b = [0.0, 1.0]
    # pairwise diffs: 2,1,4,3 -> median 2.5
    assert hodges_lehmann(a, b) == pytest.approx(2.5)


def test_hl_is_robust_to_an_extreme_value():
    a = [0.5, 0.6, 0.7, 10.0]        # one catastrophic value
    b = [0.0, 0.0, 0.0, 0.0]
    # Median of pairwise diffs ignores the 10.0's leverage on the mean.
    assert hodges_lehmann(a, b) == pytest.approx(0.65)


def test_hl_handles_empty_samples():
    assert hodges_lehmann([], [1.0]) == 0.0
    ci = hodges_lehmann_ci([], [1.0])
    assert ci["n_pairs"] == 0 and ci["lo"] == 0.0


def test_hl_ci_brackets_the_point_and_stays_in_range():
    a = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    b = [0.0, 0.05, 0.1, 0.0, 0.0, 0.0]
    ci = hodges_lehmann_ci(a, b)
    assert ci["n_pairs"] == 36
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    assert ci["lo"] > 0                       # clearly positive shift


def test_ci_rank_in_bounds_for_tiny_samples():
    # Must not index out of range when the normal approx pushes C to the edge.
    ci = hodges_lehmann_ci([0.5, 0.6], [0.0, 0.1])
    assert ci["n_pairs"] == 4
    assert ci["lo"] <= ci["hi"]


def test_analyse_reports_all_three_estimators():
    rows = ([{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(4)]
            + [{"name": f"A{i}", "language": "yoruba", "cer": 0.3 + 0.1 * i}
               for i in range(4)])
    res = analyse(rows, n_boot=200, seed=0)
    assert res["n_african"] == 4 and res["n_english"] == 4
    assert res["hl"] > 0 and res["hl_ci"]["lo"] <= res["hl"] <= res["hl_ci"]["hi"]
    md = render_markdown(res)
    assert "Hodges-Lehmann" in md and "distribution-free" in md
