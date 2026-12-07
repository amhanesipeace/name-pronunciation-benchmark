"""Tests for the KS two-sample test and ECDF view (ecdf_ks.py)."""
import pytest

from ttsbench.stats import ecdf, ks_two_sample

from ecdf_ks import _split, render_figure, render_markdown


def test_ecdf_is_a_fraction_at_or_below_x():
    vals = [0.0, 0.2, 0.4, 0.6, 0.8]
    assert ecdf(vals, -1.0) == 0.0
    assert ecdf(vals, 0.4) == pytest.approx(0.6)     # 0.0, 0.2, 0.4
    assert ecdf(vals, 10.0) == 1.0
    assert ecdf([], 0.5) == 0.0


def test_ks_detects_a_clear_difference():
    afr = [0.5, 0.6, 0.7, 0.8, 0.9]
    eng = [0.0, 0.0, 0.1, 0.0, 0.05]
    ks = ks_two_sample(afr, eng)
    assert ks["D"] == pytest.approx(1.0)             # fully separated
    assert ks["p"] < 0.05


def test_ks_finds_no_difference_for_identical_samples():
    same = [0.1, 0.2, 0.3, 0.4, 0.5]
    ks = ks_two_sample(same, list(same))
    assert ks["D"] == pytest.approx(0.0)
    assert ks["p"] > 0.5


def test_ks_location_is_where_the_cdf_gap_is_largest():
    # Two groups that coincide below 0.5 and separate above it: the biggest CDF
    # gap sits at the separation point.
    a = [0.1, 0.2, 0.6, 0.7, 0.8]
    b = [0.1, 0.2, 0.3, 0.35, 0.4]
    ks = ks_two_sample(a, b)
    assert ks["D"] > 0.0
    assert ks["location"] >= 0.4


def test_empty_group_is_safe():
    ks = ks_two_sample([], [0.1, 0.2])
    assert ks["D"] == 0.0 and ks["p"] == 1.0


def test_render_markdown_and_figure(tmp_path):
    afr = [0.3, 0.5, 0.7, 0.9, 0.4]
    eng = [0.0, 0.0, 0.1, 0.05]
    ks = ks_two_sample(afr, eng)
    md = render_markdown(ks, n_english=len(eng), n_african=len(afr))
    assert "Kolmogorov-Smirnov" in md
    assert render_figure(afr, eng, ks, tmp_path / "ecdf.png").exists()


def test_split_separates_english_from_the_rest():
    rows = ([{"language": "english", "cer": "0.0"}]
            + [{"language": "yoruba", "cer": "0.5"}]
            + [{"language": "hausa", "cer": "0.4"}])
    afr, eng = _split(rows)
    assert eng == [0.0]
    assert sorted(afr) == [0.4, 0.5]
