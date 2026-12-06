"""Tests for the quantile treatment effect (quantile_gap.py)."""
from ttsbench.stats import sample_quantile

from quantile_gap import quantile_gaps, render_figure, render_markdown


def test_sample_quantile_interpolates_and_hits_ends():
    vals = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert sample_quantile(vals, 0.0) == 0.0
    assert sample_quantile(vals, 1.0) == 4.0
    assert sample_quantile(vals, 0.5) == 2.0
    assert sample_quantile([10.0, 0.0], 0.25) == 2.5     # unsorted input is sorted


def test_quantile_gap_is_african_minus_english_at_each_quantile():
    afr = [0.2, 0.4, 0.6, 0.8, 1.0]
    eng = [0.0, 0.1, 0.2, 0.3, 0.4]
    rows = quantile_gaps(afr, eng, quantiles=[0.25, 0.5, 0.75], n_boot=200, seed=0)
    assert [r["quantile"] for r in rows] == [0.25, 0.5, 0.75]
    for r in rows:
        assert r["gap"] == sample_quantile(afr, r["quantile"]) - \
            sample_quantile(eng, r["quantile"])
        assert r["gap_lo"] <= r["gap"] <= r["gap_hi"]


def test_clear_separation_gives_positive_gap_ci_at_the_median():
    afr = [0.6, 0.7, 0.8, 0.9, 0.75, 0.85]
    eng = [0.0, 0.0, 0.05, 0.0, 0.1]
    rows = quantile_gaps(afr, eng, quantiles=[0.5], n_boot=1500, seed=0)
    assert rows[0]["gap"] > 0.0
    assert rows[0]["gap_lo"] > 0.0        # the median gap is significant


def test_no_difference_gives_a_gap_ci_that_includes_zero():
    same = [0.1, 0.2, 0.3, 0.4, 0.5, 0.25]
    rows = quantile_gaps(same, list(same), quantiles=[0.5], n_boot=1500, seed=0)
    assert rows[0]["gap"] == 0.0
    assert rows[0]["gap_lo"] <= 0.0 <= rows[0]["gap_hi"]


def test_markdown_reports_where_the_ci_first_excludes_zero():
    afr = [0.0, 0.0, 0.3, 0.5, 0.7, 0.9]       # easy low end, hard upper end
    eng = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    rows = quantile_gaps(afr, eng, n_boot=800, seed=0)
    md = render_markdown(rows, n_english=6, n_african=6)
    assert "quantile treatment effect" in md
    assert "upper half" in md


def test_figure_renders(tmp_path):
    afr = [0.1, 0.3, 0.5, 0.7, 0.9]
    eng = [0.0, 0.0, 0.0, 0.1, 0.2]
    rows = quantile_gaps(afr, eng, n_boot=200, seed=0)
    out = render_figure(rows, tmp_path / "q.png")
    assert out.exists() and out.stat().st_size > 0
