"""Tests for the Hoover (Robin Hood) index."""
import pytest

from ttsbench.stats import hoover_index

from hoover_index import analyse, render_markdown


def test_perfect_equality_is_zero():
    assert hoover_index([0.3, 0.3, 0.3, 0.3]) == pytest.approx(0.0, abs=1e-12)


def test_all_mass_on_one_unit_approaches_one():
    vals = [0.0] * 9 + [1.0]
    # H = (9*0.1 + 0.9) / (2*1.0) = 0.9
    assert hoover_index(vals) == pytest.approx(0.9, abs=1e-9)


def test_matches_manual_two_point():
    # values [0, 1], mean 0.5, sum 1 -> H = (0.5 + 0.5)/(2*1) = 0.5
    assert hoover_index([0.0, 1.0]) == pytest.approx(0.5, abs=1e-12)


def test_zero_total_and_empty_are_zero():
    assert hoover_index([0.0, 0.0, 0.0]) == 0.0
    assert hoover_index([]) == 0.0


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": "0.0"} for _ in range(20)]
        + [{"language": "yoruba", "cer": round(0.2 + 0.02 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.3 + 0.02 * i, 3)} for i in range(30)]
    )
    rows = [{"language": r["language"], "cer": str(r["cer"])} for r in rows]
    res = analyse(rows)
    assert res["n"] == 80 and res["n_african"] == 60
    # English contributes no error here -> African carries all of it.
    assert res["african_error_share"] == pytest.approx(1.0, abs=1e-9)
    assert 0.0 < res["hoover"] < 1.0
    md = render_markdown(res)
    assert "Hoover" in md and "not\na causal claim" not in md and "causal claim" in md
