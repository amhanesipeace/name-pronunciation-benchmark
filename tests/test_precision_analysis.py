"""Tests for the precision (CI-width) curve (precision_analysis.py)."""
import random

from precision_analysis import (precision_curve, render_figure, render_markdown,
                                smallest_n_for_precision, subsample_precision)


def _rows():
    return ([{"language": "english", "cer": c}
             for c in [0.0, 0.0, 0.05, 0.0, 0.1, 0.0, 0.0, 0.08]]
            + [{"language": "yoruba", "cer": c}
               for c in [0.4, 0.6, 0.3, 0.7, 0.5, 0.8, 0.45, 0.9]]
            + [{"language": "igbo", "cer": c}
               for c in [0.5, 0.35, 0.6, 0.55, 0.4, 0.7, 0.3, 0.65]])


def test_subsample_precision_returns_a_nonnegative_half_width():
    eng = [0.0, 0.1, 0.0, 0.05, 0.0, 0.0]
    afr = [0.4, 0.5, 0.6, 0.7, 0.8, 0.3]
    r = subsample_precision(eng, afr, 4, iters=20, n_boot=100,
                            rng=random.Random(0))
    assert r["n"] == 4 and r["n_eng"] == 4 and r["n_afr"] == 4
    assert r["half_width"] >= 0.0


def test_precision_curve_is_seed_reproducible():
    rows = _rows()
    c1 = precision_curve(rows, ns=[4, 6], iters=30, n_boot=100, seed=1)
    c2 = precision_curve(rows, ns=[4, 6], iters=30, n_boot=100, seed=1)
    assert [r["half_width"] for r in c1] == [r["half_width"] for r in c2]


def test_smallest_n_for_precision_picks_the_first_to_meet_target():
    curve = [{"n": 5, "half_width": 0.4}, {"n": 10, "half_width": 0.3},
             {"n": 20, "half_width": 0.2}]
    assert smallest_n_for_precision(curve, target=0.25) == 20
    assert smallest_n_for_precision(curve, target=0.45) == 5
    assert smallest_n_for_precision(curve, target=0.1) is None


def test_markdown_and_figure_render(tmp_path):
    curve = precision_curve(_rows(), ns=[4, 6, 8], iters=30, n_boot=100, seed=0)
    md = render_markdown(curve)
    assert "half-width" in md and "Conclusion" in md
    assert render_figure(curve, out_path=tmp_path / "p.png").exists()
