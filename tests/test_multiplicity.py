"""Tests for the whole-family FDR (Benjamini-Hochberg) analysis."""
import pytest

from ttsbench.stats import benjamini_hochberg

from multiplicity import analyse, render_markdown


def test_bh_matches_worked_example():
    # Classic BH example: p = .01,.02,.03,.04,.05 ; m=5.
    p = [0.01, 0.02, 0.03, 0.04, 0.05]
    q = benjamini_hochberg(p)
    assert q[0] == pytest.approx(0.05)          # .01*5/1
    assert q[-1] == pytest.approx(0.05)          # .05*5/5
    # q-values are monotone non-decreasing in p.
    assert all(a <= b + 1e-12 for a, b in zip(q, q[1:]))


def test_bh_preserves_input_order():
    p = [0.9, 0.001, 0.5]
    q = benjamini_hochberg(p)
    assert len(q) == 3
    # smallest p -> smallest q; order preserved relative to input positions
    assert q[1] < q[2] < q[0]


def test_bh_clamped_and_empty():
    assert benjamini_hochberg([]) == []
    assert all(v <= 1.0 for v in benjamini_hochberg([0.6, 0.7, 0.9, 0.95]))


def test_bh_is_less_strict_than_bonferroni():
    p = [0.01, 0.02, 0.03]
    q = benjamini_hochberg(p)
    # BH q for the largest is p (×m/m); Bonferroni would be p×m = 0.09.
    assert q[2] == pytest.approx(0.03)
    assert q[2] < 0.03 * 3


def test_analyse_builds_family_and_flags_survivors():
    def mk(gap):
        return ([{"name": f"E{i}", "language": "english", "cer": 0.0}
                 for i in range(8)]
                + [{"name": f"Y{i}", "language": "yoruba", "cer": gap}
                   for i in range(8)]
                + [{"name": f"I{i}", "language": "igbo", "cer": gap}
                   for i in range(8)])
    runs = {"strong": mk(0.8), "weak": mk(0.0)}
    res = analyse(runs)
    assert res["m"] == 4                          # 2 engines x 2 languages
    strong = [t for t in res["tests"] if t["engine"] == "strong"]
    assert all(t["survives"] for t in strong)
    md = render_markdown(res)
    assert "false discovery rate" in md.lower()
    assert "multiple-comparisons artefact" in md
