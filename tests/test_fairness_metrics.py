"""Tests for the algorithmic-fairness metrics (disparate impact, parity)."""
import pytest

from ttsbench.stats import disparate_impact

from fairness_metrics import analyse, render_markdown


def test_di_ratio_and_four_fifths_flag():
    # protected 30% recovered, reference 100% -> DI = 0.30 < 0.8 -> adverse
    d = disparate_impact(30, 100, 50, 50)
    assert d["r_prot"] == pytest.approx(0.30)
    assert d["r_ref"] == pytest.approx(1.0)
    assert d["di"] == pytest.approx(0.30)
    assert d["adverse_impact"]


def test_di_above_threshold_not_flagged():
    d = disparate_impact(85, 100, 95, 100)      # DI ~ 0.89 > 0.8
    assert not d["adverse_impact"]
    assert d["lo"] is not None and d["hi"] is not None


def test_ceiling_reference_still_gives_interval():
    # reference at 100% -> its variance term is zero, interval from protected only
    d = disparate_impact(28, 60, 20, 20)
    assert d["r_ref"] == 1.0
    assert d["lo"] is not None and d["lo"] < d["di"] < d["hi"]


def test_degenerate_rates():
    assert disparate_impact(0, 0, 5, 10)["di"] == 0.0        # empty protected
    assert disparate_impact(5, 10, 0, 10)["di"] == float("inf")  # reference 0


def test_analyse_recovery_fairness_shape():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0,
          "exact_match": "1"} for i in range(20)]
        + [{"name": f"A{i}", "language": "yoruba",
            "cer": 0.0 if i < 10 else 0.5,
            "exact_match": "1" if i < 10 else "0"} for i in range(40)]
    )
    res = analyse(rows)
    assert res["e_rec"] == 20 and res["e_n"] == 20
    assert res["di"]["adverse_impact"]            # 25% vs 100% -> DI 0.25
    assert res["spd"]["diff"] < 0                 # African recovered less often
    md = render_markdown(res)
    assert "four-fifths" in md and "screening heuristic" in md
