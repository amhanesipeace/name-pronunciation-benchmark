"""Tests for the absolute-risk translation (risk difference, NNE, PAF)."""
import pytest

from ttsbench.stats import absolute_risk_translation

from absolute_risk import analyse, render_markdown


def test_basic_risk_difference_and_nne():
    # focal: 2/10 recover -> 80% fail; ref: 8/10 recover -> 20% fail.
    res = absolute_risk_translation(rec_focal=2, n_focal=10, rec_ref=8, n_ref=10)
    assert res["fail_focal"] == pytest.approx(0.8)
    assert res["fail_ref"] == pytest.approx(0.2)
    assert res["risk_difference"] == pytest.approx(0.6)
    assert res["nne"] == pytest.approx(1 / 0.6)


def test_zero_reference_failures_give_paf_one():
    # ref never fails -> every failure is attributable to the focal group.
    res = absolute_risk_translation(rec_focal=3, n_focal=10, rec_ref=10, n_ref=10)
    assert res["ref_failures_zero"] is True
    assert res["paf"] == pytest.approx(1.0)
    # continuity-corrected PAF is just below 1 and NNE stays finite.
    assert res["paf_cc"] < 1.0
    assert res["nne_cc"] != float("inf")


def test_no_excess_risk_gives_infinite_nne_and_zero_paf():
    res = absolute_risk_translation(rec_focal=8, n_focal=10, rec_ref=8, n_ref=10)
    assert res["risk_difference"] == pytest.approx(0.0)
    assert res["nne"] == float("inf")
    assert res["paf"] == pytest.approx(0.0)


def test_empty_group_returns_safely():
    res = absolute_risk_translation(0, 0, 5, 10)
    assert res["nne"] == float("inf") and res["paf"] == 0.0


def test_analyse_on_committed_shape_and_prose():
    rows = (
        [{"language": "english", "cer": "0.0", "exact_match": "1"} for _ in range(20)]
        + [{"language": "yoruba", "cer": "0.9", "exact_match": "0"} for _ in range(30)]
        + [{"language": "igbo", "cer": "0.0", "exact_match": "1"} for _ in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # 30 of 60 African recover here -> 50% fail; English 0% fail.
    assert res["rec_african"] == 30
    assert res["paf"] == pytest.approx(1.0)
    md = render_markdown(res)
    assert "number needed to expose" in md and "not causal" in md
