"""Tests for the Fleiss' kappa recovery-agreement analysis."""
import pytest

from ttsbench.stats import fleiss_kappa

from recovery_agreement import _recovered, analyse, render_markdown


def test_perfect_agreement_is_kappa_one():
    # Every subject rated unanimously, both labels used across subjects.
    subjects = [[3, 0]] * 5 + [[0, 3]] * 5
    f = fleiss_kappa(subjects)
    assert f["kappa"] == pytest.approx(1.0)
    assert f["k"] == 3 and f["n"] == 10


def test_split_votes_below_chance_are_negative():
    # Every subject splits 2/1 with a balanced 50/50 marginal: per-subject agreement
    # (1/3) sits below chance (1/2), so kappa is negative (= -1/3).
    subjects = [[2, 1], [1, 2]] * 10
    f = fleiss_kappa(subjects)
    assert f["p_observed"] == pytest.approx(1 / 3)
    assert f["p_expected"] == pytest.approx(0.5)
    assert f["kappa"] == pytest.approx(-1 / 3)


def test_prevalence_paradox_negative_kappa_with_high_observed():
    # One label dominates: high observed agreement, chance pushed up -> kappa <= 0.
    subjects = [[3, 0]] * 18 + [[2, 1]] * 2
    f = fleiss_kappa(subjects)
    assert f["p_observed"] > 0.8        # raters mostly agree
    assert f["kappa"] <= 0.0            # yet kappa collapses (paradox)


def test_degenerate_inputs():
    assert fleiss_kappa([])["kappa"] == 0.0
    assert fleiss_kappa([[2, 0]])["kappa"] == 0.0        # one subject
    assert fleiss_kappa([[1, 0], [1, 0]])["k"] == 1      # k<2 -> kappa 0
    assert fleiss_kappa([[1, 0], [1, 0]])["kappa"] == 0.0


def test_recovered_helper():
    assert _recovered(0.0) == 1 and _recovered(0.15) == 1 and _recovered(0.16) == 0


def test_analyse_and_prose_on_synthetic_runs():
    # gtts recovers English, espeak/mms saturate -> low cross-engine agreement.
    def run(base):
        rows = [{"name": f"E{i}", "language": "english", "cer": base} for i in range(10)]
        rows += [{"name": f"A{i}", "language": "yoruba", "cer": base + 0.5}
                 for i in range(10)]
        return rows
    runs = {"gtts": run(0.0), "espeak": run(0.3), "mms": run(0.4)}
    res = analyse(runs)
    assert res["n_all"] == 20 and res["n_african"] == 10
    assert res["recovery_rates"]["gtts"] > res["recovery_rates"]["espeak"]
    md = render_markdown(res)
    assert "Fleiss" in md and "prevalence paradox" in md
