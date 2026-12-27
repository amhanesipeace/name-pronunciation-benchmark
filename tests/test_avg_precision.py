"""Tests for average precision (PR-AUC)."""
import pytest

from ttsbench.stats import average_precision

from avg_precision import analyse, render_markdown


def test_perfect_ranking_gives_ap_one():
    scores = [0.9, 0.8, 0.7, 0.2, 0.1]
    labels = [1, 1, 1, 0, 0]
    got = average_precision(scores, labels)
    assert got["average_precision"] == pytest.approx(1.0, abs=1e-12)
    assert got["baseline"] == pytest.approx(3 / 5)


def test_known_small_example():
    # ranking: scores desc -> labels [1,0,1]; P@1=1,R=0.5; at the 0 precision 0.5;
    # at second 1: P=2/3,R=1 -> AP = 1*0.5 + (2/3)*0.5 = 0.8333...
    scores = [0.9, 0.5, 0.3]
    labels = [1, 0, 1]
    got = average_precision(scores, labels)
    assert got["average_precision"] == pytest.approx(0.5 + (2 / 3) * 0.5, abs=1e-9)


def test_baseline_equals_prevalence_for_random_like():
    scores = [0.5] * 10          # no ranking signal
    labels = [1, 0] * 5
    got = average_precision(scores, labels)
    assert got["baseline"] == pytest.approx(0.5)


def test_no_positives_returns_safe():
    got = average_precision([0.1, 0.2, 0.3], [0, 0, 0])
    assert got["average_precision"] == 0.0 and got["n_pos"] == 0


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": round(0.005 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.3 + 0.01 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.4 + 0.01 * i, 3)} for i in range(30)]
    )
    rows = [{"language": r["language"], "cer": str(r["cer"])} for r in rows]
    res = analyse(rows)
    assert res["n_african"] == 60 and res["n_english"] == 20
    # clean separation -> both framings well above their prevalence baselines
    assert res["english"]["lift"] > 2.0
    assert res["african"]["average_precision"] > res["african"]["baseline"]
    md = render_markdown(res)
    assert "average precision" in md and "not a causal\nclaim" not in md and "causal claim" in md
