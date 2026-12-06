"""Tests for the ROC / AUC origin-classifier view (roc_origin.py)."""
import pytest

from ttsbench.stats import (probability_of_superiority, roc_auc, roc_curve,
                            youden_threshold)

from roc_origin import analyse, render_figure, render_markdown


def test_auc_equals_probability_of_superiority():
    # The AUC of a score separating two groups IS the common-language effect
    # size, ties at 0.5. The two code paths must agree exactly.
    afr = [0.6, 0.7, 0.3, 0.9, 0.5]
    eng = [0.0, 0.1, 0.3, 0.2]            # a tie at 0.3 exercises the 0.5 rule
    assert roc_auc(afr, eng) == pytest.approx(probability_of_superiority(afr, eng))


def test_perfect_separation_gives_auc_one():
    assert roc_auc([0.5, 0.6, 0.7], [0.0, 0.1, 0.2]) == pytest.approx(1.0)


def test_identical_groups_give_auc_half():
    same = [0.2, 0.3, 0.4, 0.5]
    assert roc_auc(same, list(same)) == pytest.approx(0.5)


def test_roc_curve_runs_corner_to_corner():
    pts = roc_curve([0.4, 0.6, 0.8], [0.0, 0.2])
    assert (pts[0]["fpr"], pts[0]["tpr"]) == (0.0, 0.0)
    assert (pts[-1]["fpr"], pts[-1]["tpr"]) == pytest.approx((1.0, 1.0))
    # Both rates are non-decreasing as the threshold drops.
    assert all(b["fpr"] >= a["fpr"] for a, b in zip(pts, pts[1:]))
    assert all(b["tpr"] >= a["tpr"] for a, b in zip(pts, pts[1:]))


def test_youden_threshold_separates_cleanly():
    afr = [0.3, 0.4, 0.5, 0.6]
    eng = [0.0, 0.0, 0.1, 0.1]
    y = youden_threshold(afr, eng)
    # A cutoff in the gap (0.1, 0.3] catches every African name with no English
    # false positives, so J = 1 at a threshold within that band.
    assert y["youden_j"] == pytest.approx(1.0)
    assert 0.1 < y["threshold"] <= 0.3
    assert y["tpr"] == pytest.approx(1.0) and y["fpr"] == pytest.approx(0.0)


def test_degenerate_inputs_do_not_crash():
    assert youden_threshold([], [])["youden_j"] == 0.0
    assert roc_auc([], [0.1]) == 0.0 or isinstance(roc_auc([], [0.1]), float)


def test_analyse_and_render(tmp_path):
    afr = [0.3, 0.5, 0.7, 0.2, 0.6]
    eng = [0.0, 0.1, 0.0, 0.05]
    res = analyse(afr, eng)
    assert res["auc"] == pytest.approx(res["prob_superiority"])
    assert render_figure(res, tmp_path / "roc.png").exists()
    assert "AUC" in render_markdown(res)
