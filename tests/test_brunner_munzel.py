"""Tests for the Brunner–Munzel test (matched against SciPy)."""
import pytest
from scipy.stats import brunnermunzel

from ttsbench.stats import brunner_munzel, probability_of_superiority

from brunner_munzel import analyse, render_markdown


def test_statistic_and_p_match_scipy():
    x = [0.0, 0.1, 0.1, 0.3, 0.5, 0.9, 1.0, 1.2]
    y = [0.0, 0.0, 0.0, 0.05, 0.1, 0.2]
    got = brunner_munzel(x, y)
    sp = brunnermunzel(x, y)
    assert got["statistic"] == pytest.approx(float(sp.statistic), abs=1e-9)
    assert got["p_two_sided"] == pytest.approx(float(sp.pvalue), rel=1e-9)


def test_one_sided_p_matches_scipy():
    x = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    y = [0.0, 0.1, 0.2, 0.3, 0.4]
    got = brunner_munzel(x, y)
    g = brunnermunzel(x, y, alternative="greater")
    assert got["p_greater"] == pytest.approx(float(g.pvalue), rel=1e-9)


def test_relative_effect_equals_probability_of_superiority():
    x = [0.1, 0.3, 0.5, 0.7, 0.9]
    y = [0.0, 0.2, 0.4, 0.6]
    got = brunner_munzel(x, y)
    assert got["relative_effect"] == pytest.approx(
        probability_of_superiority(x, y), abs=1e-9)


def test_ci_brackets_the_estimate_within_unit_interval():
    x = [0.2, 0.4, 0.6, 0.8, 1.0]
    y = [0.0, 0.1, 0.2, 0.3]
    got = brunner_munzel(x, y)
    assert got["ci_lo"] <= got["relative_effect"] <= got["ci_hi"]
    assert 0.0 <= got["ci_lo"] and got["ci_hi"] <= 1.0


def test_degenerate_small_group_returns_safely():
    got = brunner_munzel([0.5], [0.1, 0.2, 0.3])
    assert got["p_two_sided"] == 1.0 and got["relative_effect"] == 0.5


def test_analyse_and_prose_on_synthetic_rows():
    # Needs within-group spread (overlap) so the placement variance is non-degenerate,
    # as the real committed data is; perfectly separated tied groups are undefined.
    rows = (
        [{"language": "english", "cer": round(0.01 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.2 + 0.02 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.1 + 0.02 * i, 3)} for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["relative_effect"] > 0.5 and res["ci_lo"] > 0.5
    md = render_markdown(res)
    assert "relative effect" in md and "not a causal claim" in md
