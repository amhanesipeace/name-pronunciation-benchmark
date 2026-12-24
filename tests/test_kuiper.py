"""Tests for the two-sample Kuiper test (V = D+ + D-)."""
import pytest
from scipy.stats import ks_2samp

from ttsbench.stats import kuiper_two_sample

from kuiper import analyse, render_markdown


def test_v_equals_ks_d_when_no_crossing():
    # b strictly below a -> the two CDFs never cross -> D+ = 0, V = KS D.
    a = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    b = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    got = kuiper_two_sample(a, b)
    assert got["d_plus"] == pytest.approx(0.0, abs=1e-12)
    ks = ks_2samp(a, b)
    assert got["statistic"] == pytest.approx(float(ks.statistic), abs=1e-9)
    assert got["p"] < 0.05


def test_v_exceeds_ks_d_when_crossing():
    # a sits at both the low and high ends, b in the middle -> the CDFs cross, so
    # both D+ and D- are positive and V exceeds the single-sided KS D.
    a = [0.0, 0.1, 0.2, 0.8, 0.9, 1.0]
    b = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
    got = kuiper_two_sample(a, b)
    ks = ks_2samp(a, b)
    assert got["d_plus"] > 0.0 and got["d_minus"] > 0.0
    assert got["statistic"] > float(ks.statistic) + 1e-9
    assert got["statistic"] == pytest.approx(got["d_plus"] + got["d_minus"], abs=1e-12)


def test_identical_samples_give_zero_v_and_large_p():
    a = [0.1, 0.2, 0.3, 0.4, 0.5]
    got = kuiper_two_sample(a, list(a))
    assert got["statistic"] == pytest.approx(0.0, abs=1e-12)
    assert got["p"] > 0.5


def test_empty_group_returns_safely():
    got = kuiper_two_sample([], [0.1, 0.2])
    assert got["p"] == 1.0 and got["statistic"] == 0.0


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": round(0.004 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.3 + 0.01 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.4 + 0.01 * i, 3)} for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["d_plus"] == pytest.approx(0.0, abs=1e-12)   # one-directional here
    md = render_markdown(res)
    assert "one direction" in md and "not a causal claim" in md
