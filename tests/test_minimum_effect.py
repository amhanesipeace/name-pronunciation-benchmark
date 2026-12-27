"""Tests for the minimum-effect (relevance) test."""
import pytest

from ttsbench.stats import minimum_effect_test

from minimum_effect import analyse, render_markdown


def test_large_gap_beats_trivial_thresholds():
    afr = [0.3 + 0.01 * i for i in range(30)]      # mean ~0.445
    eng = [0.0 + 0.002 * i for i in range(20)]     # mean ~0.019
    res = minimum_effect_test(afr, eng, deltas=(0.05, 0.1, 0.2), n_boot=2000)
    assert res["observed_gap"] > 0.3
    assert res["p_by_delta"][0.2] < 0.05           # exceeds a 0.20 trivial bar
    assert res["threshold_95"] > 0.2               # 95% lower bound well above trivial


def test_small_gap_does_not_beat_a_large_threshold():
    afr = [0.10 + 0.001 * i for i in range(30)]    # mean ~0.1145
    eng = [0.09 + 0.001 * i for i in range(20)]    # mean ~0.0995
    res = minimum_effect_test(afr, eng, deltas=(0.20,), n_boot=2000)
    # the ~0.015 gap is nowhere near 0.20, so H0: gap<=0.20 is not rejected
    assert res["p_by_delta"][0.20] > 0.5


def test_seeded_reproducible_and_p_never_zero():
    afr = [0.4, 0.5, 0.6, 0.7, 0.8]
    eng = [0.0, 0.1, 0.2, 0.3]
    r1 = minimum_effect_test(afr, eng, deltas=(0.1,), n_boot=1000, seed=0)
    r2 = minimum_effect_test(afr, eng, deltas=(0.1,), n_boot=1000, seed=0)
    assert r1["p_by_delta"][0.1] == r2["p_by_delta"][0.1]
    assert 0.0 < r1["p_by_delta"][0.1] <= 1.0


def test_empty_group_returns_safely():
    res = minimum_effect_test([], [0.1, 0.2], deltas=(0.1,))
    assert res["n_boot"] == 0 and res["p_by_delta"][0.1] == 1.0


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": round(0.002 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.3 + 0.01 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.35 + 0.01 * i, 3)} for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["threshold_95"] > 0.2
    md = render_markdown(res)
    assert "minimum-effect" in md and "not a causal" in md
