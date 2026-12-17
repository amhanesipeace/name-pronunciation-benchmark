"""Tests for the conjugate Beta-Binomial recovery-gap posterior."""
import pytest

from ttsbench.stats import beta_binomial_recovery

from bayesian_recovery import analyse, render_markdown


def test_posterior_means_shrink_toward_the_prior():
    # 20/20 -> Beta(21,1), mean 21/22; 0/20 -> Beta(1,21), mean 1/22.
    out = beta_binomial_recovery(0, 20, 20, 20, n_draws=40000, seed=0)
    assert out["p_better_mean"] == pytest.approx(21 / 22, abs=0.01)
    assert out["p_worse_mean"] == pytest.approx(1 / 22, abs=0.01)


def test_clear_gap_is_certain_and_positive():
    out = beta_binomial_recovery(5, 60, 19, 20, n_draws=40000, seed=0)
    assert out["prob_worse_lower"] > 0.99
    assert out["gap_lo"] > 0 and out["gap_hi"] > out["gap_lo"]


def test_equal_rates_give_symmetric_uncertainty():
    out = beta_binomial_recovery(10, 20, 10, 20, n_draws=40000, seed=0)
    assert out["gap_mean"] == pytest.approx(0.0, abs=0.02)
    assert out["prob_worse_lower"] == pytest.approx(0.5, abs=0.03)


def test_rate_ratio_tracks_the_point_estimate():
    out = beta_binomial_recovery(15, 60, 20, 20, n_draws=40000, seed=0)
    # ~ (15/60) / (20/20) = 0.25, pulled slightly by the prior.
    assert 0.2 < out["ratio_mean"] < 0.4


def test_seeded_reproducible():
    a = beta_binomial_recovery(17, 60, 20, 20, n_draws=20000, seed=7)
    b = beta_binomial_recovery(17, 60, 20, 20, n_draws=20000, seed=7)
    assert a["gap_mean"] == b["gap_mean"]


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": 0.0, "exact_match": "1"} for _ in range(20)]
        + [{"language": "yoruba", "cer": 0.5, "exact_match": "0"} for _ in range(40)]
        + [{"language": "igbo", "cer": 0.05, "exact_match": "0"} for _ in range(5)]
    )
    res = analyse(rows, n_draws=20000)
    assert res["rec_english"] == 20 and res["n_english"] == 20
    assert res["rec_african"] == 5 and res["n_african"] == 45
    assert res["post"]["gap_lo"] > 0
    md = render_markdown(res)
    assert "credible interval" in md and "not a causal claim" in md
