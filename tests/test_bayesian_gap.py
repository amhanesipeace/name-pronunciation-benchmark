"""Tests for the Bayesian-bootstrap posteriors in ttsbench.stats."""
import random
from statistics import mean

from ttsbench.stats import (_dirichlet_weights, bayesian_bootstrap,
                            bayesian_gap_posterior, mean_gap_ci)


def test_dirichlet_weights_form_a_distribution():
    rng = random.Random(0)
    w = _dirichlet_weights(rng, 5)
    assert len(w) == 5
    assert all(x >= 0 for x in w)
    assert abs(sum(w) - 1.0) < 1e-12


def test_bayesian_bootstrap_is_reproducible_with_seed():
    pools = ([0.2, 0.4, 0.6, 0.8], [0.0, 0.1, 0.2])
    stat = lambda p, w: sum(v * x for v, x in zip(p[0], w[0]))
    d1 = bayesian_bootstrap(stat, pools, n_draws=300, seed=5)
    d2 = bayesian_bootstrap(stat, pools, n_draws=300, seed=5)
    assert d1 == d2
    d3 = bayesian_bootstrap(stat, pools, n_draws=300, seed=6)
    assert d3 != d1                      # a different seed moves the posterior


def test_posterior_brackets_a_clear_positive_gap():
    afr = [0.6, 0.7, 0.8, 0.9, 0.75, 0.85]
    eng = [0.0, 0.0, 0.05, 0.0, 0.1]
    post = bayesian_gap_posterior(afr, eng, n_draws=2000, seed=0)
    g = post["mean_gap"]
    assert g["lo"] <= g["point"] <= g["hi"]
    assert g["lo"] > 0.0                 # a real positive gap
    assert g["p_beyond_null"] > 0.99     # posterior is almost all positive


def test_posterior_credible_interval_tracks_percentile_bootstrap():
    # With a flat prior the Bayesian-bootstrap credible interval and the
    # percentile bootstrap CI should land in nearly the same place.
    afr = [0.3, 0.5, 0.6, 0.8, 0.9, 0.4, 0.7]
    eng = [0.0, 0.1, 0.0, 0.2, 0.05]
    bayes = bayesian_gap_posterior(afr, eng, n_draws=3000, seed=0)["mean_gap"]
    freq = mean_gap_ci(afr, eng, n_boot=3000, seed=0)
    assert abs(bayes["lo"] - freq["lo"]) < 0.05
    assert abs(bayes["hi"] - freq["hi"]) < 0.05


def test_identical_groups_give_a_centred_gap_posterior():
    # No real difference: the gap posterior straddles zero and the posterior
    # probability of a positive gap is near one-half (not pinned at 0 or 1).
    same = [0.2, 0.3, 0.25, 0.35, 0.28, 0.22]
    post = bayesian_gap_posterior(same, list(same), n_draws=2000, seed=0)
    g = post["mean_gap"]
    assert g["lo"] < 0.0 < g["hi"]
    assert 0.3 < g["p_beyond_null"] < 0.7


def test_probability_of_superiority_posterior_uses_half_as_null():
    afr = [0.5, 0.6, 0.7, 0.8]
    eng = [0.0, 0.1, 0.2]
    s = bayesian_gap_posterior(afr, eng, n_draws=1500, seed=0)["prob_superiority"]
    assert s["null"] == 0.5
    assert 0.0 <= s["lo"] <= s["point"] <= s["hi"] <= 1.0
    assert s["p_beyond_null"] > 0.9      # PS sits above 0.5 with high probability


def test_posterior_is_none_without_both_groups():
    assert bayesian_gap_posterior([], [0.1, 0.2]) is None
    assert bayesian_gap_posterior([0.5], []) is None
