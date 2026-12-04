"""Tests for the bootstrap confidence intervals in ttsbench.stats."""
from statistics import mean

import pytest

from ttsbench.stats import (_bca_endpoints, _percentile, bootstrap_ci,
                            cliffs_delta_ci, english_vs_african_ci, mean_gap_ci,
                            per_language_vs_english)


def test_percentile_endpoints_and_midpoint():
    vals = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert _percentile(vals, 0.0) == 0.0
    assert _percentile(vals, 1.0) == 4.0
    assert _percentile(vals, 0.5) == 2.0


def test_percentile_interpolates():
    assert _percentile([0.0, 10.0], 0.25) == 2.5


def test_bootstrap_is_reproducible_with_seed():
    a, b = [1.0, 2.0, 3.0, 4.0], [0.0, 0.5, 1.0]
    f = lambda x, y: mean(x) - mean(y)
    r1 = bootstrap_ci(f, (a, b), n_boot=500, seed=42)
    r2 = bootstrap_ci(f, (a, b), n_boot=500, seed=42)
    assert r1 == r2
    # A different seed should (almost surely) move the interval.
    r3 = bootstrap_ci(f, (a, b), n_boot=500, seed=7)
    assert (r3["lo"], r3["hi"]) != (r1["lo"], r1["hi"])


def test_ci_brackets_the_point_estimate():
    a, b = [0.3, 0.4, 0.5, 0.6, 0.7], [0.0, 0.1, 0.2]
    r = mean_gap_ci(a, b, n_boot=1000, seed=0)
    assert r["lo"] <= r["point"] <= r["hi"]


def test_clear_gap_ci_excludes_zero():
    # African names much worse than English -> CI for the gap stays positive.
    afr = [0.6, 0.7, 0.8, 0.9, 0.75, 0.85]
    eng = [0.0, 0.0, 0.05, 0.0, 0.1]
    r = mean_gap_ci(afr, eng, n_boot=2000, seed=0)
    assert r["lo"] > 0.0


def test_no_difference_ci_includes_zero():
    same = [0.2, 0.3, 0.25, 0.35, 0.28]
    r = mean_gap_ci(same, list(same), n_boot=2000, seed=0)
    assert r["lo"] <= 0.0 <= r["hi"]


def test_cliffs_delta_ci_bounds():
    afr = [0.6, 0.7, 0.8, 0.9]
    eng = [0.0, 0.1, 0.2]
    r = cliffs_delta_ci(afr, eng, n_boot=1000, seed=0)
    assert -1.0 <= r["lo"] <= r["point"] <= r["hi"] <= 1.0
    assert r["lo"] > 0.0  # clearly positive effect


def test_empty_sample_returns_degenerate_interval():
    r = bootstrap_ci(lambda x, y: mean(x) - mean(y) if x and y else 0.0,
                     ([1.0, 2.0], []), n_boot=100, seed=0)
    assert r["n_boot"] == 0
    assert r["lo"] == r["hi"] == r["point"]


def test_method_tag_defaults_to_percentile():
    r = bootstrap_ci(lambda x: mean(x), ([0.1, 0.2, 0.3, 0.4],), n_boot=200, seed=0)
    assert r["method"] == "percentile"


def test_bca_brackets_point_and_is_tagged():
    afr = [0.6, 0.7, 0.8, 0.9, 0.75, 0.85]
    eng = [0.0, 0.0, 0.05, 0.0, 0.1]
    r = mean_gap_ci(afr, eng, n_boot=2000, seed=0, method="bca")
    assert r["method"] == "bca"
    assert r["lo"] <= r["point"] <= r["hi"]
    assert r["lo"] > 0.0           # a real positive effect stays significant


def test_bca_and_percentile_share_the_point_and_se():
    # The two methods differ only in the interval; the estimate and the bootstrap
    # standard error (which meta-analysis weights by) are identical.
    afr = [0.3, 0.5, 0.6, 0.8, 0.9]
    eng = [0.0, 0.1, 0.0, 0.2]
    p = cliffs_delta_ci(afr, eng, n_boot=1500, seed=0, method="percentile")
    b = cliffs_delta_ci(afr, eng, n_boot=1500, seed=0, method="bca")
    assert b["point"] == p["point"]
    assert b["se"] == p["se"]


def test_bca_agrees_with_percentile_on_symmetric_data():
    import random
    rng = random.Random(3)
    a = [rng.gauss(0.0, 1.0) for _ in range(150)]
    b = [rng.gauss(0.0, 1.0) for _ in range(150)]
    f = lambda x, y: mean(x) - mean(y)
    p = bootstrap_ci(f, (a, b), n_boot=1500, seed=0, method="percentile")
    q = bootstrap_ci(f, (a, b), n_boot=1500, seed=0, method="bca")
    # No skew/bias to correct -> BCa should barely move the bounds.
    assert abs(q["lo"] - p["lo"]) < 0.05
    assert abs(q["hi"] - p["hi"]) < 0.05


def test_bca_is_reproducible_with_seed():
    afr = [0.4, 0.5, 0.6, 0.7, 0.8]
    eng = [0.0, 0.1, 0.2]
    r1 = mean_gap_ci(afr, eng, n_boot=800, seed=11, method="bca")
    r2 = mean_gap_ci(afr, eng, n_boot=800, seed=11, method="bca")
    assert (r1["lo"], r1["hi"]) == (r2["lo"], r2["hi"])


def test_identical_groups_give_a_zero_width_interval():
    # Every gap replicate is 0: z0 and a are both 0, so BCa reduces cleanly to the
    # zero-width percentile interval rather than returning NaN bounds.
    same = [0.2, 0.2, 0.2, 0.2]
    r = mean_gap_ci(same, list(same), n_boot=500, seed=0, method="bca")
    assert r["lo"] == r["hi"] == r["point"] == 0.0


def test_bca_endpoints_return_none_when_bias_correction_is_undefined():
    # z0 = Phi^-1(prop) is +/-inf when no replicate is below (or none above) the
    # point estimate, so the correction is not estimable and the caller must fall
    # back to the percentile interval.
    f = lambda a: 0.0
    assert _bca_endpoints(f, [[1.0]], 0.0, [0.1, 0.2, 0.3], 0.025) is None   # prop=0
    assert _bca_endpoints(f, [[1.0]], 1.0, [0.1, 0.2, 0.3], 0.025) is None   # prop=1


def test_bootstrap_ci_falls_back_to_percentile_when_bca_undefined(monkeypatch):
    # When the BCa correction is not estimable, bootstrap_ci must return the plain
    # percentile interval (tagged "percentile"), not NaN bounds.
    import ttsbench.stats as st
    monkeypatch.setattr(st, "_bca_endpoints", lambda *a, **k: None)
    xs = [0.1, 0.2, 0.3, 0.4, 0.5]
    r = st.bootstrap_ci(mean, (xs,), n_boot=300, seed=0, method="bca")
    p = st.bootstrap_ci(mean, (xs,), n_boot=300, seed=0, method="percentile")
    assert r["method"] == "percentile"
    assert (r["lo"], r["hi"]) == (p["lo"], p["hi"])


def test_english_vs_african_ci_from_rows():
    rows = (
        [{"language": "english", "cer": 0.0} for _ in range(5)]
        + [{"language": "yoruba", "cer": 0.6} for _ in range(5)]
    )
    ci = english_vs_african_ci(rows, n_boot=500, seed=0)
    assert ci is not None
    assert ci["gap_ci"]["lo"] > 0.0
    assert "cliffs_delta_ci" in ci
    # The probability-of-superiority CI is present and sits inside [0, 1];
    # with every African CER above every English one it is pinned near 1.
    ps = ci["prob_superiority_ci"]
    assert 0.0 <= ps["lo"] <= ps["hi"] <= 1.0
    assert ps["point"] == pytest.approx(1.0)


def test_english_vs_african_ci_needs_both_groups():
    rows = [{"language": "english", "cer": 0.0}]
    assert english_vs_african_ci(rows) is None


def test_per_language_ci_attaches_delta_interval():
    rows = (
        [{"language": "english", "cer": 0.0} for _ in range(6)]
        + [{"language": "yoruba", "cer": 0.6} for _ in range(6)]
        + [{"language": "igbo", "cer": 0.5} for _ in range(6)]
    )
    out = per_language_vs_english(rows, n_boot=300)
    assert {r["language"] for r in out} == {"yoruba", "igbo"}
    for r in out:
        assert r["delta_lo"] <= r["cliffs_delta"] <= r["delta_hi"]


def test_per_language_ci_can_be_skipped():
    rows = (
        [{"language": "english", "cer": 0.0} for _ in range(4)]
        + [{"language": "hausa", "cer": 0.6} for _ in range(4)]
    )
    out = per_language_vs_english(rows, ci=False)
    assert out and "delta_lo" not in out[0]
