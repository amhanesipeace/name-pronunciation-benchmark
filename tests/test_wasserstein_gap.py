"""Tests for the 1-Wasserstein (earth-mover) distance and its script."""
import pytest

from ttsbench.stats import wasserstein1, wasserstein_permutation

from wasserstein_gap import analyse, render_markdown


def test_identical_samples_have_zero_distance():
    out = wasserstein1([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert out["w1"] == pytest.approx(0.0)
    assert out["signed"] == pytest.approx(0.0)


def test_signed_area_equals_mean_gap():
    a = [0.5, 0.7, 0.9, 1.0]
    b = [0.0, 0.1, 0.2, 0.3]
    out = wasserstein1(a, b)
    assert out["signed"] == pytest.approx(sum(a) / len(a) - sum(b) / len(b))


def test_clean_shift_has_w1_equal_to_mean_gap_and_no_excess():
    # a lies entirely above b -> first-order dominance, no crossing.
    a = [2.0, 3.0, 4.0]
    b = [0.0, 0.5, 1.0]
    out = wasserstein1(a, b)
    assert out["w1"] == pytest.approx(abs(out["signed"]))
    assert out["excess"] == pytest.approx(0.0, abs=1e-9)
    assert out["favourable"] == pytest.approx(0.0, abs=1e-9)


def test_crossing_distributions_make_w1_exceed_the_mean_gap():
    # Symmetric spread around a shared mean -> mean gap ~0 but mass is displaced.
    a = [0.0, 0.0, 4.0, 4.0]      # mean 2, wide
    b = [2.0, 2.0, 2.0, 2.0]      # mean 2, tight
    out = wasserstein1(a, b)
    assert abs(out["signed"]) < 1e-9
    assert out["w1"] > 0.5
    assert out["excess"] == pytest.approx(out["w1"], abs=1e-9)


def test_distance_is_symmetric_in_magnitude():
    a = [0.1, 0.4, 0.9]
    b = [0.0, 0.2, 0.3]
    assert wasserstein1(a, b)["w1"] == pytest.approx(wasserstein1(b, a)["w1"])


def test_permutation_detects_a_real_shift():
    a = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    perm = wasserstein_permutation(a, b, n_perm=2000, seed=0)
    assert perm["p"] < 0.01
    assert perm["w1"] > 0.0


def test_degenerate_inputs():
    assert wasserstein1([], [1.0])["w1"] == 0.0
    perm = wasserstein_permutation([], [1.0], n_perm=100, seed=0)
    assert perm["p"] == 1.0 and perm["n_perm"] == 0


def test_analyse_and_prose_on_synthetic_gap():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0} for i in range(20)]
        + [{"name": f"A{i}", "language": "yoruba", "cer": 0.3 + (i % 5) * 0.05}
           for i in range(40)]
    )
    res = analyse(rows, n_perm=2000)
    assert res["n_african"] == 40 and res["n_english"] == 20
    assert res["emd"]["w1"] > 0.2
    # Clean dominance here -> W1 equals the mean gap.
    assert res["emd"]["excess"] == pytest.approx(0.0, abs=1e-9)
    md = render_markdown(res)
    assert "earth-mover" in md and "faithful" in md
