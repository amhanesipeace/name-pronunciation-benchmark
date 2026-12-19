"""Tests for the quadratic-EDF two-sample tests (Cramér–von Mises, Anderson–Darling)."""
import pytest
from scipy.stats import cramervonmises_2samp

from ttsbench.stats import (anderson_darling_2sample, anderson_darling_test,
                            cramer_von_mises_2sample, cramer_von_mises_test)

from quadratic_edf import analyse, render_markdown


def test_cvm_matches_scipy_statistic():
    a = [1.0, 2.0, 3.0, 7.0, 9.0, 11.0]
    b = [4.0, 5.0, 6.0, 8.0, 10.0]
    assert cramer_von_mises_2sample(a, b) == pytest.approx(
        float(cramervonmises_2samp(a, b).statistic), abs=1e-9)


def test_cvm_matches_scipy_with_ties():
    a = [0.0, 0.0, 0.1, 0.2, 0.2, 0.5]
    b = [0.0, 0.3, 0.3, 0.6, 0.9]
    assert cramer_von_mises_2sample(a, b) == pytest.approx(
        float(cramervonmises_2samp(a, b).statistic), abs=1e-9)


def test_statistics_zero_on_empty():
    assert cramer_von_mises_2sample([], [1.0]) == 0.0
    assert anderson_darling_2sample([1.0], []) == 0.0


def test_ad_grows_with_separation():
    base = [0.0, 0.1, 0.2, 0.3, 0.4]
    near = [0.05, 0.15, 0.25, 0.35, 0.45]
    far = [1.0, 1.1, 1.2, 1.3, 1.4]
    assert anderson_darling_2sample(base, far) > anderson_darling_2sample(base, near)


def test_permutation_detects_a_clear_difference():
    a = [0.0] * 10 + [0.05] * 10
    b = [0.8, 0.9, 1.0, 1.1, 1.2] * 4
    cvm = cramer_von_mises_test(a, b, n_perm=2000, seed=0)
    ad = anderson_darling_test(a, b, n_perm=2000, seed=0)
    assert cvm["p"] < 0.01 and ad["p"] < 0.01


def test_permutation_seeded_reproducible():
    a = [0.1, 0.2, 0.3, 0.4, 0.5]
    b = [0.2, 0.4, 0.6, 0.8, 1.0]
    x = cramer_von_mises_test(a, b, n_perm=1000, seed=3)
    y = cramer_von_mises_test(a, b, n_perm=1000, seed=3)
    assert x["p"] == y["p"] and x["stat"] == y["stat"]


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": 0.0} for _ in range(20)]
        + [{"language": "yoruba", "cer": 0.6} for _ in range(30)]
        + [{"language": "hausa", "cer": 0.4} for _ in range(30)]
    )
    res = analyse(rows, n_perm=2000)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["cvm"]["p"] < 0.01 and res["ad"]["p"] < 0.01
    md = render_markdown(res)
    assert "Cramér–von Mises" in md and "not a causal claim" in md
