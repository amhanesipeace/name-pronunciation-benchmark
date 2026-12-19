"""Tests for the overlap descriptors (OVL + Cohen's U3)."""
import pytest

from ttsbench.stats import cohens_u3, overlapping_coefficient

from overlap import analyse, render_markdown


def test_identical_samples_fully_overlap():
    x = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert overlapping_coefficient(x, x, bins=10) == pytest.approx(1.0)


def test_disjoint_samples_do_not_overlap():
    a = [0.0, 0.0, 0.05, 0.1]
    b = [0.9, 0.95, 1.0, 1.0]
    assert overlapping_coefficient(a, b, bins=20) == pytest.approx(0.0)


def test_ovl_is_symmetric():
    a = [0.0, 0.1, 0.2, 0.3, 0.4]
    b = [0.2, 0.3, 0.4, 0.5, 0.6]
    assert overlapping_coefficient(a, b, bins=12) == pytest.approx(
        overlapping_coefficient(b, a, bins=12))


def test_ovl_empty_is_zero():
    assert overlapping_coefficient([], [0.1], bins=10) == 0.0


def test_u3_half_when_split_at_reference_median():
    ref = [0.0, 0.2, 0.4, 0.6]  # median 0.3
    vals = [0.1, 0.2, 0.4, 0.5]  # two above 0.3, two below
    assert cohens_u3(vals, ref) == pytest.approx(0.5)


def test_u3_all_above_reference():
    ref = [0.0, 0.0, 0.0, 0.0]
    vals = [0.3, 0.4, 0.5]
    assert cohens_u3(vals, ref) == pytest.approx(1.0)


def test_analyse_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": 0.0} for _ in range(20)]
        + [{"language": "yoruba", "cer": 0.6} for _ in range(30)]
        + [{"language": "igbo", "cer": 0.0} for _ in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # Half the African names sit at 0 (overlapping English), half far away.
    assert 0.0 < res["ovl"] < 1.0
    assert res["u3"] == pytest.approx(0.5, abs=0.01)
    assert res["ovl_min"] <= res["ovl"] <= res["ovl_max"]
    md = render_markdown(res)
    assert "overlapping coefficient" in md and "not a new claim" in md
