"""Tests for the per-group normality report (matched against SciPy)."""
import pytest
from scipy.stats import normaltest, shapiro, skew

from ttsbench.stats import normality_report

from normality import analyse, render_markdown


def test_matches_scipy():
    x = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 1.5]
    got = normality_report(x)
    w, pw = shapiro(x)
    k2, pk = normaltest(x)
    assert got["shapiro_w"] == pytest.approx(float(w), rel=1e-9)
    assert got["shapiro_p"] == pytest.approx(float(pw), rel=1e-9)
    assert got["dagostino_p"] == pytest.approx(float(pk), rel=1e-9)
    assert got["skew"] == pytest.approx(float(skew(x)), abs=1e-9)


def test_spike_is_far_from_normal():
    spike = [0.0] * 19 + [1.0]          # a near-degenerate zero spike
    got = normality_report(spike)
    assert got["shapiro_p"] < 0.01
    assert got["skew"] > 2.0            # strong right skew


def test_small_sample_has_no_dagostino():
    got = normality_report([0.1, 0.2, 0.3, 0.4, 0.5])   # n < 8
    assert got["dagostino_p"] is None and got["dagostino_k2"] is None
    assert got["shapiro_w"] is not None


def test_too_small_returns_safe_nones():
    got = normality_report([0.1, 0.2])
    assert got["shapiro_w"] is None and got["n"] == 2


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": "0.0"} for _ in range(19)]
        + [{"language": "english", "cer": "0.4"}]
        + [{"language": "yoruba", "cer": round(0.1 + 0.02 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.2 + 0.02 * i, 3)} for i in range(30)]
    )
    # cer values must be strings like the real CSV for float() in analyse
    rows = [{"language": r["language"], "cer": str(r["cer"])} for r in rows]
    res = analyse(rows)
    assert "english" in res and "african" in res
    assert res["english"]["n"] == 20 and res["african"]["n"] == 60
    md = render_markdown(res)
    assert "Shapiro" in md and "not a causal claim" in md
