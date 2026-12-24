"""Tests for the point-biserial correlation (matched against SciPy)."""
import math

import pytest
from scipy.stats import pointbiserialr

from ttsbench.stats import point_biserial

from point_biserial import analyse, render_markdown


def test_matches_scipy():
    binary = [0, 0, 0, 1, 1, 1, 1, 0, 1, 0]
    values = [0.0, 0.1, 0.05, 0.9, 1.0, 0.7, 0.8, 0.02, 0.6, 0.0]
    got = point_biserial(binary, values)
    r, p = pointbiserialr(binary, values)
    assert got["r"] == pytest.approx(float(r), abs=1e-12)
    assert got["p"] == pytest.approx(float(p), rel=1e-9)
    assert got["r_squared"] == pytest.approx(float(r) ** 2, abs=1e-12)


def test_positive_r_when_label_1_has_higher_values():
    binary = [0, 0, 0, 0, 1, 1, 1, 1]
    values = [0.0, 0.1, 0.0, 0.05, 0.8, 0.9, 1.0, 0.7]
    got = point_biserial(binary, values)
    assert got["r"] > 0.0 and 0.0 <= got["r_squared"] <= 1.0


def test_degenerate_single_class_returns_safely():
    got = point_biserial([1, 1, 1, 1], [0.1, 0.2, 0.3, 0.4])
    assert got["r"] == 0.0 and got["p"] == 1.0


def test_r_squared_is_r_squared():
    binary = [0, 1, 0, 1, 0, 1]
    values = [0.1, 0.5, 0.2, 0.6, 0.15, 0.55]
    got = point_biserial(binary, values)
    assert got["r_squared"] == pytest.approx(got["r"] ** 2, abs=1e-12)
    assert not math.isnan(got["r"])


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"language": "english", "cer": round(0.005 * i, 3)} for i in range(20)]
        + [{"language": "yoruba", "cer": round(0.3 + 0.01 * i, 3)} for i in range(30)]
        + [{"language": "igbo", "cer": round(0.35 + 0.01 * i, 3)} for i in range(30)]
    )
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    assert res["r"] > 0.0
    md = render_markdown(res)
    assert "point-biserial" in md and "not variance *caused*" in md
