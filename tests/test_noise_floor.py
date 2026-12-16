"""Tests for the measurement noise-floor framing."""
import math

import pytest

from ttsbench.stats import noise_floor

from noise_floor import analyse, render_markdown


def test_zero_gap_gives_zero_snr():
    out = noise_floor([1.0, 1.0, 1.0, 1.0], [1.0, 0.9, 1.1, 1.0])
    assert out["gap"] == pytest.approx(0.0, abs=1e-9)
    assert out["snr"] == pytest.approx(0.0, abs=1e-9)


def test_snr_is_gap_over_floor_sd():
    floor = [0.0, 0.1, 0.2, 0.3, 0.4]        # mean 0.2
    signal = [1.2, 1.2, 1.2, 1.2]            # mean 1.2
    out = noise_floor(signal, floor)
    import statistics
    assert out["snr"] == pytest.approx((1.2 - 0.2) / statistics.stdev(floor))


def test_counts_above_floor():
    floor = [0.0, 0.0, 0.0, 0.0, 0.1]        # max 0.1
    signal = [0.05, 0.2, 0.3, 0.4]           # one within floor p95, three above max
    out = noise_floor(signal, floor)
    assert out["frac_above_max"] == pytest.approx(3 / 4)
    assert out["frac_within_floor"] + out["frac_above_p95"] == pytest.approx(1.0)


def test_constant_floor_gives_infinite_snr():
    out = noise_floor([1.0, 2.0], [0.0, 0.0, 0.0])
    assert math.isinf(out["snr"])


def test_degenerate_inputs():
    assert noise_floor([1.0], [0.0])["snr"] == 0.0        # floor n < 2
    assert noise_floor([], [0.0, 0.1])["snr"] == 0.0      # empty signal


def test_analyse_and_prose_on_synthetic_gap():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0 if i % 10 else 0.03}
         for i in range(20)]
        + [{"name": f"A{i}", "language": "igbo", "cer": 0.3 + (i % 4) * 0.1}
           for i in range(40)]
    )
    res = analyse(rows)
    assert res["n_african"] == 40 and res["n_english"] == 20
    assert res["floor"]["snr"] > 1.0
    assert res["floor"]["frac_above_max"] > 0.5
    md = render_markdown(res)
    assert "noise floor" in md and "construct-validity" in md
