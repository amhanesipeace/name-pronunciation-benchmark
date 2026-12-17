"""Tests for the Bland-Altman metric-agreement analysis."""
import pytest

from ttsbench.stats import bland_altman

from bland_altman import analyse, render_markdown


def test_identical_measurements_have_zero_bias_and_tight_loa():
    a = [0.1, 0.2, 0.3, 0.4]
    ba = bland_altman(a, list(a))
    assert ba["bias"] == pytest.approx(0.0)
    assert ba["sd_diff"] == pytest.approx(0.0)
    assert ba["loa_lower"] == pytest.approx(0.0)
    assert ba["loa_upper"] == pytest.approx(0.0)


def test_constant_offset_is_pure_bias():
    a = [1.0, 2.0, 3.0, 4.0]
    b = [0.0, 1.0, 2.0, 3.0]      # a is exactly 1.0 higher everywhere
    ba = bland_altman(a, b)
    assert ba["bias"] == pytest.approx(1.0)
    assert ba["sd_diff"] == pytest.approx(0.0)
    assert ba["prop_bias_r"] == pytest.approx(0.0)       # no proportional drift


def test_proportional_bias_is_detected():
    # difference grows with magnitude -> positive difference-vs-mean correlation.
    a = [0.0, 0.2, 0.6, 1.2]
    b = [0.0, 0.1, 0.3, 0.6]
    ba = bland_altman(a, b)
    assert ba["prop_bias_r"] > 0.9
    assert ba["prop_bias_slope"] > 0.0


def test_limits_of_agreement_bracket_the_differences():
    a = [0.0, 0.3, 0.5, 0.9, 0.2]
    b = [0.0, 0.1, 0.4, 0.4, 0.3]
    ba = bland_altman(a, b)
    assert ba["loa_lower"] < ba["bias"] < ba["loa_upper"]
    assert ba["within_loa"] >= len(a) - 1


def test_degenerate_inputs():
    assert bland_altman([1.0], [1.0])["sd_diff"] == 0.0
    assert bland_altman([1.0, 2.0], [1.0])["n"] == 2        # mismatched lengths


def test_analyse_and_prose_on_synthetic_rows():
    rows = (
        [{"id": f"e{i}", "language": "english", "cer": 0.0, "jw": 0.0}
         for i in range(10)]
        + [{"id": f"a{i}", "language": "yoruba", "cer": 0.4 + 0.02 * i,
            "jw": 0.2 + 0.01 * i} for i in range(20)]
    )
    res = analyse(rows)
    assert res["n_english"] == 10 and res["n_african"] == 20
    # Agreement is tight on English (both ~0) and looser on African.
    assert res["english"]["bias"] == pytest.approx(0.0)
    assert res["african"]["bias"] > res["english"]["bias"]
    md = render_markdown(res)
    assert "limits of agreement" in md and "caveat" in md
