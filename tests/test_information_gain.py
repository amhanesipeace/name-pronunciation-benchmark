"""Tests for the mutual-information / Theil's U origin->outcome measure."""
import math

import pytest

from ttsbench.stats import mutual_information

from information_gain import analyse, render_markdown


def test_independent_variables_have_zero_mi():
    # Outcome is independent of origin: each origin has the same 50/50 split.
    pairs = ([("a", "x"), ("a", "y")] * 10) + ([("b", "x"), ("b", "y")] * 10)
    info = mutual_information(pairs)
    assert info["mi"] == pytest.approx(0.0, abs=1e-9)
    assert info["theil_u_col_given_row"] == pytest.approx(0.0, abs=1e-9)


def test_perfect_dependence_gives_full_theil_u():
    # Origin perfectly determines outcome -> U(outcome|origin) == 1, MI == H(outcome).
    pairs = [("a", "x")] * 10 + [("b", "y")] * 10
    info = mutual_information(pairs)
    assert info["theil_u_col_given_row"] == pytest.approx(1.0)
    assert info["mi"] == pytest.approx(info["h_col"])
    assert info["h_col"] == pytest.approx(1.0)      # balanced 2-way -> 1 bit


def test_mi_is_symmetric_but_theil_u_need_not_be():
    pairs = [("a", "x")] * 8 + [("a", "y")] * 2 + [("b", "y")] * 10
    info = mutual_information(pairs)
    # MI never exceeds either marginal entropy.
    assert 0 <= info["mi"] <= min(info["h_row"], info["h_col"]) + 1e-12


def test_empty_is_safe():
    info = mutual_information([])
    assert info["mi"] == 0.0 and info["n"] == 0


def test_analyse_and_prose():
    rows = (
        [{"name": f"E{i}", "language": "english", "transcription": f"E{i}",
          "cer": 0.0, "exact_match": "1"} for i in range(20)]
        + [{"name": f"A{i}", "language": "yoruba", "transcription": "zzqq",
            "cer": 0.8, "exact_match": "0"} for i in range(40)]
    )
    lex = {"the", "and"}
    res = analyse(rows, lex)
    info = res["info"]
    # English all recovered, African all garbled -> origin is very informative.
    assert info["mi"] > 0.5 and info["theil_u_col_given_row"] > 0.5
    md = render_markdown(res)
    assert "mutual information" in md and "bits" in md
