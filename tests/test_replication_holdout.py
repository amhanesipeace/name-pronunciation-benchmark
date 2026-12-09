"""Tests for the out-of-sample held-out replication."""
import pytest

from replication_holdout import analyse, render_markdown, summarise


def _rows(spec):
    out = []
    for name, lang, cer in spec:
        out.append({"name": name, "language": lang, "cer": cer})
    return out


def test_analyse_isolates_the_held_out_names():
    original = _rows([("E1", "english", 0.0), ("A1", "yoruba", 0.5),
                      ("A2", "yoruba", 0.6)])
    # Extended = original + two fresh names.
    extended = original + _rows([("E2", "english", 0.0), ("A3", "igbo", 0.5)])
    res = analyse(original, extended, n_boot=200, seed=0)
    assert res["n_heldout"] == 2                      # only E2 and A3 are new
    assert res["heldout"]["english_n"] == 1 and res["heldout"]["african_n"] == 1


def test_analyse_reports_matching_effects_when_the_pattern_holds():
    original = _rows([("E%d" % i, "english", 0.0) for i in range(5)]
                     + [("A%d" % i, "yoruba", 0.5) for i in range(5)])
    extended = original + _rows([("H%d" % i, "english", 0.0) for i in range(5)]
                                + [("G%d" % i, "igbo", 0.5) for i in range(5)])
    res = analyse(original, extended, n_boot=300, seed=0)
    # Fresh names carry the same effect: large positive delta in both sets.
    assert res["original"]["cliffs_delta"] == pytest.approx(1.0)
    assert res["heldout"]["cliffs_delta"] == pytest.approx(1.0)
    assert res["heldout"]["p"] < 0.05


def test_summarise_returns_none_without_both_groups():
    assert summarise(_rows([("A1", "yoruba", 0.5)])) is None


def test_render_markdown_states_replication_and_scope():
    original = _rows([("E%d" % i, "english", 0.0) for i in range(4)]
                     + [("A%d" % i, "yoruba", 0.5) for i in range(4)])
    extended = original + _rows([("H%d" % i, "english", 0.0) for i in range(3)]
                                + [("G%d" % i, "igbo", 0.6) for i in range(3)])
    md = render_markdown(analyse(original, extended, n_boot=200, seed=0))
    assert "out-of-sample" in md and "held-out 40" in md
    assert "not** an" in md and "Scope" in md
