"""Tests for the isolated-vs-carrier context-effect analysis."""
from context_effect import analyse, render_markdown


def _rows(cers: dict[str, float], language_of):
    return [{"name": n, "language": language_of(n), "cer": c}
            for n, c in cers.items()]


def _lang(n):
    return "english" if n.startswith("E") else "yoruba"


def test_analyse_detects_a_real_reduction_that_does_not_close_the_gap():
    # English near zero in both conditions; African improves under carrier but a
    # clear residual gap remains.
    iso = _rows({"E1": 0.0, "E2": 0.0, "A1": 0.6, "A2": 0.5, "A3": 0.7}, _lang)
    car = _rows({"E1": 0.0, "E2": 0.0, "A1": 0.3, "A2": 0.25, "A3": 0.35}, _lang)
    res = analyse(iso, car)
    assert res["n_african"] == 3 and res["n_english"] == 2
    assert res["gap_iso"] > res["gap_car"] > 0            # helps, not closed
    assert res["gap_reduction_abs"] > 0
    assert res["improved"] == 3 and res["worse"] == 0
    assert res["residual_gap_ci"]["lo"] > 0               # residual stays > 0


def test_analyse_counts_unchanged_and_worse_names():
    iso = _rows({"E1": 0.0, "A1": 0.5, "A2": 0.4, "A3": 0.3}, _lang)
    car = _rows({"E1": 0.0, "A1": 0.2, "A2": 0.4, "A3": 0.5}, _lang)  # down/eq/up
    res = analyse(iso, car)
    assert res["improved"] == 1 and res["unchanged"] == 1 and res["worse"] == 1


def test_analyse_pairs_only_shared_names():
    iso = _rows({"E1": 0.0, "A1": 0.5, "A2": 0.6}, _lang)
    car = _rows({"E1": 0.0, "A1": 0.3}, _lang)            # A2 missing from carrier
    res = analyse(iso, car)
    assert res["n_african"] == 1                          # only A1 is paired


def test_analyse_returns_empty_without_both_groups():
    iso = _rows({"A1": 0.5, "A2": 0.6}, _lang)
    car = _rows({"A1": 0.3, "A2": 0.4}, _lang)
    assert analyse(iso, car) == {}


def test_render_markdown_states_help_and_closure_verdicts():
    iso = _rows({"E1": 0.0, "E2": 0.0, "A1": 0.6, "A2": 0.5, "A3": 0.7}, _lang)
    car = _rows({"E1": 0.0, "E2": 0.0, "A1": 0.3, "A2": 0.25, "A3": 0.35}, _lang)
    md = render_markdown(analyse(iso, car))
    assert "Does context help?" in md and "Does context close the gap?" in md
    assert "gTTS only" in md
