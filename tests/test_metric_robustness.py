"""Tests for Jaro-Winkler similarity and the metric-robustness check."""
import pytest

from ttsbench.scoring import char_error_rate, jaro_winkler_similarity, normalize

from metric_robustness import build, jw_distance, render_markdown


def test_jaro_winkler_matches_canonical_values():
    # The textbook reference values (Winkler p=0.1, prefix capped at 4).
    assert jaro_winkler_similarity("MARTHA", "MARHTA") == pytest.approx(0.961, abs=1e-3)
    assert jaro_winkler_similarity("DWAYNE", "DUANE") == pytest.approx(0.840, abs=1e-3)
    assert jaro_winkler_similarity("DIXON", "DICKSONX") == pytest.approx(0.813, abs=1e-3)


def test_jaro_winkler_bounds_and_identity():
    assert jaro_winkler_similarity("abc", "abc") == 1.0
    assert jaro_winkler_similarity("", "x") == 0.0
    assert jaro_winkler_similarity("abc", "xyz") == 0.0
    for sim in (jaro_winkler_similarity("oluwaseun", "alois"),
                jaro_winkler_similarity("emeka", "america")):
        assert 0.0 <= sim <= 1.0


def test_jw_distance_is_zero_for_a_perfect_transcription():
    assert jw_distance("James", "James") == 0.0
    assert jw_distance("Oluwa-seun!", "oluwaseun") == 0.0      # normalised equal


def test_build_recovers_the_gap_under_both_metrics():
    rows = ([{"language": "english", "name": "James", "transcription": "James",
              "cer": "0.0"} for _ in range(5)]
            + [{"language": "yoruba", "name": "Oluwaseun",
                "transcription": "Alois", "cer": "0.7"} for _ in range(5)])
    res = build(rows)
    assert res["cer"]["cliffs_delta"] > 0.0
    assert res["jw"]["cliffs_delta"] > 0.0            # gap holds under JW too
    assert -1.0 <= res["spearman_rho"] <= 1.0


def test_markdown_reports_both_metrics():
    rows = ([{"language": "english", "name": "Emily", "transcription": "Emily",
              "cer": "0.0"} for _ in range(4)]
            + [{"language": "igbo", "name": "Chidiebere",
                "transcription": "Cheddar bear", "cer": "0.6"} for _ in range(4)])
    md = render_markdown(rows, build(rows))
    assert "Jaro-Winkler" in md and "CER (Levenshtein)" in md


def test_committed_cer_column_matches_recomputed_cer():
    # The committed cer column is exactly char_error_rate(name, transcription),
    # so recomputing from the raw columns (as the JW metric does) is well founded.
    import csv
    from pathlib import Path
    path = Path("outputs/scores.csv")
    if not path.exists():
        pytest.skip("committed outputs not present")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows[:20]:
        recomputed = char_error_rate(r["name"], r.get("transcription", ""))
        # The committed column is rounded to 3 decimals.
        assert recomputed == pytest.approx(float(r["cer"]), abs=1e-3)
