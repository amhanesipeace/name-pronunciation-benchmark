"""Tests for the Soundex phonetic-robustness check."""
from ttsbench.scoring import soundex

from phonetic_robustness import analyse, phonetic_match, render_markdown


def test_soundex_matches_textbook_codes():
    assert soundex("Robert") == "R163"
    assert soundex("Rupert") == "R163"            # sounds alike -> same code
    assert soundex("Tymczak") == "T522"          # h/w transparency rule
    assert soundex("Pfister") == "P236"          # adjacent same-code letters
    assert soundex("") == "" and soundex("123") == ""


def test_phonetic_match_accepts_a_matching_token():
    # transcription has several words; one shares the name's code.
    assert phonetic_match("Robert", "I think rupert maybe") is True
    assert phonetic_match("Emeka", "America the beautiful") is False


def test_phonetic_match_whole_string_fallback():
    assert phonetic_match("Folake", "folake") is True


def test_analyse_computes_rates_and_gap():
    rows = ([{"name": "Robert", "language": "english",
              "transcription": "robert"} for _ in range(4)]
            + [{"name": "Oluwaseun", "language": "yoruba",
                "transcription": "america"} for _ in range(4)])
    res = analyse(rows)
    assert res["english"]["phon_rate"]["p"] == 1.0
    assert res["african"]["phon_rate"]["p"] == 0.0
    assert res["phon_gap_ci"]["diff"] == 1.0        # English − African
    md = render_markdown(res)
    assert "Soundex" in md and "underestimate" in md


def test_analyse_empty_without_both_groups():
    assert analyse([{"name": "A", "language": "igbo", "transcription": "x"}]) == {}
