"""Tests for the error taxonomy (recovered / english_sub / garble / dropped)."""
import csv
from pathlib import Path

import pytest

from error_taxonomy import (classify, examples, load_lexicon, render_figure,
                            summarise)

ROOT = Path(__file__).resolve().parent.parent
LEX = {"for", "all", "you", "might", "america", "second", "bail", "at"}


def test_classify_recovered_on_exact_and_near():
    assert classify("Ada", "Ada", 0.0, True, LEX) == "recovered"
    assert classify("Ada", "Adah", 0.1, False, LEX) == "recovered"   # CER<=0.15


def test_classify_english_substitution():
    # majority of content words are ordinary English words
    assert classify("Olumide", "All you might", 1.0, False, LEX) == "english_sub"
    assert classify("Emeka", "America", 0.8, False, LEX) == "english_sub"


def test_classify_garble_when_novel_nonwords():
    assert classify("Oluwaseun", "Alois Seyoon", 0.78, False, LEX) == "garble"


def test_classify_dropped_on_empty():
    assert classify("Ada", "", 1.0, False, LEX) == "dropped"
    assert classify("Ada", "   .", 1.0, False, LEX) == "dropped"


def test_classify_name_tokens_dont_count_as_english():
    # A transcribed token that merely echoes the name must not be scored as the
    # recognizer "reaching for an English word": 'all' is in the lexicon, but
    # here it is the name itself, so it is excluded and the result is garble.
    assert classify("All", "all zzzq", 0.9, False, LEX) == "garble"
    # control: without the name-echo, the same English word -> english_sub
    assert classify("Zuberi", "all zzzq", 0.9, False, LEX | {"zzzq"}) == "english_sub"


def test_summarise_rates():
    rows = [
        {"name": "A", "language": "english", "cer": "0.0", "exact_match": "1",
         "transcription": "A"},
        {"name": "Olumide", "language": "yoruba", "cer": "1.0", "exact_match": "0",
         "transcription": "All you might"},
        {"name": "X", "language": "igbo", "cer": "0.9", "exact_match": "0",
         "transcription": "zzzzq"},
    ]
    s = summarise(rows, LEX)
    assert s["english"]["recovered_rate"] == 1.0
    assert s["african"]["counts"]["english_sub"] == 1
    assert s["african"]["counts"]["garble"] == 1
    assert s["african"]["english_sub_of_errors"] == pytest.approx(0.5)


def test_summarise_attaches_wilson_ci():
    rows = [{"name": "A", "language": "english", "cer": "0.0", "exact_match": "1",
             "transcription": "A"} for _ in range(5)]
    rows += [{"name": "X", "language": "yoruba", "cer": "0.9", "exact_match": "0",
              "transcription": "zzz"} for _ in range(5)]
    s = summarise(rows, LEX)
    en = s["english"]["recovered_ci"]
    assert en["n"] == 5 and en["p"] == 1.0
    # Wilson keeps a 5/5 interval strictly inside [0, 1] (not the degenerate 1–1).
    assert 0.0 < en["lo"] < 1.0 and en["hi"] == 1.0
    af = s["african"]["recovered_ci"]
    assert af["p"] == 0.0 and af["lo"] == 0.0 and 0.0 < af["hi"] < 1.0
    # The difference CI (English − African) is attached and, here, excludes 0.
    gap = s["recovery_gap"]
    assert gap["diff"] == pytest.approx(1.0)      # 5/5 vs 0/5
    assert gap["lo"] > 0.0


def test_per_language_recovery_breaks_down_by_language():
    rows = [{"name": "A", "language": "english", "cer": "0.0", "exact_match": "1",
             "transcription": "A"} for _ in range(4)]
    # yoruba: 1/2 recovered; igbo: 0/2 recovered.
    rows += [{"name": "Y1", "language": "yoruba", "cer": "0.0", "exact_match": "1",
              "transcription": "Y1"},
             {"name": "Y2", "language": "yoruba", "cer": "0.9", "exact_match": "0",
              "transcription": "zzz"},
             {"name": "I1", "language": "igbo", "cer": "0.8", "exact_match": "0",
              "transcription": "qqq"},
             {"name": "I2", "language": "igbo", "cer": "0.7", "exact_match": "0",
              "transcription": "www"}]
    by = summarise(rows, LEX)["by_language"]
    assert by["english"]["recovered_rate"] == 1.0 and by["english"]["n"] == 4
    assert by["yoruba"]["recovered"] == 1 and by["yoruba"]["n"] == 2
    assert by["igbo"]["recovered"] == 0
    # every language carries a Wilson CI
    assert set(by["yoruba"]["recovered_ci"]) >= {"lo", "hi", "n"}


def test_render_language_figure_writes_png(tmp_path):
    from error_taxonomy import render_language_figure
    rows = [{"name": "A", "language": "english", "cer": "0.0", "exact_match": "1",
             "transcription": "A"} for _ in range(4)]
    rows += [{"name": "Y", "language": "yoruba", "cer": "0.9", "exact_match": "0",
              "transcription": "zzz"} for _ in range(4)]
    out = render_language_figure(summarise(rows, LEX), tmp_path / "lang.png")
    assert out.exists() and out.stat().st_size > 0


def test_render_figure_writes_png(tmp_path):
    rows = [{"name": "A", "language": "english", "cer": "0.0", "exact_match": "1",
             "transcription": "A"},
            {"name": "Olumide", "language": "yoruba", "cer": "1.0",
             "exact_match": "0", "transcription": "All you might"}]
    out = render_figure(summarise(rows, LEX), tmp_path / "t.png")
    assert out.exists() and out.stat().st_size > 0


def test_lexicon_loads_and_is_large():
    lex = load_lexicon(ROOT / "data" / "common_english_words.txt")
    assert len(lex) > 5000 and "america" in lex


def test_reproducibility_english_substitution_is_real():
    """From the committed clean-baseline run: English names are near-perfectly
    recovered, African names often replaced by ordinary English words."""
    scores = ROOT / "outputs" / "scores.csv"
    if not scores.exists():
        pytest.skip("outputs/scores.csv not present")
    rows = list(csv.DictReader(open(scores, encoding="utf-8")))
    lex = load_lexicon(ROOT / "data" / "common_english_words.txt")
    s = summarise(rows, lex)
    assert s["english"]["recovered_rate"] == 1.0
    assert s["african"]["recovered_rate"] < 0.5
    assert s["african"]["english_sub_of_errors"] >= 0.2   # conservative lower bound
