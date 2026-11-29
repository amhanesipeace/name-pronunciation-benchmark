"""Tests for the score-table integrity validator.

The committed tables must pass (a guard against a corrupt score file slipping
into the repo), and each individual check must fire on a deliberately broken row.
"""
from pathlib import Path

from validate_scores import REQUIRED_COLUMNS, validate_file, validate_rows

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = list(REQUIRED_COLUMNS)


def _row(**over):
    base = {"id": "n001", "name": "James", "language": "english",
            "engine": "gtts", "transcription": "James", "cer": "0.0",
            "exact_match": "1"}
    base.update(over)
    return base


def test_committed_score_tables_all_pass():
    files = sorted(ROOT.glob("outputs*/scores.csv"))
    assert files, "no committed score tables found"
    for f in files:
        problems, n = validate_file(f)
        assert n > 0
        assert problems == [], f"{f}: {problems}"


def test_clean_rows_have_no_problems():
    rows = [_row(), _row(id="n002", name="Ada", language="igbo", engine="gtts",
                         transcription="Adder", cer="0.4", exact_match="0")]
    assert validate_rows(rows, COLUMNS) == []


def test_missing_column_is_reported_once():
    cols = [c for c in COLUMNS if c != "cer"]
    problems = validate_rows([_row()], cols)
    assert len(problems) == 1 and "cer" in problems[0]


def test_empty_table_is_flagged():
    assert validate_rows([], COLUMNS) == ["no data rows"]


def test_duplicate_id_is_caught():
    problems = validate_rows([_row(), _row()], COLUMNS)
    assert any("duplicate id" in p for p in problems)


def test_bad_cer_values_are_caught():
    assert any("not a number" in p for p in validate_rows([_row(cer="abc")], COLUMNS))
    assert any("out of range" in p
               for p in validate_rows([_row(cer="-0.1", exact_match="0")], COLUMNS))


def test_bad_exact_match_value_is_caught():
    problems = validate_rows([_row(exact_match="2")], COLUMNS)
    assert any("exact_match not 0/1" in p for p in problems)


def test_exact_match_cer_biconditional_both_directions():
    # exact_match=1 but non-zero CER -> inconsistent
    p1 = validate_rows([_row(exact_match="1", cer="0.3")], COLUMNS)
    assert any("exact match must have zero CER" in p for p in p1)
    # zero CER but exact_match=0 -> also inconsistent
    p2 = validate_rows([_row(exact_match="0", cer="0.0")], COLUMNS)
    assert any("zero CER must be an exact match" in p for p in p2)


def test_empty_required_fields_are_caught():
    problems = validate_rows([_row(name="  ", language="")], COLUMNS)
    assert any("empty name" in p for p in problems)
    assert any("empty language" in p for p in problems)
