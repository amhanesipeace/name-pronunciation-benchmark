"""Tests for the name-dataset integrity validator.

The committed dataset files must pass, and each check must fire on a broken row.
The English-IPA-required / African-IPA-optional asymmetry is a real invariant
(English refs are pipeline-filled; African IPA awaits native speakers), so both
directions are tested.
"""
from pathlib import Path

from validate_dataset import REQUIRED_COLUMNS, validate_file, validate_rows

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = list(REQUIRED_COLUMNS)


def _row(**over):
    base = {"id": "n001", "name": "James", "language": "english",
            "origin": "Common English given name", "ipa": "d ʒ e ɪ m z"}
    base.update(over)
    return base


def test_committed_dataset_files_pass():
    files = sorted(ROOT.glob("data/names*.csv"))
    assert files, "no committed dataset files found"
    for f in files:
        problems, counts = validate_file(f)
        assert problems == [], f"{f}: {problems}"
        assert sum(counts.values()) > 0


def test_clean_rows_have_no_problems():
    rows = [_row(),
            _row(id="n002", name="Adebayo", language="yoruba",
                 origin="Yoruba given name", ipa="")]   # African ipa may be blank
    assert validate_rows(rows, COLUMNS) == []


def test_missing_column_reported_once():
    cols = [c for c in COLUMNS if c != "origin"]
    problems = validate_rows([_row()], cols)
    assert len(problems) == 1 and "origin" in problems[0]


def test_empty_dataset_flagged():
    assert validate_rows([], COLUMNS) == ["no data rows"]


def test_duplicate_id_caught():
    assert any("duplicate id" in p for p in validate_rows([_row(), _row()], COLUMNS))


def test_empty_required_fields_caught():
    problems = validate_rows([_row(name="  ", origin="")], COLUMNS)
    assert any("empty name" in p for p in problems)
    assert any("empty origin" in p for p in problems)


def test_unknown_language_caught():
    assert any("unknown language" in p
               for p in validate_rows([_row(language="swahili")], COLUMNS))


def test_english_requires_ipa_but_african_does_not():
    # English name with blank IPA -> flagged.
    p1 = validate_rows([_row(ipa="")], COLUMNS)
    assert any("missing reference ipa" in p for p in p1)
    # African name with blank IPA -> clean (documented limitation, not a defect).
    p2 = validate_rows([_row(id="n9", name="Chidi", language="igbo",
                             origin="Igbo given name", ipa="")], COLUMNS)
    assert p2 == []
