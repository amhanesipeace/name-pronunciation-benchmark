"""Integrity checks for the name dataset (data/names*.csv).

``validate_scores.py`` guards the ASR score tables — the pipeline's *output*.
This guards the pipeline's *input*: the curated list of names. A fairness
benchmark is only as trustworthy as the dataset behind it, so a dropped column,
a duplicate id, an unlabelled language, or a name added without a provenance note
should fail loudly rather than quietly skew the comparison.

    python validate_dataset.py            # check data/names.csv + names_extended.csv
    python validate_dataset.py --file data/names.csv

Checks, per file:
  - the required columns are present, and there is at least one row;
  - ``id`` is present and unique within the file;
  - ``name``, ``language`` and ``origin`` are non-empty — every name must carry a
    provenance note (``origin``), since the dataset doubles as its own record;
  - ``language`` is one of the known languages;
  - English names carry a reference ``ipa`` (the pipeline fills it; an empty one
    would silently break phoneme scoring). African ``ipa`` is deliberately left
    blank pending native-speaker transcription, so it is NOT required — that is a
    documented limitation, not a defect.

It also reports the per-language counts, since the benchmark is designed balanced.
Stdlib only; no TTS/ASR stack required.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

REQUIRED_COLUMNS = ["id", "name", "language", "origin", "ipa"]
KNOWN_LANGUAGES = {"english", "yoruba", "igbo", "hausa"}
IPA_REQUIRED_FOR = {"english"}      # African IPA is pending native speakers


def validate_rows(rows: list[dict], columns: list[str]) -> list[str]:
    """Return a list of human-readable problems (empty list == the dataset is clean)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        return [f"missing required column(s): {', '.join(missing)}"]
    if not rows:
        return ["no data rows"]

    problems: list[str] = []
    seen: set[str] = set()
    for i, r in enumerate(rows, start=2):           # row 1 is the header
        rid = (r.get("id") or "").strip()
        if not rid:
            problems.append(f"row {i}: empty id")
        elif rid in seen:
            problems.append(f"row {i}: duplicate id {rid!r}")
        else:
            seen.add(rid)

        for col in ("name", "language", "origin"):
            if not (r.get(col) or "").strip():
                problems.append(f"row {i} (id {rid}): empty {col}")

        lang = (r.get("language") or "").strip()
        if lang and lang not in KNOWN_LANGUAGES:
            problems.append(f"row {i} (id {rid}): unknown language {lang!r}")

        if lang in IPA_REQUIRED_FOR and not (r.get("ipa") or "").strip():
            problems.append(f"row {i} (id {rid}): {lang} name missing reference ipa")
    return problems


def validate_file(path: str | Path) -> tuple[list[str], Counter]:
    """Validate one names file; return (problems, per-language counts)."""
    path = Path(path)
    if not path.exists():
        return ([f"file not found: {path}"], Counter())
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        rows = list(reader)
    counts = Counter((r.get("language") or "").strip() for r in rows)
    return (validate_rows(rows, cols), counts)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Validate the name dataset against the schema.")
    ap.add_argument("--file", help="validate one names file "
                                   "(default: every data/names*.csv)")
    ap.add_argument("--glob", default="data/names*.csv")
    args = ap.parse_args()

    files = ([Path(args.file)] if args.file
             else sorted(Path(".").glob(args.glob)))
    if not files:
        print("no dataset files found")
        return 1

    total = 0
    for f in files:
        problems, counts = validate_file(f)
        balance = ", ".join(f"{k}={counts[k]}" for k in sorted(counts))
        if problems:
            total += len(problems)
            print(f"FAIL {f}  ({len(problems)} problem(s))  [{balance}]")
            for p in problems:
                print(f"       - {p}")
        else:
            print(f"ok   {f}  (n={sum(counts.values())}; {balance})")

    if total:
        print(f"\n{total} problem(s) across {len(files)} dataset file(s).")
        return 1
    print(f"\nAll {len(files)} dataset file(s) pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
