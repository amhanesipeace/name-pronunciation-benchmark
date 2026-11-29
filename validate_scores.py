"""Integrity checks for the committed score tables.

Every analysis in this repo is reproduced from ``outputs*/scores.csv`` — CI never
re-synthesizes audio, so if one of those tables were truncated, mis-merged, or had
a column shifted, every downstream statistic would silently compute on corrupt
input and still "pass." This validator is the guard: it checks each score table
against the schema and the invariants the scoring pipeline guarantees, and exits
non-zero if any file fails.

    python validate_scores.py            # check every outputs*/scores.csv
    python validate_scores.py --run outputs

Checks, per file:
  - the required columns are present, and there is at least one data row;
  - ``id`` is present and unique within the file;
  - ``name``, ``language`` and ``engine`` are non-empty (``transcription`` may be
    empty — that is a dropped name);
  - ``cer`` parses to a finite number >= 0;
  - ``exact_match`` is 0 or 1;
  - ``exact_match == 1`` **iff** ``cer == 0`` — a scored exact match has zero CER
    and a zero CER is an exact match. This biconditional is what catches a shifted
    column or a scoring regression, since either breaks it immediately.

Stdlib only; reproducible from the committed scores, no TTS/ASR stack required.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

REQUIRED_COLUMNS = ["id", "name", "language", "engine",
                    "transcription", "cer", "exact_match"]


def validate_rows(rows: list[dict], columns: list[str]) -> list[str]:
    """Return a list of human-readable problems (empty list == the table is clean)."""
    problems: list[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        # Without the schema the per-row checks are meaningless.
        return [f"missing required column(s): {', '.join(missing)}"]
    if not rows:
        return ["no data rows"]

    seen: set[str] = set()
    for i, r in enumerate(rows, start=2):           # row 1 is the header
        rid = (r.get("id") or "").strip()
        if not rid:
            problems.append(f"row {i}: empty id")
        elif rid in seen:
            problems.append(f"row {i}: duplicate id {rid!r}")
        else:
            seen.add(rid)

        for col in ("name", "language", "engine"):
            if not (r.get(col) or "").strip():
                problems.append(f"row {i} (id {rid}): empty {col}")

        raw = (r.get("cer") or "").strip()
        cer: float | None
        try:
            cer = float(raw)
            if not math.isfinite(cer) or cer < 0:
                problems.append(f"row {i} (id {rid}): cer out of range: {raw!r}")
                cer = None
        except ValueError:
            problems.append(f"row {i} (id {rid}): cer not a number: {raw!r}")
            cer = None

        em = (r.get("exact_match") or "").strip()
        if em not in ("0", "1"):
            problems.append(f"row {i} (id {rid}): exact_match not 0/1: {em!r}")
        elif cer is not None and (em == "1") != (cer == 0.0):
            problems.append(
                f"row {i} (id {rid}): exact_match={em} but cer={cer} — an exact "
                "match must have zero CER and a zero CER must be an exact match")
    return problems


def validate_file(path: str | Path) -> tuple[list[str], int]:
    """Validate one scores.csv; return (problems, n_rows)."""
    path = Path(path)
    if not path.exists():
        return ([f"file not found: {path}"], 0)
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        rows = list(reader)
    return (validate_rows(rows, cols), len(rows))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Validate the committed score tables against the schema.")
    ap.add_argument("--run", help="validate one run directory's scores.csv "
                                  "(default: every outputs*/scores.csv)")
    ap.add_argument("--glob", default="outputs*/scores.csv",
                    help="glob for score tables when --run is not given")
    args = ap.parse_args()

    files = ([Path(args.run) / "scores.csv"] if args.run
             else sorted(Path(".").glob(args.glob)))
    if not files:
        print("no score tables found")
        return 1

    total = 0
    for f in files:
        problems, n = validate_file(f)
        if problems:
            total += len(problems)
            print(f"FAIL {f}  ({len(problems)} problem(s))")
            for p in problems:
                print(f"       - {p}")
        else:
            print(f"ok   {f}  (n={n})")

    if total:
        print(f"\n{total} problem(s) across {len(files)} score table(s).")
        return 1
    print(f"\nAll {len(files)} score table(s) pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
