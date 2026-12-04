"""Audit that the numbers quoted in the prose match the committed data.

``results_summary.py`` computes the headline statistics once and writes them to
``results_summary.json``; ``results_summary.py --check`` guards that JSON against
the scores. But the figures a reader actually sees are hand-typed into the prose
of FINDINGS.md, README.md and RESULTS.md — "CER 0.37", "Cliff's δ = +0.82",
"recovered 72 points" — and nothing stops those from drifting out of step with
the data as the writeup is edited. A benchmark whose reported numbers no longer
match its own scores is worse than one with no numbers at all.

This binds the prose to the data. Each claim names an exact fragment of a
document and the computed quantities that fragment asserts; the audit recomputes
those quantities from the committed scores and fails loudly if either (a) the
recomputed number no longer renders into the fragment we wrote, or (b) the
fragment is no longer present in the document. Comparison is whitespace- and
Unicode-minus-insensitive, so ordinary rewrapping and ``−``/``-`` differences do
not trip it — only the numbers do.

    python claims_audit.py            # audit all prose claims; exit non-zero on drift

Deterministic statistics (mean CER, Cliff's δ, probability of superiority) are
recomputed directly from the scores. The bootstrap CIs, the random-effects pool
and the recovery rates are read from the already-staleness-guarded
``results_summary.json``, so this layer does not duplicate that machinery. The
``p``-values quoted in prose are approximate ("p≈9e-9") and are guarded exactly,
at full precision, by ``results_summary.py --check`` instead.

Reproducible from the committed scores; no TTS/ASR stack required. Stdlib + the
project's own ``ttsbench.stats``.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from ttsbench.stats import english_vs_african

AFRICAN = {"yoruba", "igbo", "hausa"}

# Runs whose mean CER / Cliff's δ the prose quotes directly.
RUNS = {
    "gtts": "outputs",
    "gtts_carrier": "outputs_gtts_carrier",
    "mms": "outputs_mms",
    "mms_carrier": "outputs_mms_carrier",
    "espeak": "outputs_espeak",
}


def _load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _cers(rows: list[dict], group: str) -> list[float]:
    if group == "english":
        keep = lambda lang: lang == "english"
    else:
        keep = lambda lang: lang in AFRICAN
    return [float(r["cer"]) for r in rows if keep(r["language"])]


def compute_values(root: Path = Path(".")) -> dict[str, float]:
    """Recompute every quantity the audited prose quotes, keyed by name."""
    vals: dict[str, float] = {}
    gtts_rows: list[dict] = []
    for key, d in RUNS.items():
        rows = _load(root / d / "scores.csv")
        if key == "gtts":
            gtts_rows = rows
        eng, afr = _cers(rows, "english"), _cers(rows, "african")
        vals[f"{key}.eng_mean"] = mean(eng)
        vals[f"{key}.afr_mean"] = mean(afr)
        vals[f"{key}.gap_mean"] = mean(afr) - mean(eng)
        st = english_vs_african(rows)
        vals[f"{key}.delta"] = st["cliffs_delta"]
        vals[f"{key}.ps"] = st["prob_superiority"]

    for lang in ("igbo", "yoruba", "hausa"):
        vals[f"gtts.{lang}_mean"] = mean(
            float(r["cer"]) for r in gtts_rows if r["language"] == lang)

    # Bootstrap CIs, the random-effects pool, and recovery rates come from the
    # committed summary, which `results_summary.py --check` already guards.
    s = json.loads((root / "results_summary.json").read_text(encoding="utf-8"))
    g = s["engines"]["gTTS"]
    vals["gtts.ps_lo"] = g["prob_superiority_ci"]["lo"]
    vals["gtts.ps_hi"] = g["prob_superiority_ci"]["hi"]
    vals["gtts.gap_ci_lo"] = g["mean_gap_ci"]["lo"]
    vals["gtts.gap_ci_hi"] = g["mean_gap_ci"]["hi"]

    p = s["pooled_meta_analysis"]
    vals["pooled.delta"] = p["pooled_cliffs_delta"]
    vals["pooled.lo"] = p["ci"]["lo"]
    vals["pooled.hi"] = p["ci"]["hi"]
    vals["pooled.i2"] = p["I2_percent"]
    vals["pooled.Q"] = p["Q"]

    rec = s["recovery_rates"]
    vals["rec.eng_pct"] = rec["english"]["recovered_rate"] * 100
    vals["rec.eng_lo"] = rec["english"]["recovered_ci"]["lo"] * 100
    vals["rec.eng_hi"] = rec["english"]["recovered_ci"]["hi"] * 100
    vals["rec.afr_pct"] = rec["african"]["recovered_rate"] * 100
    vals["rec.afr_lo"] = rec["african"]["recovered_ci"]["lo"] * 100
    vals["rec.afr_hi"] = rec["african"]["recovered_ci"]["hi"] * 100
    vals["rec.gap_pct"] = rec["gap"]["diff"] * 100
    vals["rec.gap_lo"] = rec["gap"]["lo"] * 100
    vals["rec.gap_hi"] = rec["gap"]["hi"] * 100
    return vals


@dataclass
class Claim:
    """One prose fragment and the computed quantities it asserts.

    ``checks`` pairs a value key with a Python format spec; the formatted number
    must appear in ``phrase``, and ``phrase`` must appear in ``doc``.
    """
    doc: str
    phrase: str
    checks: list[tuple[str, str]] = field(default_factory=list)
    label: str = ""


def _norm(s: str) -> str:
    """Collapse whitespace and fold the Unicode minus to ASCII for matching."""
    return " ".join(s.replace("−", "-").split())


# The audited claims. Phrases are copied verbatim from the documents; matching is
# whitespace-insensitive, so line wrapping is irrelevant, but the numbers are not.
CLAIMS: list[Claim] = [
    # --- FINDINGS.md: headline effect sizes -------------------------------
    Claim("FINDINGS.md", "Cliff's δ = +0.82",
          [("gtts.delta", "+.2f")], "TL;DR gTTS Cliff's delta"),
    Claim("FINDINGS.md",
          "probability of superiority 0.91, 95% bootstrap CI [0.86, 0.96]",
          [("gtts.ps", ".2f"), ("gtts.ps_lo", ".2f"), ("gtts.ps_hi", ".2f")],
          "TL;DR gTTS probability of superiority + CI"),
    # --- FINDINGS.md: results table (English voice, n=80) -----------------
    Claim("FINDINGS.md", "**gTTS** (Google) | **0.01** | 0.37 | **+0.36**",
          [("gtts.eng_mean", ".2f"), ("gtts.afr_mean", ".2f"),
           ("gtts.gap_mean", "+.2f")], "results table: gTTS"),
    Claim("FINDINGS.md", "**espeak-ng** (formant) | 0.64 | 0.90 | +0.26",
          [("espeak.eng_mean", ".2f"), ("espeak.afr_mean", ".2f"),
           ("espeak.gap_mean", "+.2f")], "results table: espeak"),
    Claim("FINDINGS.md", "**MMS** (neural) | 0.87 | 0.90 | +0.04",
          [("mms.eng_mean", ".2f"), ("mms.afr_mean", ".2f"),
           ("mms.gap_mean", "+.2f")], "results table: MMS"),
    Claim("FINDINGS.md", "gTTS — Igbo 0.32, Yoruba 0.37, Hausa 0.42",
          [("gtts.igbo_mean", ".2f"), ("gtts.yoruba_mean", ".2f"),
           ("gtts.hausa_mean", ".2f")], "per-language gTTS means"),
    # --- FINDINGS.md: carrier-sentence table ------------------------------
    Claim("FINDINGS.md", "| gTTS | isolated | 0.01 | 0.37 | +0.36 | δ=+0.82",
          [("gtts.eng_mean", ".2f"), ("gtts.afr_mean", ".2f"),
           ("gtts.gap_mean", "+.2f"), ("gtts.delta", "+.2f")],
          "carrier table: gTTS isolated"),
    Claim("FINDINGS.md", "| gTTS | +carrier | 0.01 | 0.24 | +0.24 | δ=+0.75",
          [("gtts_carrier.eng_mean", ".2f"), ("gtts_carrier.afr_mean", ".2f"),
           ("gtts_carrier.gap_mean", "+.2f"), ("gtts_carrier.delta", "+.2f")],
          "carrier table: gTTS +carrier"),
    Claim("FINDINGS.md", "| MMS  | +carrier | 0.21 | 0.61 | **+0.40** | **δ=+0.70",
          [("mms_carrier.eng_mean", ".2f"), ("mms_carrier.afr_mean", ".2f"),
           ("mms_carrier.gap_mean", "+.2f"), ("mms_carrier.delta", "+.2f")],
          "carrier table: MMS +carrier"),
    # --- FINDINGS.md: recovery taxonomy -----------------------------------
    Claim("FINDINGS.md",
          "recovered 100% of the time (95% Wilson CI 84–100%, n=20)",
          [("rec.eng_pct", ".0f"), ("rec.eng_lo", ".0f"), ("rec.eng_hi", ".0f")],
          "recovery: English"),
    Claim("FINDINGS.md", "African names only 28% (19–41%, n=60)",
          [("rec.afr_pct", ".0f"), ("rec.afr_lo", ".0f"), ("rec.afr_hi", ".0f")],
          "recovery: African"),
    Claim("FINDINGS.md", "72 points (Newcombe 95% CI 51–81 points)",
          [("rec.gap_pct", ".0f"), ("rec.gap_lo", ".0f"), ("rec.gap_hi", ".0f")],
          "recovery: gap"),
    # --- FINDINGS.md: random-effects pool ---------------------------------
    Claim("FINDINGS.md",
          "pooled (random-effects)** | **+0.43** | **[−0.07, +0.92]**",
          [("pooled.delta", "+.2f"), ("pooled.lo", "+.2f"),
           ("pooled.hi", "+.2f")], "meta-analysis: pooled delta + CI"),
    Claim("FINDINGS.md", "Q = 24.8 on 2 df (p < 0.001), **I² = 92%**",
          [("pooled.Q", ".1f"), ("pooled.i2", ".0f")],
          "meta-analysis: Q and I-squared"),
    # --- README.md --------------------------------------------------------
    Claim("README.md", "English vs African CER gap: +0.36",
          [("gtts.gap_mean", "+.2f")], "README headline gap"),
    Claim("README.md", "Cliff's **δ = +0.82 (large)**",
          [("gtts.delta", "+.2f")], "README headline delta"),
    # --- RESULTS.md -------------------------------------------------------
    Claim("RESULTS.md",
          "| gtts | isolated | 80 | 0.01 | 0.37 | **+0.36** | [0.28, 0.45] "
          "| +0.82 (large) |",
          [("gtts.eng_mean", ".2f"), ("gtts.afr_mean", ".2f"),
           ("gtts.gap_mean", "+.2f"), ("gtts.gap_ci_lo", ".2f"),
           ("gtts.gap_ci_hi", ".2f"), ("gtts.delta", "+.2f")],
          "RESULTS table: gtts isolated row"),
]


def check_claims(claims: list[Claim], vals: dict[str, float],
                 texts: dict[str, str]) -> list[str]:
    """Return a list of problems (empty == every quoted number matches the data)."""
    problems: list[str] = []
    normed = {doc: _norm(t) for doc, t in texts.items()}
    for c in claims:
        phrase = _norm(c.phrase)
        for key, fmt in c.checks:
            if key not in vals:
                problems.append(f"[{c.doc}] {c.label}: unknown value key {key!r}")
                continue
            rendered = _norm(format(vals[key], fmt))
            if rendered not in phrase:
                problems.append(
                    f"[{c.doc}] {c.label}: computed {key}={vals[key]:.4f} renders "
                    f"as {rendered!r}, which is not in the audited phrase "
                    f"{c.phrase!r} — prose and data disagree")
        if phrase not in normed.get(c.doc, ""):
            problems.append(
                f"[{c.doc}] {c.label}: audited phrase no longer present in the "
                f"document: {c.phrase!r}")
    return problems


def audit(root: Path = Path(".")) -> list[str]:
    vals = compute_values(root)
    docs = {c.doc for c in CLAIMS}
    texts = {d: (root / d).read_text(encoding="utf-8") for d in docs}
    return check_claims(CLAIMS, vals, texts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit prose numbers against the data.")
    ap.add_argument("--root", default=".", help="repository root")
    args = ap.parse_args()
    problems = audit(Path(args.root))

    docs = sorted({c.doc for c in CLAIMS})
    print(f"Auditing {len(CLAIMS)} quoted-number claims across {len(docs)} "
          f"document(s): {', '.join(docs)}")
    if problems:
        print(f"\nFAIL — {len(problems)} claim(s) no longer match the data:")
        for p in problems:
            print(f"  - {p}")
        print("\nRecompute `make summary`, then reconcile the prose with the data.")
        return 1
    print(f"\nAll {len(CLAIMS)} claims match the committed scores.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
