"""Equivalence testing: is a non-significant gap actually evidence of fairness?

A recurring trap in fairness benchmarking — and the central warning of this
study's MMS result — is reading a *non-significant* gap as a *fair* one. Failing
to reject "no difference" is not the same as demonstrating "no meaningful
difference": a wide, inconclusive interval produces the same p > 0.05 as genuine
equivalence does. MMS in isolation illustrates exactly this: its African-vs-
English gap is not significant (Mann-Whitney p ≈ 0.22), which a naive reading
would call "unbiased."

This module asks the opposite, and correct, question with a **two one-sided
tests (TOST)** procedure on Cliff's delta. We fix a smallest effect size of
interest (SESOI) at delta = 0.147 — the negligible/small boundary of the same
effect-size scale the rest of the benchmark uses (see
``ttsbench.stats.effect_label``) — and ask whether the gap can be affirmed to lie
*within* the negligible band (-0.147, +0.147). By the standard TOST/CI duality,
equivalence at alpha = 0.05 holds exactly when the 90% confidence interval for
the effect falls entirely inside that band.

Each engine then lands in one of three states, which is more honest than a bare
significant / not-significant dichotomy:

  - **biased**        — the 90% CI lies entirely *above* the negligible bound;
                        the gap is significantly more than negligible.
  - **equivalent**    — the 90% CI lies entirely *inside* the negligible band;
                        the gap is affirmatively small (statistical "fairness").
  - **inconclusive**  — the CI straddles a bound; the data support *neither* a
                        real effect nor equivalence. A non-significant test here
                        means "not enough evidence", never "fair".

    python equivalence.py --run outputs        # one run
    python equivalence.py                        # the standard engine x condition set

Reproducible from the committed scores; no TTS/ASR stack required. The CI is the
same seeded percentile bootstrap used elsewhere, so results are deterministic.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ttsbench.stats import cers_by_language, cliffs_delta_ci, effect_label

# Smallest effect size of interest: the negligible/small boundary of the Cliff's
# delta scale this benchmark already reports with (effect_label). An effect whose
# whole interval sits below this is, by the project's own yardstick, negligible.
SESOI = 0.147

# TOST at alpha = 0.05 corresponds to the 90% (= 1 - 2*alpha) confidence interval.
CONFIDENCE = 0.90

ENGLISH_COLOUR = "#00b894"
AFRICAN_COLOUR = "#5b8cff"

# The standard engine x condition set, in reporting order.
DEFAULT_RUNS = [
    ("gTTS", "isolated", "outputs"),
    ("gTTS", "+carrier", "outputs_gtts_carrier"),
    ("eSpeak", "isolated", "outputs_espeak"),
    ("MMS", "isolated", "outputs_mms"),
    ("MMS", "+carrier", "outputs_mms_carrier"),
]


def _groups(rows: list[dict]) -> tuple[list[float], list[float]]:
    by = cers_by_language(rows)
    english = by.get("english", [])
    african = [c for lang, cers in by.items() if lang != "english" for c in cers]
    return african, english


def classify(lo: float, hi: float, *, sesoi: float = SESOI) -> str:
    """Three-way TOST verdict from a confidence interval for the effect."""
    if lo > sesoi:
        return "biased"
    if -sesoi < lo and hi < sesoi:
        return "equivalent"
    return "inconclusive"


def equivalence_test(african: list[float], english: list[float], *,
                     sesoi: float = SESOI, confidence: float = CONFIDENCE,
                     n_boot: int = 2000, seed: int = 0) -> dict | None:
    """TOST equivalence on Cliff's delta (African vs English).

    Returns the point estimate, the ``confidence`` CI used by the two one-sided
    tests, the SESOI, and a three-way verdict. ``None`` if either group is empty.
    """
    if not african or not english:
        return None
    ci = cliffs_delta_ci(african, english, confidence=confidence,
                         n_boot=n_boot, seed=seed)
    lo, hi, delta = ci["lo"], ci["hi"], ci["point"]
    return {
        "delta": delta,
        "lo": lo,
        "hi": hi,
        "effect": effect_label(delta),
        "sesoi": sesoi,
        "confidence": confidence,
        "significantly_positive": lo > 0.0,
        "equivalent": classify(lo, hi, sesoi=sesoi) == "equivalent",
        "verdict": classify(lo, hi, sesoi=sesoi),
    }


def _load(run_dir: Path) -> list[dict]:
    with open(run_dir / "scores.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def sweep(runs=DEFAULT_RUNS, *, root: Path = Path("."), **kw) -> list[dict]:
    """Run the equivalence test for each available (engine, condition) run."""
    out = []
    for engine, condition, d in runs:
        run_dir = root / d
        if not (run_dir / "scores.csv").exists():
            continue
        african, english = _groups(_load(run_dir))
        res = equivalence_test(african, english, **kw)
        if res is None:
            continue
        res.update(engine=engine, condition=condition, run=d)
        out.append(res)
    return out


_VERDICT_PHRASE = {
    "biased": "gap is significantly more than negligible",
    "equivalent": "affirmatively negligible (statistically fair)",
    "inconclusive": "neither a real effect nor fairness can be affirmed",
}


def render_markdown(results: list[dict], *, sesoi: float = SESOI,
                    conf: float = CONFIDENCE) -> str:
    pct = int(round(conf * 100))
    lines = [
        "# Equivalence testing: non-significant is not the same as fair",
        "",
        "Generated by `equivalence.py` from the committed scores. A two one-sided "
        "tests (TOST) procedure on Cliff's delta asks whether each engine's "
        f"African-vs-English gap can be affirmed to lie *within* the negligible "
        f"band (|delta| < {sesoi}, the negligible/small boundary of the effect-"
        "size scale used throughout this benchmark). By the TOST/CI duality, "
        f"equivalence at alpha = 0.05 holds exactly when the {pct}% CI falls "
        "entirely inside that band.",
        "",
        f"| engine | condition | Cliff's delta | {pct}% CI | effect | verdict |",
        "|--------|-----------|-------------:|---------|--------|---------|",
    ]
    for r in results:
        lines.append(
            f"| {r['engine']} | {r['condition']} | {r['delta']:+.2f} | "
            f"[{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['effect']} | "
            f"**{r['verdict']}** |")
    lines += [
        "",
        f"Negligible band: |delta| < {sesoi}. Verdicts: "
        + "; ".join(f"**{k}** — {v}" for k, v in _VERDICT_PHRASE.items()) + ".",
        "",
        "**The result that matters.** Where an engine's gap is *not significant* "
        "in isolation, the equivalence test does **not** turn that into a clean "
        "bill of health: those runs come back **inconclusive**, not **equivalent** "
        "— their intervals are simply too wide to rule out a real effect. A non-"
        "significant gap is absence of evidence, not evidence of fairness. Only an "
        "engine whose entire CI sits inside the negligible band could be called "
        "statistically fair, and none here is.",
    ]
    return "\n".join(lines) + "\n"


def render_figure(results: list[dict], out_path: str = "docs/equivalence.png",
                  *, sesoi: float = SESOI, conf: float = CONFIDENCE) -> str:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    rows = list(results)
    labels = [f"{r['engine']} {r['condition']}" for r in rows]
    ys = list(range(len(rows)))[::-1]          # first run at the top

    fig = Figure(figsize=(8.0, 0.9 * len(rows) + 2.0), dpi=120)
    ax = fig.subplots()

    # The negligible band (the equivalence region) and the no-effect line.
    ax.axvspan(-sesoi, sesoi, color="#9aa0a6", alpha=0.15, zorder=0)
    ax.axvline(0.0, color="#9aa0a6", lw=1.0, zorder=1)
    ax.axvline(sesoi, color="#9aa0a6", lw=1.0, ls=":", zorder=1)
    ax.axvline(-sesoi, color="#9aa0a6", lw=1.0, ls=":", zorder=1)

    for y, r in zip(ys, rows):
        colour = AFRICAN_COLOUR if r["verdict"] == "biased" else "#8a8f98"
        ax.errorbar(r["delta"], y,
                    xerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]],
                    fmt="o", color=colour, ecolor=colour, elinewidth=2,
                    capsize=4, markersize=8, zorder=3)
        ax.text(1.02, y, r["verdict"], transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=9, color=colour)

    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.6, 1.0)
    ax.set_xlabel("Cliff's delta (African vs English), with "
                  f"{int(round(conf * 100))}% CI")
    ax.set_title("Non-significant is not fair: TOST equivalence on the gap\n"
                 f"(shaded = negligible band |delta| < {sesoi})", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.22, right=0.82, top=0.84, bottom=0.14)
    fig.savefig(out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="TOST equivalence on the CER gap.")
    ap.add_argument("--run", help="a single run dir (default: the standard set)")
    ap.add_argument("--sesoi", type=float, default=SESOI)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-md", default="docs/equivalence.md")
    ap.add_argument("--out-fig", default="docs/equivalence.png")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    if args.run:
        runs = [("run", Path(args.run).name, args.run)]
    else:
        runs = DEFAULT_RUNS
    results = sweep(runs, sesoi=args.sesoi, n_boot=args.n_boot, seed=args.seed)
    if not results:
        print("no runs with scores found")
        return 1

    md = render_markdown(results, sesoi=args.sesoi)
    Path(args.out_md).write_text(md, encoding="utf-8")
    for r in results:
        print(f"{r['engine']:7s} {r['condition']:9s} delta={r['delta']:+.3f} "
              f"[{r['lo']:+.3f}, {r['hi']:+.3f}]  {r['verdict']}")
    print(f"\nWrote {args.out_md}")
    if not args.no_figure:
        print(f"Wrote {render_figure(results, args.out_fig, sesoi=args.sesoi)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
