"""A simultaneous confidence band for each CER distribution (DKW)

`ecdf_ks.py` reports the single *point* where the English and African CDFs diverge
most — the Kolmogorov-Smirnov statistic. This script reports the companion
*simultaneous* object: a **Dvoretzky-Kiefer-Wolfowitz** confidence band that
contains each group's whole true CDF, at **every** threshold at once, with 95%
confidence. The band has constant half-width ``ε = sqrt(ln(2/α) / (2n))`` around
the empirical CDF (see `ttsbench.stats.dkw_band`).

The payoff is a distribution-free, whole-distribution verdict. The African CER CDF
lies below the English one (African names score higher); the two 95% bands
**separate** wherever the observed gap between the CDFs exceeds the summed band
half-widths. On the committed gTTS run the gap peaks at ≈ 0.82 (near CER 0.11),
while the two band half-widths sum to ≈ 0.48 — so the bands separate by a margin of
≈ **0.34**. Even allowing for simultaneous sampling error at 95%, the distributions
are distinct, not merely different at one point (KS) or on average (Mann-Whitney).

Honest about what it is and is not:

  - The band is **conservative by design**. DKW with the Massart constant is a
    worst-case bound, and the English band is wide because the English sample is
    small (n = 20, so ε ≈ 0.30) — yet the bands still separate. A tighter
    (bootstrap or Clopper-Pearson-pointwise) band would separate by more, so this
    is a lower bound on the evidence.
  - Joint confidence over both bands is at least 1 − 2α by a union bound, i.e. this
    is conservative on top of DKW; the reported margin is not inflated.
  - It is **one engine's isolated run** (the clean baseline). It complements, and
    does not replace, the KS test, the first-order-dominance check
    (`stochastic_dominance.py`) and the per-engine replication.

    python ecdf_band.py              # docs/ecdf_band.md + .png

Reproducible from the committed score tables — no TTS/ASR stack required.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ttsbench.stats import cers_by_language, dkw_band, dkw_separation, ecdf

import matplotlib
matplotlib.use("Agg")            # headless: render straight to a file
from matplotlib.figure import Figure

ENGLISH_COLOUR = "#00b894"       # match the rest of the repo: English vs African,
AFRICAN_COLOUR = "#5b8cff"       # with a label/legend so colour is never the sole cue.


def analyse(rows: list[dict], *, alpha: float = 0.05) -> dict:
    by = cers_by_language(rows)
    eng = by.get("english", [])
    afr = [c for lang, cers in by.items() if lang != "english" for c in cers]
    if len(eng) < 2 or len(afr) < 2:
        return {}
    return {
        "english_band": dkw_band(eng, alpha=alpha),
        "african_band": dkw_band(afr, alpha=alpha),
        "separation": dkw_separation(afr, eng, alpha=alpha),
        "english": eng, "african": afr, "alpha": alpha,
    }


def _step_xy(values: list[float], xs: list[float]) -> tuple[list[float], list[float]]:
    return xs, [ecdf(values, x) for x in xs]


def render_figure(res: dict, out_path: str | Path = "docs/ecdf_band.png") -> Path:
    eng, afr = res["english"], res["african"]
    ee = res["english_band"]["eps"]
    ea = res["african_band"]["eps"]
    xmax = max(max(eng), max(afr))
    xs = [i / 200.0 * xmax for i in range(201)]
    fig = Figure(figsize=(7.6, 4.2), dpi=120)
    ax = fig.add_subplot(111)
    for vals, eps, colour, label in (
            (eng, ee, ENGLISH_COLOUR, "English"),
            (afr, ea, AFRICAN_COLOUR, "African")):
        _, ys = _step_xy(vals, xs)
        lo = [max(0.0, y - eps) for y in ys]
        hi = [min(1.0, y + eps) for y in ys]
        ax.step(xs, ys, where="post", color=colour, lw=2, label=f"{label} ECDF", zorder=3)
        ax.fill_between(xs, lo, hi, step="post", color=colour, alpha=0.18, zorder=1)
    sep = res["separation"]
    ax.axvline(sep["sup_at"], color="#334155", ls=":", lw=1.2, zorder=2)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("character error rate (CER)")
    ax.set_ylabel("P(CER ≤ x)")
    ax.set_title(f"CER CDFs with {int((1-res['alpha'])*100)}% DKW bands "
                 "(bands separate → distributions differ)", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.8, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


def render_markdown(res: dict) -> str:
    sep = res["separation"]
    eb, ab = res["english_band"], res["african_band"]
    pct = int((1 - res["alpha"]) * 100)
    verdict = ("the two bands **separate**" if sep["separated"]
               else "the two bands do **not** separate")
    lines = [
        f"# Simultaneous {pct}% confidence bands for each CER distribution (DKW)",
        "",
        "Generated by `ecdf_band.py` from the committed gTTS scores. `ecdf_ks.py` "
        "reports the single point of maximum divergence (the KS statistic); this is "
        "the companion **simultaneous** object — a Dvoretzky-Kiefer-Wolfowitz band "
        f"that contains each group's whole true CDF, at every threshold at once, with "
        f"{pct}% confidence. Band half-width is `ε = sqrt(ln(2/α) / (2n))`.",
        "",
        "| group | n | band half-width ε |",
        "|:------|--:|------------------:|",
        f"| English | {eb['n']} | {eb['eps']:.3f} |",
        f"| African | {ab['n']} | {ab['eps']:.3f} |",
        "",
        f"- The CDF gap peaks at **{sep['sup_gap']:.3f}** (near CER "
        f"{sep['sup_at']:.3f}), while the two band half-widths sum to "
        f"**{eb['eps'] + ab['eps']:.3f}** — so {verdict} by a margin of "
        f"**{sep['margin']:+.3f}**. Even allowing for simultaneous sampling error at "
        f"{pct}%, the African and English CER distributions are distinct — not merely "
        "different at one point (KS) or on average (Mann-Whitney).",
        f"- **Conservative by design.** DKW is a worst-case bound, and the English "
        f"band is wide because its sample is small (n = {eb['n']}, ε ≈ {eb['eps']:.2f}) "
        "— yet the bands still separate. A tighter (bootstrap) band would separate by "
        "more, so this margin is a lower bound on the evidence. Joint confidence over "
        "both bands is at least 1 − 2α by a union bound.",
        "- It is **one engine's isolated run** (the clean baseline). It complements — "
        "does not replace — the KS test, the first-order-dominance check "
        "(`stochastic_dominance.py`) and the per-engine replication.",
        "",
        f"![CER CDFs with {pct}% DKW confidence bands](ecdf_band.png)",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="outputs")
    ap.add_argument("--out", default="docs/ecdf_band.md")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(Path(args.run) / "scores.csv", encoding="utf-8")))
    if not rows:
        print(f"No scored rows in {args.run}. Run the pipeline first.")
        return
    res = analyse(rows, alpha=args.alpha)
    if not res:
        print("Need at least two names per group to build a band.")
        return
    fig = render_figure(res, Path(args.out).with_suffix(".png"))
    text = render_markdown(res)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"Written to {args.out} and {fig}")


if __name__ == "__main__":
    main()
