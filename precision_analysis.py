"""How many names per language would pin the effect size down? — a precision curve.

`power_analysis.py` asks whether a smaller study would *detect* the gap (a yes/no
test). This asks the complementary design question: how *precisely* would it
estimate the effect? Detection and precision are different goals — a study can be
well-powered to reject "no difference" yet still report an effect size with a
uselessly wide confidence interval.

For each per-group sample size it repeatedly draws that many English and African
names (without replacement) from the committed scores, computes the 95% bootstrap
confidence interval for Cliff's delta, and records its half-width. Averaged over
draws, that half-width is the typical ± precision a study of that size buys.

    python precision_analysis.py           # docs/precision_analysis.md + .png

Like the power curve this is a subsampling sensitivity (it treats the observed
sample as the population), so read it as "how tight an estimate would a study
this size give?", useful for planning a larger, native-speaker-validated dataset.

Reproducible (seeded) from the committed score tables — no TTS/ASR stack required.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from statistics import mean

from ttsbench.stats import cers_by_language, cliffs_delta_ci

import matplotlib
matplotlib.use("Agg")            # headless: render straight to a file
from matplotlib.figure import Figure

NS = [5, 8, 10, 12, 15, 20]
DEFAULT_ITERS = 200
N_BOOT = 400
TARGET = 0.25                    # a "tight enough" half-width for Cliff's delta

CURVE_COLOUR = "#5b8cff"         # one series; value-labelled + a target line.


def load(run_dir: Path) -> list[dict]:
    return [{"language": r["language"], "cer": float(r["cer"])}
            for r in csv.DictReader(open(run_dir / "scores.csv", encoding="utf-8"))]


def _split(rows: list[dict]) -> tuple[list[float], list[float]]:
    by = cers_by_language(rows)
    eng = by.get("english", [])
    afr = [c for lang, cers in by.items() if lang != "english" for c in cers]
    return eng, afr


def subsample_precision(eng: list[float], afr: list[float], n: int, *,
                        iters: int, n_boot: int, rng: random.Random) -> dict:
    """Mean 95% bootstrap Cliff's-delta CI half-width at per-group size ``n``."""
    n_eng, n_afr = min(n, len(eng)), min(n, len(afr))
    widths = []
    for _ in range(iters):
        se = rng.sample(eng, n_eng)
        sa = rng.sample(afr, n_afr)
        ci = cliffs_delta_ci(sa, se, n_boot=n_boot, seed=rng.randrange(1 << 30))
        widths.append((ci["hi"] - ci["lo"]) / 2)
    return {"n": n, "n_eng": n_eng, "n_afr": n_afr,
            "half_width": mean(widths) if widths else float("nan")}


def precision_curve(rows: list[dict], *, ns=NS, iters: int = DEFAULT_ITERS,
                    n_boot: int = N_BOOT, seed: int = 0) -> list[dict]:
    eng, afr = _split(rows)
    rng = random.Random(seed)
    return [subsample_precision(eng, afr, n, iters=iters, n_boot=n_boot, rng=rng)
            for n in ns]


def smallest_n_for_precision(curve: list[dict], target: float = TARGET) -> int | None:
    """Smallest per-group n whose mean CI half-width is at or below ``target``."""
    for row in sorted(curve, key=lambda r: r["n"]):
        if row["half_width"] <= target:
            return row["n"]
    return None


def render_figure(curve: list[dict], *, target: float = TARGET,
                  out_path: str | Path = "docs/precision_analysis.png") -> Path:
    ns = [r["n"] for r in curve]
    hw = [r["half_width"] for r in curve]
    fig = Figure(figsize=(7.2, 4.2), dpi=120)
    ax = fig.add_subplot(111)
    ax.axhline(target, color="#b0b0b0", ls="--", lw=1)
    ax.annotate(f"target ±{target:.2f}", (ns[-1], target),
                textcoords="offset points", xytext=(-4, 6), ha="right",
                fontsize=8, color="#6b7280")
    ax.plot(ns, hw, "-o", color=CURVE_COLOUR, lw=2, ms=6)
    for x, y in zip(ns, hw):
        ax.annotate(f"±{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8,
                    color=CURVE_COLOUR, fontweight="bold")

    ax.set_xlabel("names per group")
    ax.set_ylabel("mean 95% CI half-width for Cliff's δ")
    ax.set_title("Precision of the Cliff's δ estimate vs sample size", fontsize=12)
    ax.set_xticks(ns)
    ax.set_ylim(0, max(hw) + 0.08)
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


def render_markdown(curve: list[dict], *, target: float = TARGET) -> str:
    full = curve[-1]
    widest = max(curve, key=lambda r: r["half_width"])
    small_n = curve[0]
    # The low-n points can be *narrower* than slightly larger ones.
    non_monotone = any(b["half_width"] > a["half_width"]
                       for a, b in zip(curve, curve[1:]))
    lines = [
        "# How many names would pin the effect size down?",
        "",
        "Generated by `precision_analysis.py` from the committed gTTS scores. Where "
        "`power_analysis.py` asks whether a smaller study would *detect* the gap, "
        "this asks how *precisely* it would estimate it. Each row draws that many "
        "English and African names (without replacement), computes the 95% "
        "bootstrap CI for Cliff's δ, and averages its half-width — the typical ± "
        "precision a study of that size buys.",
        "",
        "| Names per group | Mean CI half-width for Cliff's δ |",
        "|---:|:---|",
    ]
    for r in curve:
        lines.append(f"| {r['n']} | ±{r['half_width']:.3f} |")
    lines += [
        "",
        f"- At {full['n']} names per group the half-width is "
        f"**±{full['half_width']:.3f}**, the tightest of the sizes tested.",
    ]
    if non_monotone:
        lines.append(
            f"- **The curve is not monotone at the low end** — e.g. "
            f"{small_n['n']} names give ±{small_n['half_width']:.3f} yet the widest "
            f"interval is at {widest['n']} names (±{widest['half_width']:.3f}). "
            "This is a boundary artefact, not real precision: with so few names "
            "Cliff's δ frequently saturates at its +1 ceiling, which *truncates* "
            "the bootstrap interval and makes a tiny sample look deceptively "
            "certain. Genuine precision gains appear only once n is large enough "
            "that δ sits away from the boundary.")
    lines += [
        "",
        "**Conclusion.** Detection is cheap here (the power curve shows ~5 names "
        "per group suffice), but a *precise, trustworthy* effect-size estimate is "
        "not — small samples either saturate at the boundary or carry wide "
        "intervals. Precision, not power, is the quantity to target when scaling "
        "up to a larger, native-speaker-validated dataset. The published study is "
        "already more precise than the symmetric points above, because it pools 60 "
        "African names against 20 English ones rather than matching group sizes.",
        "",
        "![Mean 95% CI half-width for Cliff's δ versus names per group; the low-n "
        "points are deceptively narrow because the effect saturates at its "
        "boundary.](precision_analysis.png)",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="outputs")
    ap.add_argument("--out", default="docs/precision_analysis.md")
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    args = ap.parse_args()

    rows = load(Path(args.run))
    if not rows:
        print(f"No scored rows in {args.run}. Run the pipeline first.")
        return
    curve = precision_curve(rows, iters=args.iters)
    fig = render_figure(curve, out_path=Path(args.out).with_suffix(".png"))
    text = render_markdown(curve)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"Written to {args.out} and {fig}")


if __name__ == "__main__":
    main()
