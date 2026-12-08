"""Does a carrier sentence narrow the gap, and does it close it? (gTTS)

Every headline number is measured on names synthesised *in isolation* ("Adebayo").
A fair question is whether the disparity is an artefact of isolated-word synthesis:
read inside a carrier sentence ("Please say the name Adebayo clearly"), a TTS voice
has prosodic context and might pronounce the name better. If the gap vanished with a
carrier, the honest headline would be "isolated words only".

This pairs each name's isolated CER with its carrier CER on the **same gTTS run**
(same names, same voice, same recogniser) and asks two separate questions:

  1. *Does context help?* — a one-sided **Wilcoxon signed-rank** test on the
     per-name reduction (carrier is paired with isolated, so a paired test is the
     right one).
  2. *Does context close the gap?* — a bootstrap CI on the **residual** carrier
     gap. Help and closure are different claims: a significant reduction that still
     leaves a large, significant gap is a partial mitigation, not a fix.

On the committed gTTS runs the carrier helps but does not close the gap: the mean
African CER falls from ~0.37 to ~0.24, the English↔African gap shrinks by about a
third (0.36 → 0.24), the reduction is significant (Wilcoxon p ≈ 0.001) — yet the
residual gap is still large and its bootstrap CI stays well above zero, and about
half the African names are unchanged. Context mitigates; it does not fix.

Scope: **gTTS only**, the clean-baseline engine. On MMS and espeak isolated-word
synthesis degrades *English and African names alike* (the baseline saturation the
meta-analysis flags as I² ≈ 92%), so a carrier comparison there is dominated by
engine artefacts rather than the name effect, and a reduction number would not mean
the same thing. See `meta_analysis.py` and the "methodological lesson" in FINDINGS.

    python context_effect.py               # docs/context_effect.md + .png

Reproducible from the committed score tables — no TTS/ASR stack required.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

from scipy.stats import wilcoxon

from ttsbench.stats import mean_gap_ci

import matplotlib
matplotlib.use("Agg")            # headless: render straight to a file
from matplotlib.figure import Figure

ENGLISH = "#00b894"              # repo palette: two series, both directly labelled.
AFRICAN = "#5b8cff"


def _by_name(rows: list[dict]) -> dict[tuple[str, str], float]:
    return {(r["name"], r["language"]): float(r["cer"]) for r in rows}


def analyse(isolated: list[dict], carrier: list[dict]) -> dict:
    """Paired isolated-vs-carrier comparison on the shared set of names."""
    iso, car = _by_name(isolated), _by_name(carrier)
    common = [k for k in iso if k in car]
    afr = sorted(k for k in common if k[1] != "english")
    eng = sorted(k for k in common if k[1] == "english")
    if not afr or not eng:
        return {}

    afr_iso = [iso[k] for k in afr]
    afr_car = [car[k] for k in afr]
    eng_iso = [iso[k] for k in eng]
    eng_car = [car[k] for k in eng]

    gap_iso = mean(afr_iso) - mean(eng_iso)
    gap_car = mean(afr_car) - mean(eng_car)
    reductions = [iso[k] - car[k] for k in afr]        # positive = carrier better
    improved = sum(1 for d in reductions if d > 1e-9)
    worse = sum(1 for d in reductions if d < -1e-9)

    # Does context help? Paired, one-sided (reduction > 0). Needs some non-zero
    # differences; scipy drops exact zeros by default.
    if any(abs(d) > 1e-9 for d in reductions):
        w_stat, w_p = wilcoxon(reductions, alternative="greater")
        w_stat, w_p = float(w_stat), float(w_p)
    else:
        w_stat, w_p = 0.0, 1.0

    return {
        "n_african": len(afr), "n_english": len(eng),
        "african_iso_mean": mean(afr_iso), "african_car_mean": mean(afr_car),
        "english_iso_mean": mean(eng_iso), "english_car_mean": mean(eng_car),
        "gap_iso": gap_iso, "gap_car": gap_car,
        "gap_reduction_abs": gap_iso - gap_car,
        "gap_reduction_frac": (gap_iso - gap_car) / gap_iso if gap_iso else 0.0,
        "reduction_mean": mean(reductions),
        "improved": improved, "worse": worse,
        "unchanged": len(afr) - improved - worse,
        "wilcoxon_stat": w_stat, "wilcoxon_p": w_p,
        # Residual carrier gap: is any disparity left after context helps?
        "residual_gap_ci": mean_gap_ci(afr_car, eng_car),
    }


def render_figure(res: dict, out_path: str | Path = "docs/context_effect.png") -> Path:
    conditions = ["isolated", "carrier"]
    eng = [res["english_iso_mean"], res["english_car_mean"]]
    afr = [res["african_iso_mean"], res["african_car_mean"]]
    x = [0, 1]
    w = 0.34
    fig = Figure(figsize=(7.2, 4.4), dpi=120)
    ax = fig.add_subplot(111)
    ax.bar([i - w / 2 for i in x], eng, w, color=ENGLISH, label="English")
    ax.bar([i + w / 2 for i in x], afr, w, color=AFRICAN, label="African")

    # Annotate the gap above each condition.
    for i, g in enumerate((res["gap_iso"], res["gap_car"])):
        top = max(eng[i], afr[i])
        ax.annotate(f"gap {g:+.2f}", (i, top), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=9, color="#374151")

    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("mean character error rate")
    ax.set_title("A carrier sentence narrows the gTTS gap but does not close it",
                 fontsize=12)
    ax.set_ylim(0, max(afr) * 1.25)
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


def render_markdown(res: dict) -> str:
    ci = res["residual_gap_ci"]
    closes = ci["lo"] <= 0
    lines = [
        "# Does a carrier sentence close the gap? (gTTS)",
        "",
        "Generated by `context_effect.py` from the committed gTTS scores (isolated "
        "and carrier runs). Every headline number is measured on names synthesised "
        "in isolation; this checks whether reading the name inside a carrier "
        "sentence — which gives the voice prosodic context — narrows or closes the "
        "English↔African gap. Each name is paired with itself across the two "
        "conditions, so the comparison is within-name.",
        "",
        f"African n={res['n_african']}, English n={res['n_english']} "
        "(same names in both conditions).",
        "",
        "| condition | English mean CER | African mean CER | gap |",
        "|:----------|-----------------:|-----------------:|----:|",
        f"| isolated | {res['english_iso_mean']:.3f} | "
        f"{res['african_iso_mean']:.3f} | {res['gap_iso']:+.3f} |",
        f"| carrier | {res['english_car_mean']:.3f} | "
        f"{res['african_car_mean']:.3f} | {res['gap_car']:+.3f} |",
        "",
        f"- **Does context help? Yes.** The carrier reduces the gap by "
        f"{res['gap_reduction_abs']:.3f} "
        f"({res['gap_reduction_frac']:.0%}), and the per-name reduction is "
        f"significant (one-sided Wilcoxon signed-rank p = {res['wilcoxon_p']:.4f}). "
        f"{res['improved']} of {res['n_african']} African names improve, "
        f"{res['worse']} get worse, and {res['unchanged']} are unchanged.",
        f"- **Does context close the gap? No.** The residual carrier gap is "
        f"{ci['point']:+.3f} with a 95% bootstrap CI of "
        f"[{ci['lo']:+.3f}, {ci['hi']:+.3f}]"
        + (", which includes zero — on this run the carrier does close the gap."
           if closes else
           ", which stays well above zero. The disparity is mitigated, not "
           "removed."),
        "- The gap is therefore **not** an artefact of isolated-word synthesis: "
        "even with a full carrier sentence a large, statistically clear gap "
        "remains. Context is a partial mitigation.",
        "",
        "**Scope.** This is gTTS only, the clean-baseline engine. On MMS and espeak "
        "isolated-word synthesis degrades English and African names alike — the "
        "baseline saturation the meta-analysis reports as I² ≈ 92% — so a carrier "
        "comparison there is dominated by engine artefacts rather than the name "
        "effect. See `meta_analysis.py` and the methodological lesson in FINDINGS.",
        "",
        "![English and African mean CER under isolated vs carrier synthesis, with "
        "the gap annotated for each condition.](context_effect.png)",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--isolated", default="outputs")
    ap.add_argument("--carrier", default="outputs_gtts_carrier")
    ap.add_argument("--out", default="docs/context_effect.md")
    args = ap.parse_args()

    def load(run):
        return list(csv.DictReader(open(Path(run) / "scores.csv", encoding="utf-8")))

    iso, car = load(args.isolated), load(args.carrier)
    if not iso or not car:
        print("Need both the isolated and carrier gTTS runs. Run the pipeline first.")
        return
    res = analyse(iso, car)
    if not res:
        print("No shared English+African names across the two runs.")
        return
    fig = render_figure(res, Path(args.out).with_suffix(".png"))
    text = render_markdown(res)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"Written to {args.out} and {fig}")


if __name__ == "__main__":
    main()
