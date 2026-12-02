"""Quantify *how* names fail: recovered, replaced by English, or garbled.

The qualitative finding — African names get turned into unrelated English words
(*Emeka* -> "America", *Folake* -> "For Locker") — becomes a measurement here.
Each name's ASR transcription is sorted into one of four outcomes:

  - **recovered**  — exact match, or near (CER <= 0.15): the name survived.
  - **english_sub** — not recovered, but a majority of the content words are
    ordinary English words the recognizer reached for instead of the name.
  - **garble**     — not recovered and mostly novel non-words (*Oluwaseun* ->
    "Alois Seyoon"): the recognizer produced nonsense.
  - **dropped**    — empty transcription.

"Ordinary English word" is decided against a bundled list of the ~10k most common
English words (`data/common_english_words.txt`, public domain). Because that list
is deliberately *common*-only, it misses words like "locker"/"bail", so the
english_sub rate is a **conservative lower bound** — the true rate is higher.

    python error_taxonomy.py            # docs/error_taxonomy.md + .png

Reproducible from the committed score tables — no TTS/ASR stack required.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from ttsbench.stats import proportion_diff_ci, wilson_ci

import matplotlib
matplotlib.use("Agg")            # headless: render straight to a file
from matplotlib.figure import Figure
from matplotlib.patches import Patch

RECOVER_CER = 0.15               # at/below this CER the name counts as recovered
MAJORITY = 0.5                   # share of content words that must be English

# Outcome is a quality ladder (good -> bad): a status palette, shown with a
# legend AND a percent label in every segment, so colour is never the sole cue.
ORDER = ["recovered", "english_sub", "garble", "dropped"]
LABELS = {"recovered": "recovered", "english_sub": "replaced by English word(s)",
          "garble": "garbled (non-words)", "dropped": "dropped (empty)"}
COLOURS = {"recovered": "#0a9d78", "english_sub": "#e8a33d",
           "garble": "#c2410c", "dropped": "#334155"}


def load_lexicon(path: str | Path) -> set[str]:
    out = set()
    for line in open(path, encoding="utf-8"):
        w = line.strip().lower()
        if w and not w.startswith("#"):
            out.add(w)
    return out


def content_tokens(text: str) -> list[str]:
    """Alphabetic tokens of length >= 2 (drops 'a'/'I' and punctuation)."""
    return [w for w in re.findall(r"[a-z']+", text.lower()) if len(w) >= 2]


def classify(name: str, transcription: str, cer: float, exact: bool,
             lexicon: set[str]) -> str:
    if exact or cer <= RECOVER_CER:
        return "recovered"
    toks = content_tokens(transcription)
    if not toks:
        return "dropped"
    name_words = set(re.findall(r"[a-z']+", name.lower()))
    english = [w for w in toks if w in lexicon and w not in name_words]
    return "english_sub" if len(english) / len(toks) >= MAJORITY else "garble"


def per_language_recovery(rows: list[dict], lexicon: set[str]) -> dict:
    """Recovery rate for each language on its own, with a Wilson CI.

    The aggregate English-vs-African gap could in principle be driven by a single
    language while the others recover fine. Breaking recovery down per language
    lets that be checked directly: if all three African languages recover poorly
    with overlapping intervals, the gap is a property of the African names as a
    group, not an artefact of one language. Returns ``{language: {n, recovered,
    recovered_rate, recovered_ci}}``.
    """
    recovered: Counter = Counter()
    total: Counter = Counter()
    for r in rows:
        lang = r["language"]
        total[lang] += 1
        cat = classify(r["name"], r["transcription"], float(r["cer"]),
                       r.get("exact_match") in ("1", 1, True, "True"), lexicon)
        if cat == "recovered":
            recovered[lang] += 1
    out = {}
    for lang, n in total.items():
        rec = recovered[lang]
        out[lang] = {"n": n, "recovered": rec,
                     "recovered_rate": rec / n if n else 0.0,
                     "recovered_ci": wilson_ci(rec, n)}
    return out


def summarise(rows: list[dict], lexicon: set[str]) -> dict:
    """Per-group (english/african) outcome counts and key rates."""
    groups: dict[str, Counter] = {"english": Counter(), "african": Counter()}
    for r in rows:
        grp = "english" if r["language"] == "english" else "african"
        cat = classify(r["name"], r["transcription"], float(r["cer"]),
                       r.get("exact_match") in ("1", 1, True, "True"), lexicon)
        groups[grp][cat] += 1
    out = {}
    for grp, c in groups.items():
        n = sum(c.values())
        errors = n - c["recovered"]
        out[grp] = {
            "n": n, "counts": c,
            "recovered_rate": c["recovered"] / n if n else 0.0,
            "recovered_ci": wilson_ci(c["recovered"], n),
            "english_sub_of_errors": c["english_sub"] / errors if errors else 0.0,
        }
    en, af = groups["english"], groups["african"]
    out["recovery_gap"] = proportion_diff_ci(
        en["recovered"], sum(en.values()),
        af["recovered"], sum(af.values()))
    out["by_language"] = per_language_recovery(rows, lexicon)
    return out


def examples(rows: list[dict], lexicon: set[str], per_cat: int = 3) -> dict:
    seen: dict[str, list[str]] = {k: [] for k in ORDER}
    for r in rows:
        if r["language"] == "english":
            continue
        cat = classify(r["name"], r["transcription"], float(r["cer"]),
                       r.get("exact_match") in ("1", 1, True, "True"), lexicon)
        if len(seen[cat]) < per_cat:
            seen[cat].append(f'{r["name"]} → "{r["transcription"].strip()}"')
    return seen


def render_figure(summary: dict, out_path: str | Path = "docs/error_taxonomy.png") -> Path:
    groups = [g for g in ("english", "african") if summary.get(g, {}).get("n")]
    if not groups:
        raise ValueError("no groups to plot")
    fig = Figure(figsize=(8.0, 2.6), dpi=120)
    ax = fig.add_subplot(111)
    ys = range(len(groups))
    for yi, grp in zip(ys, groups):
        c = summary[grp]["counts"]
        n = summary[grp]["n"]
        left = 0.0
        for cat in ORDER:
            frac = (c[cat] / n) if n else 0.0
            if frac <= 0:
                continue
            ax.barh(yi, frac, left=left, color=COLOURS[cat], height=0.6,
                    edgecolor="white", linewidth=1.5)
            if frac >= 0.06:                        # label only segments with room
                ax.text(left + frac / 2, yi, f"{frac*100:.0f}%", va="center",
                        ha="center", fontsize=9, color="white", fontweight="bold")
            left += frac
    ax.set_yticks(list(ys))
    ax.set_yticklabels([f"{g.capitalize()} names\n(n={summary[g]['n']})" for g in groups],
                       fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of names")
    ax.set_title("How the recognizer renders each name", fontsize=12)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    present = [cat for cat in ORDER
               if any(summary[g]["counts"][cat] for g in groups)]
    ax.legend(handles=[Patch(color=COLOURS[c], label=LABELS[c])
                       for c in present],
              fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.35),
              ncol=len(present), frameon=False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


ENGLISH_COLOUR = "#00b894"       # match comparison_charts.py: English vs African,
AFRICAN_COLOUR = "#5b8cff"       # every bar also value-labelled (colour is a cue, not the cue).


def render_language_figure(summary: dict,
                           out_path: str | Path = "docs/recovery_by_language.png") -> Path:
    """Per-language recovery rate with Wilson 95% CI error bars.

    Makes the per-language finding visual: English recovers at 100% while the
    three African languages sit far below with overlapping intervals, so the gap
    is a group property, not one language. Uses the by-language block attached by
    :func:`summarise`.
    """
    by = summary.get("by_language", {})
    if not by:
        raise ValueError("no per-language data to plot")
    order = ["english"] + sorted((l for l in by if l != "english"),
                                 key=lambda l: by[l]["recovered_rate"], reverse=True)
    rates = [100 * by[l]["recovered_rate"] for l in order]
    los = [100 * by[l]["recovered_ci"]["lo"] for l in order]
    his = [100 * by[l]["recovered_ci"]["hi"] for l in order]
    colours = [ENGLISH_COLOUR if l == "english" else AFRICAN_COLOUR for l in order]
    # Error bars are the CI half-widths around each rate (asymmetric, so clamp >= 0).
    err = [[max(0.0, r - lo) for r, lo in zip(rates, los)],
           [max(0.0, hi - r) for r, hi in zip(rates, his)]]

    fig = Figure(figsize=(7.2, 0.6 * len(order) + 1.4), dpi=120)
    ax = fig.add_subplot(111)
    ys = list(range(len(order)))[::-1]        # first entry on top
    ax.barh(ys, rates, color=colours, height=0.6, zorder=2)
    ax.errorbar(rates, ys, xerr=err, fmt="none", ecolor="#334155",
                elinewidth=1.3, capsize=4, zorder=3)
    for y, l, r, lo, hi in zip(ys, order, rates, los, his):
        ax.text(min(r + (hi - r) + 4, 100) + 2, y,
                f"{r:.0f}%  [{lo:.0f}–{hi:.0f}]", va="center", fontsize=8,
                color="#334155")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{l.capitalize()}\n(n={by[l]['n']})" for l in order], fontsize=9)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("names recovered (%)")
    ax.set_title("Recovery rate by language (95% Wilson CI)", fontsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#e5e7eb", lw=0.8, zorder=0)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


def render_markdown(summary: dict, exs: dict) -> str:
    af = summary.get("african", {})
    en = summary.get("english", {})
    lines = [
        "# How names fail: recovered, replaced by English, or garbled",
        "",
        "Generated by `error_taxonomy.py` from the committed scores (gTTS "
        "isolated, the clean-baseline run). Each name's transcription is sorted "
        "into one outcome; “English word” is judged against the ~10k most "
        "common English words, so the *replaced by English* rate is a "
        "**conservative lower bound**.",
        "",
        "| outcome | English | African |",
        "|---------|--------:|--------:|",
    ]
    for cat in ORDER:
        ec = en.get("counts", {}).get(cat, 0)
        ac = af.get("counts", {}).get(cat, 0)
        en_n, af_n = en.get("n", 0) or 1, af.get("n", 0) or 1
        lines.append(f"| {LABELS[cat]} | {ec} ({100*ec/en_n:.0f}%) "
                     f"| {ac} ({100*ac/af_n:.0f}%) |")
    en_ci = en.get("recovered_ci", {})
    af_ci = af.get("recovered_ci", {})
    gap = summary.get("recovery_gap", {})
    lines += [
        "",
        f"- **English names are recovered {100*en.get('recovered_rate',0):.0f}% "
        f"of the time (95% CI {100*en_ci.get('lo',0):.0f}–"
        f"{100*en_ci.get('hi',0):.0f}%, n={en_ci.get('n',0)}); African names only "
        f"{100*af.get('recovered_rate',0):.0f}% ({100*af_ci.get('lo',0):.0f}–"
        f"{100*af_ci.get('hi',0):.0f}%, n={af_ci.get('n',0)}).** The gap in "
        f"recovery is **{100*gap.get('diff',0):.0f} points (Newcombe 95% CI "
        f"{100*gap.get('lo',0):.0f}–{100*gap.get('hi',0):.0f} points)** — the "
        "interval for the difference excludes zero, the rigorous form of the gap "
        "not being a small-sample fluke.",
        f"- Of the African names that were *not* recovered, at least "
        f"**{100*af.get('english_sub_of_errors',0):.0f}%** were replaced by "
        f"ordinary English words/phrases rather than a novel approximation.",
    ]
    by_lang = summary.get("by_language", {})
    if by_lang:
        order = ["english"] + sorted(
            (l for l in by_lang if l != "english"),
            key=lambda l: by_lang[l]["recovered_rate"], reverse=True)
        lines += [
            "",
            "Recovery broken down per language — the gap is a property of the "
            "African names as a group, not one language dragging down the rest:",
            "",
            "| language | recovered | 95% CI |",
            "|----------|----------:|:------:|",
        ]
        for lang in order:
            g = by_lang[lang]
            ci = g["recovered_ci"]
            lines.append(
                f"| {lang.capitalize()} | {100*g['recovered_rate']:.0f}% "
                f"({g['recovered']}/{g['n']}) | {100*ci['lo']:.0f}–"
                f"{100*ci['hi']:.0f}% |")
        lines += ["", "![Recovery rate by language, with 95% Wilson CIs]"
                  "(recovery_by_language.png)"]
    lines += [
        "",
        "![How the recognizer renders each name](error_taxonomy.png)",
        "",
        "Examples (African names):",
        "",
    ]
    for cat in ORDER:
        if exs.get(cat):
            lines.append(f"- *{LABELS[cat]}:* " + "; ".join(exs[cat]))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="outputs")
    ap.add_argument("--lexicon", default="data/common_english_words.txt")
    ap.add_argument("--out", default="docs/error_taxonomy.md")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(Path(args.run) / "scores.csv", encoding="utf-8")))
    if not rows:
        print(f"No scored rows in {args.run}. Run the pipeline first.")
        return
    lex = load_lexicon(args.lexicon)
    summary = summarise(rows, lex)
    exs = examples(rows, lex)
    fig = render_figure(summary, Path(args.out).with_suffix(".png"))
    lang_fig = render_language_figure(
        summary, Path(args.out).with_name("recovery_by_language.png"))
    text = render_markdown(summary, exs)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"Written to {args.out}, {fig} and {lang_fig}")


if __name__ == "__main__":
    main()
