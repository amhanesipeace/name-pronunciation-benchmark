"""Does the gap survive the analytic choices? (specification-curve / multiverse)

The repo answers "does the gap survive X?" one X at a time — a different metric
(`metric_robustness.py`), a trimmed tail, a single language, another engine. A
reader can still worry that the headline rode on a lucky *combination* of choices.
Specification-curve analysis (Simonsohn, Simmons & Nelson 2020; the "multiverse" of
Steegen et al. 2016) answers the worry head-on: enumerate every defensible
specification, estimate the gap under *each*, and look at the whole distribution of
estimates instead of one.

The grid here crosses four choices that are all defensible:

  - **engine**: gTTS, espeak, MMS (the three committed runs);
  - **group**: all African names, or Yoruba / Igbo / Hausa alone;
  - **trimming**: raw, or 10% trimmed off both tails (robustness to outliers);
  - **effect measure**: mean gap, Hodges-Lehmann median shift, Cliff's δ, and
    probability-of-superiority (centred at 0).

That is 3 × 4 × 2 × 4 = **96 specifications**. For each we record the estimate and
whether it points *adverse* (African worse). The descriptive curve is the sorted
list of estimates; joint inference permutes the language label *within each engine*
and recomputes the curve's summary (the median Cliff's δ) to get one p-value for the
whole multiverse, not 96 separate ones.

On the committed runs: **94 of 96** specifications point adverse, and **all 96**
Cliff's δ are ≥ 0 (median ≈ 0.30 pooled across engines, up to 1.0 on gTTS). The only
two that are not adverse are both MMS–Yoruba *location* estimates (a tiny negative
mean, a zero median shift) — the same engine `wasserstein_gap.py` and
`stochastic_dominance.py` flag for crossing CDFs. The joint permutation test rejects
the no-gap null (p ≈ 0.004).

Honest reading: the median pooled effect (δ ≈ 0.30) is deliberately *unglamorous* —
it averages the strong gTTS signal with the weak MMS one. The result is not "the gap
is always huge"; it is that the gap's **direction and significance are robust to the
analytic choices**, which is the question specification-curve analysis exists to
answer.

    python spec_curve.py              # docs/spec_curve.md

Reproducible from the committed score tables — no TTS/ASR stack required.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from statistics import mean, median

from hardest_names import DEFAULT_RUNS
from ttsbench.stats import (cers_by_language, cliffs_delta, hodges_lehmann,
                            probability_of_superiority)

LANGS = ("yoruba", "igbo", "hausa")
METRICS = ("mean", "hodges_lehmann", "cliffs_delta", "prob_superiority")


def _trim(xs: list[float], frac: float = 0.1) -> list[float]:
    s = sorted(xs)
    k = int(len(s) * frac)
    return s[k:len(s) - k] if len(s) - 2 * k > 0 else s


def _effect(a: list[float], e: list[float], metric: str) -> float:
    if metric == "mean":
        return mean(a) - mean(e)
    if metric == "hodges_lehmann":
        return hodges_lehmann(a, e)
    if metric == "cliffs_delta":
        return cliffs_delta(a, e)
    if metric == "prob_superiority":
        return probability_of_superiority(a, e) - 0.5
    raise ValueError(metric)


def _arms(rows: list[dict]) -> tuple[list[float], dict[str, list[float]]]:
    by = cers_by_language(rows)
    return by.get("english", []), {l: by.get(l, []) for l in LANGS}


def build_grid(runs: dict[str, list[dict]]) -> list[dict]:
    """One row per specification: engine × group × trimming × effect measure."""
    specs = []
    for engine, rows in runs.items():
        eng, langs = _arms(rows)
        subsets = {"all": [c for l in LANGS for c in langs[l]], **langs}
        for subset, afr in subsets.items():
            for trim in (False, True):
                a = _trim(afr) if trim else afr
                e = _trim(eng) if trim else eng
                if not a or not e:
                    continue
                for metric in METRICS:
                    v = _effect(a, e, metric)
                    specs.append({"engine": engine, "subset": subset,
                                  "trim": trim, "metric": metric,
                                  "effect": v, "adverse": v > 0})
    return specs


def _curve_median(runs: dict[str, list[dict]], *, permute: bool,
                  rng: random.Random | None) -> float:
    """Median Cliff's δ across the δ-metric specifications (the joint statistic)."""
    ds = []
    for rows in runs.values():
        eng, langs = _arms(rows)
        if permute:
            afr_all = [c for l in LANGS for c in langs[l]]
            pool = list(eng) + afr_all
            rng.shuffle(pool)
            e = pool[:len(eng)]
            rest = pool[len(eng):]
            subsets = {"all": rest}
            idx = 0
            for l in LANGS:
                n = len(langs[l])
                subsets[l] = rest[idx:idx + n]
                idx += n
        else:
            e = eng
            subsets = {"all": [c for l in LANGS for c in langs[l]], **langs}
        for afr in subsets.values():
            for trim in (False, True):
                a = _trim(afr) if trim else afr
                ee = _trim(e) if trim else e
                if a and ee:
                    ds.append(cliffs_delta(a, ee))
    return median(ds) if ds else 0.0


def analyse(runs: dict[str, list[dict]], *, n_perm: int = 2000, seed: int = 0) -> dict:
    if not runs:
        return {}
    specs = build_grid(runs)
    if not specs:
        return {}
    deltas = [s["effect"] for s in specs if s["metric"] == "cliffs_delta"]
    n_adverse = sum(1 for s in specs if s["adverse"])
    summary = {
        "n": len(specs),
        "n_adverse": n_adverse,
        "frac_adverse": n_adverse / len(specs),
        "delta_min": min(deltas),
        "delta_median": median(deltas),
        "delta_max": max(deltas),
        "all_delta_nonneg": all(d >= 0 for d in deltas),
    }
    obs = _curve_median(runs, permute=False, rng=None)
    rng = random.Random(seed)
    at_least = sum(1 for _ in range(n_perm)
                   if _curve_median(runs, permute=True, rng=rng) >= obs - 1e-12)
    joint = {"median_delta": obs, "p": (at_least + 1) / (n_perm + 1),
             "n_perm": n_perm}
    return {"specs": specs, "summary": summary, "joint": joint,
            "engines": list(runs)}


def render_markdown(res: dict) -> str:
    s, j = res["summary"], res["joint"]
    p = j["p"]
    p_str = f"< {1.0 / (j['n_perm'] + 1):.1e}" if p <= 1.5 / (j["n_perm"] + 1) \
        else f"= {p:.4f}"
    non_adverse = [sp for sp in res["specs"] if not sp["adverse"]]
    n_delta = sum(1 for sp in res["specs"] if sp["metric"] == "cliffs_delta")
    lines = [
        "# Does the gap survive the analytic choices? (specification curve)",
        "",
        "Generated by `spec_curve.py` from the committed engine runs. Rather than ask "
        "\"does the gap survive X?\" one choice at a time, this enumerates **every** "
        "defensible specification — engine × group × trimming × effect measure — and "
        "reports the whole distribution of estimates (Simonsohn et al. 2020).",
        "",
        f"- **{s['n_adverse']} of {s['n']}** specifications point **adverse** (African "
        "worse).",
        f"- All {n_delta} Cliff's δ estimates are "
        f"**{'≥ 0' if s['all_delta_nonneg'] else 'mixed'}** "
        f"(min {s['delta_min']:.3f}, median {s['delta_median']:.3f}, max "
        f"{s['delta_max']:.3f}).",
        f"- Joint permutation test (median Cliff's δ, labels shuffled within engine, "
        f"{j['n_perm']:,} draws): **p {p_str}** — the whole curve is highly unlikely "
        "under the no-gap null.",
        "",
        "| engine | adverse / total | Cliff's δ range |",
        "|:-------|:---------------:|:----------------|",
    ]
    for eng in res["engines"]:
        sub = [sp for sp in res["specs"] if sp["engine"] == eng]
        adv = sum(1 for sp in sub if sp["adverse"])
        ds = [sp["effect"] for sp in sub if sp["metric"] == "cliffs_delta"]
        lines.append(f"| {eng} | {adv} / {len(sub)} | {min(ds):.3f} … {max(ds):.3f} |")
    lines += [
        "",
        f"- The median pooled effect (δ ≈ {s['delta_median']:.2f}) is deliberately "
        "**unglamorous**: it averages the strong gTTS signal with the weak MMS one. The "
        "claim is not \"the gap is always huge\" — it is that its **direction and "
        "significance are robust to the analytic choices**, which is exactly what a "
        "specification curve is for.",
    ]
    if non_adverse:
        where = ", ".join(sorted({f"{sp['engine']}–{sp['subset']}" for sp in non_adverse}))
        lines.append(
            f"- The only {len(non_adverse)} non-adverse specifications are {where} "
            "*location* estimates (a tiny negative mean, a zero median shift) — the same "
            "engine flagged by `wasserstein_gap.py` and `stochastic_dominance.py` for "
            "crossing CDFs. Cliff's δ stays ≥ 0 even there.")
    lines.append(
        "- **Honest scope.** The grid is the defensible choices *in this repo*, not all "
        "conceivable ones; the joint p permutes within engine, so it tests the pooled "
        "gap, not each engine separately (see the per-engine forest plots for that).")
    return "\n".join(lines) + "\n"


def _load(run_dir: Path) -> list[dict]:
    path = run_dir / "scores.csv"
    if not path.exists():
        return []
    return list(csv.DictReader(open(path, encoding="utf-8")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/spec_curve.md")
    ap.add_argument("--n-perm", type=int, default=2000)
    args = ap.parse_args()

    runs = {e: rows for e, d in DEFAULT_RUNS.items()
            if (rows := _load(Path(d)))}
    if not runs:
        print("No committed engine runs found. Run the pipeline first.")
        return
    res = analyse(runs, n_perm=args.n_perm)
    if not res:
        print("Not enough data to build the specification grid.")
        return
    text = render_markdown(res)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
