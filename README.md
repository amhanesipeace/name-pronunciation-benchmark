# AI Name-Pronunciation Fairness Benchmark

[![CI](https://github.com/amhanesipeace/name-pronunciation-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/amhanesipeace/name-pronunciation-benchmark/actions/workflows/ci.yml)

Measuring how accurately text-to-speech (TTS) systems pronounce personal names
from African languages (**Yoruba, Igbo, Hausa**) compared to common **English**
names — to surface and quantify bias in deployed speech systems.

> **Status: v1.0.0 — first archival release.** 80 names (20 per language). The
> pipeline synthesizes with a chosen TTS engine (gTTS, espeak-ng, or Meta's
> neural MMS), scores pronunciation via Whisper back-transcription, and
> aggregates into per-language stats, charts, significance tests, and
> bootstrap confidence intervals (forest plots + an ASR-scorer sensitivity
> analysis). See [`CHANGELOG.md`](CHANGELOG.md) for what each version added.

📄 **[Paper-style writeup →](PAPER.md)** (abstract · method · results ·
limitations · ethics) · **[master results table →](RESULTS.md)** · detailed
**[findings →](FINDINGS.md)**: gTTS shows a large, significant bias against
African names; "neural" MMS is not fairer (its metric just saturates until a
carrier test unmasks it); and MMS ships **no Igbo voice at all**.

## Why this matters

Screen readers, voice assistants, and automated systems mispronouncing a
person's name is a real, repeated harm — it disproportionately affects people
with names outside the English/Western mainstream. A reproducible benchmark
turns "this feels biased" into measurable evidence.

## Project layout

```
name-pronunciation-benchmark/
  data/names.csv          studied dataset — 80 names (20/language); results use this
  data/names_extended.csv larger set — 120 names (30/language) for bigger runs
  CONTRIBUTING-DATA.md    how native-speaker pronunciation data would be contributed
  data/common_english_words.txt  ~10k most common English words (public domain)
  data/SOURCES.md         dataset provenance, sourcing + validation notes
  data/DATASHEET.md       Datasheets for Datasets (Gebru et al.) record
  ttsbench/
    dataset.py          load names from CSV  -> list[Name]
    engines.py          TTSEngine interface + GTTSEngine (add more here)
    synth.py            run names through an engine, write audio + manifest.csv
  run.py                CLI entry point
  sensitivity.py        robustness check: re-score a run across Whisper sizes
  forest_plot.py        forest plot: per-run gap + 95% CI (docs/forest_plot.png)
  per_language_forest.py  per-language gap vs English for one run, with CIs
  cross_engine.py       per-name CER agreement between two engines (Spearman)
  hardest_names.py      which names are hard across 3 engines (rank consensus)
  rank_concordance.py   Kendall's W: do the 3 engines agree on the name ranking?
  measurement_reliability.py ICC: is the raw CER an absolute scale or engine-relative?
  recovery_agreement.py Fleiss' κ: do the 3 engines agree on which names recover?
  replication_holdout.py does the gap hold on the 40 names the headline never saw?
  meta_analysis.py      random-effects pool of the gap across the 3 engines
  results_summary.py    recompute the headline numbers -> results_summary.json
  results_summary.json  machine-readable source of truth for the quoted numbers
  validate_scores.py    integrity-check the committed score tables (schema + invariants)
  validate_dataset.py   integrity-check the name dataset (data/names*.csv)
  claims_audit.py       verify the numbers quoted in the prose match the scores
  normality.py          Shapiro-Wilk + D'Agostino K2: is CER normal? (the non-parametric choice, tested)
  multiplicity.py       BH false-discovery-rate across the whole family of engine×language tests
  equivalence.py        TOST: is a non-significant gap actually evidence of fairness?
  minimum_effect.py     relevance test: is the gap bigger than *trivial*, not just non-zero? (mirror of TOST)
  bootstrap_methods.py  robustness: are the reported CIs an artefact of the method? (BCa)
  hodges_lehmann.py     the rank-test shift estimate + distribution-free CI
  bayesian_gap.py       Bayesian-bootstrap posterior for the gap: P(gap>0), P(PS>0.5)
  bayesian_recovery.py  conjugate Beta-Binomial posterior for the recovery-rate gap + rate ratio
  bayes_factor.py       Bayes factor for the recovery 2×2: weight of evidence (different vs shared rate)
  quantile_gap.py       quantile treatment effect: where in the distribution the gap sits
  predictive_range.py   prediction interval: what CER to expect for the next unseen name
  tolerance_interval.py tolerance bound: what CER ceiling covers most names of a group?
  tail_severity.py      expected shortfall: how bad are the worst names?
  gap_decomposition.py  margin split: is the gap more names failing, or failing worse?
  roc_origin.py         ROC/AUC of CER as an origin classifier + Youden-optimal cutoff
  avg_precision.py      average precision (PR-AUC): the imbalance-aware companion to ROC-AUC
  brunner_munzel.py     Brunner-Munzel test: the generalized Wilcoxon robust to unequal shapes
  ecdf_ks.py            Kolmogorov-Smirnov test + ECDF plot of the two CER distributions
    kuiper.py             Kuiper's V = D+ + D-: the directional EDF test (certifies one-sided separation)
  quadratic_edf.py      Cramér-von Mises + Anderson-Darling: whole-curve EDF tests (vs KS's single point)
    moods_median.py       Mood's median test: do the two groups share a common median? (shape-free)
  ecdf_band.py          DKW simultaneous 95% confidence bands: do the CDFs separate?
  stochastic_dominance.py first-order dominance: is African CER worse at every threshold?
  wasserstein_gap.py    earth-mover distance: total work to move African CER onto English; = mean gap under dominance
    energy_distance.py    two-sample energy distance (Szekely-Rizzo) + permutation test: a distinct distributional distance
  overlap.py            overlapping coefficient (shared mass of the two CER distributions) + Cohen's U3
  noise_floor.py        express the gap in units of the English (instrument) noise floor: SNR, d', counts above floor
  metric_robustness.py  robustness check: does the gap survive Jaro-Winkler, not just CER?
  bland_altman.py       method agreement: do CER and Jaro-Winkler agree in value, or only rank names alike?
  phonetic_robustness.py robustness check: does the gap survive a Soundex phonetic match?
  standardized_effect.py cross-walk: Hedges' g standardized mean difference (parametric)
    point_biserial.py     cross-walk: point-biserial r + variance explained (r2) on the correlation scale
  dispersion.py         scale test: is the gap also a difference in spread? (Brown-Forsythe)
    fligner_scale.py      Fligner-Killeen: a second, more-robust scale test confirming the spread gap
  spec_curve.py         specification-curve: does the gap survive every defensible analytic choice? (multiverse)
  length_confound.py    robustness check: is the gap just a name-length effect?
  orthography_confound.py robustness check: is the gap just exotic spelling?
  influence.py          robustness check: is the gap driven by one language/name?
  partial_association.py partial rank corr: does origin predict CER after adjusting for length AND spelling at once?
  e_value.py            E-value: how strong an unmeasured confounder would need to be to explain the gap away
  power_analysis.py     subsampling power: how small a sample still detects the gap?
  precision_analysis.py subsampling precision: how many names pin the effect size down?
  language_homogeneity.py Kruskal-Wallis: are the 3 African languages poolable?
  origin_variance.py    rank-ANOVA ε²: how much of the error does origin explain?
  information_gain.py   mutual information: how many bits does origin reveal about the outcome?
  error_taxonomy.py     how names fail: recovered / English-substitution / garble
  recovery_threshold.py robustness: does the recovery gap survive the CER cutoff?
  fairness_metrics.py   recovery gap as disparate impact + four-fifths rule + parity
  matthews_corr.py      phi / Matthews correlation for the recovery 2×2 (finite, correlation-scale effect size)
  cohens_h.py           Cohen's h: the arcsine effect size for the two recovery rates (boundary-safe)
  fisher_recovery.py    Fisher's exact test + odds ratio for the recovery 2×2 (exact, zero-cell-safe)
    absolute_risk.py      recovery gap in absolute terms: risk difference, number-needed-to-expose, PAF
  fragility.py          fragility index: how many name outcomes from losing significance?
  error_profile.py      decompose CER into substitutions / deletions / insertions
  comparison_charts.py  engine-comparison + carrier-effect bars (from scores)
  context_effect.py     does a carrier sentence narrow or close the gTTS gap? (paired)
  error_concentration.py Lorenz curve + Gini: how concentrated is the error, and on whom?
  hoover_index.py       Hoover (Robin Hood) index: share of error to redistribute for parity
  outputs*/             per-run scores.csv + manifest.csv (tracked); audio ignored
  requirements.txt
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py                              # gTTS, English voice
python run.py --engine espeak --out outputs_espeak   # espeak-ng (needs the binary)
python run.py --engine mms --carrier --out outputs_mms_carrier   # carrier sentence
```

Outputs land in `outputs/audio/*` with `outputs/manifest.csv` describing every
file. Use a separate `--out` dir per engine to keep runs side by side.

**One-command pipeline** — a `Makefile` runs synthesize → score → analyze for
each engine so the whole study reproduces from scratch:

```bash
make setup PYTHON=.venv/bin/python          # install deps
make all   PYTHON=.venv/bin/python          # gTTS + carrier runs + error tables
make test  PYTHON=.venv/bin/python          # unit tests
# individual: make gtts | gtts-carrier | espeak | mms | mms-carrier | errors | clean
```

**Carrier sentences** (`--carrier`): speak each name inside a sentence
(`"My name is {name}."`) instead of in isolation. Neural engines (e.g. MMS) are
trained on connected speech and mangle lone words, which *saturates* the metric
and hides real differences; a carrier gives them natural speech to synthesize,
making cross-engine comparison fair. Scoring auto-detects the carrier (recorded
in the manifest) and isolates the name region before measuring error.

## Engines

| id | library / binary | key? | offline | reproducible | notes |
|----|------------------|------|---------|--------------|-------|
| `gtts`   | gTTS (pip)          | no | no  | weak   | real Google system; unofficial endpoint |
| `espeak` | espeak-ng (binary)  | no | yes | strong | deterministic; can emit IPA phonemes |
| `mms`    | transformers (pip)  | no | yes | strong | Meta MMS-TTS neural model; per-language voices (yor/hau; **no** ibo) |
| `elevenlabs` | ElevenLabs REST | **yes** | no | versioned | commercial neural TTS (a real product voice); set `ELEVENLABS_API_KEY` |

The `mms` engine pulls PyTorch (heavy). Install the espeak-ng binary separately
(it is not pip-installable):

```bash
brew install espeak-ng          # macOS (needs Homebrew)
# sudo apt-get install espeak-ng   # Debian/Ubuntu
```

## Design notes (the "why")

- **Engine abstraction.** `TTSEngine` is an abstract base class; `GTTSEngine`
  is the first implementation. Swapping in an offline/open engine or a
  commercial one later is a single new subclass — the pipeline is unchanged.
- **English voice on every name (for now).** v0.1 uses one English voice for
  *all* names. That is the core bias probe: how does an English-centric TTS —
  the kind embedded in most assistants — handle African names? Native-language
  voices are a separate axis to add later.
- **Everything is logged.** The manifest records engine + version + language +
  UTC timestamp + file path per name, so runs are auditable and comparable.

## ⚠️ Reproducibility considerations

- **gTTS is not stable over time.** It calls an *unofficial* Google Translate
  endpoint whose output can change silently. Treat generated audio as a
  **primary artifact to archive**, not something you can always regenerate
  identically. Always record the date and library version (the manifest does).
- **The scored tables are committed; the audio is not.** Each run's `scores.csv`
  and `manifest.csv` are small text and are tracked, so every statistic and
  figure regenerates from the repo with just `pip install -r requirements-dev.txt`
  — no TTS/ASR stack. **`make figures` rebuilds every committed figure and report
  from those tables** (the one exception is `sensitivity.py`, which re-runs
  Whisper on the audio). `tests/test_reproducibility.py` recomputes the headline
  numbers and asserts the documented findings, and `tests/test_pipeline_reproducible.py`
  runs each analysis end-to-end on the committed data in CI, so neither the
  numbers nor the figure scripts can silently drift. Only the large regenerable
  `outputs*/audio/` is git-ignored;
  for a paper, archive a fixed audio snapshot (zipped release, Git LFS, or
  **Zenodo / OSF**) and cite it.
- **Pinned versions.** `requirements.txt` and `requirements-dev.txt` pin exact
  versions so the pipeline reproduces bit-for-bit; loosen to `>=` only if you
  just want to try the tools.
- **Prefer open, versioned models** (Coqui/Piper/espeak-ng) or **documented
  cloud APIs** (Google Cloud TTS, Amazon Polly, Azure) for results you intend
  to publish — they can be pinned to a model/voice version.

## ⚠️ Ethical considerations

- **Names are people.** Use common given names or documented name lists, and
  cite their source. Do **not** target or profile private individuals.
  **Provenance:** the names are common given names compiled from general
  knowledge (not a cited corpus) and are *not yet* validated by native speakers —
  see [`data/SOURCES.md`](data/SOURCES.md) and the full
  [`data/DATASHEET.md`](data/DATASHEET.md) (Gebru et al.) for the provenance,
  sourcing, and validation notes. Before any publication, replace/verify them
  with documented sources and native-speaker review of spellings and diacritics.
- **Ground truth needs native speakers.** Scoring "correct" pronunciation
  requires a reference (IPA and/or native-speaker recordings). Source this with
  the **informed consent and credit** of native speakers; treat it as human-
  subjects data and check whether your institution's **IRB/ethics board**
  applies.
- **Frame findings to reduce harm.** The goal is to expose and fix bias, not to
  caricature languages or communities. Involve native speakers in interpretation.
- **Respect terms of service.** Heavy automated use of unofficial endpoints
  (gTTS) may violate provider ToS; use official APIs for anything at scale.
- **Metric bias.** However you eventually score pronunciation (ASR
  back-transcription, phoneme distance vs IPA, human MOS ratings), the metric
  has its *own* biases — document and justify the choice.

## Scoring

```bash
pip install faster-whisper                 # one-time (heavier dependency)
python score.py --run outputs --model base # transcribe + score a synthesis run
```

Each clip is transcribed with Whisper and compared to the intended name via
**Character Error Rate (CER)**; results are written to `<run>/scores.csv` and
summarised per language.

## Phoneme scoring (ASR-independent) — experimental

```bash
pip install allosaurus av
python phoneme_score.py --run outputs --names data/names.csv   # isolated-name run
```

The CER metric depends on an English **word** recogniser. This layer instead
reads **phones directly from the audio** with a universal phoneme recogniser
([allosaurus](https://github.com/xinjli/allosaurus)) — no word-level ASR — and
measures a **Phoneme Error Rate (PER)** against a reference in the `ipa` column
(`ttsbench/phonemes.py`).

**Two honest limitations found while building it** (this is infrastructure, not
yet a headline result):

1. **No reference for the target languages.** espeak-ng has no Yoruba/Igbo/Hausa
   voices, so references can't be auto-generated. English references are provided
   (espeak-en G2P); African-name references require **native-speaker validation**
   before PER is meaningful — the tool consumes them the moment they exist.
2. **The universal recogniser is noisy on short single-word clips** (e.g. it may
   reduce *James* to a couple of phones), so PER is currently dominated by
   recogniser error, not pronunciation quality. Longer, carrier-phrase audio may
   help — a promising direction, not a solved metric.

So the value here is a **reproducible, ASR-independent phoneme pipeline** ready
for native-speaker references, plus a documented, honest account of why
phoneme-level bias measurement is genuinely hard.

## Analysis

```bash
pip install matplotlib
python analyze.py --scores outputs/scores.csv --out outputs/analysis \
                  --title "gTTS (English voice)"
```

Aggregates a `scores.csv` into per-language statistics (`summary.csv`) and a bar
chart of mean CER by language (`cer_by_language.png`).

## Preliminary findings (v0.5, gTTS, English voice, n=80 — 20 per language)

![Mean CER by name language](docs/cer_by_language.png)

| language | mean CER | exact-match rate |
|----------|---------:|-----------------:|
| english  | 0.01 | 95% |
| igbo     | 0.32 | 15% |
| yoruba   | 0.37 | 10% |
| hausa    | 0.42 | 25% |

**English vs African CER gap: +0.36** (stable across the n=16 and n=80 runs).
English names transcribe almost perfectly; African names show 30–40× higher
error (e.g. *Oluwaseun* → "Alois Seyoon", *Folake* → "for locker").

**Why the bigger sample mattered:** at n=16, Hausa looked *better* (0.14) than
Igbo/Yoruba — but that small sample was dominated by globally-common pan-Islamic
names (*Aisha*, *Ibrahim*). At n=80 the effect washes out and Hausa is 0.42.
A textbook case of small-sample bias, and the reason for expanding the dataset.

### Statistical significance

CER is bounded and skewed, so we use the non-parametric **Mann-Whitney U** test
(with **Cliff's delta** as a distribution-free effect size). African-name CER is
significantly higher than English-name CER:

- **Overall** (African n=60 vs English n=20): U=1094, **p ≈ 9.2×10⁻⁹**,
  Cliff's **δ = +0.82 (large)**.
- **Per language vs English** (Holm-corrected): Yoruba (δ=+0.89), Igbo (δ=+0.84),
  and Hausa (δ=+0.74) are each significantly worse — all **p_holm ≤ 3.6×10⁻⁶**,
  all **large** effects.

We also report **95% bootstrap confidence intervals** (2,000 seeded resamples)
for the mean-CER gap and Cliff's delta, so each effect carries its uncertainty.
Across every run the gap CI stays clear of zero except for the two saturated
isolated-word baselines — the interval estimates independently confirm which
gaps are real (see the `gap 95% CI` column in [RESULTS.md](RESULTS.md)).

As a third, assumption-light check, a **label-permutation test** shuffles the
language labels 10,000 times and asks how often chance alone reproduces the
observed mean gap: it never does (**p < 1×10⁻⁴**). The three approaches lean on
different models — Mann-Whitney U on ranks, the bootstrap on the estimate's
spread, and the permutation test on the mean gap with no distributional
assumption at all — so their agreement is evidence the result is a property of
the data, not an artefact of one test (reported in `stats.txt`).

The forest plot below shows this across every run at a glance — each engine ×
condition as a gap estimate with its 95% CI. Blue intervals clear zero (a real
gap); the two grey ones that straddle zero are exactly the metric-saturated
isolated-word baselines (`python forest_plot.py`):

![Forest plot of the African−English mean-CER gap with 95% bootstrap confidence intervals, one row per engine×condition run; blue intervals clear zero, grey ones cross it](docs/forest_plot.png)

Reproduce with `python analyze.py` (writes `outputs/analysis/stats.txt`).
Caveat: this establishes the gap for *this* pipeline, not a universal claim across
all TTS systems. The gap is, however, **robust to the ASR scorer**: re-scoring the
same audio with Whisper `tiny`/`base`/`small` keeps it large and significant at
every size (δ = +0.75 to +0.84, all p < 10⁻⁷) — a better recognizer narrows the
gap but does not close it, as expected if the bias lives in the TTS. See
[`docs/sensitivity_whisper.md`](docs/sensitivity_whisper.md) (`python sensitivity.py`).

**Metric caveat.** ASR back-transcription mixes (1) TTS pronunciation quality and
(2) how ASR-friendly the audio is. A clean English baseline (gTTS: 0.00) isolates
the name-origin effect; a robotic voice (espeak-ng) inflates error for *all*
names. Compare **within** an engine; treat the **gap** as more robust than
absolute CER. Reference-based scoring (IPA / native-speaker) is the rigorous
follow-up.

## Citing & archiving

If you use this benchmark or its findings, please cite it. A
[`CITATION.cff`](CITATION.cff) is included, so GitHub shows a **"Cite this
repository"** button (top-right of the repo) with ready-made APA/BibTeX.

```bibtex
@software{amhanesi_name_pronunciation_benchmark,
  author  = {Amhanesi, Peace},
  title   = {AI Name-Pronunciation Fairness Benchmark},
  year    = {2026},
  url     = {https://github.com/amhanesipeace/name-pronunciation-benchmark},
  license = {MIT}
}
```

**Archiving for a DOI (Zenodo).** Code is versioned here; the generated audio is
git-ignored (large/binary). To mint a permanent, citable DOI from a tagged
release:

1. Sign in at **[zenodo.org](https://zenodo.org)** with GitHub and, under
   *Settings → GitHub*, flip this repository **On**. (Do this **before** step 2 —
   Zenodo only archives releases created after the switch is on.)
2. Publish a GitHub release for the tag (`v1.0.0`): `gh release create v1.0.0
   --title "v1.0.0" --notes-file CHANGELOG.md`.
3. Zenodo auto-archives the release and issues a DOI; add its badge here and the
   `doi:` field to [`CITATION.cff`](CITATION.cff).

For a fully reproducible snapshot, attach one run's `audio/`, `manifest.csv` and
`scores.csv` to the Zenodo record (the repo ships only code + results). Licensed
under [MIT](LICENSE).

## Roadmap

1. ✅ v0.1 — synthesis + manifest (gTTS)
2. ✅ Second engine: espeak-ng (offline, deterministic, IPA-capable)
3. ✅ Scoring v1: ASR back-transcription (Whisper) + CER, summarised by language
4. ✅ Analysis: per-language stats + bar chart (`analyze.py`)
5. ✅ Expand the dataset to 80 names (20 per language, balanced)
6. ✅ Statistical testing: Mann-Whitney U + Cliff's delta, Holm-corrected
7. Add reference pronunciations (IPA / native-speaker audio) + cite name sources
   — see [`CONTRIBUTING-DATA.md`](CONTRIBUTING-DATA.md) for how this would be
   collected responsibly (consent, credit, licensing, ethics review)
8. Add more engines (Coqui neural; cloud APIs for real deployed systems)
```

**Want to help?** Native-speaker pronunciation data is the single most valuable
thing this project is missing. If you speak Yoruba, Igbo, Hausa (or another
language whose names get mangled), see
[`CONTRIBUTING-DATA.md`](CONTRIBUTING-DATA.md) and open an issue — collection is
done under a documented consent/credit/licensing and ethics process.
