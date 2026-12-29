# Findings: how three open TTS systems handle African names

*A preliminary study from the [name-pronunciation fairness benchmark](README.md).*
*All numbers are from n=80 names (20 each: English, Yoruba, Igbo, Hausa),
scored by Whisper back-transcription. Preliminary — one ASR scorer, small n.*

## TL;DR

1. **The mainstream system is measurably biased.** Google's gTTS pronounces
   English names almost perfectly (CER 0.01) but African names far worse
   (0.37) — a gap that is **statistically significant and large**
   (Mann-Whitney p ≈ 9×10⁻⁹, Cliff's δ = +0.82). Put plainly, a gTTS English
   name is pronounced better than a given African name **91% of the time**
   (probability of superiority 0.91, 95% bootstrap CI [0.86, 0.96]).
2. **"Newer/neural" does not mean "fairer" — and naive benchmarking hides that.**
   Meta's neural MMS model scored *badly on everything*, including English
   (0.87), so its gap looks tiny (+0.04, not significant). That is a **metric
   artifact**, not fairness: MMS mumbles isolated names. Reading the small gap
   as "fair" would be wrong.
3. **Coverage gaps come before pronunciation.** Meta's "massively multilingual"
   MMS ships Yoruba and Hausa TTS voices but **no Igbo voice at all**
   (`facebook/mms-tts-ibo` does not exist). Some languages are excluded before
   quality is even a question.
4. **A fairer test unmasks hidden bias.** Evaluating names inside a **carrier
   sentence** ("My name is X.") removes the isolated-word saturation. The neural
   engine's fake "no gap" (§2) becomes a **large, significant gap** (English
   0.21 vs African 0.61, Cliff's δ = +0.70, p ≈ 1.5×10⁻⁶) — the bias was real
   all along, just hidden by the naive metric.

![Engine comparison](docs/engine_comparison.png)

## Carrier-sentence result — the methodology matters

Speaking each name inside "My name is **X**." (instead of in isolation) lets
neural engines produce natural connected speech, fixing the saturation from §2.

![Carrier effect](docs/carrier_effect.png)

| engine | condition | English CER | African CER | gap | significance |
|--------|-----------|------------:|------------:|----:|--------------|
| gTTS | isolated | 0.01 | 0.37 | +0.36 | δ=+0.82, p≈9e-9 |
| gTTS | +carrier | 0.01 | 0.24 | +0.24 | δ=+0.75, p≈1e-7 |
| MMS  | isolated | 0.87 | 0.90 | +0.04 | *not sig. (saturated)* |
| MMS  | +carrier | 0.21 | 0.61 | **+0.40** | **δ=+0.70, p≈1.5e-6** |

**Takeaways:**
- **The bias is robust**, not a scoring artifact: gTTS stays significantly biased
  even with the fairer carrier test (African error drops as context helps, but
  the gap persists).
- **The neural engine is biased too** — and only the carrier test could show it.
  Its isolated-word "no gap" was a measurement failure, not fairness. This is the
  clearest lesson of the study: *how you evaluate determines whether you can even
  see the bias.*

**Help vs closure, name by name (`context_effect.py`).** Pairing each gTTS name
with itself across the two conditions separates two claims that the table above
runs together. The carrier *helps* — the per-name reduction is significant
(one-sided Wilcoxon signed-rank p ≈ 0.001; 26 of 60 African names improve, 4 get
worse). It does *not close* the gap: the residual carrier gap is +0.24 with a 95%
bootstrap CI of [+0.19, +0.29], and about half the African names are unchanged. So
the disparity is not an artefact of isolated-word synthesis — a partial mitigation,
not a fix. (Restricted to gTTS: on MMS and espeak isolated synthesis degrades every
name, the I² ≈ 92% heterogeneity, so a carrier comparison there measures the engine,
not the names.)

## Method

Each name is (1) synthesized with a TTS engine's **English** voice (so engines
are compared on equal footing), (2) transcribed back with Whisper (`base`), and
(3) scored by **Character Error Rate (CER)** between the intended name and the
transcription. Per-language means are compared with the non-parametric
**Mann-Whitney U** test and **Cliff's delta** effect size, and every gap is
reported with a **95% bootstrap confidence interval** (see
[README](README.md#statistical-significance) and the CI column in
[RESULTS.md](RESULTS.md)). Reassuringly, the only gaps whose CI crosses zero are
exactly the saturated isolated-word runs flagged below — the uncertainty
quantification independently confirms which gaps are real.

**The non-parametric choice is tested, not assumed (`normality.py`).** The whole repo
prefers rank and permutation methods because CER is skewed and bounded. That is put to
a formal test per group: **Shapiro–Wilk** and **D'Agostino–Pearson K²** both reject
normality decisively — English is a near-degenerate spike at zero (Shapiro W ≈ 0.24,
p ≈ 3×10⁻⁹; skewness ≈ 4.1, excess kurtosis ≈ 15) and African is right-skewed and
heavy-tailed (W ≈ 0.87, p ≈ 1×10⁻⁵; skewness ≈ 1.5, excess kurtosis ≈ 2.9). So a
t-test or parametric CI on either group would rest on an assumption the data violate
by a wide margin — the rank-based tooling is a measured requirement, not a preference,
and it is one reason Hedges' g below is read only loosely
([`docs/normality.md`](docs/normality.md)).

**A cross-walk for readers from the parametric tradition (`standardized_effect.py`).**
The rank-based effect sizes are primary, but much of the bias literature reports a
standardized mean difference, so the repo also provides **Hedges' g** (the
small-sample-corrected Cohen's d) purely for comparability: on the gTTS run g ≈
**1.25** (95% CI ≈ [0.71, 1.79]), a *very large* effect that agrees with Cliff's δ
(+0.82). Stated with its caveat, not buried: English CER barely varies (SD ≈ 0.02)
while African CER spreads widely (SD ≈ 0.33), so the equal-variance assumption behind
*d* does not hold and g is read loosely — which is exactly why the non-parametric
estimates stay primary ([`docs/standardized_effect.md`](docs/standardized_effect.md)).
A reader from the regression tradition can take the same effect on a correlation
scale (`point_biserial.py`): the **point-biserial r** between origin (1 = African,
0 = English) and CER is **≈ 0.48** (p ≈ 5×10⁻⁶), so origin alone explains **r² ≈
0.23 — about a quarter of the raw CER variance**. It is a monotone transform of
Hedges' g (the same mean difference, not new evidence) and is Pearson-based, so it
inherits the same skew caveat; `r²` is variance *explained*, not *caused*
([`docs/point_biserial.md`](docs/point_biserial.md)).

**That unequal spread is itself a tested result (`dispersion.py`).** The caveat above
— English CER barely varies while African CER spreads widely — is not left as an
eyeball claim: a permutation **Brown-Forsythe** test (on each value's absolute
deviation from its group median, so no normality is assumed) puts the African spread
at ≈ **13×** the English spread, significant at permutation *p* < 0.0001. Every other
test in the repo asks a *location* question (is African CER higher?); this is the
orthogonal *scale* question, and its job is a methodological guardrail — it is the
measured justification for the rank-based, distribution-free choices, not a second
headline. The large African spread also means the harm is *not uniform*: some names
recover perfectly while others are badly mangled, so the mean understates the worst
cases (cf. `tail_severity.py`) ([`docs/dispersion.md`](docs/dispersion.md)). *Checked
with a second scale test (`fligner_scale.py`):* the most distribution-robust of the
classical scale tests, **Fligner–Killeen** (normal scores of the ranked
median-absolute-deviations), reaches the same verdict — statistic ≈ 26.5,
*p* ≈ 2.6×10⁻⁷ — so the unequal-spread result does not ride on Brown-Forsythe's
particular Levene-family internals ([`docs/fligner_scale.md`](docs/fligner_scale.md)).

**Why back-transcription:** if a TTS mispronounces a name, an English recognizer
cannot recover it. It needs no human ground truth. **Its limitation** (central to
these findings): it conflates *pronunciation quality* with *how ASR-friendly the
audio is*, so it is only interpretable when the engine has a clean English
baseline.

## Results (English voice, n=80)

| engine | English CER | African CER | gap | interpretable? |
|--------|------------:|------------:|----:|----------------|
| **gTTS** (Google) | **0.01** | 0.37 | **+0.36** | ✅ clean baseline → gap is real (p≈9e-9, δ=+0.82 large) |
| **espeak-ng** (formant) | 0.64 | 0.90 | +0.26 | ⚠️ robotic audio inflates the baseline |
| **MMS** (neural) | 0.87 | 0.90 | +0.04 | ❌ baseline saturated → gap uninformative |

Per language (mean CER): gTTS — Igbo 0.32, Yoruba 0.37, Hausa 0.42.

**No single language is driving the gap.** On the clean-baseline gTTS run, each
of the three African languages is pronounced significantly worse than English,
with a *large* Cliff's δ whose 95% bootstrap CI stays well clear of zero —
Yoruba δ=+0.89, Igbo δ=+0.84, Hausa δ=+0.74, all significant after
Holm-Bonferroni correction. The bias is broad, not one outlier language
(`per_language_forest.py`):

> **Correcting for the *whole* family, not one run (`multiplicity.py`).** The
> Holm correction above controls the family-wise error rate for gTTS's three
> contrasts. Widening the family to every per-language test across all three
> engines — nine one-sided Mann-Whitney tests — and controlling the false
> discovery rate with Benjamini-Hochberg, **all three gTTS contrasts survive at
> FDR 5%** (q ≈ 1e-5–1e-6). On espeak only Igbo clears the bar and on MMS none
> do, but that is a power effect, not a reversal: both engines saturate the
> metric (poor English baselines), so the within-engine contrast is weak there by
> construction — the same I² ≈ 92% heterogeneity the meta-analysis reports.
> Even under the strict whole-family correction the disparities on the
> discriminating engine are not a multiple-comparisons artefact
> ([docs/multiplicity.md](docs/multiplicity.md)).

![Per-language gap vs English (gTTS, isolated): Yoruba, Igbo and Hausa each with
Cliff's δ and a 95% bootstrap CI clear of zero.](docs/per_language_forest.png)

And the three languages are statistically indistinguishable *from each other* — a
Kruskal-Wallis test across them is non-significant (H = 0.18, p = 0.91) and every
pairwise Cliff's δ is negligible (|δ| ≤ 0.08) — so collapsing them into one
"African" group is justified rather than assumed (`language_homogeneity.py`,
[docs/language_homogeneity.md](docs/language_homogeneity.md)).

**How much of the error origin explains (`origin_variance.py`).** The pairwise
effect sizes above all ask "how far apart are two groups?". The omnibus companion
asks "how much does origin matter overall?" — a Kruskal-Wallis test over English
and all three African languages at once (H ≈ 32, p ≈ 5e-7, n = 80, k = 4),
converted to the rank-ANOVA variance-explained effect size ε² = H/(n−1) ≈ **0.41**
(η² ≈ 0.38) — *large* by the conventional cutoffs. So name origin accounts for
roughly 40% of the rank-variance in transcription error. Two honest caveats: it is
**descriptive, not causal** (a large ε² says origin *structures* the error, not
that it is the mechanism — spelling and length are probed separately, and a
frequency/exposure mechanism remains untested), and part of it is the floor —
English clusters at CER 0, so some between-group variance is the baseline doing its
job, which is exactly what "English is handled, African names are not" looks like
in a variance decomposition. This complements `language_homogeneity.py`, which runs
Kruskal-Wallis only *within* the African languages to justify pooling
([docs/origin_variance.md](docs/origin_variance.md)).

**The same effect measured in bits (`information_gain.py`).** ε² works on the CER
*ranks* and `fairness_metrics.py` on the *binary* recover-or-not outcome; the
information-theoretic view asks how much origin tells you about the **full
categorical outcome** from the taxonomy (recovered / replaced by an English word /
garbled). The outcome entropy is ≈ **1.47 bits**; knowing a name's origin removes
≈ **0.35 bits** of it — **Theil's U(outcome|origin) ≈ 0.24**, so origin accounts for
about a quarter of the uncertainty in *how* a name is rendered, not merely whether it
fails. Bits are a shape-free common currency, unaffected by the English group sitting
at a ceiling (its outcome entropy is exactly 0). Like ε² this is **descriptive, not
causal**, and it inherits the taxonomy's conservative *replaced-by-English* class, so
the split between failure modes is approximate
([`docs/information_gain.md`](docs/information_gain.md)).

**The shift estimate that matches the rank test (`hodges_lehmann.py`).** The
headline pairs a Mann-Whitney U test with a *mean* gap, but the mean is pulled up
by the skew. The **Hodges-Lehmann** estimate — the median of all African-minus-
English CER differences, the location estimator that belongs to the rank test —
is **+0.33** with a **distribution-free** 95% CI of **[+0.17, +0.43]** (an order
statistic of the 1,200 pairwise differences; no bootstrap, no normality). It sits
just below the +0.36 mean precisely because it ignores the extreme tail, and it is
one more estimator — alongside mean, median, Cliff's δ and PS — that lands on the
same large, positive gap ([docs/hodges_lehmann.md](docs/hodges_lehmann.md)).

**Where in the distribution the gap lives.** The mean and median summarise the
centre; they do not say whether the disparity is a uniform shift or a tail of a
few hard names. The **quantile treatment effect** (`quantile_gap.py`) answers
that by computing the gap at each quantile with a bootstrap CI:

![African − English CER gap at each quantile (gTTS, isolated): ≈ 0 at the low
quantiles, widening through the upper half to +0.75 at the 90th
percentile.](docs/quantile_gap.png)

- At the low quantiles the gap is **≈ 0** — the *easiest* African names are
  pronounced about as well as English ones (so this is **not** a uniform shift,
  and the honest claim is not "every African name is worse").
- The gap's CI first excludes zero at the **median** and widens steeply above it:
  **+0.33** at the 50th percentile, **+0.75** at the 90th. The disparity is
  concentrated in the **upper half** of the African distribution — most of it, not
  a thin tail, consistent with only ~28% of African names being recovered (full
  table: [`docs/quantile_gap.md`](docs/quantile_gap.md)).

**How severe the worst cases are (`tail_severity.py`).** A quantile marks where the
tail starts; the **expected shortfall** (the mean CER *beyond* it, a standard
risk measure) says how bad it gets. Among the worst 10% of African names the mean
CER is **≈ 1.10** — above 1.0, meaning the transcription carries more wrong
characters than the name has, a name swallowed by a longer English phrase — versus
≈ 0.06 for the worst English names (tail gap +1.04, 95% CI [+0.69, +1.39]).
Severity is a harm distinct from frequency: the recovery rate says how *many*
names fail; this says that when they fail, they fail *completely*
([docs/tail_severity.md](docs/tail_severity.md)).

**What to expect for the *next* name (`predictive_range.py`).** Every interval
above is a *confidence* interval — about a population parameter. A practitioner
about to deploy asks a different question: for the next, as-yet-unseen African
name, what CER should I budget for? That is a *prediction* interval (about a future
observation), and built distribution-free from order statistics it is stark. For
English the 90% upper prediction bound is **0.000** (95%: 0.111) — budget
essentially perfect transcription. For African names the 90% upper bound is
**0.778** and the 95% bound is **1.000** — to cover nine of ten unseen names you
must allow a CER up to ~0.78, and to cover 95% a *completely wrong* transcription.
The point the mean gap cannot make: the harm is not only a worse *average* but an
enormous *predictive spread* — no individual African name can be promised a usable
result, so a system that is "fine on average" can still fail catastrophically on
the next name ([docs/predictive_range.md](docs/predictive_range.md)).

**A ceiling for *most* names, not just the next one (`tolerance_interval.py`).** The
prediction bound covers the single next name; a *tolerance* bound makes the two-
parameter population statement a deployment SLA actually needs — "with 95% confidence,
at least X% of a group's names stay below this CER." Distribution-free from order
statistics, with a normal-model companion. For **African** names the 90%/95% upper
tolerance bound is **CER ≈ 1.4** — the only guarantee is that nine in ten names stay
below a level at which the transcription is longer and more wrong than the name
itself; even a lenient 75% content sits at **≈ 0.60**. For **English** the 90% case is
*not certifiable distribution-free at n=20* (the sample is too small; max attainable
confidence ≈ 0.88) — a limitation of n, not evidence of fairness — while the 75% bound
is **≈ 0.0**; the normal-model companion puts the 90/95 ceiling at **≈ 0.05** for
English vs **≈ 0.90** for African, an ~17× difference. So there is no useful error
ceiling one can promise for the bulk of African names
([docs/tolerance_interval.md](docs/tolerance_interval.md)).

**More names failing, or failures being worse? (`gap_decomposition.py`).** The
recovery-rate and tail-severity findings are two faces of one identity. Writing each
group's mean CER as `p·c_fail + (1 − p)·c_ok`, the mean gap (≈ 0.363) is **≈ 97% the
fail channel** (≈ 0.353) — the difference among *recovered* names is negligible,
both groups scoring near zero there. Within that channel both margins are large:
African names fail far more often (≈ 72% vs **0%** for English) *and* those failures
are severe (mean CER among failures ≈ 0.49). Reported honestly as **not** a tidy
50/50 split: English essentially never enters the failure regime, so the symmetric
extensive/intensive rule halves the fail channel by construction — the defensible
statement is that *both* margins are engaged, the harm being simultaneously that
more African names fail and that the failures are catastrophic
([docs/gap_decomposition.md](docs/gap_decomposition.md)).

**How concentrated the error is (`error_concentration.py`).** The same per-name
CER, read through the standard inequality tools — a **Lorenz curve** and its
summary the **Gini coefficient** — becomes a distribution of harm: who bears the
error? On the gTTS run the Gini of per-name CER is **≈ 0.59**, and African names
(75% of the benchmark) carry **≈ 99.5%** of all the character error while English
names (25% of the benchmark) carry **≈ 0.5%**. This is a descriptive restatement,
not a new effect — but it is the fairness framing a policy reader asks for
([docs/error_concentration.md](docs/error_concentration.md)). The same Lorenz curve
has one more interpretable summary (`hoover_index.py`): the **Hoover (Robin Hood)
index ≈ 0.45** — about **45% of all character error would have to be reassigned**
across names for every name to bear an equal share, and since the English names sit
near zero essentially all of it is away from African names
([docs/hoover_index.md](docs/hoover_index.md)).

**CER as an origin classifier.** The same gap can be read as a classification
problem: how well does CER alone tell an African name from an English one?
`roc_origin.py` plots the ROC curve and reports the area under it.

![ROC curve for CER as an origin classifier on the gTTS run: it hugs the
top-left corner, AUC 0.91, with a Youden-optimal cutoff at CER ≥
0.125.](docs/roc_origin.png)

- **AUC = 0.91** — but this is *not* a new number. The area under the ROC curve
  equals the probability of superiority already reported (0.9121); the AUC of a
  score separating two groups *is* the common-language effect size. It is shown
  here only because the classifier view is familiar, and the two code paths
  agreeing to the digit is a built-in consistency check.
- The **Youden-optimal cutoff is CER ≥ 0.125** — a *derived* threshold for "this
  was mispronounced" that catches 82% of African names with **zero** English
  false positives, landing right next to the 0.15 the taxonomy assumes. That the
  principled and the assumed cutoffs nearly coincide is reassurance that the 0.15
  line was not doing hidden work (full write-up:
  [`docs/roc_origin.md`](docs/roc_origin.md)).
- **The imbalance-aware companion (`avg_precision.py`).** ROC-AUC is insensitive to
  class imbalance, and the benchmark is imbalanced (60 African vs 20 English). The
  **average precision** (area under the precision–recall curve) is read against the
  positive-class prevalence instead of ROC's fixed 0.5: detecting the **minority
  English** names from low CER gives AP ≈ **0.98** against a 0.25 baseline — a **≈
  3.9× lift**, the case PR-AUC is built for — while detecting African names from high
  CER gives AP ≈ 0.96 against a 0.75 baseline. Not a new effect (the AUC already
  equals the probability of superiority); the same separation read with imbalance in
  view ([`docs/avg_precision.md`](docs/avg_precision.md)).

**The rank test, without the equal-shape assumption (`brunner_munzel.py`).** The
headline Mann-Whitney U test has a null of *identical* distributions, but the two CER
distributions differ grossly in shape — English SD ≈ 0.025 vs African SD ≈ 0.33, a
~13× scale gap — so that assumption is strained and the Mann-Whitney p-value need not
be calibrated. The **Brunner–Munzel** test (Brunner & Munzel 2000) estimates the same
relative effect `p = P(English < African)` with a variance valid under unequal shapes,
referred to a Satterthwaite *t*. It agrees: relative effect **0.91** (robust 95% CI
**[0.86, 0.96]**, df ≈ 63), statistic ≈ −15.9, two-sided **p ≈ 1×10⁻²³**. The estimate
and CI coincide with the probability of superiority and its bootstrap CI, so the
headline is not an artefact of Mann-Whitney's equal-distribution assumption — the same
finding by a more robust route ([`docs/brunner_munzel.md`](docs/brunner_munzel.md)).

**A distributional test to match.** Mann-Whitney asks about ranks; the two-sample
**Kolmogorov-Smirnov** test (`ecdf_ks.py`) asks whether the two CER distributions
differ at all — in location, spread or shape — through the largest gap between
their empirical CDFs. It agrees by a different route: **D = 0.82, p ≈ 1×10⁻¹⁰**,
with the gap widest at CER ≈ 0.11.

![Empirical CDFs of English and African CER: the English curve jumps to ~1 almost
immediately while the African curve climbs slowly, the maximum gap D = 0.82 marked
at CER ≈ 0.11.](docs/ecdf_ks.png)

**Which direction does the gap run? (`kuiper.py`).** KS reports the single largest
CDF gap but hides its direction. **Kuiper's test** splits that distance into its two
one-sided pieces — `D⁺ = max(F_African − F_English)` and `D⁻ = max(F_English −
F_African)` — and sums them (`V = D⁺ + D⁻`). On the committed gTTS run **D⁺ = 0
exactly**: there is no threshold at which English names carry more character error
than African ones, so the whole-curve separation is purely one-directional (the EDF
counterpart of the first-order stochastic dominance), and `V = D⁻ ≈ 0.82 = the KS D`
(p ≈ 1.8×10⁻⁸) — the two statistics coincide *because* nothing crosses. Kuiper adds
no new magnitude here; its job is to certify the direction in one number, the piece
KS leaves implicit ([`docs/kuiper.md`](docs/kuiper.md)).

**The whole curve, not one point (`quadratic_edf.py`).** KS summarises the CDF gap by
its single largest value. The quadratic EDF statistics integrate the *squared* gap
over the whole support, so they use the entire curve: **Cramér–von Mises** (uniform
weight, body-sensitive) gives **T ≈ 3.37** (permutation p ≈ 1×10⁻⁴, its floor at
10,000 relabelings; SciPy's analytic asymptotic p ≈ 9×10⁻⁹), and **Anderson–Darling**
(a tail-up-weighting `1/[H(1−H)]` weight) gives **A²akN ≈ 24.5** (permutation p
≈ 1×10⁻⁴). Both agree with KS that the
distributions differ — and because they read the whole curve, including the tails,
rather than one location, the finding does not depend on *where* the CDFs are
compared. These are more views of the same separation the other tests establish, not
independent evidence ([`docs/quadratic_edf.md`](docs/quadratic_edf.md)).

**A median-specific restatement (`moods_median.py`).** The rank tests target a
stochastic ordering and Hodges-Lehmann a shift; none tests the **median** itself.
**Mood's median test** does: it pools the two samples, finds the grand median CER
(**≈ 0.17** on the committed gTTS run), and splits each group above vs at-or-below
it. The split is categorical — **39 of 60** African names lie above the grand median
versus **0 of 20** English names (chi-square ≈ 22.8, p ≈ 1.8×10⁻⁶): every English
name sits at or below a value most African names exceed. The test is deliberately
coarse — it keeps only which side of one cutpoint each name is on, so it is *less*
powerful than the rank tests — and is reported only as a median-specific restatement
that agrees with them ([`docs/moods_median.md`](docs/moods_median.md)).

**A simultaneous confidence band, not just a point (`ecdf_band.py`).** The KS
statistic is the gap at one point; the companion question is whether the *whole*
distributions are distinguishable once sampling error is accounted for everywhere at
once. A **Dvoretzky-Kiefer-Wolfowitz** band puts a 95% simultaneous envelope around
each group's CDF (half-width `ε = sqrt(ln(2/α)/(2n))`). The peak CDF gap (≈ 0.82) is
larger than the two band half-widths combined (≈ 0.30 for English at n = 20, ≈ 0.18
for African), so the bands **separate by a margin of ≈ 0.34** — the distributions are
distinct even allowing for simultaneous sampling error. DKW is deliberately
conservative (a worst-case bound, and the English band is wide at this small n), so
the margin is a lower bound on the evidence; a tighter band would only separate more
([`docs/ecdf_band.md`](docs/ecdf_band.md)).

**Worse at *every* threshold, not just on average (`stochastic_dominance.py`).**
The KS test shows the CDFs differ *somewhere*; the stronger statement is that
African CER **first-order stochastically dominates** English — its CDF lies on or
below English's at every point, so there is no crossing. On the committed gTTS run
the maximum violation `max(F_African − F_English)` is **0.000** (sup CDF gap ≈ 0.82
at a low CER). This generalises the recovery-threshold robustness check below from a
*grid* of cutoffs to **all** of them: whatever CER defines "mispronounced", the
African group has at least as high a failure rate, and every increasing-in-error
summary — recovery rate, any quantile, any tail measure — ranks the groups the same
way. The ordering is uniform, not merely average (weak dominance, one engine's
run; [`docs/stochastic_dominance.md`](docs/stochastic_dominance.md)).

**How far the whole distribution must move (`wasserstein_gap.py`).** The KS test
takes the single largest gap between the CDFs; the 1-Wasserstein (earth-mover)
distance instead *integrates* the gap — the total work to transport the African CER
distribution onto the English one, `W1 = ∫ |F_African − F_English| dx`. Its signed
version equals the mean gap exactly, so under clean dominance the two coincide: on
the committed gTTS run `W1 = 0.363`, the mean gap to the digit (espeak likewise,
`W1 = 0.260`), which certifies the mean as a faithful one-number summary of the
displacement rather than an artefact of its first moment. The instructive case is
**MMS**, the one engine whose CDFs cross: there the mean gap is a near-zero 0.037
while `W1 = 0.192`, about five times larger — the earth-mover distance exposes real
distributional displacement (African names both better and worse than English in
different regions) that cancels in the mean. This is the magnitude-side view of the
dominance check, and it is part of why the headline is reported on gTTS
([`docs/wasserstein_gap.md`](docs/wasserstein_gap.md)).

**A fourth distance, a different sensitivity (`energy_distance.py`).** KS reads the
single largest CDF gap and Wasserstein integrates it; the **energy distance**
(Székely & Rizzo) instead builds the discrepancy from *pairwise* absolute
differences, `E² = 2·E|X−Y| − E|X−X'| − E|Y−Y'|` — large when the two samples are
far apart *and* each is internally tight, zero only when the distributions are
identical. On the committed gTTS run it is **≈ 0.61**, and a seeded 10,000-label
permutation test floors its p at **≈ 1×10⁻⁴** (no reshuffle reached the observed
value). This is deliberately not independent evidence: it is a fourth
distributional distance agreeing with the KS, Cramér-von Mises, Anderson-Darling
and Wasserstein readings, reported because a reviewer who distrusts any one
distance's sensitivity can check a different one
([`docs/energy_distance.md`](docs/energy_distance.md)).

**How much the two distributions share (`overlap.py`).** The distances above each
read one feature of the separation; the complementary reading a reader asks for is
how much the distributions *overlap*. The overlapping coefficient — the shared area
of the two histograms, `OVL = ∫ min(f_African, f_English)` — is **≈ 0.22** on the
committed gTTS run (stable across bin counts 12–25; range 0.18–0.28 over 10–25),
so the two CER distributions have only about a fifth of their mass in common and
**≈ 78% is separated**. Put as a single landmark, **Cohen's U3 ≈ 0.83**: about five
in six African names incur more character error than the *typical* (median) English
name. These are descriptive restatements of the same separation the significance
tests establish — in the units of shared mass and of a median crossing, not a new
claim — and OVL, being a density-overlap estimate, is reported as a bin sweep rather
than a single point ([`docs/overlap.md`](docs/overlap.md)).

**The gap in units of the instrument's noise floor (`noise_floor.py`).** The English
names are common, well-covered words, so their residual CER measures the TTS→ASR
*instrument's* own irreducible error rather than the names — a noise floor. On the
committed gTTS run that floor is near-degenerate (mean CER ≈ 0.006, SD ≈ 0.025, worst
English name ≈ 0.111). Against it the African mean sits about **15 floor-SDs** above
(signal-to-noise ratio / Glass's Δ), the more conservative **d′ ≈ 1.1** (dividing by
the pooled spread the wide African arm dominates), and — the assumption-light
statement — **49 of 60** African names score worse than the *worst* English name,
with only ~17% falling within the floor. This reframes the gap as a
**construct-validity** result: the disparity is many multiples of the instrument's
own error, so it is not an artefact of measurement noise. The honest caveat is that
it assumes English CER is *pure* instrument noise (plausible for common names, not
proven), which is why the SNR is read as an upper-ish bound and the max-based count
is the robust fallback ([`docs/noise_floor.md`](docs/noise_floor.md)).

## What it actually sounds like (gTTS, isolated)

The numbers show *that* there's bias; these show *what it sounds like*. English
names come back essentially perfect; African names are turned into unrelated
English words. (Full table: [`docs/error_analysis_gtts.md`](docs/error_analysis_gtts.md),
generated by `error_analysis.py`.)

| name | language | heard by ASR as |
|------|----------|-----------------|
| Katherine | English | "Catherine" *(the worst English case — CER 0.11)* |
| Aliyu | Hausa | "I'll leave you." |
| Hauwa | Hausa | "How are you?" |
| Emeka | Igbo | "America" |
| Uchenna | Igbo | "channel" |
| Olumide | Yoruba | "All you might." |
| Oluwaseun | Yoruba | "Alois Seyoon" |
| Folake | Yoruba | "For Locker" |

The failure mode is consistent: rather than attempt the name, the English voice
(and recogniser) reach for the nearest English word.

**Quantified.** Sorting every name's transcription into an outcome
(`error_taxonomy.py`) turns that anecdote into a measurement:

![How the recognizer renders each name: English 100% recovered; African 28%
recovered, 22% replaced by English words, 50% garbled](docs/error_taxonomy.png)

- **English names are recovered 100% of the time (95% Wilson CI 84–100%, n=20);
  African names only 28% (19–41%, n=60).** The gap in recovery is **72 points
  (Newcombe 95% CI 51–81 points)** — a confidence interval on the difference that
  excludes zero, so the recovery gap is not a small-sample fluke.
- **The failure is not driven by one language.** Broken down per language, all
  three African languages recover poorly and with overlapping intervals — Hausa
  35% (95% CI 18–57%), Yoruba 25% (11–47%), Igbo 25% (11–47%) — every one of them
  far below English's 100% (84–100%). The gap is a property of the African names
  as a group, not an artefact of a single language.

  ![Recovery rate by language, with 95% Wilson CIs](docs/recovery_by_language.png)
- **Nor an artefact of the "recovered" cutoff.** Sweeping the CER cutoff that
  defines *recovered* from 0.05 to 0.40, the English-vs-African recovery gap
  narrows as the bar is loosened but its Newcombe 95% CI excludes zero at every
  cutoff — the weakest, at 0.40, is still a 37-point gap (CI [17, 49]). See
  [`docs/recovery_threshold.md`](docs/recovery_threshold.md).
- **In algorithmic-fairness terms (`fairness_metrics.py`).** The same recovery
  outcome read through the standard ML/EEOC vocabulary: the statistical parity
  difference is the −72-point gap above, and the **disparate-impact ratio** — the
  *ratio* of recovery rates, African ÷ English — is **≈ 0.28 (95% CI [0.19, 0.42])**,
  far below the **0.8** four-fifths threshold, a flagrant adverse impact by the
  standard screening rule, with the whole interval below 0.8. Two honest caveats: the
  four-fifths rule is a *screening heuristic* (from US employment law), not a legal
  finding or a claim of intent — the explanation here is a grapheme-to-phoneme
  modelling gap; and English sits at the 100% recovery ceiling, so the DI interval is
  driven by the African group's uncertainty
  ([`docs/fairness_metrics.md`](docs/fairness_metrics.md)). *As a rate effect size
  (`cohens_h.py`):* the arcsine **Cohen's h** between the 100% and ~28% recovery
  rates is **≈ 2.02**, about 2.5× the 0.8 "large" convention — the one effect-size
  family that handles the English ceiling without the odds ratio's blow-up
  ([`docs/cohens_h.md`](docs/cohens_h.md)).
- **As a correlation, finite despite the empty cell (`matthews_corr.py`).** The odds
  ratio runs to ∞ on this table's empty English-failure cell; the **Matthews
  correlation coefficient** — identical to the Pearson **φ coefficient** for a 2×2 —
  instead reads the table as the correlation between origin and recovery and stays
  finite: **φ = MCC ≈ 0.62** (|φ| = Cramér's V ≈ 0.62), a strong positive association.
  It is the binary-outcome analogue of the point-biserial correlation and the measure
  ML practitioners prefer on imbalanced binary problems. φ is attenuated by the skewed
  margins, so read it as "strong," not against its 1.0 ceiling
  ([`docs/matthews_corr.md`](docs/matthews_corr.md)).
- **Exact, not approximate (`fisher_recovery.py`).** The recovery table has a *zero
  cell* — 0 of 20 English names fail to recover — which is exactly where the χ²/normal
  approximations behind the intervals above, and the sample odds ratio (→ ∞), misfire.
  **Fisher's exact test** conditions on the margins and sums hypergeometric
  probabilities with no large-sample assumption: **p ≈ 4.5×10⁻⁹** (two-sided). The raw
  odds ratio is infinite, so a finite **Haldane–Anscombe** estimate is reported — **OR
  ≈ 102**, Woolf 95% interval [≈ 6, ≈ 1800] (English names have ~100× the odds of
  recovering). The exact *p* is the robust statement; the corrected OR and its wide
  interval are an approximate, readable companion, wide precisely because one cell is
  empty — read the magnitude as "very large," not to three figures
  ([`docs/fisher_recovery.md`](docs/fisher_recovery.md)).
- **The same gap in absolute terms (`absolute_risk.py`).** The odds ratio and the
  four-fifths ratio are both *relative*; the absolute, public-health translation
  reads the failure (non-recovery) outcome with African origin as the "exposure".
  The failure rates are **0% (English) vs ~72% (African)**, so the **risk difference
  is ≈ 0.72** and the **number-needed-to-expose is ≈ 1.4** — roughly every one to two
  names shifted to African origin costs one additional failure. The **population
  attributable fraction is 100%**: all 43 failures in the benchmark are African
  names — an exact consequence of the zero English-failure cell, so a Haldane-
  corrected companion (reference rate nudged to ≈ 0.024) is also reported, giving
  PAF ≈ 96%. These are absolute-scale restatements of the same recovery 2×2, not new
  evidence, and "exposure" labels origin — it is not an intervention and the reading
  is not causal ([`docs/absolute_risk.md`](docs/absolute_risk.md)).
- **How many names from the edge? (`fragility.py`).** A concrete restatement of that
  robustness: the **fragility index** is **9** — either 9 of the 20 English names would
  have to flip from recovered to failed, or 32 of the 43 failed African names would
  have to flip to recovered, before the Fisher test loses significance at α = 0.05. The
  result is not balanced on a knife's edge. Honest caveat: the fragility index is a
  known-imperfect metric (strongly correlated with the p-value and sample size, and the
  9-vs-32 asymmetry mostly reflects the small English arm), so it is an intuitive
  illustration, not evidence beyond the exact test
  ([`docs/fragility.md`](docs/fragility.md)).
- Of the African names that were *not* recovered, **at least 30%** were replaced
  by ordinary English words/phrases (*Adebayo* → "At a bail", *Folake* → "For
  Locker", *Olumide* → "All you might", *Segun* → "second") rather than a novel
  approximation. Because "English word" is scored against only the ~10k *most
  common* words, that 30% is a conservative lower bound. Full breakdown:
  [`docs/error_taxonomy.md`](docs/error_taxonomy.md).

**What kind of error, at the character level.** The taxonomy classifies whole
outcomes; decomposing each name's CER into its edit operations
(`error_profile.py`) shows the *mechanics*.

![Each group's CER split into substitution, deletion and insertion rates:
English is a near-zero sliver while the African languages are dominated by
substitutions, with insertions second and deletions barely present](docs/error_profile.png)
 The African-name gap is **65%
substitutions** (characters heard as different ones) and **29% insertions**
(extra characters the name never had), with **deletions just 6%**. In other
words the names are not being *clipped* — they are being confidently
re-pronounced as something else, which is exactly the character-level signature
of a name expanding into English words. A deletion-heavy failure would look like
under-articulation; this looks like mis-identification. Full table:
[`docs/error_profile.md`](docs/error_profile.md).

## Replication on the extended set (gTTS, n=120)

Re-running gTTS on the larger 120-name set (`data/names_extended.csv`, 30 per
language) **replicates and strengthens** the headline result:

| language | mean CER | exact-match |
|----------|---------:|------------:|
| english  | 0.00 | 97% |
| hausa    | 0.38 | 33% |
| igbo     | 0.39 | 10% |
| yoruba   | 0.44 | 3%  |

English vs African: Cliff's **δ = +0.84 (large)**, **p ≈ 1×10⁻¹²** — a stronger
significance level than at n=80, with every per-language gap significant after
correction. The effect is not an artifact of the small sample.

**Out-of-sample, not just larger (`replication_holdout.py`).** The 120-name run is
a *superset* of the headline 80, so the 40 names unique to it (10 English, 30
African) are a set the headline never saw. Scored on their own they reproduce the
effect: mean gap **+0.39** (headline +0.36), Cliff's **δ = +0.83** (headline +0.82),
PS **0.92**, p ≈ 3×10⁻⁵, with bootstrap CIs that overlap the headline almost
entirely. So the disparity is not an artefact of the specific 60 African names
first chosen — it reappears on fresh names. (This is replication within the study's
own sourcing process, not an independent corpus; see
[`docs/replication_holdout.md`](docs/replication_holdout.md).)

![CER by language, n=120](docs/cer_by_language_ext120.png)

**Carrier replication (n=120) holds too:** gTTS+carrier English 0.00 / African
0.25 (p≈1.9×10⁻¹¹); MMS+carrier English 0.20 / African 0.58 (p≈7×10⁻⁸) — the
neural engine's bias, unmasked by the carrier, replicates at the larger scale.

**The pattern holds across all three engines.** espeak also saturates in
isolation (English baseline 0.59–0.64, small effect) but, under the carrier test,
cleans up (English 0.13) and shows a **large, significant gap (+0.46, δ=+0.74,
p≈6×10⁻¹⁰)**. So for gTTS, MMS *and* espeak, the fairer carrier protocol reveals a
large, significant bias — the effect is a property of the systems, not of one
engine or one scoring quirk. See [RESULTS.md](RESULTS.md) for all runs side by side.

## The methodological lesson (the real result)

**You cannot compare fairness across engines by comparing gap sizes.** An engine
whose audio the ASR can barely read (espeak, MMS) pushes *every* name toward the
error ceiling, shrinking the apparent gap. The gap is only meaningful relative to
each engine's own English baseline:

- gTTS: baseline 0.01 → the +0.36 gap is a genuine, large disparity.
- MMS: baseline 0.87 → a +0.04 gap says nothing about fairness, only that the
  metric is saturated.

A benchmark that ignored this would have proudly (and wrongly) reported "the
modern neural model is unbiased." Catching the confound is the point.

### "Not significant" is not "fair" (equivalence test)

The MMS-isolated gap is *not statistically significant* (p ≈ 0.22). It is
tempting — and wrong — to read that as evidence of fairness. Failing to reject
"no difference" is not the same as demonstrating "no meaningful difference": a
wide, inconclusive interval produces the same p > 0.05 that genuine equivalence
would. The honest way to ask "is the gap negligibly small?" is a **two
one-sided tests (TOST) equivalence test**, not a significance test
(`equivalence.py`). Fixing the smallest effect size of interest at the
**negligible/small boundary of Cliff's δ (|δ| < 0.147)** — the same effect-size
scale used throughout this study — equivalence at α = 0.05 holds only when the
90% CI for δ sits entirely inside that band.

![Each engine's Cliff's δ with its 90% CI against the shaded negligible band:
gTTS (both conditions) and MMS+carrier sit entirely above the band (biased),
while MMS-isolated and espeak-isolated straddle it (inconclusive).](docs/equivalence.png)

- **MMS isolated comes back `inconclusive`, not `equivalent`.** Its δ point
  estimate is negligible, but the 90% CI is far too wide to place inside the
  negligible band — it cannot rule out a real effect *or* affirm fairness. The
  non-significant result was **absence of evidence, not evidence of absence**.
- **gTTS (both conditions) and MMS+carrier are `biased`:** their whole 90% CIs
  lie *above* the negligible bound, so the gap is affirmatively more than
  negligible, not merely "significant."
- **No engine is `equivalent`** — none has a CI contained in the negligible band,
  so fairness cannot be affirmed for any of them. Full table:
  [`docs/equivalence.md`](docs/equivalence.md).
- **The mirror image for the gTTS gap (`minimum_effect.py`).** Where TOST asks "is
  the gap *within* ±δ?", a **minimum-effect (relevance) test** asks the opposite —
  "is the gap *bigger* than a trivial δ?" — raising the bar above the usual
  reject-zero test. Bootstrapping the gTTS mean CER gap (observed ≈ 0.363), `H0: gap
  ≤ δ` is rejected at one-sided p ≈ 1×10⁻⁴ for every δ up to 0.20, and the largest
  trivial magnitude the gap still clears at 95% one-sided confidence is **≈ 0.30**.
  So on gTTS the gap is not just non-zero but larger than any character-error
  difference one could call negligible — δ is a stated judgement call, and this
  re-expresses the established gap as a relevance claim, not new evidence
  ([`docs/minimum_effect.md`](docs/minimum_effect.md)).

### A Bayesian check on the headline gap

Every test above is frequentist. A reviewer can fairly ask what the *posterior*
says — not "is the gap significant?" but "given these data, how probable is it
that African names score worse?" The **Bayesian bootstrap** (Rubin, 1981,
`bayesian_gap.py`) answers that directly: it reweights the observed gTTS CERs
with a flat Dirichlet posterior instead of resampling them, producing a posterior
distribution for each effect.

- The posterior puts **essentially all** of its mass on a positive mean gap:
  P(gap > 0) ≈ **1.00**, with a 95% credible interval of **[+0.29, +0.45]**.
- The probability of superiority has posterior mean **0.91** and P(PS > 0.5) ≈
  **1.00**.

With a flat prior the credible interval closely tracks the percentile bootstrap
CI — the reassuring outcome. The point is not that the Bayesian analysis finds
anything new, but that a second inferential paradigm reaches the same conclusion
by a different route (full write-up: [`docs/bayesian_gap.md`](docs/bayesian_gap.md)).

The same posterior lens on the **recovery proportions** (a conjugate Beta-Binomial,
`bayesian_recovery.py`, the Bayesian counterpart to the Wilson/Newcombe intervals)
tells the same story: posterior recovery rate ≈ 0.95 for English vs ≈ 0.29 for
African, a posterior gap of **+0.66** (95% credible interval [+0.51, +0.79]) and a
posterior **rate ratio of ≈ 0.30** (African names recover at about a third of the
English rate — the Bayesian echo of the disparate-impact ratio below), with
P(African recovers less often) **> 0.9999**. Flat prior, so it tracks the
frequentist intervals; a probabilistic restatement, not a causal claim
([`docs/bayesian_recovery.md`](docs/bayesian_recovery.md)).

Posteriors answer "how probable is the gap?"; a **Bayes factor** answers the
complementary "how much do the data move the evidence?" (`bayes_factor.py`).
Comparing a model with *different* recovery rates against one *shared* rate (uniform
Beta(1, 1) priors) gives **BF₁₀ ≈ 1.4×10⁷** (log₁₀ ≈ 7.1) — the recovery counts are
about ten-million times more likely under different rates, "decisive" on Jeffreys'
scale. The exact magnitude depends on the prior (a different reasonable prior shifts
it by orders of magnitude without changing the grade), so the *grade* is the claim,
not the digits — a third inferential paradigm agreeing with the frequentist and
posterior readings ([`docs/bayes_factor.md`](docs/bayes_factor.md)).

## Is it the name, or the vendor? (cross-engine agreement)

If the difficulty were just one vendor's quirk, two unrelated systems would fail
on *different* names. They don't. Correlating the per-name CER of the two engines
under the fair carrier protocol (gTTS vs MMS, same 80 names) shows a **moderate,
highly significant** rank agreement — the names that trip one engine tend to trip
the other (`cross_engine.py`):

![Per-name CER, gTTS carrier vs MMS carrier: African names cluster above the
equal-difficulty diagonal (MMS is the weaker engine), and difficulty rises
together across both engines.](docs/cross_engine_carrier.png)

- **All names:** Spearman ρ = **0.54** (p ≈ 2×10⁻⁷, n=80).
- **African names only:** ρ = **0.39** (p ≈ 2×10⁻³, n=60) — weaker once the easy
  English names are removed, but still significant.

Read honestly, this cuts both ways: a name's difficulty is **substantially
intrinsic** (shared across independent systems, so not a single vendor's bug),
yet the drop from 0.54 to 0.39 shows **engine-specific factors also matter** — the
two systems don't rank the African names identically. The bias is systemic, not
anecdotal, but it is not fully explained by the names alone.

**Which names, concretely.** `hardest_names.py` makes this per-name: it ranks
each name *within* each of three independent engines (gTTS, espeak-ng, MMS) as a
percentile — immune to the metric saturation that inflates espeak/MMS CERs — then
averages the ranks. African names rank harder across all three (mean consensus
percentile **0.52 vs 0.27** for English), confirming a cross-system effect. But
only a handful sit in the top third of *every* engine while ~12/60 do so in at
least two — so there is **no fixed set of "unpronounceable" names**; the bias is a
population-level property, not a short blocklist. The hardest by consensus
(Obiageli, Aliyu, Hauwa, Zainab, Maryam…) and the full per-engine table are in
[`docs/hardest_names.md`](docs/hardest_names.md).

**One number for all three at once (`rank_concordance.py`).** Kendall's
coefficient of concordance W is the multi-rater summary the pairwise Spearman and
the consensus counts circle around: across all three isolated engines W ≈ **0.37**
over the 80 names (permutation p ≈ 0.18 — *not* significant), and ≈ 0.33 over the
African names alone. This is the honest, easily-overclaimed boundary of the study.
It is **not** a contradiction of the headline: *between* groups every engine ranks
African names above English ones (that is what the meta-analysis pools), but
*within* the African names the engines agree only moderately on exactly which are
hardest — each system's grapheme-to-phoneme failures are partly its own. The
group-level disparity is reproducible; the name-level ranking is only partly a
property of the names (consistent with the I² ≈ 92% heterogeneity below;
[`docs/rank_concordance.md`](docs/rank_concordance.md)).

**Agreement on the *number*, not just the ranking (`measurement_reliability.py`).**
Kendall's W asks whether the engines agree on the *order* of the names; the
intraclass correlation asks the stricter question of whether they agree on the CER
*value*. They do not: across the three isolated engines ICC(A,1) (absolute
agreement) ≈ **0.05** and ICC(C,1) (consistency) ≈ **0.08** — both essentially
zero. The two-way mean squares show why: the between-*engine* term (MSC ≈ 9.3)
dwarfs the between-*name* term (MSR ≈ 0.2), because espeak and isolated MMS
saturate the ASR metric and so sit on a different CER level from gTTS. The reading
is a **guardrail, not a result**: the raw CER is engine-relative, not an absolute
scale that can be averaged across engines — which is exactly why the study ranks
each name *within* its engine (`hardest_names.py`) and pools the per-engine *gap*
rather than the raw scores (`meta_analysis.py`). It is the magnitude-space
companion of the moderate Kendall's W, and like it does **not** contradict the
headline: the disparity is a within-engine contrast and holds on every engine
([`docs/measurement_reliability.md`](docs/measurement_reliability.md)).

**The same guardrail in categorical form (`recovery_agreement.py`).** ICC works on
the continuous CER; its nominal counterpart asks whether the engines agree on the
discrete *label* each name gets — recovered (CER ≤ 0.15) vs not — beyond chance, via
**Fleiss' kappa**. They do not: κ ≈ **0.02**, essentially chance agreement, because
the engines recover names at very different base rates (gTTS ≈ 46%, eSpeak ≈ 8%, MMS
≈ 3% on the shared names). Whether a name clears the absolute cutoff is mostly a fact
about the *engine*, not the *name*. One honest subtlety is reported in full: within a
single group κ can turn slightly *negative* while raw agreement is high — the **kappa
prevalence paradox**, where a rare label inflates chance agreement — so the script
prints observed agreement next to κ and the negative values are read as that artefact,
not as meaningful disagreement. Like the ICC this is a guardrail that corroborates
"rank within engine, pool the gap," not a new claim
([`docs/recovery_agreement.md`](docs/recovery_agreement.md)).

## Pooling the engines: one estimate, honest heterogeneity

The per-name view above asks whether the *names* agree across systems; the
complementary question is whether the *engines* agree on the size of the bias.
`meta_analysis.py` combines the three independent systems with a
DerSimonian-Laird **random-effects meta-analysis**, pooling **Cliff's δ**
(rank-based, so it is comparable across engines even where absolute CER is not):

![Forest plot: each engine's Cliff's δ (African vs English) with a 95% CI —
gTTS large and clear of zero, espeak and MMS small with CIs crossing zero — and
the random-effects pooled estimate as a diamond at δ=+0.43 whose width crosses
zero, annotated with I²=92% heterogeneity.](docs/meta_analysis.png)

| engine | Cliff's δ (African vs English) | 95% CI | effect |
|--------|-------------------------------:|--------|--------|
| gTTS   | +0.82 | [+0.72, +0.92] | large |
| eSpeak | +0.28 | [−0.05, +0.56] | small |
| MMS    | +0.12 | [−0.22, +0.44] | negligible |
| **pooled (random-effects)** | **+0.43** | **[−0.07, +0.92]** | medium |

The honest reading is **a consistent direction with engine-dependent magnitude**,
not a single universal effect size:

- **All three engines point the same way** (δ > 0), and the pooled estimate is a
  medium positive effect.
- **But heterogeneity is high** — Q = 24.8 on 2 df (p < 0.001), **I² = 92%** — so
  the engines are *not* estimating one common number, and the pooled interval
  therefore crosses zero. This is expected, and is exactly why a random-effects
  model (which allows a true between-engine spread) is the right tool: magnitude
  tracks **baseline quality** — a clean-baseline engine (gTTS) shows a large
  effect, a metric-saturated one (MMS) a small one. The pooled number should be
  read *alongside* the clean-baseline engine, never as a substitute for it. Full
  write-up: [`docs/meta_analysis.md`](docs/meta_analysis.md).
- **A leave-one-engine-out sensitivity makes that dependence concrete.** Re-pooling
  with each engine removed in turn, the combined effect leans on gTTS: drop it and
  the remaining (saturated) engines pool to just δ = +0.20 (95% CI [−0.02, +0.42]),
  whereas dropping a saturated engine *raises* the estimate. The saturated engines
  cannot carry the pool on their own — a quantitative restatement of "read the
  clean baseline directly."

This is the inferential counterpart to the methodological lesson above: averaging
engines without modelling their heterogeneity would manufacture a tidy — and
misleading — single figure, understating gTTS's real bias and overstating MMS's.

## Native-voice observation (qualitative)

MMS ships per-language voices (`mms-tts-yor`, `mms-tts-hau`; **no** `mms-tts-ibo`).
Informal listening suggests the native models render their own names far more
naturally than the English model does. But this axis **cannot** be scored with an
English ASR — the honest evaluation is **native-speaker judgement**, which is the
proper (and ethically correct) next step.

## Limitations

- One ASR scorer (Whisper `base`); ASR has its own biases folded into the metric.
  *Checked:* re-scoring the same gTTS audio with Whisper `tiny`/`base`/`small`
  keeps the gap large and significant at every size (δ +0.75 to +0.84, all
  p < 10⁻⁷) — see [docs/sensitivity_whisper.md](docs/sensitivity_whisper.md). A
  better recognizer shrinks the gap but does not close it, so the bias is not an
  artefact of one recognizer.
- **Not a length effect.** African names are marginally longer, but length does
  not predict CER (ρ = +0.09 overall, −0.16 within African, both n.s.) and the gap
  holds at matched lengths (English 0.01 vs African 0.37 in the 4–9-char band,
  p ≈ 1×10⁻⁸) — see [docs/length_confound.md](docs/length_confound.md). The
  disparity is about origin/phonology, not string length.
- **Not an exotic-spelling effect.** Non-English letter patterns (gb/kp/nw,
  initial syllabic nasals, long vowel runs) are rare even in the African set
  (p = 0.09 vs English) and don't predict CER within African names (ρ ≈ 0); among
  plain-spelled names the full gap persists (English 0.01 vs African 0.37,
  p ≈ 2×10⁻⁸) — see [docs/orthography_confound.md](docs/orthography_confound.md).
  It's familiarity, not spelling.
- **And not length-and-spelling together.** The two checks above each adjust for
  one confound; a partial rank correlation adjusts for **both at once**. The
  origin↔CER association hardly moves — zero-order Spearman ρ ≈ +0.63 → partial
  ρ ≈ +0.63 holding length *and* marker count fixed (permutation p < 1×10⁻⁴),
  because neither confound tracks CER (ρ ≈ +0.09 and +0.11). This is the
  single-model confirmation of the one-at-a-time checks. It adjusts only for
  *measured* confounds and is **not** a causal claim — above all it cannot rule out
  name frequency / training exposure, the mechanism still only asserted here (see
  [docs/partial_association.md](docs/partial_association.md)).
- **How strong would a hidden confounder have to be? (`e_value.py`).** The checks above
  rule out the *measured* confounds; the **E-value** (VanderWeele & Ding 2017) bounds
  the *unmeasured* ones — the minimum risk-ratio association a hidden confounder would
  need with **both** origin and CER to explain the gap away. From the standardized
  effect (Hedges' g ≈ 1.25 → approx RR ≈ 3.1) the **E-value is ≈ 5.7**, and even the
  conservative 95%-CI bound gives **≈ 3.2** (the recovery rate ratio gives ≈ 6.5). So a
  confounder would have to be implausibly strong to be the whole story — which does
  **not** close the question for the frequency/exposure mechanism (common names are
  plausibly both more training-frequent *and* easier), but does quantify how large that
  effect would need to be. A sensitivity analysis about the gap, not a causal claim
  ([docs/e_value.md](docs/e_value.md)).
- **Not one outlier.** Leave-one-language-out keeps the pooled gap large and
  significant whichever African language is removed (Cliff's δ = +0.79 to +0.87,
  p ≤ 1×10⁻⁷), and a leave-one-name-out jackknife moves δ by at most 0.015 (range
  [+0.82, +0.84] over all 80 names) — see [docs/influence.md](docs/influence.md).
  The disparity is a property of the whole sample, not a single language or name.
- Small n (20/language); results are illustrative, not a population claim. But
  "small n" here is about **representativeness, not power**: a subsampling power
  analysis shows even 5 names/group detects the gap with ≥90% power (≈100% by 8),
  so the study isn't under-powered — whether 20 names represent a language's full
  name space is the real open question — see [docs/power_analysis.md](docs/power_analysis.md).
  *Precision* is the subtler cost: a companion curve shows the Cliff's-δ CI
  half-width only reaches ±0.16 at 20 names/group and that very small samples look
  deceptively precise because δ saturates at its +1 boundary — so a *tight*
  estimate, not mere detection, is what a larger dataset should target (see
  [docs/precision_analysis.md](docs/precision_analysis.md)).
- **Not a metric artefact.** Every number uses Levenshtein CER; re-scoring the
  same committed transcriptions with an unrelated string metric, **Jaro-Winkler
  distance**, keeps the gap large and significant (Cliff's δ = +0.81, p ≈
  1.5×10⁻⁸) and the two metrics rank the names almost identically (Spearman ρ =
  0.97) — see [docs/metric_robustness.md](docs/metric_robustness.md). The
  disparity is in the pronunciations, not the distance formula. *What that
  agreement does and does not mean:* a Bland-Altman method-comparison shows the two
  metrics agree on the **ranking** and the **direction of the gap** but **not on a
  name's absolute value** — CER reads ~0.15 higher on average, the 95% limits of
  agreement are wide (≈ [−0.24, +0.55]), and the disagreement grows with the error
  (≈ 0 for English, ≈ +0.20 on African names). So the robust object is the ordering
  and the gap, not the absolute CER number — compare within one metric
  ([docs/bland_altman.md](docs/bland_altman.md)).
- **Not a metric-severity artefact either.** Dropping exact characters entirely
  and matching on an English-designed phonetic code (**Soundex**) still leaves a
  gap: English names hit their code ~95% of the time, African names ~67% (diff
  28%, 95% CI [7%, 42%]) — and Soundex is both lenient *and* English-oriented, so
  it is biased against finding an African deficit and the gap is if anything an
  underestimate. The nuance worth keeping: 67% phonetic is far above the 17%
  exact-recovery rate, so many African failures are near-misses that keep the
  consonant skeleton, not total losses (see
  [docs/phonetic_robustness.md](docs/phonetic_robustness.md)).
- CIs are a seeded **percentile** bootstrap. *Checked:* re-deriving every
  headline interval as a **bias-corrected and accelerated (BCa)** bootstrap from
  the same replicates moves no bound by more than ~0.03 and never across its
  no-effect line, so which gaps are significant does not depend on the bootstrap
  method — see [docs/bootstrap_methods.md](docs/bootstrap_methods.md).
- The individual robustness checks above vary *one* analytic choice at a time.
  *Checked jointly:* a **specification curve** (multiverse) crosses all of them —
  engine × group × trimming × effect measure, **96 specifications** — and **94 of
  96** point adverse while **all 96** Cliff's δ are ≥ 0 (median ≈ 0.30 pooled,
  joint permutation p ≈ 0.004). The only two non-adverse specs are MMS–Yoruba
  location estimates, the engine whose CDFs cross. The pooled median effect is
  deliberately unglamorous; the point is that the gap's *direction and
  significance* do not ride on a lucky combination of choices — see
  [docs/spec_curve.md](docs/spec_curve.md).
- Names are a general-knowledge list, **not** native-speaker validated (see
  README ethics). Spellings/diacritics need review.
- One English voice per engine; commercial systems (Polly, Azure, Google Cloud,
  ElevenLabs — the ones actually in assistants/screen readers) are untested.

## Reproduce

```bash
pip install -r requirements.txt        # includes gTTS, faster-whisper, matplotlib, scipy
# transformers + torch for the neural (MMS) engine; espeak-ng binary for espeak
for eng in gtts espeak mms; do
  python run.py   --engine $eng --out outputs_$eng
  python score.py --run outputs_$eng --model base
  python analyze.py --scores outputs_$eng/scores.csv --out outputs_$eng/analysis
done
```
