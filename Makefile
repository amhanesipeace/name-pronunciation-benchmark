# Reproducible benchmark pipeline.
#
#   make setup            install Python dependencies
#   make gtts             gTTS: synthesize -> score -> analyze (isolated names)
#   make gtts-carrier     gTTS with carrier sentences
#   make espeak           espeak-ng (needs the espeak-ng binary)
#   make mms              Meta MMS neural (needs torch/transformers)
#   make mms-carrier      MMS with carrier sentences
#   make forest           forest plot of the gap (all runs, 95% CIs)
#   make per-language-forest   per-language gap vs English for the gTTS run
#   make cross-engine     per-name CER agreement between two engines (carrier)
#   make meta             random-effects pool of the gap across the 3 engines
#   make summary          machine-readable headline numbers -> results_summary.json
#   make validate         integrity-check every committed outputs*/scores.csv
#   make validate-dataset integrity-check the name dataset (data/names*.csv)
#   make check-summary    verify results_summary.json is current (not stale)
#   make claims           verify the numbers quoted in the prose match the data
#   make length-check     robustness: is the gap just a name-length effect?
#   make influence        robustness: is the gap driven by one language/name?
#   make partial          does origin predict CER after adjusting for length AND spelling together?
#   make e-value          E-value: how strong an unmeasured confounder would need to be
#   make power            how small a sample could still detect the gap?
#   make taxonomy         how names fail: recovered / English-sub / garbled
#   make recovery-threshold  robustness: does the recovery gap survive the CER cutoff?
#   make fairness         recovery gap as disparate impact + four-fifths + parity
#   make matthews         phi / Matthews correlation for the recovery 2×2 (finite, correlation-scale)
#   make cohens-h         Cohen's h: the arcsine effect size for the two recovery rates (boundary-safe)
#   make fisher           Fisher's exact test + odds ratio for the recovery 2×2 (exact)
#   make absolute-risk    recovery gap in absolute terms: risk difference, NNE, PAF
#   make fragility        fragility index: how many name outcomes from losing significance?
#   make normality        Shapiro-Wilk + D'Agostino K2: is CER normal? (the non-parametric choice, tested)
#   make multiplicity     BH false-discovery-rate across all engine×language tests
#   make equivalence      TOST: is a non-significant gap actually evidence of fairness?
#   make minimum-effect   relevance test: is the gap bigger than *trivial*, not just non-zero?
#   make bootstrap-methods are the reported CIs robust to the bootstrap method (BCa)?
#   make bayesian         Bayesian-bootstrap posterior for the gap (P(gap>0))
#   make bayesian-recovery conjugate Beta-Binomial posterior for the recovery-rate gap
#   make bayes-factor     Bayes factor for the recovery 2×2: weight of evidence (different vs shared rate)
#   make quantile         quantile treatment effect: where in the distribution the gap sits
#   make predictive-range prediction interval: CER to expect for the next unseen name
#   make tolerance        tolerance bound: what CER ceiling covers most names of a group?
#   make roc              ROC/AUC of CER as an origin classifier + Youden cutoff
#   make avg-precision    average precision (PR-AUC): the imbalance-aware companion to ROC-AUC
#   make brunner          Brunner-Munzel test: generalized Wilcoxon robust to unequal shapes
#   make ks               Kolmogorov-Smirnov test + ECDF plot of the two distributions
#   make kuiper           Kuiper's V = D+ + D-: the directional EDF test (one-sided separation)
#   make quadratic-edf    Cramér-von Mises + Anderson-Darling whole-curve two-sample tests
#   make moods            Mood's median test: do the two groups share a common median?
#   make ecdf-band        DKW simultaneous 95% confidence bands: do the CDFs separate?
#   make dominance        first-order stochastic dominance: worse at every threshold?
#   make wasserstein      earth-mover distance: total work to move African CER onto English
#   make energy           two-sample energy distance (Szekely-Rizzo) + permutation test
#   make overlap          overlapping coefficient (shared mass) + Cohen's U3
#   make noise-floor      express the gap in units of the English (instrument) noise floor
#   make metric           robustness: does the gap survive a different string metric? (Jaro-Winkler)
#   make bland-altman     agreement: do CER and Jaro-Winkler agree in value, or only rank names alike?
#   make phonetic         robustness: does the gap survive a Soundex phonetic match?
#   make standardized     cross-walk: Hedges' g standardized mean difference
#   make point-biserial   cross-walk: point-biserial r + variance explained (r2)
#   make dispersion       scale test: is the gap also a difference in spread? (Brown-Forsythe)
#   make fligner          Fligner-Killeen: a second, more-robust scale test confirming the spread gap
#   make spec-curve       specification-curve: does the gap survive every defensible analytic choice?
#   make precision        how many names/group would pin the effect size down? (CI width vs n)
#   make homogeneity      Kruskal-Wallis: are the 3 African languages poolable?
#   make origin-variance  rank-ANOVA effect size: how much does origin explain?
#   make information-gain mutual information: how many bits does origin reveal about the outcome?
#   make context          does a carrier sentence narrow or close the gTTS gap?
#   make concentration    Lorenz curve + Gini: how concentrated is the error?
#   make hoover           Hoover (Robin Hood) index: share of error to redistribute for parity
#   make concordance      Kendall's W: do the 3 engines agree on the name ranking?
#   make reliability      ICC: is the raw CER an absolute scale or engine-relative?
#   make recovery-agreement Fleiss' κ: do the 3 engines agree on which names recover?
#   make replication      does the gap hold on the 40 held-out extended-set names?
#   make hodges           Hodges-Lehmann shift + distribution-free CI (rank-test)
#   make tail             expected shortfall: how severe are the worst names?
#   make decompose        margin split: is the gap more names failing, or failing worse?
#   make errors           qualitative error tables from the gTTS run
#   make figures          regenerate EVERY committed figure/report from the
#                         committed scores (no TTS/ASR stack; skips sensitivity)
#   make test             run the unit tests
#   make all              gtts + gtts-carrier + mms-carrier + errors
#   make clean            remove all generated outputs
#
# PYTHON lets you point at a venv, e.g.  make gtts PYTHON=.venv/bin/python
PYTHON ?= python
NAMES  ?= data/names.csv
MODEL  ?= base

# $(call pipeline,<engine>,<outdir>,<extra run.py args>)
define pipeline
	$(PYTHON) run.py --engine $(1) --names $(NAMES) --out $(2) $(3)
	$(PYTHON) score.py --run $(2) --model $(MODEL)
	$(PYTHON) analyze.py --scores $(2)/scores.csv --out $(2)/analysis --title "$(1) $(3)"
endef

.PHONY: setup gtts gtts-carrier espeak mms mms-carrier errors test all clean \
        sensitivity forest per-language-forest cross-engine length-check influence partial e-value \
        power taxonomy recovery-threshold fairness matthews cohens-h fisher absolute-risk fragility equivalence minimum-effect multiplicity bootstrap-methods bayesian bayesian-recovery bayes-factor \
        quantile roc avg-precision brunner ks kuiper quadratic-edf moods ecdf-band dominance wasserstein energy overlap noise-floor metric bland-altman phonetic standardized point-biserial dispersion fligner spec-curve precision homogeneity origin-variance \
        context concentration hoover profile information-gain recovery-agreement \
        hardest concordance reliability replication hodges tail decompose predictive-range tolerance meta summary \
        normality validate check-summary validate-dataset claims figures

setup:
	$(PYTHON) -m pip install -r requirements.txt

gtts:
	$(call pipeline,gtts,outputs,)

gtts-carrier:
	$(call pipeline,gtts,outputs_gtts_carrier,--carrier)

espeak:
	$(call pipeline,espeak,outputs_espeak,)

mms:
	$(call pipeline,mms,outputs_mms,)

mms-carrier:
	$(call pipeline,mms,outputs_mms_carrier,--carrier)

errors:
	$(PYTHON) error_analysis.py --scores outputs/scores.csv --top 5 \
		--out docs/error_analysis_gtts.md

sensitivity:
	$(PYTHON) sensitivity.py --run outputs --models tiny base small

forest:
	$(PYTHON) forest_plot.py

per-language-forest:
	$(PYTHON) per_language_forest.py --run outputs

cross-engine:
	$(PYTHON) cross_engine.py --run-a outputs_gtts_carrier --run-b outputs_mms_carrier

length-check:
	$(PYTHON) length_confound.py --run outputs

influence:
	$(PYTHON) influence.py --run outputs

partial:
	$(PYTHON) partial_association.py --run outputs

e-value:
	$(PYTHON) e_value.py

power:
	$(PYTHON) power_analysis.py --run outputs

taxonomy:
	$(PYTHON) error_taxonomy.py --run outputs

recovery-threshold:
	$(PYTHON) recovery_threshold.py --run outputs

fairness:
	$(PYTHON) fairness_metrics.py

matthews:
	$(PYTHON) matthews_corr.py

cohens-h:
	$(PYTHON) cohens_h.py

fisher:
	$(PYTHON) fisher_recovery.py

absolute-risk:
	$(PYTHON) absolute_risk.py

fragility:
	$(PYTHON) fragility.py

normality:
	$(PYTHON) normality.py

multiplicity:
	$(PYTHON) multiplicity.py

equivalence:
	$(PYTHON) equivalence.py

minimum-effect:
	$(PYTHON) minimum_effect.py

bootstrap-methods:
	$(PYTHON) bootstrap_methods.py

bayesian:
	$(PYTHON) bayesian_gap.py

bayesian-recovery:
	$(PYTHON) bayesian_recovery.py

bayes-factor:
	$(PYTHON) bayes_factor.py

quantile:
	$(PYTHON) quantile_gap.py

roc:
	$(PYTHON) roc_origin.py

avg-precision:
	$(PYTHON) avg_precision.py

brunner:
	$(PYTHON) brunner_munzel.py

ks:
	$(PYTHON) ecdf_ks.py

kuiper:
	$(PYTHON) kuiper.py

quadratic-edf:
	$(PYTHON) quadratic_edf.py

moods:
	$(PYTHON) moods_median.py

ecdf-band:
	$(PYTHON) ecdf_band.py

dominance:
	$(PYTHON) stochastic_dominance.py

wasserstein:
	$(PYTHON) wasserstein_gap.py

energy:
	$(PYTHON) energy_distance.py

overlap:
	$(PYTHON) overlap.py

noise-floor:
	$(PYTHON) noise_floor.py

metric:
	$(PYTHON) metric_robustness.py

bland-altman:
	$(PYTHON) bland_altman.py

phonetic:
	$(PYTHON) phonetic_robustness.py

standardized:
	$(PYTHON) standardized_effect.py

point-biserial:
	$(PYTHON) point_biserial.py

dispersion:
	$(PYTHON) dispersion.py

fligner:
	$(PYTHON) fligner_scale.py

spec-curve:
	$(PYTHON) spec_curve.py

precision:
	$(PYTHON) precision_analysis.py

homogeneity:
	$(PYTHON) language_homogeneity.py

origin-variance:
	$(PYTHON) origin_variance.py

information-gain:
	$(PYTHON) information_gain.py

context:
	$(PYTHON) context_effect.py

concentration:
	$(PYTHON) error_concentration.py

hoover:
	$(PYTHON) hoover_index.py

concordance:
	$(PYTHON) rank_concordance.py

reliability:
	$(PYTHON) measurement_reliability.py

recovery-agreement:
	$(PYTHON) recovery_agreement.py

replication:
	$(PYTHON) replication_holdout.py

hodges:
	$(PYTHON) hodges_lehmann.py

tail:
	$(PYTHON) tail_severity.py

decompose:
	$(PYTHON) gap_decomposition.py

predictive-range:
	$(PYTHON) predictive_range.py

tolerance:
	$(PYTHON) tolerance_interval.py

profile:
	$(PYTHON) error_profile.py --run outputs

hardest:
	$(PYTHON) hardest_names.py

meta:
	$(PYTHON) meta_analysis.py

summary:
	$(PYTHON) results_summary.py

validate:
	$(PYTHON) validate_scores.py

validate-dataset:
	$(PYTHON) validate_dataset.py

check-summary:
	$(PYTHON) results_summary.py --check

claims:
	$(PYTHON) claims_audit.py

# Regenerate every committed figure/report straight from the committed score
# tables (no TTS/ASR stack). analyze.py also writes summary.csv/stats.txt, so its
# charts go through a tmp dir and only the PNG is kept, leaving docs/ clean.
figures:
	$(PYTHON) comparison_charts.py all
	$(PYTHON) forest_plot.py
	$(PYTHON) per_language_forest.py --run outputs
	$(PYTHON) cross_engine.py --run-a outputs_gtts_carrier --run-b outputs_mms_carrier
	$(PYTHON) error_taxonomy.py --run outputs
	$(PYTHON) recovery_threshold.py --run outputs
	$(PYTHON) fairness_metrics.py
	$(PYTHON) matthews_corr.py
	$(PYTHON) cohens_h.py
	$(PYTHON) fisher_recovery.py
	$(PYTHON) absolute_risk.py
	$(PYTHON) fragility.py
	$(PYTHON) equivalence.py
	$(PYTHON) minimum_effect.py
	$(PYTHON) normality.py
	$(PYTHON) multiplicity.py
	$(PYTHON) bootstrap_methods.py
	$(PYTHON) bayesian_gap.py
	$(PYTHON) bayesian_recovery.py
	$(PYTHON) bayes_factor.py
	$(PYTHON) quantile_gap.py
	$(PYTHON) roc_origin.py
	$(PYTHON) avg_precision.py
	$(PYTHON) brunner_munzel.py
	$(PYTHON) ecdf_ks.py
	$(PYTHON) kuiper.py
	$(PYTHON) quadratic_edf.py
	$(PYTHON) moods_median.py
	$(PYTHON) ecdf_band.py
	$(PYTHON) stochastic_dominance.py
	$(PYTHON) wasserstein_gap.py
	$(PYTHON) energy_distance.py
	$(PYTHON) overlap.py
	$(PYTHON) noise_floor.py
	$(PYTHON) metric_robustness.py
	$(PYTHON) bland_altman.py
	$(PYTHON) phonetic_robustness.py
	$(PYTHON) standardized_effect.py
	$(PYTHON) point_biserial.py
	$(PYTHON) dispersion.py
	$(PYTHON) fligner_scale.py
	$(PYTHON) spec_curve.py
	$(PYTHON) precision_analysis.py
	$(PYTHON) language_homogeneity.py
	$(PYTHON) origin_variance.py
	$(PYTHON) information_gain.py
	$(PYTHON) context_effect.py
	$(PYTHON) error_concentration.py
	$(PYTHON) hoover_index.py
	$(PYTHON) length_confound.py --run outputs
	$(PYTHON) orthography_confound.py --run outputs
	$(PYTHON) influence.py --run outputs
	$(PYTHON) partial_association.py --run outputs
	$(PYTHON) e_value.py
	$(PYTHON) power_analysis.py --run outputs
	$(PYTHON) error_profile.py --run outputs
	$(PYTHON) hardest_names.py
	$(PYTHON) rank_concordance.py
	$(PYTHON) measurement_reliability.py
	$(PYTHON) recovery_agreement.py
	$(PYTHON) replication_holdout.py
	$(PYTHON) hodges_lehmann.py
	$(PYTHON) tail_severity.py
	$(PYTHON) gap_decomposition.py
	$(PYTHON) predictive_range.py
	$(PYTHON) tolerance_interval.py
	$(PYTHON) meta_analysis.py
	$(PYTHON) results_summary.py
	$(PYTHON) error_analysis.py --scores outputs/scores.csv --top 5 --out docs/error_analysis_gtts.md
	$(PYTHON) aggregate_results.py
	$(PYTHON) analyze.py --scores outputs/scores.csv --out docs/_tmp --title "gtts n=80" && mv docs/_tmp/cer_by_language.png docs/cer_by_language.png
	$(PYTHON) analyze.py --scores outputs_ext_gtts/scores.csv --out docs/_tmp --title "gtts n=120" && mv docs/_tmp/cer_by_language.png docs/cer_by_language_ext120.png
	$(PYTHON) analyze.py --scores outputs_ext_gtts_carrier/scores.csv --out docs/_tmp --title "gtts carrier n=120" && mv docs/_tmp/cer_by_language.png docs/cer_gtts_carrier_ext120.png
	$(PYTHON) analyze.py --scores outputs_ext_mms_carrier/scores.csv --out docs/_tmp --title "mms carrier n=120" && mv docs/_tmp/cer_by_language.png docs/cer_mms_carrier_ext120.png
	@rm -rf docs/_tmp
	@echo "All figures regenerated from committed scores (sensitivity needs audio)."

test:
	$(PYTHON) -m pytest

all: gtts gtts-carrier mms-carrier errors
	@echo "Done. See outputs*/analysis/ for charts + stats, docs/ for tables."

clean:
	rm -rf outputs outputs_*/
