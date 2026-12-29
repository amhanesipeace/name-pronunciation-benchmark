"""End-to-end reproducibility: every analysis runs on the COMMITTED scores.

The other test modules exercise each analysis on synthetic rows. This one closes
the remaining gap: it drives each real entry point against the committed score
tables and asserts it produces output without error — so CI fails if any figure
or report script breaks on the actual data shapes (not just synthetic ones), and
the "regenerate everything from the repo" claim stays true.

Skips cleanly when the committed outputs are absent (partial checkout). Does not
cover `sensitivity.py`, which re-runs Whisper on the audio and so needs the
heavy stack by design.
"""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _in_repo_root(monkeypatch):
    """Scripts resolve run dirs relative to CWD; run from the repo root."""
    if not (ROOT / "outputs" / "scores.csv").exists():
        pytest.skip("committed outputs not present")
    monkeypatch.chdir(ROOT)


def test_aggregate_results_summarises_committed_runs():
    from aggregate_results import summarise
    s = summarise(Path("outputs"))
    assert s and s["n"] == 80 and s["engine"] == "gtts"


def test_forest_plot_builds_and_renders(tmp_path):
    import forest_plot
    rows = forest_plot.build_rows()
    assert len(rows) >= 4                       # several committed runs
    out = forest_plot.render(rows, tmp_path / "forest.png")
    assert out.exists() and out.stat().st_size > 0


def test_per_language_forest_builds_and_renders(tmp_path):
    import per_language_forest
    rows = per_language_forest.build_rows(Path("outputs"))
    assert {r["language"] for r in rows} == {"yoruba", "igbo", "hausa"}
    out = per_language_forest.render(rows, title="t", out_path=tmp_path / "plf.png")
    assert out.exists()


def test_cross_engine_runs_on_committed_carrier_runs(tmp_path):
    import cross_engine
    rows = cross_engine.paired(cross_engine.load(Path("outputs_gtts_carrier")),
                               cross_engine.load(Path("outputs_mms_carrier")))
    assert len(rows) == 80
    corr = cross_engine.correlations(rows)
    assert corr["all"]["rho"] > 0               # positive agreement
    out = cross_engine.render(rows, corr, label_a="a", label_b="b",
                              out_path=tmp_path / "ce.png")
    assert out.exists()


def test_error_taxonomy_runs_on_committed_scores(tmp_path):
    import csv
    from error_taxonomy import load_lexicon, render_figure, summarise
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    s = summarise(rows, load_lexicon("data/common_english_words.txt"))
    assert s["english"]["recovered_rate"] == 1.0
    out = render_figure(s, tmp_path / "tax.png")
    assert out.exists()


def test_comparison_charts_regenerate(tmp_path):
    import comparison_charts
    for name in ("engines", "carrier"):
        groups = comparison_charts.build_groups(comparison_charts.FIGURES[name][2])
        assert len(groups) >= 3
        out = comparison_charts.render(groups, title=name, out_path=tmp_path / f"{name}.png")
        assert out.exists()


def test_orthography_confound_runs_on_committed_scores():
    from orthography_confound import load, report, simple_gap, split
    rows = load(Path("outputs"), Path("data/names.csv"))
    assert len(rows) == 80
    _, afr = split(rows)
    sg = simple_gap(rows)
    assert sg["african_cer"] > sg["english_cer"]      # gap among plain-spelled names
    assert "Conclusion" in report(rows)


def test_length_confound_runs_on_committed_scores():
    from length_confound import load, matched_gap, report
    rows = load(Path("outputs"), Path("data/names.csv"))
    assert len(rows) == 80
    assert matched_gap(rows)["african_cer"] > matched_gap(rows)["english_cer"]
    assert "Conclusion" in report(rows)


def test_influence_check_runs_on_committed_scores():
    from influence import leave_one_language_out, leave_one_name_out, load, report
    rows = load(Path("outputs"))
    assert len(rows) == 80
    lolo = leave_one_language_out(rows)
    assert len(lolo) == 3                                 # yoruba, igbo, hausa
    assert all(r["cliffs_delta"] > 0 for r in lolo)       # gap survives each drop
    assert leave_one_name_out(rows)["min"] > 0            # no single name flips it
    assert "Conclusion" in report(rows)


def test_power_analysis_runs_on_committed_scores():
    from power_analysis import load, power_curve, report
    rows = load(Path("outputs"))
    assert len(rows) == 80
    curve = power_curve(rows, ns=[5, 20], iters=100, seed=0)
    assert curve[0]["power"] > 0.8        # even 5/group is well-powered
    assert curve[-1]["power"] > 0.99      # full sample detects it ~always
    assert "representativeness" in report(rows, iters=50).lower()


def test_error_profile_runs_on_committed_scores(tmp_path):
    from error_profile import load, profile, render_figure, report
    rows = load(Path("outputs"))
    assert len(rows) == 80
    afr = profile([r for r in rows if r["language"] != "english"])
    # On the gTTS baseline the gap is substitution-dominated, not deletions.
    assert afr["sub_share"] > afr["del_share"]
    assert afr["sub_rate"] + afr["del_rate"] + afr["ins_rate"] == pytest.approx(afr["cer"])
    assert "CER decomposition" in report(rows)
    assert render_figure(rows, tmp_path / "ep.png").exists()


def test_permutation_test_confirms_gap_on_committed_scores():
    import csv
    from ttsbench.stats import english_vs_african, english_vs_african_permutation
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    perm = english_vs_african_permutation(rows, n_perm=2000, seed=0)
    # Third inferential leg agrees with the Mann-Whitney result: no label
    # reshuffle of 2000 reaches the observed gap, so p sits at the floor.
    assert perm["p"] == pytest.approx(1 / (2000 + 1))
    assert perm["observed_gap"] == pytest.approx(0.363, abs=0.01)
    assert english_vs_african(rows)["p"] < 1e-6      # and so does MWU


def test_bayesian_gap_posterior_on_committed_scores():
    import csv
    from ttsbench.stats import bayesian_gap_posterior, cers_by_language
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    by = cers_by_language(rows)
    afr = [c for lang, cers in by.items() if lang != "english" for c in cers]
    post = bayesian_gap_posterior(afr, by["english"], n_draws=2000, seed=0)
    g = post["mean_gap"]
    # The Bayesian leg agrees with the frequentist one: the whole posterior sits
    # on a positive gap, with a credible interval near the documented +0.36.
    assert g["p_beyond_null"] == 1.0
    assert g["point"] == pytest.approx(0.363, abs=0.01)
    assert g["lo"] > 0.0
    assert post["prob_superiority"]["p_beyond_null"] == 1.0


def test_quantile_gap_runs_on_committed_scores(tmp_path):
    from quantile_gap import _split, quantile_gaps, render_figure
    import csv
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    afr, eng = _split(rows)
    assert len(afr) == 60 and len(eng) == 20
    data = quantile_gaps(afr, eng, n_boot=500, seed=0)
    # The gap is ~0 at the low quantiles (easy African names are fine) but is
    # clearly positive and significant by the median and above.
    q10 = next(r for r in data if r["quantile"] == 0.10)
    q90 = next(r for r in data if r["quantile"] == 0.90)
    assert q10["gap_lo"] <= 0.0                 # low end not distinguishable
    assert q90["gap"] > q10["gap"]              # widens through the distribution
    assert q90["gap_lo"] > 0.0                  # upper end significant
    assert render_figure(data, tmp_path / "q.png").exists()


def test_roc_origin_runs_on_committed_scores(tmp_path):
    import csv
    from roc_origin import _split, analyse, render_figure
    from ttsbench.stats import english_vs_african
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    afr, eng = _split(rows)
    res = analyse(afr, eng)
    # AUC is the probability of superiority in classifier form: it must match the
    # value the significance pipeline reports, to the float.
    assert res["auc"] == pytest.approx(english_vs_african(rows)["prob_superiority"])
    assert res["auc"] == pytest.approx(0.9121, abs=1e-3)
    # A principled cutoff near the taxonomy's assumed 0.15, with no English false
    # positives on this clean-baseline run.
    assert 0.0 < res["youden"]["threshold"] <= 0.2
    assert res["youden"]["fpr"] == 0.0
    assert render_figure(res, tmp_path / "roc.png").exists()


def test_ecdf_ks_runs_on_committed_scores(tmp_path):
    import csv
    from ecdf_ks import _split, render_figure
    from ttsbench.stats import ks_two_sample
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    afr, eng = _split(rows)
    ks = ks_two_sample(afr, eng)
    # A different test from Mann-Whitney, same verdict: the distributions differ.
    assert ks["D"] > 0.5 and ks["p"] < 1e-6
    assert 0.0 < ks["location"] < 0.3        # they split near CER 0.1
    assert render_figure(afr, eng, ks, tmp_path / "ecdf.png").exists()


def test_metric_robustness_runs_on_committed_scores():
    import csv
    from metric_robustness import build
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = build(rows)
    assert res["n"] == 80
    # The gap replicates under an unrelated string metric: still large and
    # significant under Jaro-Winkler, and the two metrics rank names together.
    assert res["jw"]["effect"] == "large"
    assert res["jw"]["p"] < 1e-6
    assert res["jw"]["cliffs_delta"] > 0.7
    assert res["spearman_rho"] > 0.8


def test_precision_analysis_runs_on_committed_scores(tmp_path):
    from precision_analysis import load, precision_curve, render_figure
    rows = load(Path("outputs"))
    assert len(rows) == 80
    curve = precision_curve(rows, ns=[5, 20], iters=40, n_boot=200, seed=0)
    # Every point is a valid half-width of a Cliff's-delta CI (0..1 scale).
    assert all(0.0 <= r["half_width"] <= 1.0 for r in curve)
    assert render_figure(curve, out_path=tmp_path / "p.png").exists()


def test_language_homogeneity_on_committed_scores():
    import csv
    from language_homogeneity import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["kruskal"]["k"] == 3
    # The three African languages are statistically indistinguishable (pooling is
    # justified) and every pairwise effect is negligible.
    assert res["kruskal"]["p"] > 0.05
    assert all(r["effect"] == "negligible" for r in res["pairwise"])


def test_context_effect_on_committed_gtts_runs():
    import csv
    from context_effect import analyse
    if not (ROOT / "outputs_gtts_carrier" / "scores.csv").exists():
        pytest.skip("committed carrier run not present")
    iso = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    car = list(csv.DictReader(open("outputs_gtts_carrier/scores.csv",
                                    encoding="utf-8")))
    res = analyse(iso, car)
    assert res["n_african"] == 60 and res["n_english"] == 20
    # A carrier sentence helps: the gap shrinks and the paired reduction is
    # significant...
    assert res["gap_car"] < res["gap_iso"]
    assert res["wilcoxon_p"] < 0.05
    # ...but it does not close the gap: a large residual remains, CI above zero.
    assert res["residual_gap_ci"]["lo"] > 0.1
    # And the mitigation is partial — a good share of names are unchanged.
    assert res["unchanged"] > 0


def test_error_concentration_on_committed_scores():
    import csv
    from error_concentration import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n"] == 80 and res["n_african"] == 60
    # The error is concentrated (high Gini) and borne overwhelmingly by African
    # names: they are 75% of the benchmark but carry nearly all the error.
    assert res["gini"] > 0.5
    assert res["african_pop_frac"] == pytest.approx(0.75)
    assert res["african_share"] > 0.95
    assert res["english_share"] < 0.05


def test_rank_concordance_on_committed_engine_runs():
    import rank_concordance as rc
    for d in rc.DEFAULT_RUNS.values():
        if not (ROOT / d / "scores.csv").exists():
            pytest.skip(f"committed run {d} not present")
    runs = {e: rc.load_run(ROOT / d) for e, d in rc.DEFAULT_RUNS.items()}
    res = rc.analyse(runs, n_perm=1000, seed=0)
    assert res["overall"]["k"] == 3 and res["overall"]["n"] == 80
    assert res["n_african"] == 60
    # Honest nuance: name-level agreement across the three engines is only
    # moderate (not strong), so W sits well below 1 on both rankings.
    assert 0.2 < res["overall"]["W"] < 0.6
    assert res["african"]["W"] < res["overall"]["W"]      # even lower within-group
    assert "moderate" in rc.render_markdown(res)


def test_replication_holdout_on_committed_ext_run():
    import csv
    from replication_holdout import analyse
    if not (ROOT / "outputs_ext_gtts" / "scores.csv").exists():
        pytest.skip("committed extended run not present")
    original = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    extended = list(csv.DictReader(open("outputs_ext_gtts/scores.csv",
                                         encoding="utf-8")))
    res = analyse(original, extended, n_boot=500, seed=0)
    assert res["n_heldout"] == 40                 # 10 English + 30 African, fresh
    h, o = res["heldout"], res["original"]
    # The effect replicates out-of-sample: large, significant, same direction.
    assert h["african_n"] == 30 and h["english_n"] == 10
    assert h["effect"] == "large" and h["p"] < 1e-3
    assert h["cliffs_delta"] > 0.7
    # Held-out point estimate sits inside the original's bootstrap CI (overlap).
    assert o["cliffs_delta_ci"]["lo"] <= h["cliffs_delta"] <= o["cliffs_delta_ci"]["hi"]


def test_hodges_lehmann_on_committed_scores():
    import csv
    from hodges_lehmann import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows, n_boot=500, seed=0)
    assert res["hl_ci"]["n_pairs"] == 60 * 20
    # The rank-test shift estimate agrees with the documented gap and its
    # distribution-free interval stays above zero...
    assert res["hl"] == pytest.approx(0.333, abs=0.01)
    assert res["hl_ci"]["lo"] > 0
    # ...and it sits at or below the skew-inflated mean gap.
    assert res["hl"] <= res["mean_gap"] + 1e-9


def test_tail_severity_on_committed_scores():
    import csv
    from tail_severity import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows, n_boot=500, seed=0)
    worst10 = next(t for t in res["tail"] if t["worst_pct"] == 10)
    # The worst 10% of African names average a CER above 1.0 (names replaced by
    # longer English phrases), dwarfing the English tail.
    assert worst10["african"] > 1.0
    assert worst10["english"] < 0.2
    assert res["headline_gap_ci"]["lo"] > 0.5      # tail gap clearly positive


def test_phonetic_robustness_on_committed_scores():
    import csv
    from phonetic_robustness import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["english"]["n"] == 20 and res["african"]["n"] == 60
    # A phonetic gap survives even the lenient English-oriented Soundex code...
    assert res["english"]["phon_rate"]["p"] > 0.85
    assert res["african"]["phon_rate"]["p"] < res["english"]["phon_rate"]["p"]
    assert res["phon_gap_ci"]["lo"] > 0
    # ...yet the African phonetic rate is well above its exact-recovery rate
    # (many failures keep the consonant skeleton).
    assert res["african"]["phon_rate"]["p"] > res["african"]["exact_rate"]


def test_measurement_reliability_on_committed_engine_runs():
    import hardest_names as hn
    from measurement_reliability import analyse
    for d in hn.DEFAULT_RUNS.values():
        if not (ROOT / d / "scores.csv").exists():
            pytest.skip(f"committed run {d} not present")
    runs = {e: hn.load_run(ROOT / d) for e, d in hn.DEFAULT_RUNS.items()}
    res = analyse(runs)
    assert res["n_all"] == 80 and res["n_african"] == 60
    ov = res["overall"]
    # Raw CER is engine-relative, not an absolute scale: both ICCs ~ 0 because the
    # between-engine mean square dwarfs the between-name one (saturation).
    assert ov["icc_a1"] < 0.2 and ov["icc_c1"] < 0.2
    assert ov["msc"] > ov["msr"]
    # Consistency is never below absolute agreement (it ignores the level offset).
    assert ov["icc_c1"] >= ov["icc_a1"] - 1e-9


def test_standardized_effect_on_committed_scores():
    import csv
    from standardized_effect import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    g = res["g_ci"]
    assert res["n_african"] == 60 and res["n_english"] == 20
    # Hedges' g is very large and its CI stays well above zero, agreeing with delta.
    assert g["g"] > 0.8 and g["lo"] > 0
    assert res["cliffs_delta"] > 0.7
    # The near-constant English arm: its SD is far below the African SD.
    assert res["sd_english"] < res["sd_african"] / 5


def test_fairness_metrics_on_committed_scores():
    import csv
    from fairness_metrics import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    di = res["di"]
    assert res["e_n"] == 20 and res["a_n"] == 60
    # English recovers everything; African far less -> flagrant adverse impact.
    assert di["r_ref"] == pytest.approx(1.0)
    assert di["di"] < 0.8 and di["adverse_impact"]
    assert di["hi"] < 0.8                           # whole CI below four-fifths
    assert res["spd"]["diff"] < -0.5 and res["spd"]["hi"] < 0


def test_gap_decomposition_on_committed_scores():
    import csv
    from gap_decomposition import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["worse"]["n"] == 60 and res["better"]["n"] == 20
    # English essentially never fails; nearly all the gap is the fail channel.
    assert res["better"]["p"] < 0.05
    assert res["shares"]["fail_channel"] > 0.9
    # Both margins engaged: African fails often and those failures are severe.
    assert res["worse"]["p"] > 0.5 and res["worse"]["c_fail"] > 0.3
    # The channels reconstruct the gap.
    assert res["residual"] == pytest.approx(0.0, abs=1e-9)


def test_stochastic_dominance_on_committed_scores():
    import csv
    from stochastic_dominance import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    d = res["dominance"]
    assert res["n_african"] == 60 and res["n_english"] == 20
    # African CER first-order stochastically dominates English: no crossing, and a
    # large sup CDF gap.
    assert d["dominates"] and d["max_violation"] <= 1e-9
    assert d["sup_gap"] > 0.7


def test_predictive_range_on_committed_scores():
    import csv
    from predictive_range import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    e, a = res["english"], res["african"]
    assert e["n"] == 20 and a["n"] == 60
    # The next unseen English name is near-perfect; the African predictive range is
    # enormous (a prediction interval, not a confidence interval).
    assert e["upper90"]["exact"] and a["upper90"]["exact"]
    assert e["upper90"]["bound"] < 0.15
    assert a["upper90"]["bound"] > 0.6
    assert a["upper95"]["bound"] > a["upper90"]["bound"] - 1e-9


def test_multiplicity_on_committed_engine_runs():
    import hardest_names as hn
    from multiplicity import analyse
    for d in hn.DEFAULT_RUNS.values():
        if not (ROOT / d / "scores.csv").exists():
            pytest.skip(f"committed run {d} not present")
    runs = {e: hn.load_run(ROOT / d) for e, d in hn.DEFAULT_RUNS.items()}
    res = analyse(runs)
    assert res["m"] == 9                           # 3 engines x 3 languages
    gtts = [t for t in res["tests"] if t["engine"] == "gtts"]
    # Every gTTS language contrast survives the whole-family FDR correction.
    assert len(gtts) == 3 and all(t["survives"] for t in gtts)
    assert all(t["q"] < 0.001 for t in gtts)
    # q-values are never below the raw p-values (a correction only inflates them).
    assert all(t["q"] >= t["p"] - 1e-12 for t in res["tests"])


def test_origin_variance_on_committed_scores():
    import csv
    from origin_variance import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    es = res["effect"]
    assert es["k"] == 4 and es["n"] == 80       # english + 3 African languages
    # Origin explains a large share of the rank-variance, and the omnibus test is
    # highly significant.
    assert es["p"] < 1e-4
    assert es["epsilon_sq"] > 0.26 and res["label"] == "large"
    assert 0.0 <= es["eta_sq"] <= 1.0


def test_dispersion_on_committed_scores():
    import csv
    from dispersion import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows, n_perm=2000)
    t = res["test"]
    assert res["n_african"] == 60 and res["n_english"] == 20
    # The African arm is far more spread out than the near-constant English arm,
    # and the difference in spread is significant.
    assert t["sd_a"] > t["sd_b"] and t["sd_ratio"] > 5.0
    assert t["p"] < 0.01


def test_ecdf_band_on_committed_scores():
    import csv
    from ecdf_band import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    sep = res["separation"]
    assert res["english_band"]["n"] == 20 and res["african_band"]["n"] == 60
    # Even with the conservative small-n English band, the two 95% DKW bands
    # separate: the sup CDF gap exceeds the summed band half-widths.
    assert sep["sup_gap"] > 0.7
    assert sep["separated"] and sep["margin"] > 0


def test_information_gain_on_committed_scores():
    import csv
    from error_taxonomy import load_lexicon
    from information_gain import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    lex = load_lexicon("data/common_english_words.txt")
    res = analyse(rows, lex)
    info = res["info"]
    # Origin carries real information about the outcome (positive MI), but far from
    # all of it (it is one factor among several) -> a mid-range Theil's U.
    assert info["mi"] > 0.1
    assert 0.0 < info["theil_u_col_given_row"] < 1.0
    # MI can never exceed the outcome entropy.
    assert info["mi"] <= info["h_col"] + 1e-12
    # Every English name is recovered; African names spread across the failure modes.
    assert res["breakdown"]["english"].get("recovered") == 20


def test_recovery_agreement_on_committed_engine_runs():
    import hardest_names as hn
    from recovery_agreement import analyse
    for d in hn.DEFAULT_RUNS.values():
        if not (ROOT / d / "scores.csv").exists():
            pytest.skip(f"committed run {d} not present")
    runs = {e: hn.load_run(ROOT / d) for e, d in hn.DEFAULT_RUNS.items()}
    res = analyse(runs)
    assert res["all"]["k"] == 3 and res["n_all"] == 80
    # Engines agree on the recovery label no better than chance (engine-relative
    # labels), corroborating the near-zero ICC by a categorical route.
    assert abs(res["all"]["kappa"]) < 0.2
    # Recovery base rates differ sharply across engines (gtts recovers far more).
    assert res["recovery_rates"]["gtts"] > res["recovery_rates"]["mms"]


def test_wasserstein_gap_on_committed_scores():
    import csv
    from wasserstein_gap import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows, n_perm=2000)
    emd = res["emd"]
    assert res["n_african"] == 60 and res["n_english"] == 20
    # gTTS dominates cleanly, so the earth-mover distance equals the mean gap to
    # the digit and there is no cancelled (crossing) mass.
    assert emd["w1"] == pytest.approx(emd["signed"], abs=1e-9)
    assert emd["excess"] == pytest.approx(0.0, abs=1e-9)
    assert emd["w1"] > 0.3
    assert res["perm"]["p"] < 0.01


def test_noise_floor_on_committed_scores():
    import csv
    from noise_floor import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    f = res["floor"]
    assert res["n_african"] == 60 and res["n_english"] == 20
    # The African mean sits many floor-SDs above the near-zero English floor, and
    # most African names score worse than the worst English name.
    assert f["snr"] > 10.0
    assert f["dprime"] > 0.8
    assert f["frac_above_max"] > 0.7


def test_spec_curve_on_committed_engine_runs():
    import csv
    import hardest_names as hn
    from spec_curve import analyse
    runs = {}
    for e, d in hn.DEFAULT_RUNS.items():
        p = ROOT / d / "scores.csv"
        if p.exists():
            runs[e] = list(csv.DictReader(open(p, encoding="utf-8")))
    if len(runs) < 3:
        pytest.skip("need the three committed engine runs")
    res = analyse(runs, n_perm=500)
    s = res["summary"]
    assert s["n"] == 96
    # Almost every specification is adverse, and every Cliff's δ is non-negative.
    assert s["n_adverse"] >= 94 and s["all_delta_nonneg"]
    assert 0.0 < s["delta_median"] < 1.0
    # The whole multiverse rejects the no-gap null.
    assert res["joint"]["p"] < 0.05


def test_bland_altman_on_committed_scores():
    from bland_altman import analyse, load
    rows = load(ROOT / "outputs", ROOT / "data" / "names.csv")
    res = analyse(rows)
    assert res["n"] == 80 and res["n_english"] == 20 and res["n_african"] == 60
    o = res["overall"]
    # CER reads larger than JW distance (positive bias), the limits of agreement are
    # wide, and the disagreement is strongly proportional (grows with magnitude).
    assert o["bias"] > 0.1
    assert o["loa_upper"] - o["loa_lower"] > 0.5
    assert o["prop_bias_r"] > 0.8
    # Agreement is tight on English (both metrics near zero), loose on African.
    assert res["african"]["bias"] > res["english"]["bias"]


def test_partial_association_on_committed_scores():
    from partial_association import analyse, load
    rows = load(ROOT / "outputs", ROOT / "data" / "names.csv")
    res = analyse(rows, n_perm=2000)
    assert res["n"] == 80
    # Origin tracks CER strongly, and adjusting for length AND markers together
    # barely changes it, because neither confound tracks CER.
    assert res["zero_order"] > 0.5
    assert abs(res["partial_both"] - res["zero_order"]) < 0.05
    assert abs(res["rho_len_cer"]) < 0.3 and abs(res["rho_markers_cer"]) < 0.3
    assert res["p_both"] < 0.01


def test_bayesian_recovery_on_committed_scores():
    import csv
    from bayesian_recovery import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows, n_draws=20000)
    p = res["post"]
    assert res["rec_english"] == 20 and res["n_english"] == 20
    assert res["rec_african"] == 17 and res["n_african"] == 60
    # Posterior gap wholly positive; African recovers far less often; ratio well
    # below the four-fifths mark.
    assert p["gap_lo"] > 0.3 and p["gap_hi"] < 1.0
    assert p["prob_worse_lower"] > 0.99
    assert p["ratio_hi"] < 0.8


def test_overlap_on_committed_scores():
    import csv
    from overlap import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # The two CER distributions share little mass, and most African names sit above
    # the median English name.
    assert res["ovl"] < 0.35
    assert res["ovl_min"] <= res["ovl"] <= res["ovl_max"]
    assert res["u3"] > 0.75


def test_fisher_recovery_on_committed_scores():
    import csv
    from fisher_recovery import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["n_english"] == 20
    assert res["rec_african"] == 17 and res["n_african"] == 60
    # Zero English-failure cell; exact test extreme; corrected OR large and finite.
    assert res["zero_cell"] is True
    assert res["p_two_sided"] < 1e-6
    assert res["odds_ratio"] > 20 and res["or_lo"] > 1


def test_quadratic_edf_on_committed_scores():
    import csv
    from quadratic_edf import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows, n_perm=2000)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # Both whole-curve statistics are large and far beyond label-shuffling.
    assert res["cvm"]["stat"] > 2.0 and res["cvm"]["p"] < 0.01
    assert res["ad"]["stat"] > 10.0 and res["ad"]["p"] < 0.01


def test_tolerance_interval_on_committed_scores():
    import csv
    from tolerance_interval import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # English 90% content is not certifiable distribution-free at n=20; African is,
    # and its ceiling sits far above the English normal-model one.
    assert res["english"]["nonparametric"][0.90]["certifiable"] is False
    afr90 = res["african"]["nonparametric"][0.90]
    assert afr90["certifiable"] is True and afr90["bound"] > 0.9
    assert res["african"]["normal_90"]["bound"] > 5 * res["english"]["normal_90"]["bound"]


def test_brunner_munzel_on_committed_scores():
    import csv
    from brunner_munzel import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # Same ~0.91 relative effect as the probability of superiority, now with a
    # heteroscedasticity-robust CI clear of 0.5, and overwhelming significance.
    assert 0.88 < res["relative_effect"] < 0.94
    assert res["ci_lo"] > 0.8
    assert res["p_two_sided"] < 1e-6


def test_e_value_on_committed_scores():
    import csv
    from e_value import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # A large standardized effect gives a sizeable E-value even at the CI bound.
    assert res["e_point"] > 4.0
    assert res["e_bound"] > 2.0
    assert "e_recovery" in res and res["e_recovery"] > 4.0


def test_fragility_on_committed_scores():
    import csv
    from fragility import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["rec_african"] == 17
    # Nine outcome flips (the cheaper, English-arm path) are needed to lose
    # significance; the result is not on a knife's edge.
    assert res["index"] == 9
    assert res["end_p"] >= 0.05 and res["start_p"] < 1e-6


def test_energy_distance_on_committed_scores():
    import csv
    from energy_distance import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # A sizeable whole-distribution distance, significant at the permutation floor.
    assert res["statistic"] > 0.4
    assert res["p"] < 1e-3


def test_moods_median_on_committed_scores():
    import csv
    from moods_median import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # No English name sits above the grand median; most African names do.
    assert res["b_above"] == 0
    assert res["a_above"] >= 30
    assert res["p"] < 1e-4


def test_fligner_scale_on_committed_scores():
    import csv
    from fligner_scale import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # Same unequal-spread verdict as Brown-Forsythe: African SD many times English SD.
    assert res["sd_ratio"] > 8.0
    assert res["p"] < 1e-4


def test_point_biserial_on_committed_scores():
    import csv
    from point_biserial import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # A large positive correlation; origin explains ~a quarter of the raw variance.
    assert 0.4 < res["r"] < 0.6
    assert 0.18 < res["r_squared"] < 0.30
    assert res["p"] < 1e-4


def test_absolute_risk_on_committed_scores():
    import csv
    from absolute_risk import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["rec_african"] == 17
    # Zero English failures -> PAF = 1.0 exactly; a large risk difference, small NNE.
    assert res["ref_failures_zero"] is True
    assert res["paf"] == 1.0
    assert res["risk_difference"] > 0.6
    assert 1.0 < res["nne"] < 2.0


def test_kuiper_on_committed_scores():
    import csv
    from kuiper import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # Purely one-directional separation: D+ = 0, so V collapses to the KS D (~0.82).
    assert res["d_plus"] == 0.0
    assert 0.80 < res["statistic"] < 0.83
    assert res["p"] < 1e-6


def test_normality_on_committed_scores():
    import csv
    from normality import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["english"]["n"] == 20 and res["african"]["n"] == 60
    # Both groups reject normality; English is the more extreme spike.
    assert res["english"]["shapiro_p"] < 1e-3
    assert res["african"]["shapiro_p"] < 1e-3
    assert res["english"]["skew"] > res["african"]["skew"]


def test_minimum_effect_on_committed_scores():
    import csv
    from minimum_effect import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_english"] == 20 and res["n_african"] == 60
    # The gap clears every trivial threshold; the 95% lower bound is well above 0.2.
    assert res["observed_gap"] > 0.3
    assert res["p_by_delta"][0.20] < 0.05
    assert res["threshold_95"] > 0.25


def test_hoover_index_on_committed_scores():
    import csv
    from hoover_index import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n"] == 80 and res["n_african"] == 60
    # ~45% of error would need redistributing; African names carry ~99% of it.
    assert 0.40 < res["hoover"] < 0.50
    assert res["african_error_share"] > 0.98


def test_avg_precision_on_committed_scores():
    import csv
    from avg_precision import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["n_african"] == 60 and res["n_english"] == 20
    # Minority English detection from low CER has a large lift over the 0.25 baseline.
    assert res["english"]["average_precision"] > 0.9
    assert res["english"]["baseline"] == pytest.approx(0.25)
    assert res["english"]["lift"] > 3.0
    assert res["african"]["average_precision"] > res["african"]["baseline"]


def test_matthews_corr_on_committed_scores():
    import csv
    from matthews_corr import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["rec_african"] == 17
    # Strong positive association, finite despite the empty English-failure cell.
    assert 0.55 < res["phi"] < 0.70
    assert res["cramers_v"] == abs(res["phi"])


def test_cohens_h_on_committed_scores():
    import csv
    from cohens_h import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["rec_african"] == 17
    # An enormous arcsine effect between a 100% and a ~28% recovery rate.
    assert 1.9 < res["h"] < 2.1
    assert res["magnitude"] > 0.8


def test_bayes_factor_on_committed_scores():
    import csv
    from bayes_factor import analyse
    rows = list(csv.DictReader(open("outputs/scores.csv", encoding="utf-8")))
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["rec_african"] == 17
    # Decisive evidence for different recovery rates.
    assert res["log10_bf10"] > 5
    assert res["interpretation"] == "decisive"


def test_hardest_names_runs_on_committed_engine_runs():
    import hardest_names as hn
    for d in hn.DEFAULT_RUNS.values():
        if not (ROOT / d / "scores.csv").exists():
            pytest.skip(f"committed run {d} not present")
    runs = {e: hn.load_run(ROOT / d) for e, d in hn.DEFAULT_RUNS.items()}
    s = hn.summarise(runs)
    assert s["n_african"] == 60
    # African names rank harder across the three independent engines than English.
    assert s["african_mean"] > s["english_mean"]
    # Partly-intrinsic: some broadly hard, but not a universal set.
    assert 0 <= s["hard_in_all"] < s["hard_in_two_plus"] <= 60
    assert "cross-engine consensus" in hn.report(runs)


def test_meta_analysis_pools_committed_engine_runs():
    import meta_analysis as ma
    for d in ma.DEFAULT_RUNS.values():
        if not (ROOT / d / "scores.csv").exists():
            pytest.skip(f"committed run {d} not present")
    runs = {label: ma.load_run(ROOT / d) for label, d in ma.DEFAULT_RUNS.items()}
    res = ma.meta_analyze(runs, n_boot=400, seed=0)
    assert len(res["studies"]) == 3
    # Every engine points the same direction (positive gap).
    assert all(s["delta"] > 0 for s in res["studies"])
    pooled = res["pooled"]
    assert pooled["k"] == 3
    assert pooled["pooled_delta"] > 0
    # Baseline saturation makes the engines genuinely heterogeneous — the pool
    # must surface that rather than claim one universal effect.
    assert pooled["I2"] > 50
    assert "random-effects" in ma.report(runs, n_boot=400)

    # Leave-one-engine-out: the pool leans on the clean-baseline engine (gTTS).
    # Dropping it should leave the lowest remaining pooled estimate, below the
    # full-pool value — the honest "read alongside the clean baseline" caveat.
    loo = {r["dropped"]: r["pooled"] for r in ma.leave_one_out(res["studies"])
           if r["pooled"]}
    lowest = min(loo, key=lambda k: loo[k]["pooled_delta"])
    assert lowest == "gTTS"
    assert loo["gTTS"]["pooled_delta"] < pooled["pooled_delta"]


def test_per_run_cer_chart_renders(tmp_path):
    from ttsbench.analyze import load_scores, plot_cer_by_language, summarize
    summary = summarize(load_scores("outputs/scores.csv"))
    out = plot_cer_by_language(summary, tmp_path / "cer.png", title="gtts")
    assert Path(out).exists()
