"""Statistical tests for the per-language CER differences.

Why these choices:
  - CER is bounded [0, ~2] and highly skewed (English names are almost all 0),
    so the normality assumption of a t-test does not hold. We use the
    non-parametric **Mann-Whitney U** test (ranks, not means).
  - We report **Cliff's delta** as a distribution-free effect size: statistical
    significance says "there is a difference"; effect size says "how big".
  - For the three per-language comparisons we apply a **Holm-Bonferroni**
    correction, because running multiple tests inflates the false-positive rate.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import NormalDist, mean, median, stdev

from scipy.stats import kruskal, ks_2samp, mannwhitneyu, rankdata

_NORMAL = NormalDist()


def cers_by_language(rows: list[dict]) -> dict[str, list[float]]:
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by[r["language"]].append(float(r["cer"]))
    return by


def cliffs_delta(a: list[float], b: list[float]) -> float:
    """Cliff's delta = P(x>y) - P(x<y) for x in a, y in b, range [-1, 1]."""
    gt = lt = 0
    for x in a:
        for y in b:
            if x > y:
                gt += 1
            elif x < y:
                lt += 1
    n = len(a) * len(b)
    return (gt - lt) / n if n else 0.0


def effect_label(delta: float) -> str:
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def hedges_g(a: list[float], b: list[float]) -> float:
    """Hedges' g — the small-sample-corrected standardized mean difference.

    The study's primary effect sizes are deliberately *non-parametric* (Cliff's δ,
    probability of superiority) because CER is skewed and the English arm is nearly
    constant at 0. Hedges' g is provided only as a **cross-walk to the wider bias
    literature**, which routinely reports a standardized mean difference (Cohen's d /
    Hedges' g): ``d = (mean_a − mean_b) / s_pooled`` with the pooled SD, times the
    bias correction ``J = 1 − 3/(4(n_a+n_b)−9)`` that removes d's small-sample
    inflation. Returns 0.0 when the pooled SD is 0 or a group has < 2 values.

    Read it with the caveat the caller should state: when one group is near-constant
    (English SD ≈ 0 here) the pooled SD is dominated by the other arm and the equal-
    variance assumption behind d does not hold, so g is interpreted loosely — the
    rank-based estimates remain primary.
    """
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    sa, sb = stdev(a), stdev(b)
    pooled = math.sqrt(((na - 1) * sa ** 2 + (nb - 1) * sb ** 2) / (na + nb - 2))
    if pooled <= 0:
        return 0.0
    d = (mean(a) - mean(b)) / pooled
    j = 1 - 3 / (4 * (na + nb) - 9)
    return d * j


def hedges_g_ci(a: list[float], b: list[float], *, confidence: float = 0.95) -> dict:
    """Hedges' g with a large-sample confidence interval.

    The interval uses the standard approximate variance of Cohen's d,
    ``SE(d) = sqrt((n_a+n_b)/(n_a·n_b) + d²/(2(n_a+n_b)))``, scaled by the same bias
    correction ``J`` as :func:`hedges_g`. Returns ``{g, d, pooled_sd, lo, hi,
    confidence, n_a, n_b}``; a degenerate input (``g`` = 0) yields a zero-width
    interval.
    """
    na, nb = len(a), len(b)
    g = hedges_g(a, b)
    if g == 0.0 or na < 2 or nb < 2:
        return {"g": g, "d": 0.0, "pooled_sd": 0.0, "lo": g, "hi": g,
                "confidence": confidence, "n_a": na, "n_b": nb}
    sa, sb = stdev(a), stdev(b)
    pooled = math.sqrt(((na - 1) * sa ** 2 + (nb - 1) * sb ** 2) / (na + nb - 2))
    d = (mean(a) - mean(b)) / pooled
    j = 1 - 3 / (4 * (na + nb) - 9)
    se_d = math.sqrt((na + nb) / (na * nb) + d ** 2 / (2 * (na + nb)))
    z = _NORMAL.inv_cdf(1 - (1 - confidence) / 2)
    return {"g": g, "d": d, "pooled_sd": pooled,
            "lo": j * (d - z * se_d), "hi": j * (d + z * se_d),
            "confidence": confidence, "n_a": na, "n_b": nb}


def wilson_ci(successes: int, n: int, *, z: float = 1.96) -> dict:
    """Wilson score confidence interval for a binomial proportion.

    The recovery/exact-match rates are proportions, and the usual normal
    approximation (p ± z·sqrt(p(1-p)/n)) behaves badly exactly where our data
    sit — near 0 and 1 (e.g. English recovered 100%) and at small n. The Wilson
    score interval stays inside [0, 1] and is reliable in those corners, so it is
    the right CI for "X% of names were recovered". Returns ``{p, lo, hi, n}``.
    """
    if n <= 0:
        return {"p": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return {"p": p, "lo": max(0.0, centre - half),
            "hi": min(1.0, centre + half), "n": n}


def proportion_diff_ci(s1: int, n1: int, s2: int, n2: int, *,
                       z: float = 1.96) -> dict:
    """Newcombe's confidence interval for the difference of two proportions.

    For the recovery-rate gap we want a CI on ``p1 - p2`` (English recovered
    minus African recovered), not two separate intervals. The common shortcut —
    "the two Wilson intervals do not overlap" — is a *conservative* and informal
    substitute: non-overlap implies the difference is significant, but overlap
    does not imply it is not, so it can only ever understate the evidence.

    Newcombe's (1998) MOVER method combines the two individual Wilson intervals
    (see :func:`wilson_ci`) into a proper interval for the difference that, like
    Wilson, behaves well near 0/1 and at small n. Writing ``(l_i, u_i)`` for each
    Wilson interval and ``d = p1 - p2``::

        lo = d - sqrt((p1 - l1)^2 + (u2 - p2)^2)
        hi = d + sqrt((u1 - p1)^2 + (p2 - l2)^2)

    A difference CI whose lower bound stays above 0 is the rigorous form of
    "English names are recovered more often." Returns ``{diff, lo, hi, n1, n2}``.
    """
    if n1 <= 0 or n2 <= 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "n1": n1, "n2": n2}
    w1 = wilson_ci(s1, n1, z=z)
    w2 = wilson_ci(s2, n2, z=z)
    p1, p2 = w1["p"], w2["p"]
    diff = p1 - p2
    lo = diff - math.sqrt((p1 - w1["lo"]) ** 2 + (w2["hi"] - p2) ** 2)
    hi = diff + math.sqrt((w1["hi"] - p1) ** 2 + (p2 - w2["lo"]) ** 2)
    return {"diff": diff, "lo": max(-1.0, lo), "hi": min(1.0, hi),
            "n1": n1, "n2": n2}


def disparate_impact(s_prot: int, n_prot: int, s_ref: int, n_ref: int, *,
                     z: float = 1.96, four_fifths: float = 0.8) -> dict:
    """Disparate-impact ratio of a favourable-outcome rate, with the four-fifths rule.

    The recovery gap can be read through the standard algorithmic-fairness / US-EEOC
    lens. With "recovered" as the favourable outcome, the **disparate-impact ratio**
    is the protected group's recovery rate divided by the reference group's,
    ``R_prot / R_ref`` — the *ratio* of selection rates, a different object from the
    absolute difference that :func:`proportion_diff_ci` already reports. The
    **four-fifths rule** flags adverse impact when that ratio falls below 0.8.

    A confidence interval comes from the Katz log method: ``SE(log DI) =
    sqrt((1−R_prot)/(R_prot·n_prot) + (1−R_ref)/(R_ref·n_ref))`` and
    ``exp(log DI ± z·SE)``. When the reference rate is 1.0 (the reference group is
    never failed, as English is here) its variance term is zero and the interval is
    driven by the protected group's uncertainty alone — honest, but the caller should
    note the reference sits at the 100% ceiling.

    Returns ``{di, adverse_impact, four_fifths, r_prot, r_ref, lo, hi, n_prot,
    n_ref}``; degenerate rates (protected rate 0, or reference rate 0) yield a
    ``di`` of 0.0 or ``inf`` with a ``None`` interval.
    """
    if n_prot <= 0 or n_ref <= 0:
        return {"di": 0.0, "adverse_impact": False, "four_fifths": four_fifths,
                "r_prot": 0.0, "r_ref": 0.0, "lo": None, "hi": None,
                "n_prot": n_prot, "n_ref": n_ref}
    r_prot, r_ref = s_prot / n_prot, s_ref / n_ref
    if r_ref <= 0:
        di = math.inf
    elif r_prot <= 0:
        di = 0.0
    else:
        di = r_prot / r_ref
    lo = hi = None
    if 0 < r_prot < 1 or (r_prot == 1):          # protected term estimable
        if r_ref > 0 and math.isfinite(di) and di > 0:
            var_prot = (1 - r_prot) / (r_prot * n_prot) if r_prot > 0 else math.inf
            var_ref = (1 - r_ref) / (r_ref * n_ref) if r_ref > 0 else math.inf
            if math.isfinite(var_prot) and math.isfinite(var_ref):
                se = math.sqrt(var_prot + var_ref)
                lo = di * math.exp(-z * se)
                hi = di * math.exp(z * se)
    return {"di": di, "adverse_impact": math.isfinite(di) and di < four_fifths,
            "four_fifths": four_fifths, "r_prot": r_prot, "r_ref": r_ref,
            "lo": lo, "hi": hi, "n_prot": n_prot, "n_ref": n_ref}


def probability_of_superiority(a: list[float], b: list[float]) -> float:
    """P(a randomly drawn value from ``a`` exceeds one from ``b``), ties at 0.5.

    The "common-language effect size" (McGraw & Wong, 1992): a single, plainly
    interpretable number in [0, 1] — here, the probability that a random African
    name's CER is worse than a random English name's. It is a monotone transform
    of Cliff's delta (PS = (delta + 1) / 2 when there are no ties) but far easier
    to communicate: 0.5 is no difference, 1.0 means every African name scores
    worse than every English one. Ties count as half, so it is exact even with the
    many zero-CER English names.
    """
    gt = eq = 0
    for x in a:
        for y in b:
            if x > y:
                gt += 1
            elif x == y:
                eq += 1
    n = len(a) * len(b)
    return (gt + 0.5 * eq) / n if n else 0.5


def _kendalls_w_from_ranks(rank_vectors: list[list[float]]) -> float:
    """Kendall's W from already-computed rank vectors (one per rater)."""
    k = len(rank_vectors)
    if k < 2:
        return 0.0
    n = len(rank_vectors[0])
    if n < 2:
        return 0.0
    r_sum = [sum(rv[i] for rv in rank_vectors) for i in range(n)]
    r_bar = sum(r_sum) / n
    s = sum((r - r_bar) ** 2 for r in r_sum)
    # Tie correction: sum of (t^3 - t) over tie groups, over all raters.
    tie = 0.0
    for rv in rank_vectors:
        counts: dict[float, int] = defaultdict(int)
        for r in rv:
            counts[r] += 1
        tie += sum(t ** 3 - t for t in counts.values())
    denom = k * k * (n ** 3 - n) - k * tie
    return (12.0 * s / denom) if denom > 0 else 0.0


def kendalls_w(score_vectors: list[list[float]]) -> float:
    """Kendall's coefficient of concordance W over ``k`` raters and ``n`` items.

    Each vector holds one rater's scores for the same ``n`` items (here: one
    engine's per-name CER). W is in [0, 1]: 0 is no agreement on the ranking, 1 is
    perfect agreement. It is the natural multi-rater generalisation of the pairwise
    Spearman correlations ``cross_engine.py`` already reports — a single number for
    "do all the engines rank the names the same way?". Ties use average ranks and
    the standard tie correction.
    """
    ranks = [list(rankdata(v)) for v in score_vectors]
    return _kendalls_w_from_ranks(ranks)


def kendalls_w_test(score_vectors: list[list[float]], *, n_perm: int = 2000,
                    seed: int = 0) -> dict:
    """Permutation test for Kendall's W (concordance beyond chance).

    The chi-square approximation ``k(n-1)W`` is unreliable at the sample sizes
    here, so the p-value is computed directly: each rater's ranks are shuffled
    independently ``n_perm`` times (the null of no concordance) and we count how
    often a reshuffled W is at least the observed one. One-sided — W is
    non-negative and larger means more agreement. Uses the ``(b+1)/(m+1)``
    correction, so p is never exactly zero. Seeded → reproducible.
    """
    ranks = [list(rankdata(v)) for v in score_vectors]
    w = _kendalls_w_from_ranks(ranks)
    k = len(ranks)
    n = len(ranks[0]) if ranks else 0
    if k < 2 or n < 2:
        return {"W": w, "p": 1.0, "k": k, "n": n, "n_perm": 0}
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_perm):
        shuffled = []
        for rv in ranks:
            perm = list(rv)
            rng.shuffle(perm)
            shuffled.append(perm)
        if _kendalls_w_from_ranks(shuffled) >= w:
            at_least += 1
    return {"W": w, "p": (at_least + 1) / (n_perm + 1), "k": k, "n": n,
            "n_perm": n_perm}


def intraclass_correlation(score_vectors: list[list[float]]) -> dict:
    """Two-way-random-effects ICC for ``k`` raters scoring the same ``n`` subjects.

    Where :func:`kendalls_w` asks whether the engines agree on the *ranking* of the
    names, this asks the stricter question of whether they agree on the actual CER
    *number* — absolute agreement on the magnitude, not just the order. The two can
    diverge sharply: if one engine saturates and scores every name high, it can rank
    the names identically (W ≈ 1) yet share almost no absolute agreement (ICC ≈ 0).

    Each vector holds one rater's scores for the same ``n`` subjects (one engine's
    per-name CER, aligned by name). A two-way ANOVA on the ``n × k`` table gives the
    between-subject (MSR), between-rater (MSC) and residual (MSE) mean squares, and
    from them two single-measure coefficients in (roughly) [0, 1]:

      - **ICC(A,1)** — absolute agreement:
        ``(MSR − MSE) / (MSR + (k−1)·MSE + (k/n)·(MSC − MSE))`` — penalises a
        systematic level difference between raters (an engine that scores high
        across the board);
      - **ICC(C,1)** — consistency:
        ``(MSR − MSE) / (MSR + (k−1)·MSE)`` — ignores a constant rater offset, so
        it is the higher of the two whenever the raters differ mainly in level.

    Returns ``{icc_a1, icc_c1, n, k, msr, msc, mse}``; a degenerate table (k < 2,
    n < 2, or no residual error) yields zeros.
    """
    k = len(score_vectors)
    if k < 2:
        return {"icc_a1": 0.0, "icc_c1": 0.0, "n": 0, "k": k,
                "msr": 0.0, "msc": 0.0, "mse": 0.0}
    n = len(score_vectors[0])
    if n < 2:
        return {"icc_a1": 0.0, "icc_c1": 0.0, "n": n, "k": k,
                "msr": 0.0, "msc": 0.0, "mse": 0.0}
    allv = [x for v in score_vectors for x in v]
    grand = mean(allv)
    row = [mean(score_vectors[j][i] for j in range(k)) for i in range(n)]  # per subject
    col = [mean(score_vectors[j][i] for i in range(n)) for j in range(k)]  # per rater
    ssr = k * sum((row[i] - grand) ** 2 for i in range(n))
    ssc = n * sum((col[j] - grand) ** 2 for j in range(k))
    sst = sum((x - grand) ** 2 for x in allv)
    sse = sst - ssr - ssc
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    if mse <= 0 and msr <= 0:
        return {"icc_a1": 0.0, "icc_c1": 0.0, "n": n, "k": k,
                "msr": msr, "msc": msc, "mse": mse}
    denom_a = msr + (k - 1) * mse + (k / n) * (msc - mse)
    denom_c = msr + (k - 1) * mse
    icc_a1 = (msr - mse) / denom_a if denom_a != 0 else 0.0
    icc_c1 = (msr - mse) / denom_c if denom_c != 0 else 0.0
    return {"icc_a1": icc_a1, "icc_c1": icc_c1, "n": n, "k": k,
            "msr": msr, "msc": msc, "mse": mse}


def gini(values: list[float]) -> float:
    """Gini coefficient of a list of non-negative values, range [0, 1].

    The standard inequality index: 0 means every value is identical, 1 means all
    the mass sits on a single observation. Applied to per-name CER it measures how
    *concentrated* the transcription error is — a fairness question distinct from
    the average gap. Computed from the sorted values via
    ``G = (2·Σ i·x_(i) − (n+1)·Σx) / (n·Σx)`` (i is 1-based), which equals the
    relative mean absolute difference. Returns 0 when the total is zero (no error
    at all) or n < 2.
    """
    xs = sorted(v for v in values)
    n = len(xs)
    total = sum(xs)
    if n < 2 or total <= 0:
        return 0.0
    weighted = sum((i + 1) * x for i, x in enumerate(xs))
    return (2 * weighted - (n + 1) * total) / (n * total)


def lorenz_curve(values: list[float]) -> list[tuple[float, float]]:
    """Lorenz-curve points ``(population_fraction, value_fraction)``.

    Values are sorted ascending and accumulated, so the curve runs from (0, 0) to
    (1, 1); the further it sags below the 45° line of equality, the more the error
    is concentrated on a few names (the gap between the two is twice the area that
    the Gini coefficient measures). Returns ``[(0, 0)]`` when the total is zero.
    """
    xs = sorted(v for v in values)
    total = sum(xs)
    pts = [(0.0, 0.0)]
    if total <= 0 or not xs:
        return pts
    n = len(xs)
    cum = 0.0
    for i, x in enumerate(xs):
        cum += x
        pts.append(((i + 1) / n, cum / total))
    return pts


def hodges_lehmann(a: list[float], b: list[float]) -> float:
    """Hodges-Lehmann estimate of the shift between two samples (median of all
    pairwise differences ``a_i − b_j``).

    This is the location estimator that *belongs to* the Mann-Whitney U test the
    study already reports: where the mean gap estimates the difference of means and
    is pulled by the skew, and the difference of medians ignores most of the data,
    the HL estimate is the median of every African-minus-English CER difference —
    robust, and the natural "typical gap between a random pair" to read alongside
    the rank test. Returns 0.0 if either sample is empty.
    """
    if not a or not b:
        return 0.0
    diffs = sorted(x - y for x in a for y in b)
    return median(diffs)


def hodges_lehmann_ci(a: list[float], b: list[float], *,
                      confidence: float = 0.95) -> dict:
    """Distribution-free CI for the Hodges-Lehmann shift (Moses interval).

    The interval is a pair of order statistics of the ``n·m`` pairwise differences,
    with the rank chosen from the Mann-Whitney null via its normal approximation::

        C = round( n·m/2 − z · sqrt( n·m·(n+m+1) / 12 ) )

    and the CI is the ``C``-th smallest and ``C``-th largest difference. Unlike the
    bootstrap intervals elsewhere it needs no resampling and no normality — it is
    the exact companion of the rank test. Returns ``{point, lo, hi, confidence,
    n_pairs}``.
    """
    if not a or not b:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0,
                "confidence": confidence, "n_pairs": 0}
    diffs = sorted(x - y for x in a for y in b)
    nm = len(diffs)
    n1, n2 = len(a), len(b)
    point = median(diffs)
    z = _NORMAL.inv_cdf(1 - (1 - confidence) / 2)
    c = round(nm / 2 - z * math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12))
    c = max(1, min(c, nm))                       # keep the rank in range
    lo = diffs[c - 1]                            # C-th smallest (1-indexed)
    hi = diffs[nm - c]                           # C-th largest
    return {"point": point, "lo": lo, "hi": hi,
            "confidence": confidence, "n_pairs": nm}


def kruskal_test(groups: dict[str, list[float]]) -> dict:
    """Kruskal-Wallis H test across two or more groups.

    The non-parametric one-way ANOVA: it asks whether several groups share the
    same distribution, on ranks rather than means, so it fits the same skewed CER
    data the rest of the study treats non-parametrically. Used to check whether
    the three African languages differ from *each other* — a non-significant
    result is the formal justification for pooling them into one "African" group.

    Returns ``{H, p, df, k}``; groups with no observations are dropped, and fewer
    than two usable groups yields a null (non-significant) result.
    """
    usable = {k: v for k, v in groups.items() if v}
    if len(usable) < 2:
        return {"H": 0.0, "p": 1.0, "df": max(0, len(usable) - 1), "k": len(usable)}
    h, p = kruskal(*usable.values())
    return {"H": float(h), "p": float(p), "df": len(usable) - 1, "k": len(usable)}


def kruskal_effect_size(groups: dict[str, list[float]]) -> dict:
    """Kruskal-Wallis H plus its rank-based variance-explained effect sizes.

    :func:`kruskal_test` reports the H *test* (is there any difference between the
    groups?). This adds the *effect size* that goes with it — how much of the
    variation in CER is explained by which group a name belongs to — the
    rank-ANOVA analogue of R². Two standard conversions of H (Tomczak & Tomczak,
    2014), both in [0, 1]:

      - **epsilon-squared** ``ε² = H / (n − 1)`` — the proportion of the
        rank-variance attributable to the grouping;
      - **eta-squared(H)** ``η² = (H − k + 1) / (n − k)`` — the ANOVA-style
        bias-adjusted version.

    Unlike the two-group effect sizes the study leans on (Cliff's δ, probability of
    superiority, the ROC-AUC), this is a *k-group omnibus* summary over English and
    all three African languages at once, so it answers "how much does origin matter
    overall?" rather than "how far apart are these two groups?". It is descriptive:
    a large value says origin structures the error strongly, not that origin is the
    *cause* (the length/orthography confound scripts probe that separately).

    Returns ``{H, p, df, k, n, epsilon_sq, eta_sq}``; fewer than two usable groups
    yields zeros.
    """
    base = kruskal_test(groups)
    usable = {k: v for k, v in groups.items() if v}
    n = sum(len(v) for v in usable.values())
    k = len(usable)
    if k < 2 or n <= k:
        return {**base, "n": n, "epsilon_sq": 0.0, "eta_sq": 0.0}
    h = base["H"]
    eps = h / (n - 1)
    eta = (h - k + 1) / (n - k)
    return {**base, "n": n,
            "epsilon_sq": max(0.0, min(1.0, eps)),
            "eta_sq": max(0.0, min(1.0, eta))}


def effect_size_label(eps: float) -> str:
    """Conventional magnitude label for epsilon-squared / eta-squared."""
    if eps < 0.01:
        return "negligible"
    if eps < 0.08:
        return "small"
    if eps < 0.26:
        return "medium"
    return "large"


def ecdf(values: list[float], x: float) -> float:
    """Empirical CDF: the fraction of ``values`` at or below ``x``."""
    n = len(values)
    return sum(1 for v in values if v <= x) / n if n else 0.0


def ks_two_sample(a: list[float], b: list[float]) -> dict:
    """Two-sample Kolmogorov-Smirnov test, with the point of maximum divergence.

    The Mann-Whitney U test asks whether one group is *stochastically larger*;
    the KS test asks the broader question of whether the two distributions differ
    *in any way* — location, spread or shape — by taking the largest gap between
    their empirical CDFs. The two tests have different nulls, so agreement is
    extra evidence the distributions genuinely differ rather than an artefact of
    one test's sensitivity.

    Returns ``{D, p, location}`` where ``D`` is the supremum CDF gap, ``p`` its
    two-sided significance (``scipy.stats.ks_2samp``), and ``location`` the value
    at which that largest gap occurs.
    """
    if not a or not b:
        return {"D": 0.0, "p": 1.0, "location": 0.0}
    res = ks_2samp(a, b)
    best_x, best_d = 0.0, -1.0
    for x in sorted(set(a) | set(b)):
        d = abs(ecdf(a, x) - ecdf(b, x))
        if d > best_d:
            best_d, best_x = d, x
    return {"D": float(res.statistic), "p": float(res.pvalue), "location": best_x}


def first_order_dominance(worse: list[float], better: list[float], *,
                          tol: float = 1e-9) -> dict:
    """Does ``worse`` first-order stochastically dominate ``better``?

    The Mann-Whitney U test says one group is stochastically larger *on average over
    pairs*, and the KS test says the two distributions differ *somewhere*. First-order
    stochastic dominance (FOSD) is the stronger, qualitative statement that sits
    between them: ``worse`` is at least as large as ``better`` at **every** threshold
    at once — formally ``F_worse(x) ≤ F_better(x)`` for all ``x`` (its CDF lies on or
    below the other's everywhere). That is exactly "whatever CER cutoff you pick for
    'mispronounced', the ``worse`` group has at least as high a failure rate" — so it
    generalises `recovery_threshold.py` from a swept grid of cutoffs to *all* of them.

    Computed on the pooled support: ``max_violation`` is ``max_x (F_worse − F_better)``
    (dominance holds when it is ≤ ``tol`` — a positive value is a crossing where
    ``better`` is momentarily worse), and ``sup_gap`` is the largest absolute CDF
    distance (the KS statistic), with the value at which it occurs. Returns
    ``{dominates, max_violation, sup_gap, sup_at, n_worse, n_better}``.
    """
    if not worse or not better:
        return {"dominates": False, "max_violation": 0.0, "sup_gap": 0.0,
                "sup_at": 0.0, "n_worse": len(worse), "n_better": len(better)}
    support = sorted(set(worse) | set(better))
    max_violation = -math.inf
    sup_gap, sup_at = -1.0, support[0]
    for x in support:
        fw, fb = ecdf(worse, x), ecdf(better, x)
        max_violation = max(max_violation, fw - fb)   # >0 means a crossing
        if abs(fw - fb) > sup_gap:
            sup_gap, sup_at = abs(fw - fb), x
    return {"dominates": max_violation <= tol, "max_violation": max_violation,
            "sup_gap": sup_gap, "sup_at": sup_at,
            "n_worse": len(worse), "n_better": len(better)}


def roc_curve(positive: list[float], negative: list[float]) -> list[dict]:
    """ROC points for using a score to separate two groups.

    Treats the score (here the CER) as a classifier of origin: a name is called
    "African" when its CER is at or above a threshold. ``positive`` carries the
    scores expected to be higher under the alternative (African CERs), ``negative``
    the lower ones (English). The threshold sweeps every observed value from high
    to low; each point is ``{fpr, tpr, threshold}``. The leading point is the
    everything-negative corner ``(0, 0)`` at an infinite threshold.

    Ties are handled by stepping true- and false-positive rates together at a
    shared threshold, so the trapezoidal area under these points equals the
    probability of superiority exactly (see :func:`roc_auc`).
    """
    n_pos, n_neg = len(positive), len(negative)
    pts = [{"fpr": 0.0, "tpr": 0.0, "threshold": math.inf}]
    tp = fp = 0
    for v in sorted(set(positive) | set(negative), reverse=True):
        tp += sum(1 for x in positive if x == v)
        fp += sum(1 for x in negative if x == v)
        pts.append({"fpr": fp / n_neg if n_neg else 0.0,
                    "tpr": tp / n_pos if n_pos else 0.0, "threshold": v})
    return pts


def roc_auc(positive: list[float], negative: list[float]) -> float:
    """Area under the ROC curve (trapezoidal).

    By construction this equals :func:`probability_of_superiority` — the AUC of a
    score separating two groups *is* the common-language effect size (ties at
    0.5). It is reported not as a new number but as the familiar classifier-view
    of a quantity the study already uses, and the identity is a cross-check that
    the two code paths agree.
    """
    pts = roc_curve(positive, negative)
    return sum((b["fpr"] - a["fpr"]) * (a["tpr"] + b["tpr"]) / 2
               for a, b in zip(pts, pts[1:]))


def youden_threshold(positive: list[float], negative: list[float]) -> dict:
    """The score threshold that maximises Youden's J = TPR − FPR.

    The operating point that best separates the two groups — here a principled,
    data-driven CER cutoff for "this was mispronounced", in contrast to the
    arbitrary 0.15 the taxonomy uses (which ``recovery_threshold.py`` sweeps).
    Returns ``{threshold, tpr, fpr, youden_j}``; a degenerate interval gives a
    zero-J point at the no-skill corner.
    """
    real = [p for p in roc_curve(positive, negative) if math.isfinite(p["threshold"])]
    if not real:
        return {"threshold": 0.0, "tpr": 0.0, "fpr": 0.0, "youden_j": 0.0}
    best = max(real, key=lambda p: p["tpr"] - p["fpr"])
    return {"threshold": best["threshold"], "tpr": best["tpr"],
            "fpr": best["fpr"], "youden_j": best["tpr"] - best["fpr"]}


def english_vs_african(rows: list[dict]) -> dict | None:
    """Pool all non-English names and test African CER > English CER."""
    by = cers_by_language(rows)
    eng = by.get("english", [])
    afr = [c for lang, cers in by.items() if lang != "english" for c in cers]
    if not eng or not afr:
        return None
    u, p = mannwhitneyu(afr, eng, alternative="greater")
    delta = cliffs_delta(afr, eng)
    return {
        "english_n": len(eng), "english_median": median(eng),
        "african_n": len(afr), "african_median": median(afr),
        "U": float(u), "p": float(p),
        "cliffs_delta": delta, "effect": effect_label(delta),
        "prob_superiority": probability_of_superiority(afr, eng),
    }


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile of an already-sorted list (q in [0, 1])."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def sample_quantile(values: list[float], q: float) -> float:
    """The ``q``-quantile (``q`` in [0, 1]) of a sample, linearly interpolated."""
    return _percentile(sorted(values), q)


def expected_shortfall(values: list[float], q: float) -> float:
    """Mean of the worst ``(1 − q)`` fraction of ``values`` (upper-tail ES).

    The quantile at level ``q`` says *where* the tail starts; the expected
    shortfall says *how bad it is beyond there* — the average CER among the worst
    names, not just the cut-point. Borrowed from risk analysis, where a quantile
    (value-at-risk) is routinely paired with the tail mean (expected shortfall)
    because two distributions can share a quantile yet differ sharply in how
    severe their worst cases are. Here it answers "when this system butchers a
    name, how badly?". The tail size is ``k = max(1, round(n·(1 − q)))`` largest
    values. Returns 0.0 for an empty sample.
    """
    xs = sorted(values, reverse=True)
    n = len(xs)
    if n == 0:
        return 0.0
    k = max(1, round(n * (1 - q)))
    return mean(xs[:k])


def upper_prediction_bound(values: list[float], *, coverage: float = 0.90) -> dict:
    """Distribution-free upper prediction bound for one *future* observation.

    Every interval the study reports so far is a *confidence* interval — a statement
    about a population *parameter* (the mean gap, Cliff's δ, the HL shift). This is a
    different object: a *prediction* interval for the *next, as-yet-unseen* name of a
    group. For an error metric the one-sided upper bound is the natural form — "how
    bad might the next name be?" — and it needs no distributional assumption at all.

    For a continuous distribution the ``u``-th smallest of ``n`` observations
    satisfies ``P(X_future ≤ X_(u)) = u / (n + 1)``, so the smallest order statistic
    with ``u / (n + 1) ≥ coverage`` is a valid upper bound. ``u = ceil(coverage·
    (n + 1))``; if that exceeds ``n`` the sample is too small to certify the bound
    distribution-free (``exact=False``, ``bound=+inf``, and the best attainable
    coverage ``n / (n + 1)`` is reported). Returns ``{bound, coverage, achieved,
    rank, n, exact}``.
    """
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return {"bound": math.inf, "coverage": coverage, "achieved": 0.0,
                "rank": 0, "n": 0, "exact": False}
    u = math.ceil(coverage * (n + 1))
    if u > n:
        return {"bound": math.inf, "coverage": coverage, "achieved": n / (n + 1),
                "rank": n + 1, "n": n, "exact": False}
    return {"bound": xs[u - 1], "coverage": coverage, "achieved": u / (n + 1),
            "rank": u, "n": n, "exact": True}


def prediction_interval(values: list[float], *, coverage: float = 0.90) -> dict:
    """Distribution-free two-sided prediction interval for one future observation.

    The central companion to :func:`upper_prediction_bound`: a pair of order
    statistics ``(X_(l), X_(u))`` that contains the next unseen observation with
    probability ``(u − l) / (n + 1)``, with no distributional assumption. The tails
    are split evenly — ``l = floor(t·(n + 1))`` and ``u = ceil((1 − t)·(n + 1))`` for
    ``t = (1 − coverage) / 2`` — and clamped into ``[1, n]``. Returns ``{lo, hi,
    coverage, achieved, n}``; ``exact`` is false when clamping shrinks the achievable
    coverage below the target (``n`` too small).
    """
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return {"lo": 0.0, "hi": 0.0, "coverage": coverage, "achieved": 0.0,
                "n": 0, "exact": False}
    t = (1 - coverage) / 2
    l = max(1, math.floor(t * (n + 1)))
    u = math.ceil((1 - t) * (n + 1))
    exact = u <= n
    u = min(u, n)
    return {"lo": xs[l - 1], "hi": xs[u - 1], "coverage": coverage,
            "achieved": (u - l) / (n + 1), "n": n, "exact": exact}


def margin_decomposition(worse: list[tuple[float, bool]],
                         better: list[tuple[float, bool]]) -> dict:
    """Split the mean-CER gap into a frequency margin and a severity margin.

    The study reports two separate harms: African names are *recovered* far less
    often (`recovery_threshold.py`), and when they fail they fail *severely*
    (`tail_severity.py`). This ties them into one identity. Writing each group's mean
    CER as ``mean = p·c_fail + (1 − p)·c_ok`` — the failure rate ``p`` times the mean
    CER among failures ``c_fail``, plus the recovered remainder — the gap splits into:

      - an **ok channel** ``(1−p_w)·c_ok_w − (1−p_b)·c_ok_b`` — differences *among
        recovered* names (tiny: recovered means are near zero), and
      - a **fail channel** ``p_w·c_fail_w − p_b·c_fail_b``, which further splits by a
        symmetric (Shapley) decomposition into an **extensive** margin
        ``(p_w − p_b)·(c_fail_w + c_fail_b)/2`` (names fail *more often*) and an
        **intensive** margin ``(c_fail_w − c_fail_b)·(p_w + p_b)/2`` (failures are
        *worse*). The two sum to the fail channel exactly.

    Each input is a list of ``(cer, recovered)`` pairs. Returns per-group ``p``,
    ``c_fail``, ``c_ok``, ``mean`` under ``worse``/``better``, plus ``gap``,
    ``fail_channel``, ``ok_channel``, ``extensive``, ``intensive``, ``residual``
    (gap − the channels, ~0 by construction) and ``shares`` of the gap.

    Caveat the caller should surface: when the reference group essentially never
    fails (``p_b ≈ 0``, ``c_fail_b ≈ 0``, as English does here) the extensive/
    intensive split is degenerate — the symmetric rule then halves the fail channel
    by construction, so the honest reading is *both margins are engaged*, not an
    empirical 50/50.
    """
    def summarise(pairs):
        n = len(pairs)
        fails = [c for c, rec in pairs if not rec]
        oks = [c for c, rec in pairs if rec]
        return {
            "n": n,
            "p": len(fails) / n if n else 0.0,
            "c_fail": mean(fails) if fails else 0.0,
            "c_ok": mean(oks) if oks else 0.0,
            "mean": mean([c for c, _ in pairs]) if n else 0.0,
        }

    w, b = summarise(worse), summarise(better)
    gap = w["mean"] - b["mean"]
    fail_channel = w["p"] * w["c_fail"] - b["p"] * b["c_fail"]
    ok_channel = (1 - w["p"]) * w["c_ok"] - (1 - b["p"]) * b["c_ok"]
    extensive = (w["p"] - b["p"]) * (w["c_fail"] + b["c_fail"]) / 2
    intensive = (w["c_fail"] - b["c_fail"]) * (w["p"] + b["p"]) / 2
    residual = gap - fail_channel - ok_channel

    def share(x):
        return x / gap if gap else 0.0

    return {
        "worse": w, "better": b, "gap": gap,
        "fail_channel": fail_channel, "ok_channel": ok_channel,
        "extensive": extensive, "intensive": intensive, "residual": residual,
        "shares": {"fail_channel": share(fail_channel), "ok_channel": share(ok_channel),
                   "extensive": share(extensive), "intensive": share(intensive)},
    }


def _bca_endpoints(fn, pools: list[list[float]], point: float,
                   boot_sorted: list[float], alpha: float) -> tuple[float, float] | None:
    """Bias-corrected and accelerated (BCa) percentile endpoints.

    Returns the ``(alpha, 1-alpha)`` BCa-adjusted quantile *positions* applied to
    the sorted bootstrap replicates, or ``None`` when the correction is not
    estimable (a degenerate replicate distribution), so the caller can fall back
    to the plain percentile interval.

    Two corrections are applied to the percentile method (Efron & Tibshirani,
    *An Introduction to the Bootstrap*, 1993, ch. 14):

      - **bias correction** ``z0`` from the fraction of replicates below the
        observed estimate — it repositions the interval when the bootstrap
        distribution is not centred on the estimate;
      - **acceleration** ``a`` from the jackknife skewness of the estimator —
        it lets the interval width vary with the estimate, which matters for a
        bounded, skewed statistic like Cliff's delta or a CER gap.
    """
    B = len(boot_sorted)
    if B < 2:
        return None
    below = sum(1 for v in boot_sorted if v < point) + \
        0.5 * sum(1 for v in boot_sorted if v == point)
    prop = below / B
    if prop <= 0.0 or prop >= 1.0:
        return None                      # z0 would be +/-inf
    z0 = _NORMAL.inv_cdf(prop)

    # Jackknife over every observation (leave-one-out within its own sample).
    jack = []
    for s_idx, pool in enumerate(pools):
        if len(pool) < 2:
            continue
        for i in range(len(pool)):
            reduced = pool[:i] + pool[i + 1:]
            args = [reduced if j == s_idx else pools[j] for j in range(len(pools))]
            jack.append(fn(*args))
    if len(jack) < 2:
        return None
    jbar = mean(jack)
    diff = [jbar - t for t in jack]
    denom = 6.0 * (sum(d * d for d in diff) ** 1.5)
    a = (sum(d ** 3 for d in diff) / denom) if denom != 0 else 0.0

    def adjust(z_a: float) -> float:
        d = 1 - a * (z0 + z_a)
        if d == 0:
            return _NORMAL.cdf(z0)
        return _NORMAL.cdf(z0 + (z0 + z_a) / d)

    lo_q = adjust(_NORMAL.inv_cdf(alpha))
    hi_q = adjust(_NORMAL.inv_cdf(1 - alpha))
    if not (math.isfinite(lo_q) and math.isfinite(hi_q)):
        return None
    return _percentile(boot_sorted, lo_q), _percentile(boot_sorted, hi_q)


def bootstrap_ci(fn, samples: tuple[list[float], ...], *, n_boot: int = 2000,
                 confidence: float = 0.95, seed: int = 0,
                 method: str = "percentile") -> dict:
    """Bootstrap confidence interval for an arbitrary statistic.

    Resamples each input sample independently with replacement ``n_boot`` times,
    recomputes ``fn(*resamples)`` each time, and reports a ``confidence`` interval
    of that distribution. The RNG is seeded, so the interval is reproducible.
    ``point`` is the statistic on the observed data, and ``se`` is the bootstrap
    standard error (the standard deviation of the replicates), which downstream
    meta-analysis uses to weight the estimate.

    ``method`` selects the interval:

      - ``"percentile"`` (default) — the raw central quantiles of the replicates.
      - ``"bca"`` — bias-corrected and accelerated (see :func:`_bca_endpoints`),
        which corrects the percentile interval for median bias and for skew in
        the estimator. It is the more accurate interval for the bounded, skewed
        statistics reported here, and falls back to the percentile interval when
        the correction is not estimable (e.g. a degenerate resample).

    ``se`` and the replicate distribution do not depend on ``method``, so a
    meta-analysis weighting by ``se`` is unaffected by the choice.
    """
    pools = [list(s) for s in samples]
    point = fn(*pools)
    if any(len(p) == 0 for p in pools):
        return {"point": point, "lo": point, "hi": point, "se": 0.0,
                "confidence": confidence, "n_boot": 0, "method": method}

    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        resamples = [[pool[rng.randrange(len(pool))] for _ in pool] for pool in pools]
        stats.append(fn(*resamples))
    se = stdev(stats) if len(stats) >= 2 else 0.0
    stats.sort()
    alpha = (1 - confidence) / 2

    used = method
    if method == "bca":
        endpoints = _bca_endpoints(fn, pools, point, stats, alpha)
        if endpoints is None:
            lo, hi = _percentile(stats, alpha), _percentile(stats, 1 - alpha)
            used = "percentile"         # degenerate: fell back
        else:
            lo, hi = endpoints
    else:
        lo, hi = _percentile(stats, alpha), _percentile(stats, 1 - alpha)

    return {
        "point": point,
        "lo": lo,
        "hi": hi,
        "se": se,
        "confidence": confidence,
        "n_boot": n_boot,
        "method": used,
    }


def mean_gap_ci(african: list[float], english: list[float], **kw) -> dict:
    """Bootstrap CI for the mean-CER gap (African − English)."""
    return bootstrap_ci(lambda a, e: mean(a) - mean(e), (african, english), **kw)


def cliffs_delta_ci(african: list[float], english: list[float], **kw) -> dict:
    """Bootstrap CI for Cliff's delta (African vs English)."""
    return bootstrap_ci(lambda a, e: cliffs_delta(a, e), (african, english), **kw)


def prob_superiority_ci(african: list[float], english: list[float], **kw) -> dict:
    """Bootstrap CI for the probability of superiority (African vs English).

    The companion interval for :func:`probability_of_superiority`, so the
    plain-language "worse X% of the time" headline carries its uncertainty like
    the mean gap and Cliff's delta already do.
    """
    return bootstrap_ci(lambda a, e: probability_of_superiority(a, e),
                        (african, english), **kw)


def english_vs_african_ci(rows: list[dict], **kw) -> dict | None:
    """Mean-gap and Cliff's-delta bootstrap CIs for the pooled comparison.

    Companion to :func:`english_vs_african`: that reports the point estimate and
    significance test; this reports how uncertain the effect is. A gap CI whose
    lower bound stays above 0 is the interval-based counterpart to a significant
    one-sided test.
    """
    by = cers_by_language(rows)
    eng = by.get("english", [])
    afr = [c for lang, cers in by.items() if lang != "english" for c in cers]
    if not eng or not afr:
        return None
    return {
        "gap_ci": mean_gap_ci(afr, eng, **kw),
        "cliffs_delta_ci": cliffs_delta_ci(afr, eng, **kw),
        "prob_superiority_ci": prob_superiority_ci(afr, eng, **kw),
    }


def permutation_test(african: list[float], english: list[float], *,
                     n_perm: int = 10000, seed: int = 0) -> dict:
    """Label-permutation (randomization) test for the African−English mean gap.

    An assumption-light third leg alongside the Mann-Whitney U test and the
    bootstrap CIs. Under the null that the language label is exchangeable, the
    pooled CERs are reshuffled between the two groups ``n_perm`` times and we ask
    how often a permuted mean gap is at least as large as the observed one.

    Why add it: the three approaches lean on different models — MWU tests
    stochastic dominance through ranks, the bootstrap quantifies the estimate's
    uncertainty, and this tests the *mean* gap directly with no distributional
    assumption at all. Agreement across all three is evidence the result is a
    property of the data, not an artefact of one test's assumptions.

    One-sided (African > English). The p-value uses the standard ``(b+1)/(m+1)``
    correction so it can never be reported as exactly zero. Seeded → reproducible.
    """
    obs = mean(african) - mean(english) if african and english else 0.0
    if not african or not english:
        return {"observed_gap": obs, "p": 1.0, "n_perm": 0}
    pool = list(african) + list(english)
    n_a = len(african)
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if mean(pool[:n_a]) - mean(pool[n_a:]) >= obs:
            at_least += 1
    return {"observed_gap": obs, "p": (at_least + 1) / (n_perm + 1),
            "n_perm": n_perm}


def english_vs_african_permutation(rows: list[dict], **kw) -> dict | None:
    """Permutation test for the pooled African-vs-English mean-CER gap.

    Companion to :func:`english_vs_african` (rank test) and
    :func:`english_vs_african_ci` (bootstrap interval): same pooled comparison,
    a different and assumption-light inferential route. Returns None when either
    group is empty.
    """
    by = cers_by_language(rows)
    eng = by.get("english", [])
    afr = [c for lang, cers in by.items() if lang != "english" for c in cers]
    if not eng or not afr:
        return None
    return permutation_test(afr, eng, **kw)


def _dirichlet_weights(rng: random.Random, n: int) -> list[float]:
    """A draw from a flat Dirichlet(1, ..., 1) over ``n`` points.

    Gamma(1, 1) deviates are exponentials; normalising a vector of them gives a
    uniform point on the simplex, which is exactly the Bayesian-bootstrap weight
    vector. Falls back to equal weights in the (astronomically unlikely) event
    that every draw underflows to zero.
    """
    g = [rng.gammavariate(1.0, 1.0) for _ in range(n)]
    s = sum(g)
    if s <= 0:
        return [1.0 / n] * n
    return [x / s for x in g]


def bayesian_bootstrap(stat, pools: tuple[list[float], ...], *,
                       n_draws: int = 2000, seed: int = 0) -> list[float]:
    """Posterior draws of ``stat(pools, weights)`` under the Bayesian bootstrap.

    The Bayesian bootstrap (Rubin, 1981) is the Bayesian counterpart of the
    ordinary resampling bootstrap: instead of resampling observations with
    replacement, it reweights the observed values with weights drawn from a flat
    Dirichlet posterior. Each draw hands ``stat`` the samples unchanged plus a
    parallel list of weight vectors (one per sample, each summing to 1); the
    returned list is a sample from the posterior of the statistic.

    Seeded, so the posterior is reproducible.
    """
    plist = [list(p) for p in pools]
    rng = random.Random(seed)
    draws = []
    for _ in range(n_draws):
        weights = [_dirichlet_weights(rng, len(p)) for p in plist]
        draws.append(stat(plist, weights))
    return draws


def _posterior_summary(draws: list[float], point: float, null: float, *,
                       confidence: float = 0.95) -> dict:
    """Credible interval and the posterior mass on the effect's useful side."""
    if not draws:
        return {"point": point, "post_mean": point, "lo": point, "hi": point,
                "p_beyond_null": 0.0, "null": null, "n_draws": 0}
    ordered = sorted(draws)
    alpha = (1 - confidence) / 2
    above = sum(1 for d in draws if d > null)
    return {
        "point": point,
        "post_mean": mean(draws),
        "lo": _percentile(ordered, alpha),
        "hi": _percentile(ordered, 1 - alpha),
        "confidence": confidence,
        "p_beyond_null": above / len(draws),
        "null": null,
        "n_draws": len(draws),
    }


def bayesian_gap_posterior(african: list[float], english: list[float], *,
                           n_draws: int = 2000, confidence: float = 0.95,
                           seed: int = 0) -> dict | None:
    """Bayesian-bootstrap posteriors for the African−English gap.

    A Bayesian complement to the frequentist leg (Mann-Whitney U, the percentile/
    BCa bootstrap CIs and the permutation test). With a flat prior the credible
    interval closely tracks the percentile bootstrap, but the posterior answers a
    question the frequentist interval cannot state directly: *how much of the
    posterior mass lies on the "African names score worse" side?* Two effects:

      - **mean gap** — posterior ``P(gap > 0)``;
      - **probability of superiority** — posterior ``P(PS > 0.5)``.

    Returns ``None`` when either group is empty.
    """
    if not african or not english:
        return None

    def mean_gap(pools, weights):
        a = sum(v * w for v, w in zip(pools[0], weights[0]))
        e = sum(v * w for v, w in zip(pools[1], weights[1]))
        return a - e

    def ps(pools, weights):
        a_vals, e_vals = pools
        a_w, e_w = weights
        s = 0.0
        for x, wx in zip(a_vals, a_w):
            for y, wy in zip(e_vals, e_w):
                if x > y:
                    s += wx * wy
                elif x == y:
                    s += 0.5 * wx * wy
        return min(1.0, max(0.0, s))     # a probability; guard FP drift past [0,1]

    pools = (african, english)
    gap_draws = bayesian_bootstrap(mean_gap, pools, n_draws=n_draws, seed=seed)
    ps_draws = bayesian_bootstrap(ps, pools, n_draws=n_draws, seed=seed + 1)
    return {
        "mean_gap": _posterior_summary(
            gap_draws, mean(african) - mean(english), 0.0, confidence=confidence),
        "prob_superiority": _posterior_summary(
            ps_draws, probability_of_superiority(african, english), 0.5,
            confidence=confidence),
    }


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values, in the input order.

    The study already applies a **Holm-Bonferroni** correction to the three
    per-language tests *within one run* (:func:`per_language_vs_english`). Holm
    controls the family-wise error rate — the chance of *any* false positive — which
    is the right, strict target for a small family. But once disparity tests are
    reported across *every* engine and condition, the natural question a reviewer
    asks is the false-*discovery* rate: of the comparisons called significant, what
    fraction are expected to be false? That is what Benjamini-Hochberg (1995)
    controls, and it is the standard choice for a large family of findings.

    Procedure: sort the ``m`` p-values ascending; the raw adjustment of the ``i``-th
    smallest (1-indexed) is ``p·m/i``; then enforce monotonicity from the largest
    down (``q_(i) = min(q_(i), q_(i+1))``) and clamp to 1. Rejecting every hypothesis
    whose ``q`` is at or below ``alpha`` controls the FDR at ``alpha``. Returns the
    q-values aligned to the original ``pvalues`` order; an empty input returns ``[]``.
    """
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    q = [0.0] * m
    prev = 1.0
    for rank in range(m - 1, -1, -1):          # largest p first (step-up)
        i = order[rank]
        val = min(prev, pvalues[i] * m / (rank + 1))
        val = min(1.0, val)
        q[i] = val
        prev = val
    return q


def per_language_vs_english(rows: list[dict], *, ci: bool = True,
                            **boot_kw) -> list[dict]:
    """Each African language vs English, with Holm-Bonferroni corrected p.

    When ``ci`` is true (the default) each result also carries a 95% bootstrap
    confidence interval for its Cliff's delta (``delta_lo``/``delta_hi``), so a
    per-language effect is reported with its uncertainty — consistent with the
    pooled comparison in :func:`english_vs_african_ci`. Pass ``ci=False`` (or
    bootstrap knobs such as ``n_boot``) through ``boot_kw`` to skip or tune it.
    """
    by = cers_by_language(rows)
    eng = by.get("english", [])
    results = []
    for lang in sorted(l for l in by if l != "english"):
        cers = by[lang]
        u, p = mannwhitneyu(cers, eng, alternative="greater")
        delta = cliffs_delta(cers, eng)
        row = {"language": lang, "n": len(cers), "median": median(cers),
               "U": float(u), "p": float(p), "cliffs_delta": delta,
               "effect": effect_label(delta)}
        if ci and cers and eng:
            dci = cliffs_delta_ci(cers, eng, **boot_kw)
            row["delta_lo"] = dci["lo"]
            row["delta_hi"] = dci["hi"]
        results.append(row)

    # Holm-Bonferroni: sort by p ascending, scale by (m - rank), keep monotonic.
    order = sorted(results, key=lambda r: r["p"])
    m = len(order)
    prev = 0.0
    for i, r in enumerate(order):
        holm = min(1.0, r["p"] * (m - i))
        prev = max(prev, holm)
        r["p_holm"] = prev
    return results


def fleiss_kappa(subjects: list[list[int]]) -> dict:
    """Fleiss' kappa: categorical agreement among a fixed number of raters.

    `intraclass_correlation` asks whether the engines agree on the CER **number**
    (a continuous reliability coefficient); this asks the categorical counterpart —
    do they agree on the discrete **label** each name gets (here: recovered vs not),
    beyond what chance predicts? Fleiss' kappa is the standard coefficient when every
    subject is rated by the same number of raters ``k`` and ratings are nominal.

    ``subjects`` is a list of per-subject category-count vectors, each summing to the
    same ``k`` (e.g. ``[2, 1]`` = two raters said "recovered", one said "not"). With
    ``N`` subjects and category totals ``n_j``:

      - per-subject agreement ``P_i = (Σ_j n_ij² − k) / (k(k−1))``;
      - observed agreement ``P̄ = mean(P_i)``;
      - chance agreement ``P_e = Σ_j p_j²`` with ``p_j = (Σ_i n_ij)/(N·k)``;
      - ``κ = (P̄ − P_e) / (1 − P_e)``.

    Returns ``{kappa, p_observed, p_expected, n, k, categories}``. **Caveat (the
    kappa prevalence paradox):** when one category is very rare, ``P_e`` is pushed
    near ``P̄`` even though raw agreement is high, so κ can be ~0 or slightly negative
    while raters in fact agree most of the time — κ measures agreement *beyond chance*,
    not raw agreement, and must be read with ``p_observed`` alongside it. Degenerate
    input (fewer than two subjects, ``k < 2``, or ``P_e = 1``) returns ``kappa`` 0.0.
    """
    N = len(subjects)
    out = {"kappa": 0.0, "p_observed": 0.0, "p_expected": 0.0, "n": N,
           "k": 0, "categories": 0}
    if N < 1:
        return out
    k = sum(subjects[0])
    out["k"] = k
    out["categories"] = len(subjects[0])
    if N < 2 or k < 2:
        return out
    cat = len(subjects[0])
    col_tot = [0] * cat
    p_is = []
    for s in subjects:
        col_tot = [t + v for t, v in zip(col_tot, s)]
        p_is.append((sum(v * v for v in s) - k) / (k * (k - 1)))
    p_obs = mean(p_is)
    p_j = [t / (N * k) for t in col_tot]
    p_exp = sum(p * p for p in p_j)
    out["p_observed"] = p_obs
    out["p_expected"] = p_exp
    out["kappa"] = (p_obs - p_exp) / (1 - p_exp) if (1 - p_exp) > 0 else 0.0
    return out


def _entropy(counts) -> float:
    """Shannon entropy (bits) of a collection of category counts."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def mutual_information(pairs: list[tuple]) -> dict:
    """Mutual information (bits) and Theil's U between two categorical variables.

    The repo already measures *how much of the CER variance* origin explains
    (``kruskal_effect_size``, ε²) and the *binary* recovery disparity
    (``disparate_impact``). This adds the information-theoretic view on the full
    categorical outcome: given a name's origin, how much of the uncertainty about
    *which kind of outcome* it gets (recovered / replaced-by-English / garbled) is
    removed? That is the mutual information ``I(row; col)``, measured in **bits**, a
    unit that does not depend on a group being at a ceiling or on any distributional
    shape.

    ``pairs`` is a list of ``(row_label, col_label)`` observations. Returns
    ``{mi, h_row, h_col, h_col_given_row, theil_u_col_given_row,
    theil_u_row_given_col, theil_u_symmetric, n}``. **Theil's U** (the uncertainty
    coefficient) normalises MI to [0, 1]: ``U(col|row) = I / H(col)`` is the fraction
    of the outcome's entropy explained by origin, an asymmetric, direction-aware
    companion to a symmetric association measure. ``theil_u_symmetric`` is
    ``2I / (H(row) + H(col))``. Zero entropy in a denominator yields a U of 0.

    This is a **descriptive dependence** measure, not a causal or significance
    claim — exactly like ε², it quantifies association in the observed table.
    """
    from collections import Counter
    n = len(pairs)
    out = {"mi": 0.0, "h_row": 0.0, "h_col": 0.0, "h_col_given_row": 0.0,
           "theil_u_col_given_row": 0.0, "theil_u_row_given_col": 0.0,
           "theil_u_symmetric": 0.0, "n": n}
    if n == 0:
        return out
    row_counts = Counter(r for r, _ in pairs)
    col_counts = Counter(c for _, c in pairs)
    joint = Counter(pairs)
    h_row = _entropy(row_counts.values())
    h_col = _entropy(col_counts.values())
    # H(col | row) = sum_r p(r) H(col | row=r)
    h_col_given_row = 0.0
    for r, nr in row_counts.items():
        sub = [joint[(r, c)] for c in col_counts]
        h_col_given_row += (nr / n) * _entropy(sub)
    mi = max(0.0, h_col - h_col_given_row)
    out.update({
        "mi": mi, "h_row": h_row, "h_col": h_col,
        "h_col_given_row": h_col_given_row,
        "theil_u_col_given_row": mi / h_col if h_col > 0 else 0.0,
        "theil_u_row_given_col": mi / h_row if h_row > 0 else 0.0,
        "theil_u_symmetric": (2 * mi / (h_row + h_col)) if (h_row + h_col) > 0 else 0.0,
    })
    return out


def dkw_band(values: list[float], *, alpha: float = 0.05) -> dict:
    """A Dvoretzky-Kiefer-Wolfowitz simultaneous confidence band for the ECDF.

    `ecdf_ks.py` reports the *point* where the two CDFs diverge most (the KS
    statistic). This gives the companion *simultaneous* object: a band that
    contains the group's whole true CDF with confidence ``1 − alpha`` at **every**
    ``x`` at once. The DKW inequality (with the Massart constant) gives a band of
    constant half-width ``ε = sqrt(ln(2/alpha) / (2n))`` around the empirical CDF.

    Returns ``{eps, alpha, n}``. The band itself is ``[F_n(x) − ε, F_n(x) + ε]``
    clamped to [0, 1]. Note ε shrinks only as ``1/sqrt(n)``, so a small sample gives
    a deliberately wide (conservative) band.
    """
    n = len(values)
    if n == 0:
        return {"eps": 1.0, "alpha": alpha, "n": 0}
    return {"eps": math.sqrt(math.log(2.0 / alpha) / (2.0 * n)), "alpha": alpha,
            "n": n}


def dkw_separation(worse: list[float], better: list[float], *,
                   alpha: float = 0.05) -> dict:
    """Do two groups' DKW confidence bands separate anywhere? (distribution-free)

    ``worse`` has the larger values (its CER is higher), so its CDF lies *below*
    ``better``'s: ``F_better(x) ≥ F_worse(x)``. The two simultaneous bands separate
    at some ``x`` when the lower edge of the higher CDF clears the upper edge of the
    lower one — ``F_better(x) − ε_better > F_worse(x) + ε_worse`` — i.e. when the
    observed sup CDF gap exceeds the summed band half-widths. Because each band
    holds simultaneously over all ``x``, a positive margin is a **distribution-free,
    whole-distribution** statement that the two CER distributions genuinely differ,
    not just a difference at one point (the KS statistic) or on average (MWU).

    Returns ``{eps_worse, eps_better, sup_gap, sup_at, margin, separated, alpha,
    n_worse, n_better}`` where ``sup_gap = max_x (F_better(x) − F_worse(x))`` and
    ``margin = sup_gap − ε_worse − ε_better`` (``separated`` is ``margin > 0``). The
    two bands are each at level ``1 − alpha``; their joint confidence is at least
    ``1 − 2·alpha`` by a union bound, so this is conservative on top of DKW.
    """
    bw = dkw_band(worse, alpha=alpha)
    bb = dkw_band(better, alpha=alpha)
    out = {"eps_worse": bw["eps"], "eps_better": bb["eps"], "sup_gap": 0.0,
           "sup_at": 0.0, "margin": -(bw["eps"] + bb["eps"]), "separated": False,
           "alpha": alpha, "n_worse": len(worse), "n_better": len(better)}
    if not worse or not better:
        return out
    best_gap, best_x = -1.0, 0.0
    for x in sorted(set(worse) | set(better)):
        gap = ecdf(better, x) - ecdf(worse, x)
        if gap > best_gap:
            best_gap, best_x = gap, x
    out["sup_gap"] = best_gap
    out["sup_at"] = best_x
    out["margin"] = best_gap - bw["eps"] - bb["eps"]
    out["separated"] = out["margin"] > 0
    return out


def _mad(values: list[float]) -> float:
    """Median absolute deviation from the median (a robust scale)."""
    if not values:
        return 0.0
    m = median(values)
    return median([abs(v - m) for v in values])


def dispersion_test(a: list[float], b: list[float], *, n_perm: int = 20000,
                    seed: int = 0) -> dict:
    """Do two samples differ in *spread* (not location)? Permutation Brown-Forsythe.

    Every location test in the repo — Mann-Whitney U, the mean-gap permutation test,
    Cliff's δ — asks whether one group sits *higher* than the other. This asks the
    orthogonal question: do they differ in how *spread out* they are? It matters here
    because the English arm is near-constant at CER 0 (SD ≈ 0.02) while the African arm
    is widely scattered (SD ≈ 0.33). That heteroscedasticity is cited as a caveat all
    over the repo (it is why Hedges' g is read loosely and the rank methods are
    primary); this turns the caveat into a measured, tested result.

    The **Brown-Forsythe** transform replaces each value with its absolute deviation
    from its *group's median* — ``z = |x − median(group)|`` — a robust stand-in for
    spread that, unlike the variance-based Levene test, does not itself assume
    normality or get dragged around by the skew in CER. The test statistic is the
    difference in mean deviation between the groups, ``|mean(z_a) − mean(z_b)|``, and
    its significance comes from a **permutation null**: the group label is exchangeable,
    so the pooled deviations are reshuffled ``n_perm`` times and we count how often a
    permuted statistic is at least as large as the observed one. The ``(b+1)/(m+1)``
    correction means the p-value is never reported as exactly zero. Seeded, so
    reproducible.

    Returns ``{sd_a, sd_b, sd_ratio, mad_a, mad_b, z_mean_a, z_mean_b, stat, p,
    n_perm, n_a, n_b}``; ``sd_ratio`` is the larger SD over the smaller. Degenerate
    inputs (fewer than two values in a group) return a p of 1.0 and a zero statistic.
    """
    out = {"sd_a": 0.0, "sd_b": 0.0, "sd_ratio": 0.0, "mad_a": _mad(a),
           "mad_b": _mad(b), "z_mean_a": 0.0, "z_mean_b": 0.0, "stat": 0.0,
           "p": 1.0, "n_perm": 0, "n_a": len(a), "n_b": len(b)}
    if len(a) < 2 or len(b) < 2:
        return out
    sd_a, sd_b = stdev(a), stdev(b)
    out["sd_a"], out["sd_b"] = sd_a, sd_b
    lo, hi = sorted((sd_a, sd_b))
    out["sd_ratio"] = (hi / lo) if lo > 0 else math.inf
    za = [abs(v - median(a)) for v in a]
    zb = [abs(v - median(b)) for v in b]
    out["z_mean_a"], out["z_mean_b"] = mean(za), mean(zb)
    obs = abs(mean(za) - mean(zb))
    out["stat"] = obs
    pool = za + zb
    n_a = len(za)
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if abs(mean(pool[:n_a]) - mean(pool[n_a:])) >= obs - 1e-12:
            at_least += 1
    out["p"] = (at_least + 1) / (n_perm + 1)
    out["n_perm"] = n_perm
    return out


def wasserstein1(a: list[float], b: list[float]) -> dict:
    """1-Wasserstein (earth-mover) distance between two CER samples, decomposed.

    Every other distributional test in the repo reads the gap at one place or in one
    direction: the KS test takes the *single largest* vertical gap between the ECDFs
    (a sup); first-order dominance checks only the *sign* of that gap at every point.
    The 1-Wasserstein distance instead *integrates* the gap — it is the total area
    between the two empirical CDFs, ``W1 = ∫ |F_a(x) − F_b(x)| dx`` — which equals the
    minimum total "work" (mass × distance) to transport one CER distribution onto the
    other. It is the natural scalar magnitude of a whole-distribution shift.

    Two facts make it worth reporting rather than just quoting the mean gap:

      - The **signed** area, ``∫ (F_b − F_a) dx``, is *exactly* ``mean(a) − mean(b)``.
        So when ``a`` first-order dominates ``b`` (``F_a ≤ F_b`` everywhere, no
        crossing) the two coincide: ``W1 == |mean gap|``. Seeing them agree confirms
        the mean is a faithful one-number summary of the displacement.
      - When the CDFs **cross**, adverse displacement (``a`` worse) and favourable
        displacement (``a`` better) partly cancel in the mean but *both* add to W1, so
        ``W1 > |mean gap|``. The excess is precisely the displacement the mean hides.

    Returns ``{w1, signed, adverse, favourable, mean_gap, excess}`` where
    ``signed = adverse − favourable = mean_gap`` and ``w1 = adverse + favourable``;
    ``excess = w1 − |signed|`` is the cancelled (crossing) mass. Empty input → zeros.
    """
    out = {"w1": 0.0, "signed": 0.0, "adverse": 0.0, "favourable": 0.0,
           "mean_gap": 0.0, "excess": 0.0}
    if not a or not b:
        return out
    xs = sorted(set(a) | set(b))
    adverse = favourable = 0.0
    for lo, hi in zip(xs, xs[1:]):
        width = hi - lo
        diff = ecdf(b, lo) - ecdf(a, lo)   # > 0 where a is shifted to larger CER
        if diff > 0:
            adverse += diff * width
        else:
            favourable += -diff * width
    out["adverse"], out["favourable"] = adverse, favourable
    out["w1"] = adverse + favourable
    out["signed"] = adverse - favourable
    out["mean_gap"] = mean(a) - mean(b)
    out["excess"] = out["w1"] - abs(out["signed"])
    return out


def wasserstein_permutation(a: list[float], b: list[float], *, n_perm: int = 10000,
                            seed: int = 0) -> dict:
    """Label-permutation test for the 1-Wasserstein distance between two samples.

    W1 is a magnitude, not a signed effect, so the null is "the group label is
    exchangeable" and the test is two-sided in spirit: the pooled values are
    reshuffled ``n_perm`` times and we count how often a permuted W1 is at least as
    large as the observed one. Uses the ``(b+1)/(m+1)`` correction so the p-value is
    never exactly zero. Seeded → reproducible. Returns ``{w1, p, n_perm}``.
    """
    obs = wasserstein1(a, b)["w1"]
    if not a or not b:
        return {"w1": obs, "p": 1.0, "n_perm": 0}
    pool = list(a) + list(b)
    n_a = len(a)
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if wasserstein1(pool[:n_a], pool[n_a:])["w1"] >= obs - 1e-12:
            at_least += 1
    return {"w1": obs, "p": (at_least + 1) / (n_perm + 1), "n_perm": n_perm}


def noise_floor(signal: list[float], floor: list[float]) -> dict:
    """Express a gap in units of a measurement noise floor (construct validity).

    The benchmark's validity rests on an argument it is worth stating as a number:
    the English names are common, well-covered words, so their residual CER measures
    the TTS→ASR *instrument's* own irreducible error — a **noise floor** — rather than
    anything about the names. This treats the English (``floor``) arm as that floor and
    asks how far the African (``signal``) arm sits above it.

    Three readings, from most to least model-dependent:

      - **Signal-to-noise ratio** ``snr = (mean_signal − mean_floor) / sd_floor`` —
        Glass's Δ with the floor as the control group: the gap in units of the floor's
        own scatter. (If the floor is perfectly constant, ``sd_floor = 0`` and this is
        reported as infinite.)
      - **d′** ``= (mean_signal − mean_floor) / sd_pooled`` — the standard detectability
        index, which unlike the SNR divides by the *pooled* spread and so is pulled down
        by the signal arm's own large scatter. Reported alongside as the conservative
        companion.
      - **Counts above the floor** — the fraction of African names exceeding the English
        95th percentile, and (the most assumption-light statement) the fraction
        exceeding the English *maximum*, i.e. scoring worse than the worst English name.

    Honest limits: it assumes the English CER is pure instrument noise. That is
    plausible for common names but not proven — some English error could still be
    name-specific — so the max-based count is the robust fallback when the floor is
    near-degenerate (as it is here: English CER clusters at 0). Returns
    ``{floor_mean, floor_sd, floor_p95, floor_max, floor_n, signal_mean, signal_n,
    gap, snr, dprime, frac_above_p95, frac_above_max, frac_within_floor}``.
    """
    out = {"floor_mean": 0.0, "floor_sd": 0.0, "floor_p95": 0.0, "floor_max": 0.0,
           "floor_n": len(floor), "signal_mean": 0.0, "signal_n": len(signal),
           "gap": 0.0, "snr": 0.0, "dprime": 0.0, "frac_above_p95": 0.0,
           "frac_above_max": 0.0, "frac_within_floor": 0.0}
    if len(floor) < 2 or not signal:
        return out
    fm = mean(floor)
    fsd = stdev(floor)
    p95 = sample_quantile(floor, 0.95)
    fmax = max(floor)
    sm = mean(signal)
    gap = sm - fm
    out.update(floor_mean=fm, floor_sd=fsd, floor_p95=p95, floor_max=fmax,
               signal_mean=sm, gap=gap)
    out["snr"] = (gap / fsd) if fsd > 0 else math.inf
    pooled = stdev(signal + floor)
    out["dprime"] = (gap / pooled) if pooled > 0 else math.inf
    n = len(signal)
    out["frac_above_p95"] = sum(1 for x in signal if x > p95) / n
    out["frac_above_max"] = sum(1 for x in signal if x > fmax) / n
    out["frac_within_floor"] = sum(1 for x in signal if x <= p95) / n
    return out


def bland_altman(a: list[float], b: list[float]) -> dict:
    """Bland-Altman agreement between two paired measurements of the same thing.

    A correlation (as in `metric_robustness.py`, Spearman ρ ≈ 0.97 between CER and
    Jaro-Winkler distance) answers "do the two metrics *rank* names the same?" — it
    cannot say whether they *agree in value*, because a correlation is invariant to
    scale and offset. The Bland-Altman method-comparison plot answers the agreement
    question: for each item it takes the difference ``a − b`` and the mean
    ``(a + b) / 2``, then reports the **bias** (mean difference), the **95% limits of
    agreement** (bias ± 1.96·SD of the differences — the band within which most
    item-level disagreements fall), and the **proportional bias** (the correlation and
    slope of the difference on the mean, i.e. whether the two metrics drift apart as
    the values grow).

    Returns ``{bias, sd_diff, loa_lower, loa_upper, prop_bias_r, prop_bias_slope,
    within_loa, n}``. Needs at least two paired values; otherwise zeros.
    """
    out = {"bias": 0.0, "sd_diff": 0.0, "loa_lower": 0.0, "loa_upper": 0.0,
           "prop_bias_r": 0.0, "prop_bias_slope": 0.0, "within_loa": 0, "n": len(a)}
    if len(a) != len(b) or len(a) < 2:
        return out
    diff = [x - y for x, y in zip(a, b)]
    avg = [(x + y) / 2 for x, y in zip(a, b)]
    bias = mean(diff)
    sd = stdev(diff)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    out.update(bias=bias, sd_diff=sd, loa_lower=lo, loa_upper=hi,
               within_loa=sum(1 for d in diff if lo <= d <= hi))
    if stdev(avg) > 1e-12 and sd > 1e-12:
        r = _pearson(avg, diff)
        out["prop_bias_r"] = r
        out["prop_bias_slope"] = r * sd / stdev(avg)
    return out


def _pearson(a: list[float], b: list[float]) -> float:
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db) if da > 0 and db > 0 else 0.0


def _rank(values: list[float]) -> list[float]:
    return list(rankdata(values))


def partial_spearman(x: list[float], y: list[float],
                     controls: list[list[float]]) -> float:
    """Partial Spearman (rank) correlation of ``x`` and ``y`` holding ``controls`` fixed.

    The confound scripts (`length_confound.py`, `orthography_confound.py`) each rule
    out *one* alternative explanation at a time. This answers the joint question a
    reviewer asks next: does the origin→CER association survive adjusting for the
    measured confounds *simultaneously*? It ranks every variable (so the result is
    distribution-free, consistent with the repo's rank-based stance) and computes the
    partial correlation from the inverse of the rank-correlation matrix — the partial
    correlation of x and y given all the controls at once, ``-Ω_xy / sqrt(Ω_xx·Ω_yy)``
    where ``Ω`` is the precision (inverse-correlation) matrix.

    Returns the partial correlation in [-1, 1]. With no controls it is the ordinary
    Spearman correlation. Degenerate input (constant column, singular matrix) → 0.0.
    """
    import numpy as np
    cols = [_rank(x), _rank(y)] + [_rank(c) for c in controls]
    m = len(cols)
    corr = [[_pearson(cols[i], cols[j]) for j in range(m)] for i in range(m)]
    try:
        prec = np.linalg.inv(np.array(corr))
    except np.linalg.LinAlgError:
        return 0.0
    denom = math.sqrt(prec[0, 0] * prec[1, 1])
    if denom == 0 or not math.isfinite(denom):
        return 0.0
    return float(-prec[0, 1] / denom)


def partial_spearman_permutation(x: list[float], y: list[float],
                                 controls: list[list[float]], *,
                                 n_perm: int = 10000, seed: int = 0) -> dict:
    """Permutation test for a partial Spearman correlation (two-sided on |r|).

    Under the null that ``x`` is unrelated to ``y`` once the controls are accounted
    for, ``x`` is exchangeable: it is shuffled ``n_perm`` times (the controls and y
    stay aligned) and we count how often a permuted ``|partial r|`` is at least as
    large as the observed one. ``(b+1)/(m+1)`` correction. Seeded → reproducible.
    Returns ``{r, p, n_perm}``.
    """
    obs = partial_spearman(x, y, controls)
    if len(x) < 3:
        return {"r": obs, "p": 1.0, "n_perm": 0}
    xs = list(x)
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_perm):
        rng.shuffle(xs)
        if abs(partial_spearman(xs, y, controls)) >= abs(obs) - 1e-12:
            at_least += 1
    return {"r": obs, "p": (at_least + 1) / (n_perm + 1), "n_perm": n_perm}


def beta_binomial_recovery(rec_worse: int, n_worse: int, rec_better: int,
                           n_better: int, *, n_draws: int = 50000,
                           seed: int = 0) -> dict:
    """Conjugate Beta-Binomial posterior for a recovery-rate gap between two groups.

    The recovery gap already has frequentist intervals — Wilson per group and the
    Newcombe difference CI (`fairness_metrics.py`, `error_taxonomy.py`). This is the
    Bayesian counterpart on the *proportions* (the Bayesian-bootstrap in
    `bayesian_gap.py` targets the continuous CER gap instead). With a flat
    ``Beta(1, 1)`` prior, each group's recovery rate has a conjugate ``Beta(rec + 1,
    n − rec + 1)`` posterior; sampling both gives posteriors for the **gap**
    (``p_better − p_worse``), the **rate ratio** (``p_worse / p_better``) and the
    direct probability ``P(p_worse < p_better)`` — a statement a confidence interval
    cannot make.

    ``worse`` is the disadvantaged group (African), ``better`` the reference
    (English). Seeded → reproducible. Returns ``{p_worse_mean, p_better_mean,
    gap_mean, gap_lo, gap_hi, ratio_mean, ratio_lo, ratio_hi, prob_worse_lower,
    n_draws}`` (95% equal-tailed credible intervals).
    """
    rng = random.Random(seed)
    pw = [rng.betavariate(rec_worse + 1, n_worse - rec_worse + 1)
          for _ in range(n_draws)]
    pb = [rng.betavariate(rec_better + 1, n_better - rec_better + 1)
          for _ in range(n_draws)]
    gaps = sorted(b - w for w, b in zip(pw, pb))
    ratios = sorted((w / b) if b > 0 else float("inf") for w, b in zip(pw, pb))

    def _ci(sorted_draws):
        lo = sorted_draws[int(0.025 * len(sorted_draws))]
        hi = sorted_draws[int(0.975 * len(sorted_draws))]
        return lo, hi

    gap_lo, gap_hi = _ci(gaps)
    ratio_lo, ratio_hi = _ci(ratios)
    return {"p_worse_mean": mean(pw), "p_better_mean": mean(pb),
            "gap_mean": mean(gaps), "gap_lo": gap_lo, "gap_hi": gap_hi,
            "ratio_mean": mean([r for r in ratios if math.isfinite(r)] or [0.0]),
            "ratio_lo": ratio_lo, "ratio_hi": ratio_hi,
            "prob_worse_lower": sum(1 for w, b in zip(pw, pb) if w < b) / n_draws,
            "n_draws": n_draws}


def overlapping_coefficient(a: list[float], b: list[float], *, bins: int = 20) -> float:
    """Overlapping coefficient (OVL): the shared area of the two histograms.

    The study's two-sample distances each read one *feature* of the separation: KS
    (`ecdf_ks.py`) the single point of maximum vertical gap between the CDFs, the
    1-Wasserstein distance (`wasserstein_gap.py`) the horizontal work to align them,
    Cliff's δ the pairwise dominance. OVL reads a different, directly interpretable
    one: ``∫ min(f_A, f_B)`` — the fraction of probability mass the two distributions
    *share*, from 1 (identical) to 0 (disjoint). Its complement ``1 − OVL`` is the
    separated mass.

    Estimated from normalized histograms on a shared range with ``bins`` equal-width
    bins: ``sum_k min(h_A[k], h_B[k])``. Like any density-overlap estimate it depends
    on the bin count, so callers should report a sweep (``overlap.py`` does); it is
    stable here for ``bins ≳ 12``. Returns 0.0 for an empty input. A *descriptive*
    separation measure, not a hypothesis test.
    """
    if not a or not b:
        return 0.0
    lo = min(min(a), min(b))
    hi = max(max(a), max(b))
    if hi <= lo:
        return 1.0

    def _hist(x):
        counts = [0] * bins
        for v in x:
            k = min(bins - 1, int((v - lo) / (hi - lo) * bins))
            counts[k] += 1
        return [c / len(x) for c in counts]

    ha, hb = _hist(a), _hist(b)
    return sum(min(x, y) for x, y in zip(ha, hb))


def cohens_u3(values: list[float], reference: list[float]) -> float:
    """Cohen's U3: the fraction of ``values`` above the *median* of ``reference``.

    A single, plain-language overlap statistic that complements OVL. Where Cliff's δ
    (and the probability of superiority) average dominance over *all* cross-pairs,
    U3 fixes one landmark — the reference (English) median — and asks what share of
    the other group lies above it. At U3 = 0.5 the groups are centred alike; here it
    reports directly how far the African distribution has shifted past the typical
    English name. Returns 0.0 for empty input.
    """
    if not values or not reference:
        return 0.0
    m = median(reference)
    return sum(1 for v in values if v > m) / len(values)


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> dict:
    """Fisher's exact test + odds ratio for a 2×2 table ``[[a, b], [c, d]]``.

    The recovery disparity already has large-sample treatments — Wilson/Newcombe
    intervals and a risk-ratio (`fairness_metrics.py`), a χ²-flavoured permutation
    elsewhere. But the committed recovery table has a **zero cell** (0 English names
    fail to recover), which is exactly where the normal/χ² approximations and the
    sample odds ratio (``a·d / b·c`` → infinite) break down. Fisher's exact test
    conditions on the margins and sums exact hypergeometric probabilities, so it needs
    no large-sample approximation and no non-empty-cell assumption.

    Rows are the two groups, columns the binary outcome; here
    ``[[recovered_ref, failed_ref], [recovered_worse, failed_worse]]``. Returns:

      - ``p_two_sided`` — sum of all tables (same margins) no more probable than the
        observed one (the conventional two-sided convention);
      - ``p_greater`` — one-sided probability of a table at least as extreme in the
        direction of the observed association;
      - ``odds_ratio`` — the **Haldane–Anscombe** estimate ``(a+½)(d+½)/((b+½)(c+½))``,
        a finite stand-in because the raw OR is infinite with the zero cell;
      - ``or_lo`` / ``or_hi`` — a Woolf (log-OR ± 1.96·SE) 95% interval on that
        corrected estimate — an *approximate companion*, not the exact conditional
        interval;
      - ``zero_cell`` — whether any cell is 0 (why the exact test is the right call).

    Pure ``math.comb``; deterministic.
    """
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    out = {"p_two_sided": 1.0, "p_greater": 1.0, "odds_ratio": float("inf"),
           "or_lo": 0.0, "or_hi": float("inf"),
           "zero_cell": min(a, b, c, d) == 0, "n": n}
    if n == 0 or r1 == 0 or c1 == 0 or r1 == n or c1 == n:
        return out

    def _p(k: int) -> float:
        return math.comb(r1, k) * math.comb(n - r1, c1 - k) / math.comb(n, c1)

    lo = max(0, c1 - (n - r1))
    hi = min(r1, c1)
    probs = {k: _p(k) for k in range(lo, hi + 1)}
    p_obs = probs[a]
    out["p_two_sided"] = min(1.0, sum(p for p in probs.values()
                                      if p <= p_obs * (1 + 1e-9)))
    # One-sided toward the observed direction: more of the association seen in cell a.
    expected = r1 * c1 / n
    if a >= expected:
        out["p_greater"] = sum(p for k, p in probs.items() if k >= a)
    else:
        out["p_greater"] = sum(p for k, p in probs.items() if k <= a)

    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    orr = (aa * dd) / (bb * cc)
    se = math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    out["odds_ratio"] = orr
    out["or_lo"] = math.exp(math.log(orr) - 1.96 * se)
    out["or_hi"] = math.exp(math.log(orr) + 1.96 * se)
    return out


def cramer_von_mises_2sample(a: list[float], b: list[float]) -> float:
    """Two-sample Cramér–von Mises statistic (Anderson 1962).

    The KS test (`ecdf_ks.py`) summarises the gap between the two CDFs by its *single*
    largest point. The quadratic EDF statistics instead *integrate* the squared gap
    over the whole support, so they use the entire curve and are more powerful against
    differences spread through the body of the distribution rather than concentrated at
    one point. This is the Cramér–von Mises member, in the exact closed form SciPy uses
    (``cramervonmises_2samp``): with combined midranks, ``U = n·Σ(r_i − i)² +
    m·Σ(s_j − j)²`` and ``T = U / (n·m·N) − (4·n·m − 1) / (6·N)`` where ``N = n + m``.

    Returns ``T`` (larger = more separated); 0.0 if either sample is empty. Pair with
    a permutation test for a p-value (:func:`cramer_von_mises_test`).
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    ranks = rankdata(list(a) + list(b))
    ra = sorted(ranks[:n])
    rb = sorted(ranks[n:])
    N = n + m
    u = (n * sum((ra[i] - (i + 1)) ** 2 for i in range(n))
         + m * sum((rb[j] - (j + 1)) ** 2 for j in range(m)))
    return u / (n * m * N) - (4 * n * m - 1) / (6 * N)


def anderson_darling_2sample(a: list[float], b: list[float]) -> float:
    """Two-sample Anderson–Darling statistic (Scholz–Stephens 1987, midrank A²akN).

    The tail-weighted cousin of Cramér–von Mises: it integrates the squared CDF gap
    with a ``1 / [H(1 − H)]`` weight that up-weights the two tails, so it is the more
    sensitive of the quadratic EDF statistics when the distributions differ most where
    the data are sparse. Returns the raw ``A²akN`` (the Scholz–Stephens k-sample
    statistic with the midrank tie correction, here k = 2); larger = more separated,
    ≈ its degrees of freedom under the null. Pair with a permutation test
    (:func:`anderson_darling_test`); the permutation p-value is invariant to the extra
    standardization SciPy's ``anderson_ksamp`` applies on top of this. 0.0 if either
    sample is empty.
    """
    if not a or not b:
        return 0.0
    samples = [list(a), list(b)]
    big_n = sum(len(s) for s in samples)
    values = sorted(set(a) | set(b))
    a2 = 0.0
    for s in samples:
        ni = len(s)
        total = 0.0
        m_ij = 0   # count in this sample ≤ current value
        b_j = 0    # count in pooled sample ≤ current value
        for z in values:
            l_j = sum(1 for ss in samples for v in ss if v == z)  # pooled multiplicity
            f_ij = sum(1 for v in s if v == z)
            m_ij += f_ij
            b_j += l_j
            ma = m_ij - f_ij / 2.0   # midrank count in sample
            ba = b_j - l_j / 2.0     # midrank count in pooled
            denom = ba * (big_n - ba) - big_n * l_j / 4.0
            if 0 < ba < big_n and denom != 0:
                total += l_j * (big_n * ma - ni * ba) ** 2 / denom
        a2 += total / ni
    return a2 * (big_n - 1) / (big_n * big_n)


def edf_permutation_test(a: list[float], b: list[float], stat, *,
                         n_perm: int = 10000, seed: int = 0) -> dict:
    """Permutation p-value for a two-sample EDF statistic ``stat(a, b)``.

    Under the null that the two samples come from one distribution, the group labels
    are exchangeable: pool, reshuffle ``n_perm`` times, and count how often a permuted
    statistic is at least as large as the observed one. ``(b+1)/(m+1)`` correction,
    seeded → reproducible. Returns ``{stat, p, n_perm}``.
    """
    obs = stat(a, b)
    pooled = list(a) + list(b)
    n = len(a)
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if stat(pooled[:n], pooled[n:]) >= obs - 1e-12:
            at_least += 1
    return {"stat": obs, "p": (at_least + 1) / (n_perm + 1), "n_perm": n_perm}


def cramer_von_mises_test(a: list[float], b: list[float], *,
                          n_perm: int = 10000, seed: int = 0) -> dict:
    """Cramér–von Mises two-sample statistic with a permutation p-value."""
    return edf_permutation_test(a, b, cramer_von_mises_2sample,
                                n_perm=n_perm, seed=seed)


def nonparametric_upper_tolerance(values: list[float], *, content: float = 0.90,
                                  confidence: float = 0.95) -> dict:
    """Distribution-free one-sided upper *tolerance* bound.

    A third kind of interval, distinct from the two the study already reports. A
    *confidence* interval bounds a population parameter (the mean gap, Cliff's δ); a
    *prediction* bound (`predictive_range.py`) bounds the **next single** observation.
    A *tolerance* bound makes a two-parameter statement about the population itself:
    "with ``confidence`` we cover at least a proportion ``content`` of the population,"
    the natural form of a deployment promise ("what CER ceiling holds for most names?").

    Distribution-free, from order statistics: the population fraction below the
    ``r``-th smallest value is ``Beta(r, n + 1 − r)``-distributed, so ``X_(r)`` is a
    valid upper tolerance bound iff ``P(Beta(r, n+1−r) ≥ content) ≥ confidence``. The
    *smallest* such ``r`` gives the tightest certifiable bound. If even the maximum
    (``r = n``) cannot reach the confidence, the sample is too small to certify this
    (content, confidence) distribution-free — ``certifiable=False``, ``bound=+inf``,
    and the confidence attainable at the maximum is reported. Returns ``{certifiable,
    rank, bound, achieved_confidence, content, confidence, n}``.
    """
    from scipy.stats import beta as _beta
    xs = sorted(values)
    n = len(xs)
    out = {"certifiable": False, "rank": n + 1, "bound": math.inf,
           "achieved_confidence": 0.0, "content": content,
           "confidence": confidence, "n": n}
    if n == 0:
        return out
    for r in range(1, n + 1):
        conf = 1.0 - float(_beta.cdf(content, r, n + 1 - r))
        if conf >= confidence:
            out.update(certifiable=True, rank=r, bound=xs[r - 1],
                       achieved_confidence=conf)
            return out
    out["achieved_confidence"] = 1.0 - float(_beta.cdf(content, n, 1))
    return out


def normal_upper_tolerance(values: list[float], *, content: float = 0.90,
                           confidence: float = 0.95) -> dict:
    """Parametric (normal) one-sided upper tolerance bound — companion to the above.

    The distribution-free bound needs a large sample to certify a high content level;
    a normal-model bound ``mean + k·sd`` always returns a finite value, at the cost of
    assuming normality (shaky for this skewed, bounded metric — read it as a rough
    companion, not the primary statement). Uses the Natrella large-sample approximation
    to the one-sided tolerance factor ``k``. Returns ``{bound, k, mean, sd, n}``; needs
    at least two values.
    """
    n = len(values)
    if n < 2:
        return {"bound": math.inf, "k": math.inf, "mean": 0.0, "sd": 0.0, "n": n}
    m, s = mean(values), stdev(values)
    zp = _NORMAL.inv_cdf(content)
    zg = _NORMAL.inv_cdf(confidence)
    a = 1 - zg ** 2 / (2 * (n - 1))
    b = zp ** 2 - zg ** 2 / n
    k = (zp + math.sqrt(max(zp ** 2 - a * b, 0.0))) / a
    return {"bound": m + k * s, "k": k, "mean": m, "sd": s, "n": n}


def anderson_darling_test(a: list[float], b: list[float], *,
                          n_perm: int = 10000, seed: int = 0) -> dict:
    """Anderson–Darling two-sample statistic with a permutation p-value."""
    return edf_permutation_test(a, b, anderson_darling_2sample,
                                n_perm=n_perm, seed=seed)


def fragility_index(a: int, b: int, c: int, d: int, *, alpha: float = 0.05) -> dict:
    """Fragility index of a significant 2×2 result (Walsh et al. 2014).

    How many individual outcomes would have to be reclassified before a significant
    association (Fisher's exact, two-sided) is no longer significant at ``alpha``? The
    index is that minimum count — a concrete, sample-size-aware restatement of
    robustness ("how many names from the edge of significance?"). Each flip keeps a
    row's total fixed (moves one subject between the two outcome columns) and pushes the
    table toward the null; both rows' toward-null directions are searched and the
    smaller count is returned.

    Table ``[[a, b], [c, d]]`` with rows = groups, columns = outcome (here
    ``[[recovered_ref, failed_ref], [recovered_worse, failed_worse]]``). Returns
    ``{start_p, index, direction, end_p, index_reference, index_worse}`` where
    ``direction`` names the cheaper path and ``index`` its flip count, while
    ``index_reference`` / ``index_worse`` give both paths' counts for transparency
    (``None`` if a path cannot reach ``alpha``). If the result is already
    non-significant, ``index = 0``.

    Honest caveat (documented in the literature): the fragility index is strongly
    correlated with the p-value and the sample size, so it is an intuitive robustness
    *illustration*, not independent evidence beyond the exact test itself.
    """
    start_p = fisher_exact_2x2(a, b, c, d)["p_two_sided"]
    if start_p >= alpha:
        return {"start_p": start_p, "index": 0, "direction": "none", "end_p": start_p,
                "index_reference": 0, "index_worse": 0}

    def _walk(a0, b0, c0, d0, step):
        """Flip one subject per step toward the null until p ≥ alpha."""
        aa, bb, cc, dd = a0, b0, c0, d0
        for k in range(1, (a0 + b0 + c0 + d0) + 1):
            aa, bb, cc, dd = step(aa, bb, cc, dd)
            if min(aa, bb, cc, dd) < 0:
                return None, None
            p = fisher_exact_2x2(aa, bb, cc, dd)["p_two_sided"]
            if p >= alpha:
                return k, p
        return None, None

    # Toward null: reference group recovers less (a→a-1,b→b+1), or worse group recovers
    # more (c→c+1,d→d-1).
    k_ref, p_ref = _walk(a, b, c, d, lambda a, b, c, d: (a - 1, b + 1, c, d))
    k_worse, p_worse = _walk(a, b, c, d, lambda a, b, c, d: (a, b, c + 1, d - 1))

    base = {"start_p": start_p, "index_reference": k_ref, "index_worse": k_worse}
    candidates = [(k, p, name) for k, p, name in
                  ((k_ref, p_ref, "reference_failures"),
                   (k_worse, p_worse, "worse_recoveries")) if k is not None]
    if not candidates:
        return {**base, "index": None, "direction": "none", "end_p": None}
    k, p, name = min(candidates, key=lambda t: t[0])
    return {**base, "index": k, "direction": name, "end_p": p}


def e_value(rr: float) -> float:
    """E-value for an observed risk ratio (VanderWeele & Ding 2017).

    A sensitivity analysis for unmeasured confounding: the minimum strength of
    association (on the risk-ratio scale) that an unmeasured confounder would need to
    have with *both* the exposure (name origin) and the outcome (mispronunciation), to
    fully explain away an observed association of ``rr``. Larger E-value ⇒ only a
    stronger (less plausible) hidden confounder could nullify the finding.

    ``E = RR* + sqrt(RR*·(RR* − 1))`` where ``RR* = max(rr, 1/rr) ≥ 1`` (protective and
    harmful ratios are symmetric on this scale). ``rr = 1`` → E = 1 (no association to
    explain). Non-positive or non-finite ``rr`` → +inf.
    """
    if not math.isfinite(rr) or rr <= 0:
        return math.inf
    r = max(rr, 1.0 / rr)
    return r + math.sqrt(r * (r - 1.0))


def smd_to_risk_ratio(d: float) -> float:
    """Approximate risk ratio from a standardized mean difference (VanderWeele-Ding).

    The E-value is defined on the risk-ratio scale; for a continuous outcome a
    standardized mean difference ``d`` (Cohen's d / Hedges' g) maps to an approximate
    RR via ``exp(0.91·|d|)`` (the logistic approximation used in VanderWeele & Ding
    2017). Lets a continuous effect size feed :func:`e_value` without dichotomizing the
    outcome — needed here because the recovery risk ratio has an empty English-failure
    cell and is formally infinite.
    """
    return math.exp(0.91 * abs(d))


def brunner_munzel(x: list[float], y: list[float]) -> dict:
    """Brunner–Munzel test: the generalized Wilcoxon that allows unequal shapes.

    The headline uses the **Mann-Whitney U** test, whose null hypothesis is that the
    two samples come from the *same* distribution — exchangeable labels. That is a
    strong assumption here: the English CER is a near-degenerate spike (SD ≈ 0.025)
    while the African CER is broadly spread (SD ≈ 0.33), a ~13× scale difference, so
    the groups plainly differ in shape, not only location, even if they were
    "equivalent". Under such heteroscedasticity the Mann-Whitney p-value can be
    miscalibrated. The **Brunner–Munzel** test (Brunner & Munzel 2000) targets the same
    estimand — the relative effect ``p = P(X > Y) + ½·P(X = Y)`` — but with a variance
    estimate that is valid **without** assuming equal distributions, and a
    Satterthwaite-style ``t`` reference. It is the assumption-appropriate version of the
    headline rank test, and the relative effect it estimates is exactly the probability
    of superiority (`probability_of_superiority`), now with a heteroscedasticity-robust
    confidence interval.

    ``x`` is the focal group (African), ``y`` the reference (English). The statistic and
    p-values follow SciPy's ``brunnermunzel`` convention (``p_greater`` is the one-sided
    test that ``x`` tends to exceed ``y``). Returns ``{statistic, df, p_two_sided,
    p_greater, p_less, relative_effect, se, ci_lo, ci_hi, n_x, n_y}``. Needs ≥ 2 per
    group with non-degenerate placement variance; otherwise zeros.
    """
    from scipy.stats import t as _t
    nx, ny = len(x), len(y)
    out = {"statistic": 0.0, "df": 0.0, "p_two_sided": 1.0, "p_greater": 1.0,
           "p_less": 1.0, "relative_effect": 0.5, "se": 0.0, "ci_lo": 0.0,
           "ci_hi": 1.0, "n_x": nx, "n_y": ny}
    if nx < 2 or ny < 2:
        return out
    n = nx + ny
    rc = rankdata(list(x) + list(y))
    rcx, rcy = rc[:nx], rc[nx:]
    rx, ry = rankdata(list(x)), rankdata(list(y))
    rcx_m, rcy_m = sum(rcx) / nx, sum(rcy) / ny
    rx_m, ry_m = sum(rx) / nx, sum(ry) / ny
    sx = sum((rcx[i] - rx[i] - rcx_m + rx_m) ** 2 for i in range(nx)) / (nx - 1)
    sy = sum((rcy[j] - ry[j] - rcy_m + ry_m) ** 2 for j in range(ny)) / (ny - 1)
    pooled = nx * sx + ny * sy
    if pooled <= 0:
        return out
    w = nx * ny * (rcy_m - rcx_m) / (n * math.sqrt(pooled))
    df = pooled ** 2 / ((nx * sx) ** 2 / (nx - 1) + (ny * sy) ** 2 / (ny - 1))
    p_hat = (rcx_m - (nx + 1) / 2) / ny          # P(X > Y) + ½·P(X = Y)
    se = math.sqrt(pooled) / (nx * ny)
    tcrit = _t.ppf(0.975, df)
    out.update(statistic=w, df=df,
               p_two_sided=2 * _t.cdf(-abs(w), df),
               p_greater=float(_t.cdf(w, df)),     # x stochastically greater than y
               p_less=float(_t.sf(w, df)),
               relative_effect=p_hat, se=se,
               ci_lo=max(0.0, p_hat - tcrit * se),
               ci_hi=min(1.0, p_hat + tcrit * se))
    return out


def energy_distance_test(a: list[float], b: list[float], *,
                         n_perm: int = 10000, seed: int = 0) -> dict:
    """Two-sample **energy-distance** test (Székely & Rizzo) with a permutation p.

    The energy distance is a whole-distribution discrepancy built from pairwise
    absolute differences: ``E = 2·E|X−Y| − E|X−X'| − E|Y−Y'|`` (SciPy returns its
    square root). Unlike the Kolmogorov-Smirnov D (a single worst-case gap between
    the CDFs) it integrates the difference over the whole line, and unlike the
    1-Wasserstein distance (``wasserstein_gap.py``) it weights by pairwise
    distances rather than the ∫|F−G|, so it is a genuinely different member of the
    distributional-distance family. It is zero iff the two distributions are equal.

    The statistic is ``scipy.stats.energy_distance(a, b)``; the p-value is a seeded
    label-permutation test (how often a reshuffled energy distance is at least the
    observed one), with the standard ``(b+1)/(n+1)`` correction so it is never
    exactly zero. Returns ``{statistic, p, n_perm}``. Needs ≥ 2 per group.
    """
    from scipy.stats import energy_distance
    if len(a) < 2 or len(b) < 2:
        return {"statistic": 0.0, "p": 1.0, "n_perm": 0}
    obs = float(energy_distance(a, b))
    pool = list(a) + list(b)
    n_a = len(a)
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if float(energy_distance(pool[:n_a], pool[n_a:])) >= obs:
            at_least += 1
    return {"statistic": obs, "p": (at_least + 1) / (n_perm + 1), "n_perm": n_perm}


def moods_median_test(a: list[float], b: list[float]) -> dict:
    """**Mood's median test**: do the two groups share a common median?

    A classic distribution-free test that targets the **median** specifically
    (not the mean, and not the rank-shift of Mann-Whitney / Brunner–Munzel): it
    pools the two samples, finds the grand median, and asks — with a chi-square
    test on the resulting 2×2 count table — whether each group splits
    above/at-or-below the grand median in the same proportion. It assumes nothing
    about shape, which matters here because the two CER distributions differ so
    much in spread.

    Wraps ``scipy.stats.median_test`` (Yates-corrected by default). Returns
    ``{statistic, p, grand_median, a_above, a_at_or_below, b_above,
    b_at_or_below}``. Returns a safe non-significant default when a group is
    empty or the split is degenerate (every value on one side of the median).
    """
    from scipy.stats import median_test
    out = {"statistic": 0.0, "p": 1.0, "grand_median": 0.0,
           "a_above": 0, "a_at_or_below": len(a),
           "b_above": 0, "b_at_or_below": len(b)}
    if len(a) < 1 or len(b) < 1:
        return out
    try:
        stat, p, grand, table = median_test(a, b)
    except ValueError:
        return out                       # degenerate split (all on one side)
    out.update(statistic=float(stat), p=float(p), grand_median=float(grand),
               a_above=int(table[0][0]), a_at_or_below=int(table[1][0]),
               b_above=int(table[0][1]), b_at_or_below=int(table[1][1]))
    return out


def fligner_killeen_test(a: list[float], b: list[float]) -> dict:
    """**Fligner–Killeen** test of equal scale (spread), rank-based and robust.

    ``dispersion.py`` already establishes that the African CER spreads far more
    than the English CER with a permutation **Brown–Forsythe** test (absolute
    deviations from the group median). Brown–Forsythe is robust, but a reviewer
    can still ask whether *its* choice — a Levene-family mean of absolute
    deviations — drives the result. The Fligner–Killeen test is the most
    distribution-robust of the classical scale tests: it ranks the absolute
    deviations from each group's median, maps the ranks through a normal score,
    and compares the scores' group means with a chi-square. It is the standard
    recommendation under non-normality, so agreement with Brown–Forsythe shows the
    spread difference is not an artefact of one scale test's internals.

    Wraps ``scipy.stats.fligner``. Returns ``{statistic, p}``. Needs ≥ 2 per group.
    """
    from scipy.stats import fligner
    if len(a) < 2 or len(b) < 2:
        return {"statistic": 0.0, "p": 1.0}
    stat, p = fligner(a, b)
    return {"statistic": float(stat), "p": float(p)}


def point_biserial(binary: list[int], values: list[float]) -> dict:
    """**Point-biserial correlation** between a 0/1 group indicator and a value.

    The point-biserial r is the Pearson correlation when one variable is a binary
    label — here ``1`` = African-origin, ``0`` = English — and the other is the
    continuous CER. It puts the effect on the familiar correlation scale [−1, 1],
    and ``r²`` is the share of raw CER *variance* that group membership explains.

    It is a parametric, value-scale companion to the repo's rank measures: it is a
    monotone transform of Hedges' g (``standardized_effect.py``), so it is **not**
    independent evidence — it restates the same mean difference as a correlation and
    a variance-explained fraction, the units a reader from the regression tradition
    expects. Because it is Pearson-based it is sensitive to the skew/outliers that
    motivate the rank tests, so the distribution-free effect sizes stay primary.

    Wraps ``scipy.stats.pointbiserialr``. Returns ``{r, r_squared, p, n}``.
    """
    from scipy.stats import pointbiserialr
    n = len(values)
    if n < 3 or len(set(binary)) < 2:
        return {"r": 0.0, "r_squared": 0.0, "p": 1.0, "n": n}
    r, p = pointbiserialr(binary, values)
    return {"r": float(r), "r_squared": float(r) ** 2, "p": float(p), "n": n}


def absolute_risk_translation(rec_focal: int, n_focal: int,
                              rec_ref: int, n_ref: int) -> dict:
    """Absolute-risk view of a recovery 2×2: risk difference, NNE, PAF.

    The recovery gap is usually read as an odds ratio (``fisher_recovery.py``) or a
    four-fifths ratio (``fairness_metrics.py``) — both *relative* measures. This is
    the *absolute*, public-health translation, on the **failure** (non-recovery)
    outcome, with the focal group = African (exposed) and the reference = English
    (unexposed):

    - **risk difference** (absolute risk increase) ``ARI = fail_focal − fail_ref``;
    - **number needed to expose** ``NNE = 1 / ARI`` — how many names moved from the
      reference to the focal group produce, on average, one extra failure;
    - **population attributable fraction** ``PAF = (fail_overall − fail_ref) /
      fail_overall`` — the share of all observed failures attributable to being in
      the focal group, under the counterfactual that everyone had the reference rate.

    Because the English (reference) failure cell is often zero here, PAF can be
    exactly 1.0 (every failure is an African name) and NNE rests on a zero cell, so a
    **Haldane-style continuity-corrected** companion is also returned
    (``fail_ref`` → ``0.5/(n_ref+1)``). Returns ``{fail_focal, fail_ref,
    risk_difference, nne, paf, fail_ref_cc, paf_cc, nne_cc, ref_failures_zero}``.
    """
    out = {"fail_focal": 0.0, "fail_ref": 0.0, "risk_difference": 0.0,
           "nne": float("inf"), "paf": 0.0, "fail_ref_cc": 0.0, "paf_cc": 0.0,
           "nne_cc": float("inf"), "ref_failures_zero": False}
    if n_focal < 1 or n_ref < 1:
        return out
    fail_focal = (n_focal - rec_focal) / n_focal
    fail_ref = (n_ref - rec_ref) / n_ref
    ari = fail_focal - fail_ref
    fail_overall = ((n_focal - rec_focal) + (n_ref - rec_ref)) / (n_focal + n_ref)
    fail_ref_cc = 0.5 / (n_ref + 1)                  # Haldane-style zero-cell nudge
    out.update(
        fail_focal=fail_focal, fail_ref=fail_ref, risk_difference=ari,
        nne=(1.0 / ari) if ari > 0 else float("inf"),
        paf=((fail_overall - fail_ref) / fail_overall) if fail_overall > 0 else 0.0,
        fail_ref_cc=fail_ref_cc,
        paf_cc=((fail_overall - fail_ref_cc) / fail_overall) if fail_overall > 0 else 0.0,
        nne_cc=(1.0 / (fail_focal - fail_ref_cc)) if (fail_focal - fail_ref_cc) > 0
        else float("inf"),
        ref_failures_zero=(n_ref - rec_ref) == 0)
    return out


def kuiper_two_sample(a: list[float], b: list[float]) -> dict:
    """Two-sample **Kuiper test**: ``V = D⁺ + D⁻``, the rotation-invariant EDF stat.

    Kuiper's statistic splits the Kolmogorov-Smirnov distance into its two
    one-sided pieces — ``D⁺ = max(F_a − F_b)`` and ``D⁻ = max(F_b − F_a)`` — and
    sums them. Where KS reports only the single largest gap (whichever direction),
    Kuiper weights the whole range equally and is in particular equally sensitive in
    both tails, which is why it is the EDF test of choice on cyclic/heavy-tailed
    data. It also certifies *direction*: if ``D⁺ = 0`` the first CDF never lies above
    the second anywhere — the separation is purely one-sided (the EDF counterpart of
    first-order stochastic dominance), and then ``V`` collapses to the KS ``D``.

    The asymptotic p-value uses Kuiper's series with the two-sample effective size
    ``n_e = n_a·n_b/(n_a+n_b)`` and Stephens' finite-size correction. Returns
    ``{statistic, d_plus, d_minus, p, n_a, n_b}``. Needs ≥ 1 per group.
    """
    import bisect
    out = {"statistic": 0.0, "d_plus": 0.0, "d_minus": 0.0, "p": 1.0,
           "n_a": len(a), "n_b": len(b)}
    if not a or not b:
        return out
    n_a, n_b = len(a), len(b)
    sa, sb = sorted(a), sorted(b)
    d_plus = d_minus = 0.0
    for v in sorted(set(sa + sb)):
        fa = bisect.bisect_right(sa, v) / n_a
        fb = bisect.bisect_right(sb, v) / n_b
        d_plus = max(d_plus, fa - fb)
        d_minus = max(d_minus, fb - fa)
    v_stat = d_plus + d_minus
    ne = n_a * n_b / (n_a + n_b)
    en = math.sqrt(ne)
    lam = (en + 0.155 + 0.24 / en) * v_stat
    if lam < 0.4:
        q = 1.0                          # series is ~1 for small lambda (incl. V=0)
    else:
        q = 0.0
        for j in range(1, 101):
            t = (j * lam) ** 2
            q += 2 * (4 * t - 1) * math.exp(-2 * t)
    out.update(statistic=v_stat, d_plus=d_plus, d_minus=d_minus,
               p=min(max(q, 0.0), 1.0), n_a=n_a, n_b=n_b)
    return out


def normality_report(values: list[float]) -> dict:
    """Formally test a sample against the normal distribution.

    The whole repo prefers rank/permutation methods on the stated grounds that
    CER is skewed and bounded — "the normality assumption of a t-test does not
    hold". This turns that assertion into a test rather than an eyeball claim:
    the **Shapiro–Wilk** test (the most powerful general normality test at these
    sample sizes) and **D'Agostino–Pearson's K²** (which combines skewness and
    kurtosis), alongside the raw sample **skewness** and **excess kurtosis**.

    Wraps ``scipy.stats`` (``shapiro``, ``normaltest``, ``skew``, ``kurtosis``).
    Returns ``{shapiro_w, shapiro_p, dagostino_k2, dagostino_p, skew, kurtosis,
    n}``. ``dagostino_*`` are ``None`` when ``n < 8`` (the test is undefined); a
    small p on either test rejects normality.
    """
    from scipy.stats import kurtosis, normaltest, shapiro, skew
    n = len(values)
    out = {"shapiro_w": None, "shapiro_p": None, "dagostino_k2": None,
           "dagostino_p": None, "skew": None, "kurtosis": None, "n": n}
    if n < 3:
        return out
    w, pw = shapiro(values)
    out.update(shapiro_w=float(w), shapiro_p=float(pw),
               skew=float(skew(values)), kurtosis=float(kurtosis(values)))
    if n >= 8:
        k2, pk = normaltest(values)
        out.update(dagostino_k2=float(k2), dagostino_p=float(pk))
    return out


def minimum_effect_test(african: list[float], english: list[float], *,
                        deltas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
                        n_boot: int = 10000, seed: int = 0) -> dict:
    """**Minimum-effect (relevance) test**: is the gap bigger than *trivial*?

    An ordinary significance test rejects "no gap" (gap = 0). That is a low bar —
    with enough data a negligible gap is "significant". A minimum-effect test
    raises the bar: for a pre-specified *trivial* magnitude ``δ`` it asks whether
    the gap **exceeds δ**, i.e. tests ``H0: gap ≤ δ`` against ``H1: gap > δ``. It is
    the mirror image of the equivalence (TOST) test in ``equivalence.py``, which
    asks the opposite (is the gap *within* ±δ?).

    Implemented as a seeded percentile bootstrap of the African−English mean CER
    gap: for each ``δ`` the one-sided p is the share of bootstrap gaps ≤ ``δ`` (with
    the ``(b+1)/(n+1)`` correction), and ``threshold_95`` is the 5th percentile of
    the bootstrap gaps — the largest trivial-magnitude the gap still clears at 95%
    one-sided confidence. Returns ``{observed_gap, threshold_95, p_by_delta,
    n_boot}``. Returns a safe default when either group is empty.
    """
    out = {"observed_gap": 0.0, "threshold_95": 0.0,
           "p_by_delta": {d: 1.0 for d in deltas}, "n_boot": 0}
    if not african or not english:
        return out
    n_a, n_e = len(african), len(english)
    rng = random.Random(seed)
    gaps = []
    for _ in range(n_boot):
        ma = sum(african[rng.randrange(n_a)] for _ in range(n_a)) / n_a
        me = sum(english[rng.randrange(n_e)] for _ in range(n_e)) / n_e
        gaps.append(ma - me)
    gaps.sort()
    p_by_delta = {d: (sum(1 for g in gaps if g <= d) + 1) / (n_boot + 1)
                  for d in deltas}
    out.update(observed_gap=mean(african) - mean(english),
               threshold_95=gaps[int(0.05 * n_boot)],
               p_by_delta=p_by_delta, n_boot=n_boot)
    return out


def hoover_index(values: list[float]) -> float:
    """The **Hoover (Robin Hood) index** of a set of non-negative magnitudes.

    A concentration measure that complements the Gini coefficient
    (``error_concentration.py``) with a directly interpretable one: the share of
    the total that would have to be **redistributed** from the above-mean units to
    the below-mean ones for every unit to carry an equal amount. It is the maximum
    vertical distance of the Lorenz curve from the line of equality,

        H = Σ|xᵢ − x̄| / (2·Σxᵢ),

    and ranges 0 (perfect equality) to →1 (all mass on one unit). Returns 0.0 when
    the total is zero or the sample is empty. Assumes ``values ≥ 0`` (CER is).
    """
    n = len(values)
    if n == 0:
        return 0.0
    total = sum(values)
    if total <= 0:
        return 0.0
    mu = total / n
    return sum(abs(x - mu) for x in values) / (2.0 * total)


def average_precision(scores: list[float], labels: list[int]) -> dict:
    """**Average precision** (area under the precision–recall curve).

    The precision–recall counterpart to ROC-AUC (``roc_origin.py``). Where ROC-AUC
    is insensitive to class imbalance, average precision is the metric of choice for
    detecting a **minority** class: it is the mean precision as the threshold sweeps
    from catching the top-scored item down to all positives, ``AP = Σ (Rₙ − Rₙ₋₁)·Pₙ``.
    Its no-skill baseline is the positive-class prevalence (not ROC's fixed 0.5), so
    the honest comparison is AP against that prevalence.

    ``scores`` is the ranking score (higher ⇒ more likely positive) and ``labels``
    are 0/1. Returns ``{average_precision, baseline, lift, n_pos, n}``, where
    ``baseline`` is the prevalence and ``lift = AP / baseline``. Returns a safe
    default when there are no positives or no samples.
    """
    n = len(labels)
    n_pos = sum(1 for y in labels if y)
    out = {"average_precision": 0.0, "baseline": 0.0, "lift": 0.0,
           "n_pos": n_pos, "n": n}
    if n == 0 or n_pos == 0:
        return out
    order = sorted(range(n), key=lambda i: -scores[i])
    tp = 0
    seen = 0
    ap = 0.0
    prev_recall = 0.0
    for i in order:
        seen += 1
        if labels[i]:
            tp += 1
        recall = tp / n_pos
        precision = tp / seen
        ap += precision * (recall - prev_recall)
        prev_recall = recall
    baseline = n_pos / n
    out.update(average_precision=ap, baseline=baseline,
               lift=ap / baseline if baseline > 0 else 0.0)
    return out


def matthews_phi_2x2(a: int, b: int, c: int, d: int) -> dict:
    """**Matthews correlation coefficient / φ coefficient** for a 2×2 table.

    For a 2×2 table ``[[a, b], [c, d]]`` the Matthews correlation coefficient and
    the Pearson φ coefficient are the same number:

        φ = (a·d − b·c) / √[(a+b)(c+d)(a+c)(b+d)],

    the correlation between the two binary variables, on [−1, 1]. It is the binary
    analogue of the point-biserial correlation, and — unlike the odds ratio, which
    runs to ∞ on this table's empty English-failure cell — it stays finite and
    well-defined when a margin cell is zero (only a zero *marginal total* makes it
    undefined). ``|φ|`` equals Cramér's V for a 2×2. Returns ``{phi, mcc, cramers_v}``
    (``mcc`` == ``phi``); returns zeros when any marginal total is zero.
    """
    denom_sq = (a + b) * (c + d) * (a + c) * (b + d)
    if denom_sq <= 0:
        return {"phi": 0.0, "mcc": 0.0, "cramers_v": 0.0}
    phi = (a * d - b * c) / math.sqrt(denom_sq)
    return {"phi": phi, "mcc": phi, "cramers_v": abs(phi)}


def cohens_h(p1: float, p2: float) -> dict:
    """**Cohen's h**: the effect size for a difference between two proportions.

    The arcsine (variance-stabilising) effect size for two rates:

        h = 2·arcsin(√p₁) − 2·arcsin(√p₂),

    with the convention small ≈ 0.2, medium ≈ 0.5, large ≈ 0.8 (Cohen 1988). Unlike
    the odds ratio or risk ratio it is well-behaved at the boundaries — a rate of
    exactly 1.0 maps to arcsin(1) = π/2 with no blow-up — which suits a recovery rate
    that sits at the 100% ceiling. It is the proportion analogue of Cohen's d.

    Returns ``{h, magnitude, phi1, phi2}`` where ``magnitude = |h|`` and ``phiᵢ`` are
    the arcsine-transformed rates. Rates are clamped to [0, 1].
    """
    def _t(p: float) -> float:
        p = min(1.0, max(0.0, p))
        return 2.0 * math.asin(math.sqrt(p))
    phi1, phi2 = _t(p1), _t(p2)
    h = phi1 - phi2
    return {"h": h, "magnitude": abs(h), "phi1": phi1, "phi2": phi2}


def _jeffreys_label(bf10: float) -> str:
    """Jeffreys' (1961) descriptive grade for a Bayes factor in favour of H1."""
    bf = bf10 if bf10 >= 1 else 1.0 / bf10
    if bf < 1:
        return "no evidence"
    if bf < 3:
        return "anecdotal"
    if bf < 10:
        return "moderate"
    if bf < 30:
        return "strong"
    if bf < 100:
        return "very strong"
    return "decisive"


def bayes_factor_2x2(a_rec: int, a_fail: int, b_rec: int, b_fail: int) -> dict:
    """**Bayes factor** for a 2×2 recovery table (two independent binomials).

    An *evidence ratio* rather than a posterior probability — the complement to the
    Bayesian posteriors in ``bayesian_recovery.py`` / ``bayesian_gap.py`` (which
    report P(gap > 0)). It compares two models of the recovery counts with uniform
    Beta(1, 1) priors:

    - **H1** — the two groups have *different* recovery rates (independent rates);
    - **H0** — the two groups share *one* recovery rate.

    Under independent-binomial sampling the shared binomial coefficients cancel, so
    the Bayes factor in favour of H1 has the closed form

        BF₁₀ = B(a_rec+1, a_fail+1)·B(b_rec+1, b_fail+1) / B(a_rec+b_rec+1, a_fail+b_fail+1)

    (``B`` the Beta function; computed via ``betaln`` for stability). Returns
    ``{bf10, ln_bf10, log10_bf10, interpretation}`` with Jeffreys' descriptive grade.
    Returns a neutral BF of 1 when a group is empty.
    """
    from scipy.special import betaln
    if (a_rec + a_fail) < 1 or (b_rec + b_fail) < 1:
        return {"bf10": 1.0, "ln_bf10": 0.0, "log10_bf10": 0.0,
                "interpretation": "no evidence"}
    ln_bf10 = (betaln(a_rec + 1, a_fail + 1) + betaln(b_rec + 1, b_fail + 1)
               - betaln(a_rec + b_rec + 1, a_fail + b_fail + 1))
    bf10 = math.exp(ln_bf10)
    return {"bf10": bf10, "ln_bf10": float(ln_bf10),
            "log10_bf10": float(ln_bf10 / math.log(10)),
            "interpretation": _jeffreys_label(bf10)}
