"""Tests for the fragility index of the recovery result."""
from ttsbench.stats import fisher_exact_2x2, fragility_index

from fragility import analyse, render_markdown


def test_already_nonsignificant_has_zero_index():
    out = fragility_index(10, 10, 9, 11)
    assert out["index"] == 0 and out["direction"] == "none"


def test_index_pushes_p_above_alpha():
    out = fragility_index(20, 0, 17, 43)
    assert out["index"] is not None and out["index"] > 0
    assert out["end_p"] >= 0.05
    assert out["start_p"] < 0.05


def test_one_fewer_flip_is_still_significant():
    # The index is minimal: flipping (index - 1) must leave p below alpha.
    out = fragility_index(20, 0, 17, 43)
    k = out["index"]  # cheaper path = reference failures (a-k, b+k)
    assert out["direction"] == "reference_failures"
    assert fisher_exact_2x2(20 - (k - 1), 0 + (k - 1), 17, 43)["p_two_sided"] < 0.05
    assert fisher_exact_2x2(20 - k, 0 + k, 17, 43)["p_two_sided"] >= 0.05


def test_both_direction_counts_reported():
    out = fragility_index(20, 0, 17, 43)
    assert out["index_reference"] is not None and out["index_worse"] is not None
    assert out["index"] == min(out["index_reference"], out["index_worse"])


def test_analyse_and_prose_on_committed_shape():
    rows = (
        [{"language": "english", "cer": 0.0, "exact_match": "1"} for _ in range(20)]
        + [{"language": "yoruba", "cer": 0.5, "exact_match": "0"} for _ in range(43)]
        + [{"language": "igbo", "cer": 0.05, "exact_match": "0"} for _ in range(17)]
    )
    res = analyse(rows)
    assert res["rec_english"] == 20 and res["rec_african"] == 17
    assert res["index"] == 9
    md = render_markdown(res)
    assert "fragility index" in md and "not a causal claim" in md
