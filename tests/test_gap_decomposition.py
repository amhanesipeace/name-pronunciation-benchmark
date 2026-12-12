"""Tests for the extensive/intensive margin decomposition."""
import pytest

from ttsbench.stats import margin_decomposition

from gap_decomposition import analyse, render_markdown


def test_channels_and_margins_reconstruct_the_gap():
    # worse: half fail at 0.8; better: all recovered at 0.0
    worse = [(0.8, False)] * 5 + [(0.0, True)] * 5
    better = [(0.0, True)] * 10
    r = margin_decomposition(worse, better)
    assert r["gap"] == pytest.approx(0.4)                       # mean worse = 0.4
    # ok + fail channels reconstruct the gap (residual ~ 0)
    assert r["residual"] == pytest.approx(0.0, abs=1e-12)
    assert r["fail_channel"] + r["ok_channel"] == pytest.approx(r["gap"])
    # extensive + intensive reconstruct the fail channel exactly
    assert r["extensive"] + r["intensive"] == pytest.approx(r["fail_channel"])


def test_degenerate_reference_halves_the_fail_channel():
    # better never fails -> symmetric split is 50/50 by construction
    worse = [(0.6, False)] * 4 + [(0.0, True)] * 6
    better = [(0.0, True)] * 10
    r = margin_decomposition(worse, better)
    assert r["better"]["p"] == 0.0
    assert r["extensive"] == pytest.approx(r["intensive"])


def test_genuine_split_when_reference_also_fails():
    # both groups fail sometimes, worse fails more and harder
    worse = [(0.8, False)] * 6 + [(0.0, True)] * 4
    better = [(0.4, False)] * 2 + [(0.0, True)] * 8
    r = margin_decomposition(worse, better)
    assert r["better"]["p"] > 0
    # extensive (fails more) and intensive (fails harder) both positive, not equal
    assert r["extensive"] > 0 and r["intensive"] > 0
    assert r["extensive"] != pytest.approx(r["intensive"])


def test_analyse_fail_channel_dominates_on_committed_shape():
    rows = (
        [{"name": f"E{i}", "language": "english", "cer": 0.0,
          "exact_match": "1"} for i in range(20)]
        + [{"name": f"A{i}", "language": "yoruba", "cer": 0.5,
            "exact_match": "0"} for i in range(40)]
        + [{"name": f"B{i}", "language": "igbo", "cer": 0.0,
            "exact_match": "1"} for i in range(20)]
    )
    res = analyse(rows)
    assert res["shares"]["fail_channel"] > 0.9
    md = render_markdown(res)
    assert "fail channel" in md and "both margins are" in md.lower()
