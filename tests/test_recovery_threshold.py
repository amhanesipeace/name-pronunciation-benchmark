"""Tests for the recovery-threshold robustness sweep."""
from pathlib import Path

import pytest

from recovery_threshold import DEFAULT_THRESHOLDS, render_figure, sweep

ROOT = Path(__file__).resolve().parent.parent


def _rows(spec):
    """spec: list of (language, cer, exact) -> score-row dicts."""
    return [{"name": f"n{i}", "language": lang, "cer": str(cer),
             "exact_match": "1" if ex else "0", "transcription": "x"}
            for i, (lang, cer, ex) in enumerate(spec)]


def test_sweep_reports_gap_and_ci_at_each_threshold():
    # English all exact (recovered at any cutoff); African all badly wrong.
    rows = _rows([("english", 0.0, True)] * 5 + [("yoruba", 0.9, False)] * 5)
    out = sweep(rows, thresholds=[0.1, 0.2])
    assert [r["threshold"] for r in out] == [0.1, 0.2]
    for r in out:
        assert r["english_rate"] == 1.0 and r["african_rate"] == 0.0
        assert r["gap"] == pytest.approx(1.0)
        assert r["gap_lo"] > 0.0            # CI excludes zero


def test_loosening_the_cutoff_does_not_shrink_african_recovery():
    # One African name at CER 0.3: recovered only once the cutoff reaches it.
    rows = _rows([("english", 0.0, True)] * 2 +
                 [("igbo", 0.3, False), ("igbo", 0.9, False)])
    out = sweep(rows, thresholds=[0.2, 0.35])
    rates = [r["african_rate"] for r in out]
    assert rates[0] == 0.0 and rates[1] == 0.5     # monotonic non-decreasing
    assert out[0]["gap"] > out[1]["gap"]           # gap narrows as bar loosens


def test_committed_run_gap_excludes_zero_across_all_thresholds():
    run = ROOT / "outputs" / "scores.csv"
    if not run.exists():
        pytest.skip("committed outputs not present")
    import csv
    rows = list(csv.DictReader(open(run, encoding="utf-8")))
    out = sweep(rows, thresholds=DEFAULT_THRESHOLDS)
    # The whole point of the robustness check: the gap is real at every cutoff.
    assert all(r["gap_lo"] > 0 for r in out)
    # And the default 0.15 reproduces the documented ~72-point gap.
    default = next(r for r in out if abs(r["threshold"] - 0.15) < 1e-9)
    assert default["gap"] == pytest.approx(0.717, abs=0.01)


def test_render_figure_writes_png(tmp_path):
    rows = _rows([("english", 0.0, True)] * 3 + [("hausa", 0.5, False)] * 3)
    out = render_figure(sweep(rows, thresholds=[0.1, 0.2, 0.3]), tmp_path / "t.png")
    assert out.exists() and out.stat().st_size > 0
