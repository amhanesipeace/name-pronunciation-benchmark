"""Tests for the prose-vs-data claims audit.

The committed documents must agree with the committed scores, and the audit must
fire when either the prose or the data drifts. The point of the module is to turn
a silent disagreement between the writeup and the numbers into a failing test, so
both failure directions are exercised here.
"""
from pathlib import Path

import pytest

from claims_audit import (CLAIMS, Claim, audit, check_claims, compute_values)

ROOT = Path(__file__).resolve().parent.parent


def test_committed_prose_matches_the_data():
    problems = audit(ROOT)
    assert problems == [], "prose has drifted from the scores:\n" + "\n".join(problems)


def test_every_claim_has_at_least_one_check():
    for c in CLAIMS:
        assert c.checks, f"claim {c.label!r} audits no number"


def test_compute_values_covers_every_key_the_claims_use():
    vals = compute_values(ROOT)
    for c in CLAIMS:
        for key, _ in c.checks:
            assert key in vals, f"{c.label!r} references missing value {key!r}"


def test_audit_catches_number_drift():
    # The phrase says 0.37, but the recomputed value now says 0.50 -> must fail.
    claim = Claim("D.md", "African CER 0.37", [("x", ".2f")], "drift")
    problems = check_claims([claim], {"x": 0.50}, {"D.md": "African CER 0.37"})
    assert len(problems) == 1
    assert "prose and data disagree" in problems[0]
    assert "x=0.5000" in problems[0]


def test_audit_catches_a_matching_number_that_is_not_in_the_doc():
    # Value renders into the phrase, but the phrase is absent from the document.
    claim = Claim("D.md", "gap +0.36", [("x", "+.2f")], "missing phrase")
    problems = check_claims([claim], {"x": 0.363}, {"D.md": "something else"})
    assert len(problems) == 1
    assert "no longer present" in problems[0]


def test_audit_passes_when_number_and_phrase_both_hold():
    claim = Claim("D.md", "gap +0.36", [("x", "+.2f")], "ok")
    problems = check_claims([claim], {"x": 0.363}, {"D.md": "the gap +0.36 is real"})
    assert problems == []


def test_matching_is_whitespace_and_minus_insensitive():
    # ASCII "-0.07" computed vs Unicode-minus "−0.07" in a rewrapped phrase.
    claim = Claim("D.md", "pooled\n   [−0.07, +0.92]",
                  [("lo", "+.2f"), ("hi", "+.2f")], "unicode")
    text = "the pooled [−0.07,     +0.92] interval"
    problems = check_claims([claim], {"lo": -0.0678, "hi": 0.9202}, {"D.md": text})
    assert problems == []


def test_unknown_value_key_is_reported():
    claim = Claim("D.md", "whatever 1.00", [("nope", ".2f")], "bad key")
    problems = check_claims([claim], {"x": 1.0}, {"D.md": "whatever 1.00"})
    assert any("unknown value key" in p for p in problems)
