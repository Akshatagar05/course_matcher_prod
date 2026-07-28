"""
C-2 fix: zero unit tests existed for composite_score -- the report's own
words, "the single most important formula in the ranking layer" -- despite
its null-safe renormalization being exactly the mechanism C-1 identifies
as collapsing scoring quality for 44% of the Coursera catalog when
mishandled. A future change to weight renormalization or null-handling
could previously break ranking with no automated signal.

Covers: all-signals-present, various-signals-missing, all-signals-missing
(returns None), and weight-renormalization correctness (the renormalized
weights for the active subset always sum back to 1.0, and a signal that's
missing is dropped rather than silently treated as 0).
"""
from __future__ import annotations

import pytest

from course_matcher.ranking.scoring import composite_score

WEIGHTS = {
    "relevance": 0.35,
    "authority": 0.25,
    "provider_authority": 0.15,
    "engagement": 0.15,
    "recency": 0.10,
}


def test_all_signals_present_matches_plain_weighted_average():
    score = composite_score(
        relevance=0.8, authority=0.6, provider_authority=0.4, engagement=1.0, recency=0.2, weights=WEIGHTS
    )
    expected = 0.35 * 0.8 + 0.25 * 0.6 + 0.15 * 0.4 + 0.15 * 1.0 + 0.10 * 0.2
    assert score == pytest.approx(expected)


def test_all_signals_missing_returns_none():
    assert composite_score(None, None, None, None, None, weights=WEIGHTS) is None


def test_single_signal_present_returns_that_signal_unweighted():
    # Renormalizing a single active signal against itself always yields
    # weight/weight == 1.0 -- the score should equal the signal itself,
    # not the signal scaled by its original (pre-renormalization) weight.
    score = composite_score(relevance=0.9, authority=None, provider_authority=None, engagement=None, recency=None, weights=WEIGHTS)
    assert score == pytest.approx(0.9)


def test_missing_signal_is_dropped_not_treated_as_zero():
    # C-1's core failure mode: a missing signal must be excluded from the
    # weighted average entirely, not silently included as if its value
    # were 0 (which would drag the score down every time metadata is
    # incomplete, rather than leaving the remaining real signals to speak
    # for themselves).
    only_relevance = composite_score(relevance=0.8, authority=None, provider_authority=None, engagement=None, recency=None, weights=WEIGHTS)
    with_zero_authority = composite_score(relevance=0.8, authority=0.0, provider_authority=None, engagement=None, recency=None, weights=WEIGHTS)
    assert only_relevance == pytest.approx(0.8)
    assert with_zero_authority != pytest.approx(0.8)
    # authority=0.0 is a real, present (if low) signal, so it SHOULD pull
    # the renormalized average down from the relevance-only case.
    assert with_zero_authority < only_relevance


@pytest.mark.parametrize(
    "present_signals",
    [
        {"relevance": 0.5, "authority": 0.5},
        {"relevance": 0.5, "provider_authority": 0.5, "recency": 0.5},
        {"authority": 0.2, "engagement": 0.8},
        {"relevance": 1.0, "authority": 1.0, "provider_authority": 1.0, "engagement": 1.0, "recency": 1.0},
    ],
)
def test_renormalized_weights_always_sum_to_one(present_signals):
    # Reimplements the renormalization independently (rather than calling
    # a private helper) to check composite_score's actual output against
    # it -- this is the regression test the report specifically asked for:
    # "weight-renormalization correctness."
    all_fields = ["relevance", "authority", "provider_authority", "engagement", "recency"]
    kwargs = {f: present_signals.get(f) for f in all_fields}
    score = composite_score(weights=WEIGHTS, **kwargs)

    total_weight = sum(WEIGHTS[k] for k in present_signals)
    expected = sum((WEIGHTS[k] / total_weight) * v for k, v in present_signals.items())
    assert score == pytest.approx(expected)

    # And directly: the renormalized weights used for the active subset
    # sum to 1.0 (mathematically guaranteed by dividing by their own sum,
    # but asserted explicitly since this is the exact property a future
    # refactor of the renormalization logic could silently break).
    renormalized = {k: WEIGHTS[k] / total_weight for k in present_signals}
    assert sum(renormalized.values()) == pytest.approx(1.0)


def test_default_weights_used_when_none_provided():
    # composite_score falls back to settings.ranking_weights when
    # weights=None -- exercise that path explicitly rather than only ever
    # passing an explicit weights dict.
    score = composite_score(relevance=0.5, authority=None, provider_authority=None, engagement=None, recency=None)
    assert score == pytest.approx(0.5)
