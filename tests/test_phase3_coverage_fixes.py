"""
Regression tests for the Phase 3 coverage-starvation fixes
(course_matcher_prod / course_matcher_phase3_providers).

Bug summary (see candidate_gen.select_rescue_candidates and
pipeline/run.py for the full narrative):

CR-1: coverage_rescue was strictly COUNT-gated -- once a node's
confident+pending candidate count reached coverage_rescue_min_courses,
every other remaining (non-suspected) candidate for that node was
dropped without ever comparing its score to what was already counted.
A genuinely strong course could lose its only shot at Tier-3
verification to a weaker course purely because the weaker one happened
to be processed first. This is the exact mechanism that caused a real
Andrew Ng "Supervised Machine Learning" course (clear NumPy / scikit-
learn / Python signal, final_score 0.435) to receive zero mapping rows
forever, despite scoring higher than pending candidates already
"filling" its target node.

CR-2: top_k_candidates=8 against a taxonomy of ~2,400+ nodes pruned
most nodes out of every course's candidate list before any threshold
was even applied.

CR-3: mark_courses_matched() used to stamp last_matched_* for EVERY
stale course processed in a run, even ones that ended up with zero
mapping rows -- permanently excluding them from ever being
re-evaluated by Tier 1/2/3 on a future run.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_matcher.config import settings
from course_matcher.matching.candidate_gen import Candidate, select_rescue_candidates


def _cand(course_id: str, score: float) -> Candidate:
    return Candidate(
        course_id=course_id, role_id="r1", role_name="Role", skill_id="s1", skill_name="Skill",
        cosine=score, keyword_overlap=score, final_score=score,
    )


class TestSelectRescueCandidatesFloorFilling:
    """The old, count-gated behavior must still work unchanged when a
    node is genuinely short of coverage -- quality_topup only adds a
    second pass on top of this, it doesn't replace it."""

    def test_fills_up_to_min_courses_from_remaining_pool(self):
        key = ("r1", "s1")
        remaining = {key: [_cand("a", 0.40), _cand("b", 0.30), _cand("c", 0.20)]}
        rescued = select_rescue_candidates(
            node_keys={key}, confident_counts={}, pending_by_node={},
            remaining_by_node=remaining, min_courses=2, quality_topup=0,
        )
        assert {c.course_id for c in rescued} == {"a", "b"}

    def test_no_rescue_when_pool_is_empty(self):
        key = ("r1", "s1")
        rescued = select_rescue_candidates(
            node_keys={key}, confident_counts={}, pending_by_node={},
            remaining_by_node={}, min_courses=2, quality_topup=0,
        )
        assert rescued == []

    def test_confident_and_pending_counts_reduce_how_many_are_needed(self):
        key = ("r1", "s1")
        remaining = {key: [_cand("a", 0.40), _cand("b", 0.30)]}
        pending = {key: [_cand("p1", 0.55)]}
        rescued = select_rescue_candidates(
            node_keys={key}, confident_counts={key: 1}, pending_by_node=pending,
            remaining_by_node=remaining, min_courses=3, quality_topup=0,
        )
        # confident(1) + pending(1) = 2, min_courses=3 -> only 1 more needed
        assert {c.course_id for c in rescued} == {"a"}


class TestSelectRescueCandidatesQualityTopup:
    """CR-1 fix: once a node's floor is nominally met by count, a
    remaining candidate that outscores the weakest already-pending
    candidate must still get escalated -- this is what rescues a
    genuinely strong course that happened to be processed after a
    node already looked 'satisfied'."""

    def test_stronger_remaining_candidate_escalated_past_a_full_node(self):
        key = ("r1", "s1")
        # Node already has 3 pending candidates -- meets a min_courses=3 floor.
        # One of them is a weak skill-collision flag scoring well under
        # mid_confidence_low, so a stronger course sitting just below that
        # threshold is a strictly better use of the same Tier-3 look.
        pending = {key: [_cand("weak_collision", 0.30), _cand("mid1", 0.50), _cand("mid2", 0.55)]}
        remaining = {key: [_cand("andrew_ng_course", 0.435), _cand("truly_irrelevant", 0.05)]}

        rescued_old = select_rescue_candidates(
            node_keys={key}, confident_counts={}, pending_by_node=pending,
            remaining_by_node=remaining, min_courses=3, quality_topup=0,
        )
        assert rescued_old == [], "count-gated behavior (topup=0) must drop everything once the floor is met"

        rescued_new = select_rescue_candidates(
            node_keys={key}, confident_counts={}, pending_by_node=pending,
            remaining_by_node=remaining, min_courses=3, quality_topup=2,
        )
        ids = {c.course_id for c in rescued_new}
        assert ids == {"andrew_ng_course"}, "the stronger candidate must be escalated"
        assert "truly_irrelevant" not in ids, "a genuinely weak candidate must never be escalated"

    def test_topup_is_bounded_and_does_not_escalate_weaker_candidates(self):
        key = ("r1", "s1")
        pending = {key: [_cand("weak1", 0.10)]}
        remaining = {key: [_cand("strong1", 0.60), _cand("strong2", 0.55), _cand("strong3", 0.50)]}
        rescued = select_rescue_candidates(
            node_keys={key}, confident_counts={key: 2}, pending_by_node=pending,
            remaining_by_node=remaining, min_courses=3, quality_topup=1,
        )
        # confident(2)+pending(1)=3 already meets min_courses=3, so the
        # count-based pass adds nothing; quality_topup=1 allows exactly one
        # extra escalation, and it must be the single strongest remaining one.
        assert [c.course_id for c in rescued] == ["strong1"]

    def test_topup_never_fires_without_any_pending_candidates(self):
        """No pending candidates means there's nothing to compare quality
        against -- topup should not invent a comparison baseline."""
        key = ("r1", "s1")
        remaining = {key: [_cand("a", 0.40)]}
        rescued = select_rescue_candidates(
            node_keys={key}, confident_counts={key: 5}, pending_by_node={},
            remaining_by_node=remaining, min_courses=2, quality_topup=3,
        )
        assert rescued == []

    def test_topup_zero_restores_old_strictly_count_gated_behavior(self):
        key = ("r1", "s1")
        pending = {key: [_cand("weak", 0.10)]}
        remaining = {key: [_cand("strong", 0.90)]}
        rescued = select_rescue_candidates(
            node_keys={key}, confident_counts={}, pending_by_node=pending,
            remaining_by_node=remaining, min_courses=1, quality_topup=0,
        )
        assert rescued == [], "topup=0 must never escalate beyond the floor, regardless of score gaps"


class TestCoverageConfigDefaults:
    """Guards against silently reverting the config-level half of the fix."""

    def test_top_k_candidates_widened_from_the_old_starvation_default(self):
        assert settings.top_k_candidates > 8

    def test_quality_topup_enabled_by_default(self):
        assert settings.coverage_rescue_quality_topup > 0
