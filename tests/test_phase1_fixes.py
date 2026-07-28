"""
Regression tests for the six Phase 1 fixes from the Master Engineering
Report (course_matcher_prod):

  E-1  -- node embedding query text polluted by sibling-skill list
  M-1  -- keyword_overlap denominator diluted by sibling skills
  M-2  -- tokenization mismatch causing zero keyword overlap for
          punctuated skill names
  RM-1 -- no skill-category tagging (design-level root cause of E-1/M-1)
  RE-1 -- guaranteed-minimum-coverage forces a low-relevance pick with
          no floor
  RE-2 -- mid_confidence_high threshold lets polluted embedding scores
          skip Tier-3 LLM verification

Each test asserts the SPECIFIC failure mode described in the report no
longer reproduces, using the real production data shape confirmed
in the report (the "AI Alignment Engineer" / Docker / Claude example,
the 17 punctuated skill names, etc.) wherever practical, not just
synthetic toy inputs.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_matcher.config import settings
from course_matcher.domain.models import CourseIn, TaxonomyNodeIn, tokenize
from course_matcher.domain.skill_categories import categorize_skill
from course_matcher.matching.candidate_gen import (
    Candidate,
    is_confidently_matched,
    keyword_overlap,
    weighted_keyword_overlap,
)
from course_matcher.ranking.scoring import build_top5


# ---------------------------------------------------------------------------
# RM-1 -- skill-category tagging
# ---------------------------------------------------------------------------
class TestSkillCategoryTagging:
    def test_docker_and_claude_land_in_different_categories(self):
        """The flagship confusion from the report: Docker (infra tooling)
        and Anthropic Claude API / OpenAI API (AI products) must not be
        judged "related" by the heuristic classifier -- that's the entire
        premise the E-1/M-1 fixes depend on."""
        assert categorize_skill("Docker") != categorize_skill("Anthropic Claude API")
        assert categorize_skill("Docker") != categorize_skill("OpenAI API")
        assert categorize_skill("Kubernetes") == categorize_skill("Docker")

    def test_explicit_skill_category_overrides_heuristic(self):
        """A real taxonomy source's own SkillCategory column must win over
        the built-in heuristic guess."""
        node = TaxonomyNodeIn(
            role_id="r1", role_name="Role", skill_id="s1", skill_name="Docker",
            skill_category="totally_custom_category",
        )
        assert node.effective_category == "totally_custom_category"

    def test_missing_skill_category_falls_back_to_heuristic(self):
        node = TaxonomyNodeIn(role_id="r1", role_name="Role", skill_id="s1", skill_name="Docker")
        assert node.skill_category is None
        assert node.effective_category == categorize_skill("Docker")

    def test_unknown_skill_name_categorizes_as_other_not_falsely_related(self):
        """Two skills the classifier can't place shouldn't be treated as
        "related" just because they share the "other" bucket -- "other"
        means "no signal", not "same domain"."""
        a = TaxonomyNodeIn(role_id="r", role_name="R", skill_id="a", skill_name="Zzyxqw Frobnicator")
        b = TaxonomyNodeIn(
            role_id="r", role_name="R", skill_id="b", skill_name="Docker",
            other_skills=["Zzyxqw Frobnicator"],
        )
        assert a.effective_category == "other"
        # "Zzyxqw Frobnicator" (other) must not be pulled in as "related"
        # to Docker (infra_tooling) just because it's unclassifiable.
        assert "Zzyxqw Frobnicator" not in b.related_other_skills


# ---------------------------------------------------------------------------
# E-1 -- node embedding query text pollution
# ---------------------------------------------------------------------------
class TestNodeContextTextNoLongerPolluted:
    """Reproduces the exact confirmed-against-real-data scenario in the
    report: a Docker node on an 'AI Alignment Engineer -- Responsible AI'
    role, whose other_skills included several AI-product names."""

    def _docker_node(self, **kwargs):
        return TaxonomyNodeIn(
            role_id="r1",
            role_name="AI Alignment Engineer",
            skill_id="s1",
            skill_name="Docker",
            other_skills=[
                "Anthropic Claude API", "Guardrails for AI", "Hugging Face Transformers",
                "OpenAI API", "Prompt Engineering", "Git", "Kubernetes", "Linux",
            ],
            **kwargs,
        )

    def test_ai_product_siblings_excluded_from_context_text(self):
        node = self._docker_node()
        text = node.node_context_text
        assert "Claude" not in text
        assert "OpenAI" not in text
        assert "Prompt Engineering" not in text
        assert "Hugging Face" not in text
        assert "Guardrails" not in text

    def test_same_category_siblings_still_present_for_disambiguation(self):
        """The fix must not throw away genuine disambiguating context --
        infra-tooling siblings on an infra-tooling node should remain."""
        node = self._docker_node()
        text = node.node_context_text
        assert "Kubernetes" in text
        assert "Linux" in text
        assert "Git" in text

    def test_context_text_omits_siblings_clause_when_nothing_related(self):
        node = TaxonomyNodeIn(
            role_id="r1", role_name="AI Alignment Engineer", skill_id="s1", skill_name="Docker",
            other_skills=["Anthropic Claude API", "OpenAI API"],
        )
        assert "also work with" not in node.node_context_text

    def test_sibling_context_capped(self):
        """taxonomy_max_context_siblings must bound how many same-category
        siblings get folded in, even when many genuinely match."""
        # Each of these contains an infra_tooling keyword (docker/git/
        # kubernetes/linux/terraform/...) so all 20 classify into the same
        # category as the node itself -- otherwise the category filter
        # alone (not the cap) would explain a short result.
        many_infra_siblings = [
            f"Docker variant {i}" if i % 2 == 0 else f"Kubernetes variant {i}"
            for i in range(20)
        ]
        node = TaxonomyNodeIn(
            role_id="r1", role_name="Role", skill_id="s1", skill_name="Docker",
            other_skills=many_infra_siblings,
        )
        related = node.related_other_skills
        assert len(related) <= settings.taxonomy_max_context_siblings
        assert len(related) < len(many_infra_siblings)


# ---------------------------------------------------------------------------
# M-1 -- keyword_overlap denominator dilution
# ---------------------------------------------------------------------------
class TestWeightedKeywordOverlapNoLongerDiluted:
    def _docker_node(self):
        return TaxonomyNodeIn(
            role_id="r1", role_name="AI Alignment Engineer", skill_id="s1", skill_name="Docker",
            other_skills=["Anthropic Claude API", "OpenAI API", "Prompt Engineering", "Kubernetes", "Linux", "Git"],
        )

    def test_ai_product_course_scores_zero_against_docker_node(self):
        """This is the exact wrong-direction bug from the report: an
        'AI Collaboration with Claude' course must NOT score above zero
        against a Docker skill node just because it shares sibling-skill
        vocabulary."""
        node = self._docker_node()
        course = CourseIn(
            course_id="c1", source="s", source_type="aggregator",
            title="AI Collaboration with Claude", description="Learn prompt engineering with OpenAI and Claude.",
            tags=[],
        )
        assert weighted_keyword_overlap(course.keyword_tokens, node) == 0.0

    def test_real_docker_course_scores_positively(self):
        node = self._docker_node()
        course = CourseIn(
            course_id="c2", source="s", source_type="aggregator",
            title="Docker Mastery", description="Learn Docker containers from scratch.", tags=[],
        )
        overlap = weighted_keyword_overlap(course.keyword_tokens, node)
        assert overlap > 0.0

    def test_real_docker_course_outranks_ai_product_course(self):
        """The core regression: previously the AI-product course could
        outrank the real Docker course because of denominator dilution.
        After the fix the ranking must be correct."""
        node = self._docker_node()
        ai_course = CourseIn(
            course_id="c1", source="s", source_type="aggregator",
            title="AI Collaboration with Claude", description="Prompt engineering with Claude and OpenAI.", tags=[],
        )
        docker_course = CourseIn(
            course_id="c2", source="s", source_type="aggregator",
            title="Docker Mastery", description="Docker containers and images.", tags=[],
        )
        ai_score = weighted_keyword_overlap(ai_course.keyword_tokens, node)
        docker_score = weighted_keyword_overlap(docker_course.keyword_tokens, node)
        assert docker_score > ai_score

    def test_legacy_keyword_overlap_still_works_for_backward_compatibility(self):
        """The old unweighted function is kept as-is for any external
        caller that still uses it directly against a plain token set."""
        assert keyword_overlap({"docker", "containers"}, {"docker", "linux"}) == 0.5
        assert keyword_overlap({"a"}, set()) == 0.0

    def test_weighted_overlap_degrades_gracefully_with_no_siblings(self):
        """A skill with zero (or zero-related) siblings should behave the
        same as plain skill_name-only overlap."""
        node = TaxonomyNodeIn(role_id="r", role_name="Role", skill_id="s", skill_name="Docker")
        course = CourseIn(
            course_id="c", source="s", source_type="aggregator",
            title="Docker basics", description="", tags=[],
        )
        assert weighted_keyword_overlap(course.keyword_tokens, node) == 1.0


# ---------------------------------------------------------------------------
# M-2 -- tokenization mismatch for punctuated skill names
# ---------------------------------------------------------------------------
class TestSharedTokenizerFixesPunctuationMismatch:
    """The 17 confirmed-affected skill names from the report -- all must
    now produce non-zero overlap against a course whose title literally
    contains the skill name, instead of always 0.0."""

    AFFECTED_SKILLS = [
        "ASP.NET Core Identity", "C#", "C++", "Express.js", "Google Cloud Pub/Sub",
        "HTTP/2", "HTTP/3", "Node.js", "SAML 2.0", "SAP BW/4HANA", "SAP PI/PO",
        "SAP S/4HANA", "TCP/IP", "Vue.js", "Web3.js",
    ]

    @pytest.mark.parametrize("skill_name", AFFECTED_SKILLS)
    def test_previously_zero_overlap_skills_now_match(self, skill_name):
        node = TaxonomyNodeIn(role_id="r", role_name="Role", skill_id="s", skill_name=skill_name)
        course = CourseIn(
            course_id="c", source="s", source_type="aggregator",
            title=f"Complete {skill_name} Bootcamp", description="", tags=[],
        )
        overlap = weighted_keyword_overlap(course.keyword_tokens, node)
        assert overlap > 0.0, f"{skill_name!r} still produces zero overlap -- tokenizer mismatch not fixed"

    def test_course_and_node_tokenizer_are_the_same_function(self):
        """The root cause was two independently-written tokenizers. Both
        CourseIn.keyword_tokens and TaxonomyNodeIn's keyword properties
        must now be built from the exact same tokenize() function."""
        text = "Node.js TCP/IP C++"
        course = CourseIn(course_id="c", source="s", source_type="aggregator", title=text, description="", tags=[])
        node = TaxonomyNodeIn(role_id="r", role_name="R", skill_id="s", skill_name=text)
        assert course.keyword_tokens == node.primary_keywords == tokenize(text)

    def test_tokenize_strips_periods_and_slashes_consistently(self):
        assert tokenize("Node.js") == {"node"}
        assert tokenize("TCP/IP") == {"tcp"}


# ---------------------------------------------------------------------------
# RE-1 -- guaranteed-minimum-coverage forces a low-relevance pick, no floor
# ---------------------------------------------------------------------------
class TestGuaranteeMinCoverageHasAFloor:
    def _course(self, course_id="c1"):
        return CourseIn(
            course_id=course_id, source="s", source_type="aggregator",
            title="Some Course", description="", tags=[], rating=None,
        )

    def test_llm_guaranteed_row_below_floor_becomes_a_coverage_gap(self):
        """This is the exact bug: previously method="llm_guaranteed" rows
        bypassed min_relevance_floor unconditionally. A very-low-score
        forced pick must now be dropped in favor of an honest gap."""
        courses_by_id = {"c1": self._course()}
        rows = [
            {
                "course_id": "c1", "role_id": "r1", "role_name": "Role",
                "skill_id": "s1", "skill_name": "Skill",
                "relevance_score": settings.guarantee_min_relevance_floor - 0.05,
                "method": "llm_guaranteed", "taxonomy_version": "v1",
            }
        ]
        ranked, gaps = build_top5(rows, courses_by_id, {}, {}, {})
        assert ranked == []
        assert gaps == [("r1", "Role", "s1", "Skill")]

    def test_llm_guaranteed_row_above_floor_still_surfaces(self):
        """The fix must not regress the original intent of the guarantee
        tier -- a genuinely-if-weakly-useful forced pick above the floor
        should still be shown, just no longer with NO floor at all."""
        courses_by_id = {"c1": self._course()}
        rows = [
            {
                "course_id": "c1", "role_id": "r1", "role_name": "Role",
                "skill_id": "s1", "skill_name": "Skill",
                "relevance_score": settings.guarantee_min_relevance_floor + 0.05,
                "method": "llm_guaranteed", "taxonomy_version": "v1",
            }
        ]
        ranked, gaps = build_top5(rows, courses_by_id, {}, {}, {})
        assert len(ranked) == 1
        assert gaps == []

    def test_ordinary_embedding_row_still_uses_min_relevance_floor(self):
        """Non-guarantee rows must be unaffected -- they still use the
        ordinary min_relevance_floor, not the new guarantee-specific one."""
        courses_by_id = {"c1": self._course()}
        rows = [
            {
                "course_id": "c1", "role_id": "r1", "role_name": "Role",
                "skill_id": "s1", "skill_name": "Skill",
                # above the (lower) guarantee floor but below the ordinary
                # min_relevance_floor, and NOT method="llm_guaranteed"
                "relevance_score": (settings.guarantee_min_relevance_floor + settings.min_relevance_floor) / 2,
                "method": "embedding", "taxonomy_version": "v1",
            }
        ]
        assert settings.guarantee_min_relevance_floor < rows[0]["relevance_score"] < settings.min_relevance_floor
        ranked, gaps = build_top5(rows, courses_by_id, {}, {}, {})
        assert ranked == []
        assert gaps == [("r1", "Role", "s1", "Skill")]


# ---------------------------------------------------------------------------
# RE-2 -- mid_confidence_high alone skips Tier-3 verification
# ---------------------------------------------------------------------------
class TestConfidentAcceptRequiresBothSignals:
    """NOTE on floor values: with score_alpha=0.7/score_beta=0.3 (the
    project's defaults) and mid_confidence_high=0.75, any candidate whose
    *blend-consistent* final_score exceeds 0.75 already has
    cosine >= ~0.643 and keyword_overlap >= ~0.167 as a pure consequence
    of the blend arithmetic (0.7*1.0+0.3*0.167~=0.75, 0.7*0.643+0.3*1.0~=0.75).
    mid_confidence_min_cosine=0.65 and mid_confidence_min_keyword=0.2 are
    set just above those natural minimums specifically so the gate has
    real teeth against borderline candidates, rather than testing an
    unreachable "one signal at literal zero" case that could never occur
    from a real blend."""

    def _candidate(self, *, cosine, kw, final=None, suspected=False):
        final = settings.score_alpha * cosine + settings.score_beta * kw if final is None else final
        return Candidate(
            course_id="c1", role_id="r1", role_name="Role", skill_id="s1", skill_name="Skill",
            cosine=cosine, keyword_overlap=kw, final_score=final, suspected=suspected,
        )

    def test_blend_consistent_borderline_keyword_is_rejected(self):
        """A candidate that crosses mid_confidence_high only because
        cosine is maxed out and keyword_overlap is scraping the blend's
        mathematical minimum (~0.167) -- exactly the shape an M-1-style
        dilution bug would produce -- must be rejected."""
        c = self._candidate(cosine=1.0, kw=0.18)
        assert c.final_score > settings.mid_confidence_high
        assert c.keyword_overlap < settings.mid_confidence_min_keyword
        assert not is_confidently_matched(c)

    def test_blend_consistent_borderline_cosine_is_rejected(self):
        """Same shape, mirrored: keyword_overlap maxed out, cosine
        scraping the blend's mathematical minimum (~0.643)."""
        c = self._candidate(cosine=0.645, kw=1.0)
        assert c.final_score > settings.mid_confidence_high
        assert c.cosine < settings.mid_confidence_min_cosine
        assert not is_confidently_matched(c)

    def test_comfortably_high_on_both_signals_still_auto_accepts(self):
        """The fix must not make Tier-2 auto-accept impossible -- a
        candidate with strong, mutually-agreeing signals on both sides
        should still skip Tier-3 as before."""
        c = self._candidate(cosine=0.9, kw=0.7)
        assert c.final_score > settings.mid_confidence_high
        assert is_confidently_matched(c)

    def test_already_suspected_candidate_never_auto_accepts(self):
        c = self._candidate(cosine=0.9, kw=0.7, suspected=True)
        assert not is_confidently_matched(c)

    def test_below_blended_threshold_never_auto_accepts_regardless_of_components(self):
        c = self._candidate(cosine=0.5, kw=0.5)
        assert c.final_score <= settings.mid_confidence_high
        assert not is_confidently_matched(c)

    def test_gate_is_a_pure_function_of_the_three_fields(self):
        """is_confidently_matched must reject purely based on the fields
        on the Candidate, independent of how final_score was derived --
        this is what makes the gate robust to a future change in
        score_alpha/score_beta, or to a final_score computed by a
        different formula entirely."""
        # final_score is deliberately inconsistent with alpha*cos+beta*kw
        # here -- the gate must still apply its floors to whatever
        # cosine/keyword_overlap values are actually present.
        c = self._candidate(cosine=0.1, kw=0.05, final=0.9)
        assert not is_confidently_matched(c)
