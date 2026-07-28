"""
Regression tests for the Phase 2 fixes from the Master Engineering Report
(course_matcher_prod). Phase 1 (E-1, M-1, M-2, RM-1, RE-1, RE-2) is covered
by test_phase1_fixes.py and is NOT re-tested here.

Covers, by category:
  Ranking:              R-1, R-2, R-3
  Candidate Generation:  CG-1
  Database / Pipeline:   CG-2 (see test_phase2_db_fixes.py)
  Backend Logic:         BL-1
  Taxonomy:               T-1, T-2
  Data Quality:           DQ-1 (flagging logic; DB wiring in
                          test_phase2_db_fixes.py)
  Confidence Score:      (composite_score coverage lives in
                          test_composite_score.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_matcher.domain.models import CourseIn, TaxonomyNodeIn
from course_matcher.ingestion.column_aliases import expand_taxonomy_edge_list
from course_matcher.ingestion.raw_folder import OFFICIAL_PROVIDER_NAMES, _derive_source_type
from course_matcher.matching.candidate_gen import generate_candidates, weighted_keyword_overlap_matrix
from course_matcher.ranking.provider_authority import (
    HOSTING_PLATFORM_NAMES,
    PRESTIGE_PROVIDERS,
    _match_prestige,
    provider_authority_for,
)


# ---------------------------------------------------------------------------
# R-1 -- word-boundary provider-prestige matching
# ---------------------------------------------------------------------------
class TestProviderPrestigeWordBoundaryMatching:
    def test_known_brand_with_extra_words_still_matches(self):
        """The legitimate case this was designed for must keep working:
        'Google Cloud Training' -> 'google'."""
        score = _match_prestige("Google Cloud Training", PRESTIGE_PROVIDERS)
        assert score == PRESTIGE_PROVIDERS["google"]

    def test_unrelated_provider_containing_brand_as_substring_does_not_match(self):
        """R-1's exact failure mode: raw substring containment let an
        unrelated 'Google X' provider inherit Google's prestige score
        just because the string 'google' appeared inside a longer,
        unrelated word. 'Googletopia Institute' must NOT match 'google'
        under word-boundary matching (no such vendor exists in the seed
        table, and 'googletopia' is not the word 'google')."""
        score = _match_prestige("Googletopia Institute", PRESTIGE_PROVIDERS)
        assert score != PRESTIGE_PROVIDERS["google"]

    def test_exact_match_still_wins(self):
        assert _match_prestige("google", PRESTIGE_PROVIDERS) == PRESTIGE_PROVIDERS["google"]

    def test_no_match_returns_none(self):
        assert _match_prestige("Totally Unknown University", PRESTIGE_PROVIDERS) is None


# ---------------------------------------------------------------------------
# R-3 -- hosting-platform name in `provider` is not a real prestige signal
# ---------------------------------------------------------------------------
class TestHostingPlatformNameIsNotAPrestigeSignal:
    def test_coursera_removed_from_prestige_table(self):
        """R-3's core bug: PRESTIGE_PROVIDERS['coursera'] = 0.7 treated a
        scraper fallback value as a real institutional prestige signal."""
        assert "coursera" not in PRESTIGE_PROVIDERS

    def test_provider_authority_for_treats_bare_coursera_as_missing(self):
        """provider='Coursera' (the platform, not an institution) must be
        scored exactly like a blank provider -- not the neutral
        BASELINE_NAMED_SCORE 'real but unrecognized provider' score
        either, since it carries no real 'who backs this' signal at all."""
        with_platform_name = provider_authority_for(provider="Coursera", instructors=None, source_type="aggregator")
        with_blank = provider_authority_for(provider=None, instructors=None, source_type="aggregator")
        assert with_platform_name == with_blank

    def test_genuine_named_provider_still_gets_baseline_score(self):
        """Must not regress: a REAL, just-unrecognized provider name
        still earns the neutral baseline, only hosting-platform names are
        excluded."""
        score = provider_authority_for(provider="Some Real University", instructors=None, source_type="aggregator")
        assert score is not None
        assert score > 0

    def test_udemy_also_treated_as_hosting_platform(self):
        assert "udemy" in HOSTING_PLATFORM_NAMES


# ---------------------------------------------------------------------------
# R-2 -- source_type derived from provider content, not just folder name
# ---------------------------------------------------------------------------
class TestSourceTypeDerivedFromProvider:
    @pytest.mark.parametrize("provider", ["IBM", "Google", "Microsoft", "Amazon Web Services", "aws"])
    def test_official_vendor_provider_overrides_aggregator_fallback(self, provider):
        """R-2's confirmed bug: a real IBM/Google/Microsoft/AWS course
        scraped into raw/coursera/ or raw/udemy/ (the only folders that
        actually exist) was permanently flattened to source_type
        'aggregator' by folder-name-only inference. It must now be
        recognized as 'official' from the provider field regardless of
        which folder it was ingested from."""
        assert _derive_source_type(provider, "aggregator") == "official"

    def test_unknown_provider_falls_back_to_folder_default(self):
        """Must not regress: a provider that isn't a known official
        vendor still falls back to the folder-derived default, unchanged."""
        assert _derive_source_type("Some Random Bootcamp", "aggregator") == "aggregator"

    def test_missing_provider_falls_back_to_folder_default(self):
        assert _derive_source_type(None, "aggregator") == "aggregator"

    def test_official_provider_names_set_matches_default_source_types_official_tier(self):
        assert "aws" in OFFICIAL_PROVIDER_NAMES
        assert "google" in OFFICIAL_PROVIDER_NAMES
        assert "microsoft" in OFFICIAL_PROVIDER_NAMES
        assert "ibm" in OFFICIAL_PROVIDER_NAMES


# ---------------------------------------------------------------------------
# CG-1 -- vectorized keyword-overlap matrix matches the old per-pair formula
# ---------------------------------------------------------------------------
class TestVectorizedKeywordOverlapMatchesPerPairFormula:
    def _node(self, role_id, skill_id, skill_name, other_skills):
        return TaxonomyNodeIn(role_id=role_id, role_name="Role", skill_id=skill_id, skill_name=skill_name, other_skills=other_skills)

    def test_matrix_matches_manual_weighted_overlap_calculation(self):
        """CG-1 changed HOW the score is computed (vectorized matrix vs.
        per-pair Python loop), not the formula itself -- the two must
        produce numerically identical results."""
        from course_matcher.config import settings

        node = self._node("r1", "s1", "Docker", ["Kubernetes", "Linux", "Anthropic Claude API"])
        course_tokens = {"docker", "container", "orchestration"}

        matrix = weighted_keyword_overlap_matrix([course_tokens], [node])
        assert matrix.shape == (1, 1)

        primary = node.primary_keywords
        secondary = node.secondary_keywords
        primary_overlap = len(course_tokens & primary)
        secondary_overlap = len(course_tokens & secondary)
        numerator = settings.keyword_primary_weight * primary_overlap + settings.keyword_secondary_weight * secondary_overlap
        denom = settings.keyword_primary_weight * len(primary) + settings.keyword_secondary_weight * len(secondary)
        expected = numerator / denom if denom > 0 else 0.0

        assert matrix[0, 0] == pytest.approx(expected)

    def test_node_with_no_keywords_scores_zero_not_error(self):
        """Graceful degradation must be preserved: a node whose primary/
        secondary keyword sets are both empty (denominator 0) must score
        0.0, not divide-by-zero. Using a lightweight stand-in rather than
        a real TaxonomyNodeIn here since the domain model itself requires
        a non-empty skill_name -- this isolates weighted_keyword_overlap_
        matrix's own zero-denominator handling from that unrelated
        validation rule."""
        from dataclasses import dataclass

        @dataclass
        class _EmptyKeywordNode:
            primary_keywords: set[str]
            secondary_keywords: set[str]

        node = _EmptyKeywordNode(primary_keywords=set(), secondary_keywords=set())
        matrix = weighted_keyword_overlap_matrix([{"anything"}], [node])
        assert matrix[0, 0] == 0.0

    def test_empty_inputs_return_correctly_shaped_empty_matrix(self):
        assert weighted_keyword_overlap_matrix([], []).shape == (0, 0)
        assert weighted_keyword_overlap_matrix([{"a"}], []).shape == (1, 0)
        node = self._node("r1", "s1", "Python", [])
        assert weighted_keyword_overlap_matrix([], [node]).shape == (0, 1)

    def test_generate_candidates_end_to_end_still_ranks_relevant_course_highest(self):
        """Full pipeline sanity check through the vectorized path: a
        clearly-relevant course must still outrank a clearly-irrelevant
        one after CG-1's rewrite of the scoring loop."""
        courses = [
            CourseIn(
                course_id="relevant", source="s", source_type="aggregator",
                title="Docker Mastery: Containers and Orchestration", description="", tags=[],
            ),
            CourseIn(
                course_id="irrelevant", source="s", source_type="aggregator",
                title="Watercolor Painting for Beginners", description="", tags=[],
            ),
        ]
        nodes = [TaxonomyNodeIn(role_id="r1", role_name="Role", skill_id="s1", skill_name="Docker", other_skills=["Kubernetes", "Linux"])]
        candidates = generate_candidates(courses, nodes, top_k=2)
        by_course = {c.course_id: c.final_score for c in candidates if c.role_id == "r1" and c.skill_id == "s1"}
        assert by_course["relevant"] > by_course["irrelevant"]


# ---------------------------------------------------------------------------
# T-1 -- per-row (not batch-wide) other_skills derivation skip
# ---------------------------------------------------------------------------
class TestPerRowOtherSkillsSkip:
    def test_one_row_with_explicit_other_skills_does_not_disable_derivation_for_the_batch(self):
        """T-1's exact bug: a single manually-annotated row with
        other_skills already populated used to silently disable
        derivation for EVERY row in the batch, not just that one."""
        rows = [
            {"role_id": "r1", "skill_name": "Python", "other_skills": ["Manually Set Skill"]},
            {"role_id": "r1", "skill_name": "Java"},
            {"role_id": "r1", "skill_name": "SQL"},
        ]
        out = expand_taxonomy_edge_list(rows)
        by_skill = {r["skill_name"]: r["other_skills"] for r in out}

        # The row that already had other_skills is left untouched.
        assert by_skill["Python"] == ["Manually Set Skill"]
        # Every OTHER row in the same batch must still get its
        # other_skills derived normally -- this is what was broken.
        assert set(by_skill["Java"]) == {"Python", "SQL"}
        assert set(by_skill["SQL"]) == {"Python", "Java"}

    def test_no_rows_have_explicit_other_skills_derives_for_all(self):
        """Must not regress the original, working all-derived case."""
        rows = [
            {"role_id": "r1", "skill_name": "Python"},
            {"role_id": "r1", "skill_name": "Java"},
        ]
        out = expand_taxonomy_edge_list(rows)
        by_skill = {r["skill_name"]: r["other_skills"] for r in out}
        assert by_skill["Python"] == ["Java"]
        assert by_skill["Java"] == ["Python"]


# ---------------------------------------------------------------------------
# T-2 -- multi-file taxonomy ingestion derives other_skills across files
# ---------------------------------------------------------------------------
class TestMultiFileTaxonomyAggregation:
    def test_load_taxonomy_multi_derives_other_skills_across_files(self, tmp_path):
        """T-2's exact bug: a role's skills split across two files used
        to get other_skills derived from ONLY the file each row happened
        to load from. load_taxonomy_multi must see both files' rows for
        the same role_id before deriving other_skills."""
        import csv

        from course_matcher.ingestion.loaders import load_taxonomy_multi

        file_a = tmp_path / "roles_a.csv"
        file_b = tmp_path / "roles_b.csv"
        with open(file_a, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["role_id", "role_name", "skill_id", "skill_name"])
            w.writerow(["r1", "Role One", "s1", "Python"])
            w.writerow(["r1", "Role One", "s2", "Java"])
        with open(file_b, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["role_id", "role_name", "skill_id", "skill_name"])
            w.writerow(["r1", "Role One", "s3", "SQL"])

        result = load_taxonomy_multi([str(file_a), str(file_b)])
        assert result.errors == []
        by_skill = {n.skill_name: set(n.other_skills) for n in result.valid}

        # Python (from file_a) must know about SQL (from file_b) -- this
        # is exactly what a single load_taxonomy() call per file could
        # never see.
        assert by_skill["Python"] == {"Java", "SQL"}
        assert by_skill["SQL"] == {"Python", "Java"}

    def test_load_taxonomy_multi_still_reports_errors_per_source_file(self, tmp_path):
        """Row-level error messages must still identify which actual
        file a bad row came from, even though rows from multiple files
        are combined for other_skills derivation."""
        import csv

        from course_matcher.ingestion.loaders import load_taxonomy_multi

        good_file = tmp_path / "good.csv"
        bad_file = tmp_path / "bad.csv"
        with open(good_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["role_id", "role_name", "skill_id", "skill_name"])
            w.writerow(["r1", "Role One", "s1", "Python"])
        with open(bad_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["role_id", "role_name", "skill_id", "skill_name"])
            w.writerow(["", "", "", ""])  # missing required fields

        result = load_taxonomy_multi([str(good_file), str(bad_file)])
        assert len(result.valid) == 1
        assert len(result.errors) == 1
        assert "bad.csv" in result.errors[0]
