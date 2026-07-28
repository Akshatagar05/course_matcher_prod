"""
Regression tests for onboarding the new official-vendor sources: Oracle
University, AWS Skill Builder, IBM SkillsBuild, Cisco Networking Academy,
and Google Skills Boost (plus re-confirming Coursera/Udemy remain
aggregators). Existing tests in test_phase2_fixes.py (R-2 in particular)
are left untouched; this file only adds coverage for the new provider
registry and its wiring into loaders.py / raw_folder.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_matcher.ingestion.loaders import load_courses
from course_matcher.ingestion.provider_registry import (
    AGGREGATOR_PROVIDER_CANONICAL_NAMES,
    OFFICIAL_PROVIDER_CANONICAL_NAMES,
    default_source_type_for_provider,
    normalize_provider_name,
)
from course_matcher.ingestion.raw_folder import DEFAULT_SOURCE_TYPES, OFFICIAL_PROVIDER_NAMES, _derive_source_type


# ---------------------------------------------------------------------------
# Alias resolution -> canonical provider name
# ---------------------------------------------------------------------------
class TestProviderAliasNormalization:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Oracle", "Oracle University"),
            ("oracle", "Oracle University"),
            ("Oracle University", "Oracle University"),
            ("AWS", "AWS Skill Builder"),
            ("Amazon Web Services", "AWS Skill Builder"),
            ("AWS Skill Builder", "AWS Skill Builder"),
            ("IBM", "IBM SkillsBuild"),
            ("IBM SkillsBuild", "IBM SkillsBuild"),
            ("Cisco", "Cisco Networking Academy"),
            ("Cisco NetAcad", "Cisco Networking Academy"),
            ("Cisco Networking Academy", "Cisco Networking Academy"),
            ("Google Skills", "Google Skills Boost"),
            ("Google Cloud Skills Boost", "Google Skills Boost"),
            ("Google Skills Boost", "Google Skills Boost"),
        ],
    )
    def test_known_alias_resolves_to_canonical_name(self, raw, expected):
        assert normalize_provider_name(raw) == expected

    def test_unknown_provider_passes_through_unchanged(self):
        assert normalize_provider_name("Some Random Bootcamp") == "Some Random Bootcamp"

    def test_aggregator_names_pass_through_unchanged(self):
        assert normalize_provider_name("Coursera") == "Coursera"
        assert normalize_provider_name("Udemy") == "Udemy"

    def test_none_and_blank_pass_through(self):
        assert normalize_provider_name(None) is None
        assert normalize_provider_name("") == ""

    def test_case_and_whitespace_insensitive(self):
        assert normalize_provider_name("  aws  ") == "AWS Skill Builder"
        assert normalize_provider_name("IBM SKILLSBUILD") == "IBM SkillsBuild"


# ---------------------------------------------------------------------------
# Registry-level source_type classification
# ---------------------------------------------------------------------------
class TestRegistrySourceTypeClassification:
    @pytest.mark.parametrize(
        "canonical",
        [
            "Oracle University",
            "AWS Skill Builder",
            "IBM SkillsBuild",
            "Cisco Networking Academy",
            "Google Skills Boost",
        ],
    )
    def test_new_official_providers_classify_as_official(self, canonical):
        assert default_source_type_for_provider(canonical) == "official"
        assert canonical.lower() in OFFICIAL_PROVIDER_CANONICAL_NAMES

    def test_aggregators_classify_as_aggregator(self):
        assert default_source_type_for_provider("Coursera") == "aggregator"
        assert default_source_type_for_provider("Udemy") == "aggregator"
        assert "coursera" in AGGREGATOR_PROVIDER_CANONICAL_NAMES
        assert "udemy" in AGGREGATOR_PROVIDER_CANONICAL_NAMES

    def test_unregistered_provider_returns_none(self):
        assert default_source_type_for_provider("Some Random Bootcamp") is None

    def test_no_duplicate_alias_across_official_and_aggregator_sets(self):
        """A provider alias must not resolve as both official and
        aggregator -- that would be an unresolvable classification
        conflict."""
        assert OFFICIAL_PROVIDER_CANONICAL_NAMES.isdisjoint(AGGREGATOR_PROVIDER_CANONICAL_NAMES)


# ---------------------------------------------------------------------------
# raw_folder.py wiring -- folder-name fallback + provider-forces-official
# ---------------------------------------------------------------------------
class TestRawFolderNewProviderWiring:
    def test_new_official_folders_default_to_official(self):
        assert DEFAULT_SOURCE_TYPES["oracle"] == "official"
        assert DEFAULT_SOURCE_TYPES["cisco"] == "official"
        # aws / google / ibm already existed pre-onboarding
        assert DEFAULT_SOURCE_TYPES["aws"] == "official"
        assert DEFAULT_SOURCE_TYPES["google"] == "official"
        assert DEFAULT_SOURCE_TYPES["ibm"] == "official"

    def test_existing_aggregator_folders_unchanged(self):
        assert DEFAULT_SOURCE_TYPES["coursera"] == "aggregator"
        assert DEFAULT_SOURCE_TYPES["udemy"] == "aggregator"

    @pytest.mark.parametrize(
        "provider",
        [
            "Oracle University", "Oracle",
            "AWS Skill Builder",
            "IBM SkillsBuild",
            "Cisco Networking Academy", "Cisco", "Cisco NetAcad",
            "Google Skills Boost", "Google Skills", "Google Cloud Skills Boost",
        ],
    )
    def test_new_provider_forces_official_regardless_of_folder_default(self, provider):
        """Mirrors the existing R-2 guarantee: a course whose `provider`
        names one of the newly onboarded official vendors is recognized
        as 'official' even if it were (hypothetically) scraped into an
        aggregator-default folder like raw/coursera/."""
        assert _derive_source_type(provider, "aggregator") == "official"

    def test_r2_existing_vendor_names_still_present(self):
        """Do-not-regress check: the pre-existing R-2 fix's vendor names
        are still recognized after extending the set for onboarding."""
        for name in ("aws", "amazon web services", "google", "google cloud", "microsoft", "ibm"):
            assert name in OFFICIAL_PROVIDER_NAMES


# ---------------------------------------------------------------------------
# End-to-end: load_courses() normalizes provider on real rows
# ---------------------------------------------------------------------------
class TestLoadCoursesNormalizesProvider:
    def test_alias_in_source_file_normalizes_on_load(self, tmp_path):
        csv_path = tmp_path / "oracle_catalog.csv"
        csv_path.write_text(
            "course_id,title,provider,source_type\n"
            "OU-1,OCI Foundations,Oracle,official\n"
            "OU-2,Autonomous Database,Oracle University,official\n",
            encoding="utf-8",
        )
        result = load_courses(str(csv_path), field_defaults={"source": "oracle"})
        assert result.ok
        providers = {c.course_id: c.provider for c in result.valid}
        assert providers["OU-1"] == "Oracle University"
        assert providers["OU-2"] == "Oracle University"

    def test_google_skills_boost_variants_normalize_on_load(self, tmp_path):
        csv_path = tmp_path / "google_catalog.csv"
        csv_path.write_text(
            "course_id,title,provider,source_type\n"
            "G-1,Intro to BigQuery,Google Cloud Skills Boost,official\n"
            "G-2,Vertex AI Basics,Google Skills,official\n",
            encoding="utf-8",
        )
        result = load_courses(str(csv_path), field_defaults={"source": "google"})
        assert result.ok
        providers = {c.course_id: c.provider for c in result.valid}
        assert providers["G-1"] == "Google Skills Boost"
        assert providers["G-2"] == "Google Skills Boost"
