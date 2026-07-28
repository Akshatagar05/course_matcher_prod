"""
PR-5 fix: no data validation/contract test existed for the taxonomy Excel
ingestion format. loaders.py::load_taxonomy tolerates a wide range of
header variations via ingestion/column_aliases.py, but nothing asserted
that the actual production taxonomy file (163-Roles (2).xlsx) continues
to load correctly -- a well-intentioned taxonomy update (e.g. a column
rename in a future export) could previously silently break ingestion or
silently drop data, with no automated signal.

This asserts the real shipped file's shape (163 roles x 15 skills each =
2445 edge-list rows, RoleID/RoleName/SkillID/SkillName/Proficiency/Reason
headers, zero invalid rows) so a schema/column-naming regression is
caught immediately instead of discovered later as a quietly-thinner
taxonomy.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from course_matcher.ingestion.loaders import load_taxonomy

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "role_skill_mapping" / "163-Roles (2).xlsx"


@pytest.mark.skipif(not TAXONOMY_PATH.exists(), reason="real taxonomy fixture file not present in this checkout")
def test_real_taxonomy_file_loads_with_expected_shape():
    result = load_taxonomy(str(TAXONOMY_PATH))

    assert result.errors == []
    assert len(result.valid) == 2445  # 163 roles x 15 skills each

    role_ids = {n.role_id for n in result.valid}
    assert len(role_ids) == 163

    skills_per_role: dict[str, int] = {}
    for node in result.valid:
        skills_per_role[node.role_id] = skills_per_role.get(node.role_id, 0) + 1
    assert all(count == 15 for count in skills_per_role.values())


@pytest.mark.skipif(not TAXONOMY_PATH.exists(), reason="real taxonomy fixture file not present in this checkout")
def test_real_taxonomy_file_derives_other_skills_and_proficiency():
    result = load_taxonomy(str(TAXONOMY_PATH))
    first = result.valid[0]

    # other_skills should be derived (RM-1/T-1 territory): every other
    # skill on the same role, none of them equal to this row's own skill.
    assert len(first.other_skills) == 14
    assert first.skill_name not in first.other_skills

    # proficiency/reason are optional columns in the real file and should
    # come through when present, not silently dropped.
    assert first.proficiency
    assert first.reason


@pytest.mark.skipif(not TAXONOMY_PATH.exists(), reason="real taxonomy fixture file not present in this checkout")
def test_real_taxonomy_file_has_no_duplicate_role_skill_pairs():
    result = load_taxonomy(str(TAXONOMY_PATH))
    pairs = [(n.role_id, n.skill_id) for n in result.valid]
    assert len(pairs) == len(set(pairs))
