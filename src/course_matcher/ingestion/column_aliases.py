"""
Real spreadsheets don't use snake_case. `RoleID`, `Role ID`, `role_id`,
and `ROLEID` should all mean the same thing to the loader -- this module
is the one place that decides what a header means, so every ingestion
path (taxonomy, courses, crosswalk, authority) gets the same tolerance.
"""
from __future__ import annotations


def _normalize_key(header: object) -> str:
    return str(header).strip().lower().replace("_", "").replace(" ", "").replace("-", "")


def build_alias_lookup(alias_groups: dict[str, list[str]]) -> dict[str, str]:
    """alias_groups: {canonical_name: [other names it might appear as]}.
    The canonical name itself is always included, so case/spacing variants
    of it match with zero extra configuration."""
    lookup: dict[str, str] = {}
    for canonical, aliases in alias_groups.items():
        for name in (canonical, *aliases):
            lookup[_normalize_key(name)] = canonical
    return lookup


def remap_headers(row: dict, alias_lookup: dict[str, str]) -> dict:
    """Unrecognized headers pass through unchanged -- harmless extras like
    a `Notes` or `InternalID` column don't need to be in the alias map to
    avoid breaking anything, they just won't be used."""
    out = {}
    for k, v in row.items():
        canonical = alias_lookup.get(_normalize_key(k))
        out[canonical or k] = v
    return out


def clean_id(value: object) -> str | None:
    """Excel commonly stores a numeric-looking ID as a float (1.0, 852.0)
    -- str()'d naively that becomes "1.0", "852.0", which is an ugly,
    easy-to-mismatch ID everywhere else that references it. Strip the
    trailing .0 when the value is actually a whole number -- whether it
    arrives as a native float (xlsx) or as literal text (csv/txt/json
    exported from something that already stringified it, e.g. "1.0")."""
    if value is None:
        return None
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    s = str(value).strip()
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return s  # not numeric at all -- leave it exactly as-is
    return str(int(f)) if f.is_integer() else s


TAXONOMY_ALIASES = build_alias_lookup({
    "role_id": ["RoleID", "Role ID"],
    "role_name": ["RoleName", "Role Name", "Role"],
    "skill_id": ["SkillID", "Skill ID"],
    "skill_name": ["SkillName", "Skill Name", "Skill"],
    "other_skills": ["OtherSkills", "Other Skills"],
    # RM-1: optional explicit category override for TaxonomyNodeIn.skill_category
    # (e.g. "infra_tooling", "ai_product") -- see domain/skill_categories.py
    # for the heuristic fallback used when this column isn't provided.
    "skill_category": ["SkillCategory", "Skill Category", "Category"],
    "proficiency": ["Proficiency", "Level", "SkillLevel"],
    "reason": ["Reason", "Notes", "Rationale", "Context"],
    "taxonomy_version": ["TaxonomyVersion", "Version"],
})

PROVIDER_AUTHORITY_ALIASES = build_alias_lookup({
    "provider_name": ["ProviderName", "Provider Name", "Provider", "Company", "CompanyName", "Company Name"],
    "prestige_score": ["PrestigeScore", "Prestige Score", "Score", "Tier Score", "TierScore"],
    "tier_label": ["TierLabel", "Tier Label", "Tier", "Notes"],
})

INSTRUCTOR_AUTHORITY_ALIASES = build_alias_lookup({
    "instructor_name": ["InstructorName", "Instructor Name", "Instructor", "Name"],
    "prestige_score": ["PrestigeScore", "Prestige Score", "Score", "Tier Score", "TierScore"],
})

COURSE_ALIASES = build_alias_lookup({
    "course_id": ["CourseID", "Course ID", "Id", "ID"],
    "source": ["Source", "Platform"],
    "source_type": ["SourceType", "Source Type"],
    "title": ["Title", "CourseTitle", "Course Title", "Name", "CourseName", "Course Name"],
    "description": ["Description", "Desc", "Summary"],
    "tags": ["Tags", "Categories", "Category", "Skills"],
    "rating": ["Rating", "Stars"],
    "review_count": ["ReviewCount", "Review Count", "Reviews", "NumReviews", "Enrollments"],
    "url": ["URL", "Course URL", "CourseURL", "Link", "Course Link"],
    "provider": ["Provider"],
    "duration": ["Duration", "Course Duration"],
    "paid_unpaid": ["Paid/Unpaid", "Paid Unpaid", "Pricing", "Price"],
    "certification": ["Certification", "Certificate"],
    "level": ["Level", "Difficulty"],
    "language": ["Language"],
    "instructors": ["Instructors", "Instructor"],
})

# Columns that carry the same information a `tags` column would, just
# under a scraper-specific name and sometimes split across two columns.
# searched_skill in particular is the strongest signal in the whole file:
# it's literally the skill the scraper searched for when it found the
# course, not something inferred after the fact.
SKILL_LIST_COLUMNS = ("skills_covered", "searched_skill")


def expand_taxonomy_edge_list(rows: list[dict]) -> list[dict]:
    """
    Taxonomy data is naturally an edge list: one row per (role, skill)
    pair, not one row per role with a pre-computed "other skills" column.
    If `other_skills` isn't already present, derive it by grouping every
    row sharing the same role_id and collecting the other skill names --
    this is what the real 163-role / 15-skill-each source file looks like,
    and requiring users to pre-flatten that themselves is unnecessary work
    this loader can just do.

    T-1 fix: this used to check `any(r.get("other_skills") for r in rows)`
    -- if ANY row anywhere in the whole batch already had other_skills
    populated, derivation was skipped for EVERY row, not just the one that
    had it. A single manually-annotated row (or a stray non-empty cell
    from a bad Excel paste) silently disabled sibling-skill context for
    the entire file, with no error/warning logged -- thinning
    node_context_text/keyword_set for every other node in that run. The
    check is now per-row: a row only skips derivation if IT ALREADY has a
    non-blank other_skills value; every other row in the same batch still
    gets other_skills derived normally.
    """
    if not rows:
        return rows

    skills_by_role: dict[str, list[str]] = {}
    for r in rows:
        rid = clean_id(r.get("role_id"))
        sname = str(r.get("skill_name") or "").strip()
        if rid and sname:
            skills_by_role.setdefault(rid, []).append(sname)

    out = []
    for r in rows:
        r = dict(r)
        if r.get("other_skills"):
            # This row already has explicit other_skills -- don't override it.
            out.append(r)
            continue
        rid = clean_id(r.get("role_id"))
        sname = str(r.get("skill_name") or "").strip()
        seen: set[str] = set()
        others = []
        for s in skills_by_role.get(rid, []):
            if s != sname and s not in seen:
                seen.add(s)
                others.append(s)
        r["other_skills"] = others
        out.append(r)
    return out