from __future__ import annotations

from dataclasses import dataclass

from course_matcher.config import settings
from course_matcher.ranking.provider_authority import provider_authority_for


def composite_score(
    relevance: float | None,
    authority: float | None,
    provider_authority: float | None,
    engagement: float | None,
    recency: float | None,
    weights: dict[str, float] | None = None,
) -> float | None:
    """Null-safe weighted average over whichever signals are actually
    available for this course. Any signal that's None (e.g. `recency` when
    no publish date is known, or `provider_authority` for an official-source
    course -- see provider_authority.py) is dropped entirely and the
    remaining weights are renormalized to sum back to 1, so a missing signal
    never silently drags the score toward zero."""
    weights = weights or settings.ranking_weights
    signals = {
        "relevance": relevance,
        "authority": authority,
        "provider_authority": provider_authority,
        "engagement": engagement,
        "recency": recency,
    }
    active = {k: v for k, v in signals.items() if v is not None}
    if not active:
        return None
    total_weight = sum(weights[k] for k in active)
    return sum((weights[k] / total_weight) * v for k, v in active.items())


def authority_for(authority_map: dict[str, dict[str, float]], role_id: str, skill_id: str, source_type: str) -> float | None:
    tiers = authority_map.get(f"{role_id}::{skill_id}")
    if tiers is None:
        return None
    return tiers.get(source_type)


def engagement_for(rating: float | None) -> float | None:
    if rating is None:
        return None
    return min(rating / 5.0, 1.0)


@dataclass
class RankedCourse:
    role_id: str
    role_name: str
    skill_id: str
    skill_name: str
    rank: int
    course_id: str
    title: str
    source_type: str
    relevance_score: float
    authority_score: float | None
    provider_authority_score: float | None
    engagement_score: float | None
    composite_score: float
    reserved_slot: bool = False


def build_top5(
    mapping_rows: list[dict],
    courses_by_id: dict,
    authority_map: dict[str, dict[str, float]],
    provider_table: dict[str, float] | None = None,
    instructor_table: dict[str, float] | None = None,
    top_n: int | None = None,
) -> tuple[list[RankedCourse], list[tuple[str, str, str, str]]]:
    """Returns (ranked_courses, coverage_gaps). coverage_gaps is
    (role_id, role_name, skill_id, skill_name) for any node where nothing
    cleared min_relevance_floor -- a visible gap beats a padded slot.

    provider_table / instructor_table are the *merged* (seed + DB-curated)
    prestige lookups -- see provider_authority.merged_provider_table() /
    merged_instructor_table(). Pass None to fall back to the built-in seed
    tables only."""
    top_n = top_n or settings.top_n
    by_node: dict[tuple[str, str], list[dict]] = {}
    for row in mapping_rows:
        by_node.setdefault((row["role_id"], row["skill_id"]), []).append(row)

    results: list[RankedCourse] = []
    coverage_gaps: list[tuple[str, str, str, str]] = []

    for (role_id, skill_id), rows in by_node.items():
        # RE-1 fix: method="llm_guaranteed" used to bypass min_relevance_floor
        # *entirely* -- any guarantee-tier row made it through regardless of
        # score. That amplified E-1/M-1: a node with no genuine coverage
        # could surface a wildly-off-topic top candidate (drawn from the
        # same polluted embedding/keyword pipeline) as a guaranteed,
        # floor-bypassing recommendation. guarantee_min_relevance_floor is a
        # real, lower floor for this tier -- not unlimited bypass -- so a
        # forced pick still needs a minimum of honest usefulness to be shown
        # at all; below it, a visible coverage gap is preferred.
        rows = [
            r for r in rows
            if r["relevance_score"] >= settings.min_relevance_floor
            or (r.get("method") == "llm_guaranteed" and r["relevance_score"] >= settings.guarantee_min_relevance_floor)
        ]
        # DQ-1 fix: a course flagged as a duplicate (see
        # db.repository.detect_and_flag_duplicates) is excluded from
        # candidate consideration entirely -- previously, real
        # duplicate/near-duplicate courses (confirmed: "Google Data
        # Analytics" x5 regional mirrors, 17 duplicate titles in the
        # Coursera file) could each independently clear
        # min_relevance_floor and burn multiple top-5/top-10 slots on
        # what is functionally the same course, and could satisfy
        # coverage_rescue_min_courses/guarantee_min_courses while masking
        # genuinely thin real coverage. courses_by_id may not carry the
        # is_duplicate flag for every caller (e.g. a minimal test double)
        # -- getattr defaults to False so callers that don't model
        # duplicates at all see unchanged behavior.
        rows = [r for r in rows if not getattr(courses_by_id.get(r["course_id"]), "is_duplicate", False)]
        if not rows:
            sample = mapping_rows[0] if mapping_rows else None
            # role_name/skill_name for the gap report come from any row that referenced this node
            any_row = next((r for r in mapping_rows if r["role_id"] == role_id and r["skill_id"] == skill_id), sample)
            coverage_gaps.append((role_id, any_row["role_name"], skill_id, any_row["skill_name"]))
            continue

        scored = []
        for row in rows:
            course = courses_by_id[row["course_id"]]
            authority = authority_for(authority_map, role_id, skill_id, course.source_type)
            provider_authority = provider_authority_for(
                course.source_type, course.provider, course.instructors, provider_table, instructor_table
            )
            engagement = engagement_for(course.rating)
            comp = composite_score(row["relevance_score"], authority, provider_authority, engagement, recency=None)
            scored.append((comp, row, course, authority, provider_authority, engagement))
        scored.sort(key=lambda t: t[0], reverse=True)

        top = scored[:top_n]

        reserved_course_id: str | None = None
        node_has_authority_data = f"{role_id}::{skill_id}" in authority_map
        if node_has_authority_data:
            has_official_in_top = any(c.source_type == "official" for _, _, c, _, _, _ in top)
            if not has_official_in_top:
                official_candidates = [
                    t for t in scored if t[2].source_type == "official" and t[1]["relevance_score"] >= settings.min_relevance_for_reserved_slot
                ]
                if official_candidates:
                    best_official = official_candidates[0]
                    reserved_course_id = best_official[2].course_id
                    top = top[:-1] + [best_official]
                    top.sort(key=lambda t: t[0], reverse=True)

        for rank, (comp, row, course, authority, provider_authority, engagement) in enumerate(top, start=1):
            results.append(
                RankedCourse(
                    role_id=role_id,
                    role_name=row["role_name"],
                    skill_id=skill_id,
                    skill_name=row["skill_name"],
                    rank=rank,
                    course_id=course.course_id,
                    title=course.title,
                    source_type=course.source_type,
                    relevance_score=row["relevance_score"],
                    authority_score=authority,
                    provider_authority_score=provider_authority,
                    engagement_score=engagement,
                    composite_score=round(comp, 4) if comp is not None else 0.0,
                    reserved_slot=(course.course_id == reserved_course_id),
                )
            )
    return results, coverage_gaps