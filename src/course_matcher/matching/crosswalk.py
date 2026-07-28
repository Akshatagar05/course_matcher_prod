from __future__ import annotations

import csv

from course_matcher.domain.models import CourseIn, TaxonomyNodeIn
from course_matcher.matching.embedder import TfidfEmbedder


def bootstrap_suggestions(
    distinct_tags: list[str],
    nodes: list[TaxonomyNodeIn],
    top_k: int = 3,
    out_csv: str = "crosswalk_review.csv",
) -> str:
    """Writes a review CSV for a human to approve/reject -- turns 'map N
    tags against the whole taxonomy cold' into 'review a short suggested
    list per tag'. Feed the approved rows to loaders.load_crosswalk()
    and repository.upsert_crosswalk_entries()."""
    if not distinct_tags:
        raise ValueError("no tags to bootstrap suggestions for")

    embedder = TfidfEmbedder()
    node_texts = [n.node_context_text for n in nodes]
    embedder.fit(distinct_tags + node_texts)

    tag_vecs = embedder.embed(distinct_tags)
    node_vecs = embedder.embed(node_texts)
    sim = embedder.similarity_matrix(tag_vecs, node_vecs)

    rows = []
    for i, tag in enumerate(distinct_tags):
        ranked_idx = sim[i].argsort()[::-1][:top_k]
        for rank, idx in enumerate(ranked_idx, start=1):
            node = nodes[idx]
            rows.append(
                {
                    "source_tag": tag,
                    "suggestion_rank": rank,
                    "role_id": node.role_id,
                    "role_name": node.role_name,
                    "skill_id": node.skill_id,
                    "skill_name": node.skill_name,
                    "similarity": round(float(sim[i][idx]), 3),
                    "decision": "",
                }
            )

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def apply_crosswalk(course: CourseIn, crosswalk: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for tag in course.tags:
        pairs.update(crosswalk.get(tag.strip().lower(), []))
    return list(pairs)
