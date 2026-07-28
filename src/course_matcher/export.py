"""
Shapes the flat recommendation+course rows from the DB into the nested
JSON structure people actually want to read/consume:

    {
      "Cloud Architect": {
        "AWS": [
          {"course_name": ..., "rating": ..., "description": ...,
           "url": ..., "confidence_score": ...},
          ... up to top_n ...
        ],
        "Kubernetes": [ ... ],
        ...
      },
      "DevOps Engineer": { ... },
      ...
    }

One entry per role, one nested entry per skill under that role, each a
ranked list of course dicts (rank order is preserved from the query, so
this is just a grouping pass -- no re-sorting needed).
"""
from __future__ import annotations

import json

from sqlalchemy.orm import Session

from course_matcher.db import repository as repo
from course_matcher.logging_config import get_logger

log = get_logger(__name__)


def build_recommendation_export(session: Session, taxonomy_version: str) -> dict:
    rows = repo.get_recommendation_export_rows(session, taxonomy_version)
    out: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        role_bucket = out.setdefault(r["role_name"], {})
        skill_bucket = role_bucket.setdefault(r["skill_name"], [])
        skill_bucket.append(
            {
                "course_name": r["course_name"],
                "rating": r["rating"],
                "description": r["description"],
                "url": r["url"],
                "publisher": r["provider"],
                "duration": r["duration"],
                "paid_unpaid": r["paid_unpaid"],
                "certification": r["certification"],
                "level": r["level"],
                "language": r["language"],
                "instructors": r["instructors"],
                "provider_authority_score": round(r["provider_authority_score"], 4)
                if r["provider_authority_score"] is not None
                else None,
                "confidence_score": round(r["confidence_score"], 4) if r["confidence_score"] is not None else None,
            }
        )
    return out


def export_recommendations_json(session: Session, taxonomy_version: str, out_path: str = "recommendations.json") -> str:
    """Writes the nested export to out_path and returns the path. Roles/
    skills with zero courses clearing the relevance floor simply don't
    appear here -- see repo.get_top5's sibling CoverageGap query for those."""
    data = build_recommendation_export(session, taxonomy_version)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    log.info("recommendations_exported", extra={"path": out_path, "roles": len(data)})
    return out_path