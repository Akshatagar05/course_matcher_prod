"""
Tier/prestige signal for *who* actually built or teaches a course --
distinct from `authority_score` (which scores the *source_type*, i.e.
official-vendor-docs vs. third-party aggregator, per role/skill node).

Why this is a separate signal instead of folded into authority_score:
authority_score answers "is this from the primary/official source for this
skill". provider_authority_score answers a different question that only
makes sense *within* the aggregator population: "of the many aggregator
listings, is this one backed by a recognized company/university, or taught
by a known instructor". A Coursera course built by Google or DeepLearning.AI
is a meaningfully stronger signal than an unbranded Coursera listing on the
same topic, even though both are equally "aggregator" for authority-tier
purposes.

Official-source rows (source_type == "official") are deliberately excluded
(return None) rather than scored low: an AWS page in the AWS docs *is* AWS,
so there is no separate third-party "who backs this" question to ask, and
scraped official exports usually don't even carry provider/instructor
columns. Scoring them 0 would incorrectly punish them for lacking metadata
that doesn't apply to them; excluding them lets composite_score() drop the
signal and renormalize weights across the ones that remain, matching the
pattern already used for authority/engagement/recency.

The PRESTIGE_PROVIDERS / PRESTIGE_INSTRUCTORS dicts below are the
built-in seed data -- enough for this to work out of the box with zero
setup. For real curation, use the DB-backed tables instead:
`authorized_providers` / `authorized_instructors` (db/models.py),
populated via `course-matcher ingest-provider-authority provider_authority.csv`
and `course-matcher ingest-instructor-authority instructor_authority.csv`
(sample CSVs at the project root). merged_provider_table() /
merged_instructor_table() layer the curated DB rows on top of the seed
dicts (curated wins on a name collision, seed fills in everything else),
so adding a new "authentic" company or instructor never requires a code
change or a deploy.
"""
from __future__ import annotations

import re

# --- Known providers -> prestige score (0-1) -------------------------------
# Deliberately coarse tiers, not a precise leaderboard: getting the *relative*
# ordering directionally right (mega-cap tech / top-20 university > a mid-size
# bootcamp brand > an anonymous individual) is what the weighting needs, not
# a precise ranking. Keys are lowercased for matching; extend freely as new
# sources are onboarded -- this is data, not logic.
PRESTIGE_PROVIDERS: dict[str, float] = {
    # Tier 1 -- mega-cap tech / creators of the technology itself (0.95-1.0)
    "google": 1.0,
    "google cloud": 1.0,
    "microsoft": 1.0,
    "amazon web services": 1.0,
    "aws": 1.0,
    "meta": 0.95,
    "ibm": 0.95,
    "deeplearning.ai": 0.95,
    "cisco learning and certifications": 0.9,
    # Tier 2 -- well-known universities (0.85-0.95)
    "university of michigan": 0.9,
    "stanford university": 0.95,
    "duke university": 0.9,
    "johns hopkins university": 0.9,
    "vanderbilt university": 0.85,
    "university of colorado boulder": 0.85,
    "university of colorado system": 0.85,
    "university of california, davis": 0.85,
    "university of california, irvine": 0.85,
    "university of california, santa cruz": 0.85,
    "university of illinois urbana-champaign": 0.9,
    "macquarie university": 0.85,
    "rice university": 0.85,
    # Tier 3 -- recognized ed-tech / training brands (0.55-0.8)
    # NOTE (R-3 fix): "coursera" / "udemy" and other hosting-PLATFORM
    # names are deliberately absent from this table -- see
    # HOSTING_PLATFORM_NAMES below. When a course's `provider` field
    # literally reads "Coursera" (95 confirmed rows in the shipped
    # sample data), that's virtually always the scraper's fallback
    # value for "no real institutional provider could be identified",
    # not a genuine claim that Coursera-the-company produced the
    # content -- so it must not silently earn a real prestige score
    # the way "Google" or "IBM" legitimately would.
    "packt": 0.65,
    "pearson": 0.7,
    "john wiley & sons": 0.7,
    "scrimba": 0.65,
    "codio": 0.6,
    "infosec": 0.65,
    "kodekloud": 0.65,
    "whizlabs": 0.6,
    "edureka": 0.6,
    "educba": 0.55,
    "board infinity": 0.55,
    "learnkarts": 0.55,
    "learnquest": 0.55,
    "skillup": 0.55,
    "skillshare": 0.55,
    "madecraft": 0.6,
}

# --- Known instructors -> prestige score (0-1) ------------------------------
# Named individuals with wide recognition in their field. Matched
# case-insensitively against each name found in the (often semicolon/comma
# separated, sometimes messy) `instructors` column.
PRESTIGE_INSTRUCTORS: dict[str, float] = {
    "andrew ng": 1.0,
    "noah gift": 0.85,
    "angela yu": 0.85,
    "jose portilla": 0.8,
    "colt steele": 0.8,
}

# Blend weights when *both* a provider and an instructor signal are present.
# Provider/institutional backing is weighted higher: it's a structured,
# verifiable field, whereas `instructors` is free text of wildly inconsistent
# quality across sources (see raw_folder.py) and is treated as corroborating,
# not primary, evidence.
_PROVIDER_BLEND_WEIGHT = 0.65
_INSTRUCTOR_BLEND_WEIGHT = 0.35

# Given to an aggregator course whose provider/instructor field is populated
# but doesn't match any known prestige entry -- "this is a real, named party"
# is still weakly informative and sits at the midpoint, neither rewarded nor
# punished relative to an average course.
BASELINE_NAMED_SCORE = 0.5


# R-3 fix: hosting-platform names that show up in the `provider` column
# as a scraper fallback (no real institutional provider was identified,
# so the platform's own name got written there instead) rather than as
# a genuine claim of platform-produced content. Treated as equivalent to
# a missing/blank provider -- see provider_authority_for below -- instead
# of either a recognized prestige entry or even the neutral
# BASELINE_NAMED_SCORE "real but unrecognized provider" score, since
# "Coursera" in this field is not evidence of *any* named party backing
# the course; it's the same signal as no provider at all.
HOSTING_PLATFORM_NAMES: frozenset[str] = frozenset({
    "coursera", "udemy", "edx", "linkedin learning", "pluralsight", "skillshare",
})


def _normalize(name: str) -> str:
    return name.strip().lower()


def _match_prestige(name: str | None, table: dict[str, float]) -> float | None:
    if not name or not name.strip():
        return None
    key = _normalize(name)
    if key in table:
        return table[key]
    # R-1 fix: this used to be raw substring containment
    # (`known in key or key in known`), with no lower bound on
    # substring length/specificity -- so an unrelated "Google X"-named
    # provider could inherit Google's 1.0 prestige score just because
    # the string "google" appears somewhere inside it (or vice versa).
    # Word-boundary regex matching still catches the intended cases
    # ("Google Cloud Training" -> "google") but requires the known name
    # to appear as whole word(s), not merely as a contiguous substring
    # inside an unrelated longer word.
    best: float | None = None
    for known, score in table.items():
        pattern = r"(?<!\w)" + re.escape(known) + r"(?!\w)"
        if re.search(pattern, key) or re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", known):
            if best is None or score > best:
                best = score
    return best


def _best_instructor_score(instructors: str | None, table: dict[str, float]) -> float | None:
    if not instructors or not instructors.strip():
        return None
    names = [n.strip() for n in instructors.replace(";", ",").split(",") if n.strip()]
    if not names:
        return None
    matched = [s for n in names if (s := _match_prestige(n, table)) is not None]
    if matched:
        return max(matched)
    return BASELINE_NAMED_SCORE  # named instructor(s), just not a recognized one


def merged_provider_table(curated: dict[str, float] | None) -> dict[str, float]:
    """Curated (DB-backed, ingested from provider_authority.csv via
    `course-matcher ingest-provider-authority`) entries take precedence
    over the built-in seed table on key collision, but the seed table
    still fills in anything the curated list hasn't covered yet -- so an
    empty/missing curation file degrades gracefully to the shipped
    defaults instead of losing every existing brand match."""
    if not curated:
        return PRESTIGE_PROVIDERS
    return {**PRESTIGE_PROVIDERS, **curated}


def merged_instructor_table(curated: dict[str, float] | None) -> dict[str, float]:
    if not curated:
        return PRESTIGE_INSTRUCTORS
    return {**PRESTIGE_INSTRUCTORS, **curated}


def provider_authority_for(
    source_type: str,
    provider: str | None,
    instructors: str | None,
    provider_table: dict[str, float] | None = None,
    instructor_table: dict[str, float] | None = None,
) -> float | None:
    """The provider/instructor prestige signal for one course.

    provider_table / instructor_table let a caller supply the merged
    (seed + DB-curated) lookup tables -- see merged_provider_table() /
    merged_instructor_table() -- so this stays a pure function that
    doesn't need to know how the tables were assembled. Omit them to fall
    back to the built-in seed tables only (PRESTIGE_PROVIDERS /
    PRESTIGE_INSTRUCTORS), which is fine for zero-setup use.

    Returns None (signal excluded, weight renormalized elsewhere) when:
      - the course is from an "official" source (question doesn't apply), or
      - it's an aggregator course with neither a provider nor an instructor
        on record (nothing to score -- guessing a baseline here would be
        indistinguishable from rewarding missing data).
    """
    if source_type != "aggregator":
        return None

    provider_table = provider_table if provider_table is not None else PRESTIGE_PROVIDERS
    instructor_table = instructor_table if instructor_table is not None else PRESTIGE_INSTRUCTORS

    provider_score: float | None
    if provider and _normalize(provider) in HOSTING_PLATFORM_NAMES:
        # R-3 fix: a bare hosting-platform name in `provider` carries no
        # real "who backs this" signal -- treat exactly like a blank
        # provider field rather than matching it against the prestige
        # table or crediting it with the neutral named-provider baseline.
        provider_score = None
    else:
        provider_score = _match_prestige(provider, provider_table)
        if provider_score is None and provider and provider.strip():
            provider_score = BASELINE_NAMED_SCORE  # real but unrecognized provider

    instructor_score = _best_instructor_score(instructors, instructor_table)

    if provider_score is None and instructor_score is None:
        return None
    if instructor_score is None:
        return provider_score
    if provider_score is None:
        return instructor_score
    return _PROVIDER_BLEND_WEIGHT * provider_score + _INSTRUCTOR_BLEND_WEIGHT * instructor_score