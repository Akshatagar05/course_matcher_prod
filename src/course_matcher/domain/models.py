"""
Every value crossing into the system from a CSV, an API payload, or an
LLM response gets validated here first. A malformed row should fail loudly
and specifically at ingestion -- not three layers deep as a KeyError or a
silent None propagating through a composite score.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from course_matcher.config import settings
from course_matcher.domain.skill_categories import categorize_skill


def tokenize(text: str) -> set[str]:
    """Shared word-tokenizer used on BOTH sides of keyword-overlap scoring
    -- CourseIn.keyword_tokens and TaxonomyNodeIn's keyword properties.

    M-2 fix: this used to be two independently-written implementations
    that differed in whether periods were stripped before splitting.
    CourseIn stripped them (turning "Node.js" into {"node","js"}) while
    TaxonomyNodeIn did not (keeping "node.js" as one token), so the
    intersection was mathematically always empty for every punctuated
    skill name (ASP.NET Core Identity, C++, Node.js, TCP/IP, SAP S/4HANA,
    etc. -- 17 confirmed affected skills). Using one function on both
    sides makes that class of mismatch structurally impossible: whatever
    normalization rule this function applies, it applies identically to
    course text and node/skill text alike.

    "/" is also stripped (not just "," and ".") since several of the
    affected skill names use it (HTTP/2, TCP/IP, SAP BW/4HANA, SAP PI/PO) --
    the same reasoning applies: without it, "TCP/IP" stays one token here
    while a course description saying "TCP/IP networking" would still
    split differently if tokenized any other way.

    The length filter (> 2 characters) exists to drop noise words like
    "a"/"an"/"to" -- but applied blindly it also drops legitimate short
    skill tokens that carry meaning entirely in a trailing symbol, like
    "c#" or "f#" (2 characters). Those are kept regardless of length so
    a skill literally named "C#" doesn't tokenize to an empty set on
    both sides (which would make its keyword overlap always 0.0 for a
    different reason than M-2, but with an identical symptom).
    """
    normalized = text.replace(",", " ").replace(".", " ").replace("/", " ")
    tokens = set()
    for raw in normalized.split():
        tok = raw.strip().lower()
        if len(tok) > 2 or any(ch in tok for ch in "#+"):
            tokens.add(tok)
    return tokens


class TaxonomyNodeIn(BaseModel):
    role_id: str = Field(min_length=1)
    role_name: str = Field(min_length=1)
    skill_id: str = Field(min_length=1)
    skill_name: str = Field(min_length=1)
    other_skills: list[str] = Field(default_factory=list)
    taxonomy_version: str = "v1"
    proficiency: str | None = None
    reason: str | None = None
    # RM-1: explicit override for the heuristic categorize_skill()
    # fallback below. Populate from a real "SkillCategory"/"Category"
    # taxonomy column when available; if the source data doesn't have
    # one, effective_category below falls back to the heuristic
    # classifier so the E-1/M-1 fixes still work without requiring a
    # taxonomy-wide re-annotation first.
    skill_category: str | None = None

    @field_validator("other_skills", mode="before")
    @classmethod
    def split_semicolons(cls, v):
        if isinstance(v, str):
            return [s.strip() for s in v.split(";") if s.strip()]
        return v

    @property
    def node_id(self) -> str:
        return f"{self.role_id}::{self.skill_id}"

    @property
    def effective_category(self) -> str:
        """RM-1: the category used to decide which other_skills are
        genuinely "related" for context/keyword purposes. Prefers an
        explicit skill_category from the taxonomy source; falls back to
        the heuristic classifier in skill_categories.py otherwise."""
        return self.skill_category or categorize_skill(self.skill_name)

    @property
    def related_other_skills(self) -> list[str]:
        """RM-1 / E-1 / M-1 fix: other_skills filtered to same-category
        siblings only, capped to settings.taxonomy_max_context_siblings.

        This is the design-level fix underlying both E-1 (embedding query
        pollution) and M-1 (keyword denominator dilution): previously
        *every* sibling skill on the role -- regardless of topical
        relevance -- was folded into node_context_text and keyword_set
        with equal weight. For an AI-titled role, a Docker node's
        other_skills literally included "Anthropic Claude API, OpenAI
        API, Prompt Engineering...", which is how a course titled "AI
        Collaboration with Claude" ended up out-scoring a real "Docker
        Mastery" course for a Docker skill node. Filtering to
        same-category siblings (as judged by effective_category) keeps
        the genuine disambiguating value other_skills was designed for
        (e.g. distinguishing "Python for Data Scientist" from "Python for
        Backend Engineer" via same-domain siblings) while dropping
        cross-domain noise. The cap guards against the same dilution
        recurring within a single category on roles with many same-
        category siblings.
        """
        own_category = self.effective_category
        related = [s for s in self.other_skills if categorize_skill(s) == own_category]
        return related[: settings.taxonomy_max_context_siblings]

    @property
    def node_context_text(self) -> str:
        """The single most important string in the system: role context,
        never the bare skill name. This is what keeps 'Python for Data
        Scientist' separable from 'Python for Backend Engineer'.
        proficiency/reason, when present, add further disambiguating
        signal for free -- e.g. distinguishing an 'Intermediate, backend
        foundation' Python edge from a 'Beginner, data interchange' one.

        E-1 fix: this used to embed *every* other_skills entry
        unconditionally, regardless of topical relevance to this specific
        skill -- see related_other_skills above for why that's wrong.
        Only same-category siblings (capped) are included now; if none
        are related, the sentence naming siblings is omitted entirely
        rather than embedding an empty/misleading "also work with:"
        clause."""
        related = self.related_other_skills
        text = f"{self.skill_name} for the {self.role_name} role."
        if related:
            others = ", ".join(related)
            text += f" {self.role_name}s also work with: {others}."
        if self.proficiency:
            text += f" Typical proficiency: {self.proficiency}."
        if self.reason:
            text += f" Context: {self.reason}."
        return text

    @property
    def primary_keywords(self) -> set[str]:
        """Tokens from the skill's own name -- the signal that must never
        be diluted by sibling vocabulary. See weighted_keyword_overlap in
        matching/candidate_gen.py for how this is combined with
        secondary_keywords."""
        return tokenize(self.skill_name)

    @property
    def secondary_keywords(self) -> set[str]:
        """Tokens from same-category sibling skills only (see
        related_other_skills) -- real disambiguating signal, but weighted
        down relative to primary_keywords so it can add context without
        being able to outweigh the skill's own name."""
        return tokenize(" ".join(self.related_other_skills))

    @property
    def keyword_set(self) -> set[str]:
        """Retained for backward compatibility with any external caller
        that used the old unweighted union directly. New pipeline code
        should prefer primary_keywords/secondary_keywords with
        matching.candidate_gen.weighted_keyword_overlap, which is what
        generate_candidates()/generate_candidates_for_nodes() now use --
        this property is no longer consulted by the matching pipeline
        itself, but is kept, and now built from the same M-1/M-2-fixed
        (category-filtered, shared-tokenizer) inputs, so any remaining
        external use also benefits from both fixes."""
        return self.primary_keywords | self.secondary_keywords


class CourseIn(BaseModel):
    course_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_type: str
    title: str = Field(min_length=1)
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    rating: float | None = None
    review_count: float | None = None
    url: str | None = None
    provider: str | None = None
    duration: str | None = None
    paid_unpaid: str | None = None
    certification: str | None = None
    level: str | None = None
    language: str | None = None
    instructors: str | None = None
    # DQ-1 fix: populated by db.repository.detect_and_flag_duplicates(),
    # not at row-validation time -- a course starts as is_duplicate=False
    # / duplicate_of_course_id=None until cross-catalog duplicate
    # detection has actually run against the full course set. See that
    # function's docstring for what counts as a duplicate and how the
    # "keeper" is chosen.
    is_duplicate: bool = False
    duplicate_of_course_id: str | None = None

    @field_validator("source_type")
    @classmethod
    def valid_source_type(cls, v: str) -> str:
        if v not in ("aggregator", "official"):
            raise ValueError(f"source_type must be 'aggregator' or 'official', got {v!r}")
        return v

    @field_validator("tags", mode="before")
    @classmethod
    def split_semicolons(cls, v):
        if isinstance(v, str):
            return [s.strip() for s in v.split(";") if s.strip()]
        return v

    @field_validator("rating")
    @classmethod
    def rating_range(cls, v: float | None) -> float | None:
        if v is not None and not (0 <= v <= 5):
            raise ValueError(f"rating must be between 0 and 5, got {v}")
        return v

    @property
    def match_text(self) -> str:
        """title+description alone under-signals for scraped exports where
        the skill this course was found for (searched_skill -> tags) is
        known ground truth, not something to re-infer from prose -- fold
        it in so Tier 2 embedding similarity actually benefits from it."""
        tag_text = f" Skills: {', '.join(self.tags)}." if self.tags else ""
        return f"{self.title}. {self.description}{tag_text}"

    @property
    def keyword_tokens(self) -> set[str]:
        """M-2 fix: now delegates to the shared `tokenize()` function also
        used by TaxonomyNodeIn, instead of a separately-maintained,
        subtly-different implementation. See tokenize()'s docstring for
        why the mismatch mattered."""
        text = f"{self.title} {self.description} {' '.join(self.tags)}"
        return tokenize(text)

    @property
    def content_hash(self) -> str:
        """Used for idempotency: if this hash hasn't changed since the last
        run, the course doesn't need to be re-matched."""
        import hashlib

        payload = f"{self.title}|{self.description}|{','.join(sorted(self.tags))}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class MappingRow(BaseModel):
    course_id: str
    role_id: str
    role_name: str
    skill_id: str
    skill_name: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    method: str  # "crosswalk" | "embedding" | "llm" | "llm_guaranteed"
    taxonomy_version: str = "v1"