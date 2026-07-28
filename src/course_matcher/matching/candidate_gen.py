from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from course_matcher.config import settings
from course_matcher.domain.models import CourseIn, TaxonomyNodeIn
from course_matcher.matching.embedder import get_embedder


@dataclass
class Candidate:
    course_id: str
    role_id: str
    role_name: str
    skill_id: str
    skill_name: str
    cosine: float
    keyword_overlap: float
    final_score: float
    suspected: bool = False
    suspect_reason: str = ""


def keyword_overlap(course_tokens: set[str], node_keywords: set[str]) -> float:
    """Legacy unweighted overlap, kept for backward compatibility with any
    external caller that passes a plain token set directly (e.g. against
    TaxonomyNodeIn.keyword_set). The matching pipeline itself no longer
    calls this -- see weighted_keyword_overlap below, which is the M-1
    fix and is what generate_candidates()/generate_candidates_for_nodes()
    use now."""
    if not node_keywords:
        return 0.0
    return len(course_tokens & node_keywords) / len(node_keywords)


def weighted_keyword_overlap(course_tokens: set[str], node: TaxonomyNodeIn) -> float:
    """M-1 fix: keyword_overlap's denominator used to be
    `len(node.keyword_set)`, where keyword_set was built from the skill
    name PLUS every other_skills token, unfiltered. For an AI-titled role,
    a Docker node's other_skills alone could contribute ~20 unrelated
    tokens ("Anthropic Claude API", "OpenAI API", "Prompt Engineering",
    ...), so a course matching several of those (an AI-product course)
    scored *higher* than a real "Docker Mastery" course matching only
    "docker" out of that same bloated denominator -- the bug ran in the
    wrong direction on purpose-built disambiguating data.

    This replaces the flat set-intersection ratio with a weighted overlap
    over two separately-scored token groups (see
    TaxonomyNodeIn.primary_keywords / secondary_keywords, themselves a
    product of the RM-1 category filter):
      - primary tokens (the skill's own name) count at
        settings.keyword_primary_weight (default 1.0)
      - secondary tokens (same-category sibling skills only, capped) count
        at settings.keyword_secondary_weight (default 0.25)

    Both the numerator and denominator use the same weights, so the
    result stays in [0, 1] like the original function, and a skill with
    no siblings at all degrades gracefully to the same ratio the old
    function would have produced against skill_name alone.
    """
    primary = node.primary_keywords
    secondary = node.secondary_keywords
    primary_w = settings.keyword_primary_weight
    secondary_w = settings.keyword_secondary_weight

    denom = len(primary) * primary_w + len(secondary) * secondary_w
    if denom <= 0:
        return 0.0

    num = len(course_tokens & primary) * primary_w + len(course_tokens & secondary) * secondary_w
    return num / denom


def weighted_keyword_overlap_matrix(
    course_tokens_list: list[set[str]], nodes: list[TaxonomyNodeIn]
) -> np.ndarray:
    """CG-1 fix: vectorized equivalent of calling weighted_keyword_overlap()
    once per (course, node) pair inside a Python double loop.

    generate_candidates()/generate_candidates_for_nodes() used to drop into
    a nested `for course: for node:` loop *after* already computing the
    embedding similarity matrix in one vectorized call -- so the similarity
    step was fast, but the keyword-overlap + blend step immediately after it
    allocated a fresh set-intersection per pair (course_tokens & primary,
    course_tokens & secondary) and summed the result in pure Python. At real
    catalog sizes (thousands of courses x thousands of taxonomy nodes) this
    dominates wall-clock time -- especially the guarantee-coverage reverse
    search (full catalog x under-covered nodes), which is exactly the case
    where scale matters most.

    This builds one shared vocabulary across every course/primary/secondary
    token set, represents each side as a boolean (n x vocab) matrix, and
    computes both weighted numerator and denominator via matrix
    multiplication instead of per-pair Python set operations. The formula
    is identical to weighted_keyword_overlap() -- same weights, same
    graceful degradation to 0.0 when a node has no keywords at all -- so
    results match the old per-pair function within floating-point
    tolerance; only the computation strategy changed.

    Returns an (n_courses, n_nodes) float array.
    """
    n_courses = len(course_tokens_list)
    n_nodes = len(nodes)
    if n_courses == 0 or n_nodes == 0:
        return np.zeros((n_courses, n_nodes), dtype=np.float64)

    primary_sets = [n.primary_keywords for n in nodes]
    secondary_sets = [n.secondary_keywords for n in nodes]

    vocab: dict[str, int] = {}
    for tokens in course_tokens_list:
        for tok in tokens:
            vocab.setdefault(tok, len(vocab))
    for tokens in primary_sets:
        for tok in tokens:
            vocab.setdefault(tok, len(vocab))
    for tokens in secondary_sets:
        for tok in tokens:
            vocab.setdefault(tok, len(vocab))

    if not vocab:
        return np.zeros((n_courses, n_nodes), dtype=np.float64)

    vocab_size = len(vocab)

    def _to_bool_matrix(sets_list: list[set[str]], n_rows: int) -> np.ndarray:
        mat = np.zeros((n_rows, vocab_size), dtype=bool)
        for i, tokens in enumerate(sets_list):
            if tokens:
                idx = [vocab[t] for t in tokens]
                mat[i, idx] = True
        return mat

    course_mat = _to_bool_matrix(course_tokens_list, n_courses)
    primary_mat = _to_bool_matrix(primary_sets, n_nodes)
    secondary_mat = _to_bool_matrix(secondary_sets, n_nodes)

    primary_w = settings.keyword_primary_weight
    secondary_w = settings.keyword_secondary_weight

    # (n_courses x vocab) @ (vocab x n_nodes) -> (n_courses x n_nodes),
    # i.e. |course_tokens & primary/secondary| per pair, computed for every
    # pair at once instead of one set intersection at a time.
    primary_overlap = course_mat.astype(np.float64) @ primary_mat.T.astype(np.float64)
    secondary_overlap = course_mat.astype(np.float64) @ secondary_mat.T.astype(np.float64)

    numerator = primary_w * primary_overlap + secondary_w * secondary_overlap
    denom_per_node = primary_w * primary_mat.sum(axis=1) + secondary_w * secondary_mat.sum(axis=1)
    denom_per_node = denom_per_node.astype(np.float64)

    result = np.zeros((n_courses, n_nodes), dtype=np.float64)
    nonzero = denom_per_node > 0
    if nonzero.any():
        result[:, nonzero] = numerator[:, nonzero] / denom_per_node[nonzero]
    return result


def is_confidently_matched(candidate: Candidate) -> bool:
    """RE-2 fix: true only when a Tier-2 candidate is confident enough to
    auto-accept as method="embedding" in pipeline/run.py, completely
    skipping Tier-3 LLM verification -- the one safety net designed to
    catch a topically-wrong course that a polluted embedding/keyword
    score (E-1/M-1) ranked highest.

    Previously this was `final_score > mid_confidence_high` alone. A
    blended score can clear that threshold even when one of its two
    components is near-zero (e.g. a very high cosine similarity propped
    up by essentially no real keyword overlap, or vice versa) -- exactly
    the shape of the E-1/M-1 pollution bug. Requiring cosine similarity
    AND keyword overlap to each individually clear their own floor means
    a candidate only auto-accepts when both independent signals agree
    it's relevant.

    Extracted as its own function (rather than left inline in
    pipeline/run.py) specifically so this gate is independently unit-
    testable without needing to exercise the full pipeline.
    """
    return (
        not candidate.suspected
        and candidate.final_score > settings.mid_confidence_high
        and candidate.cosine >= settings.mid_confidence_min_cosine
        and candidate.keyword_overlap >= settings.mid_confidence_min_keyword
    )


def _nodes_by_skill_name(nodes: list[TaxonomyNodeIn]) -> dict[str, list[TaxonomyNodeIn]]:
    grouped: dict[str, list[TaxonomyNodeIn]] = {}
    for n in nodes:
        grouped.setdefault(n.skill_name.lower(), []).append(n)
    return grouped


def generate_candidates(courses: list[CourseIn], nodes: list[TaxonomyNodeIn], top_k: int | None = None) -> list[Candidate]:
    if not courses or not nodes:
        return []
    top_k = top_k or settings.top_k_candidates

    embedder = get_embedder(settings.embedding_backend, settings.sentence_transformer_model)
    course_texts = [c.match_text for c in courses]
    node_texts = [n.node_context_text for n in nodes]

    # One fit call, not two -- fit() used to be called twice back-to-back
    # here with the identical corpus. SentenceTransformerEmbedder.fit()
    # is a no-op so it was harmless there, but TfidfEmbedder.fit()
    # actually rebuilds the vocabulary from scratch, so this was doubling
    # fit time (and, on a large catalog, doubling the biggest allocation
    # in the run) for zero benefit -- the second call always produced an
    # identical vectorizer state.
    #
    # Embedding course and node text as two separate embed() calls (not
    # one combined call) is still deliberate: now that both sides always
    # go through the same local, single-process embedder instance (no
    # more Gemini API call that could fail partway and drop to a
    # different fallback backend mid-batch), splitting is safe -- the
    # vectorizer/model state from fit() above is identical for both
    # calls, so TF-IDF's fitted vocabulary and a real embedding model's
    # weights are unaffected by which text goes through embed() first or
    # in a separate call.
    #
    # The split matters for BGE-family models specifically: they're
    # trained for asymmetric retrieval, where a "query" (is_query=True)
    # gets an instruction prefix the "passage"/document side doesn't.
    # Node/taxonomy text is treated as the query here -- semantically,
    # it's "what are we looking for a course to satisfy" -- and course
    # text is the passage being searched. For any non-BGE model (plain
    # MiniLM/mpnet, or the TF-IDF fallback) is_query is simply ignored,
    # so this is a no-op change in behavior for those backends.
    embedder.fit(course_texts + node_texts)
    course_vecs = embedder.embed(course_texts, is_query=False)
    node_vecs = embedder.embed(node_texts, is_query=True)
    sim = embedder.similarity_matrix(course_vecs, node_vecs)

    # CG-1 fix: keyword overlap and the alpha/beta blend used to be computed
    # one (course, node) pair at a time in the Python loop below, allocating
    # a fresh set intersection per pair. Both are now precomputed as
    # matrices up front (kw_matrix via weighted_keyword_overlap_matrix,
    # final_matrix via a single numpy blend) -- the loop below only sorts
    # and truncates each row's already-computed scores, no per-pair work.
    course_tokens_list = [c.keyword_tokens for c in courses]
    kw_matrix = weighted_keyword_overlap_matrix(course_tokens_list, nodes)
    sim_arr = np.asarray(sim, dtype=np.float64)
    final_matrix = settings.score_alpha * sim_arr + settings.score_beta * kw_matrix

    out: list[Candidate] = []
    for i, course in enumerate(courses):
        scored = [
            (float(final_matrix[i, j]), float(sim_arr[i, j]), float(kw_matrix[i, j]), node)
            for j, node in enumerate(nodes)
        ]
        scored.sort(key=lambda t: t[0], reverse=True)
        for final, cos, kw, node in scored[:top_k]:
            out.append(
                Candidate(
                    course_id=course.course_id,
                    role_id=node.role_id,
                    role_name=node.role_name,
                    skill_id=node.skill_id,
                    skill_name=node.skill_name,
                    cosine=round(cos, 4),
                    keyword_overlap=round(kw, 4),
                    final_score=round(final, 4),
                )
            )
    return out


def generate_candidates_for_nodes(
    courses: list[CourseIn],
    nodes: list[TaxonomyNodeIn],
    top_k: int,
    embedder=None,
    course_vecs=None,
) -> dict[tuple[str, str], list[Candidate]]:
    """Reverse-direction retrieval used only by the guarantee-min-coverage
    step: generate_candidates() above is course-centric (top_k *nodes*
    per course), so a course can simply never surface as a candidate for
    a node it wasn't in the top_k for -- even if it's the best available
    match for that specific node. This instead ranks ALL courses against
    EACH given node and returns the best top_k per node, regardless of
    score, so a thinly-covered node always has a real pool to hand the
    LLM. Batched (one fit/embed pass for every node, like
    generate_candidates does for every course) rather than called once
    per node -- a per-node fit against the full catalog is only cheap in
    isolation; run across hundreds of under-covered nodes it's the same
    O(n) refit repeated hundreds of times, which is what made the
    original per-node version unusably slow on a catalog of any size.

    embedder/course_vecs: pass a pre-fitted embedder and pre-computed
    course_vecs (both keyed to the same `courses` list/order) to reuse
    across repeated calls against different node chunks -- e.g. the
    guarantee-min-coverage loop in pipeline/run.py, which calls this once
    per batch of under-covered nodes against the SAME full course catalog
    every time. Without reuse, every call rebuilds the embedder from
    scratch (a full model load for the sentence-transformer backend) and
    re-embeds every course, purely to get a different node_vecs -- for a
    catalog of any real size that dwarfs the actual per-chunk work. If
    omitted, an embedder is built and course_vecs computed locally here,
    same as before.
    """
    if not courses or not nodes:
        return {}
    if embedder is None:
        embedder = get_embedder(settings.embedding_backend, settings.sentence_transformer_model)
    course_texts = [c.match_text for c in courses]
    node_texts = [n.node_context_text for n in nodes]
    if course_vecs is None:
        embedder.fit(course_texts + node_texts)
        course_vecs = embedder.embed(course_texts, is_query=False)
    node_vecs = embedder.embed(node_texts, is_query=True)
    sim = embedder.similarity_matrix(course_vecs, node_vecs)

    course_tokens_list = [c.keyword_tokens for c in courses]
    kw_matrix = weighted_keyword_overlap_matrix(course_tokens_list, nodes)
    sim_arr = np.asarray(sim, dtype=np.float64)
    final_matrix = settings.score_alpha * sim_arr + settings.score_beta * kw_matrix

    out: dict[tuple[str, str], list[Candidate]] = {}
    for j, node in enumerate(nodes):
        scored = [
            Candidate(
                course_id=course.course_id, role_id=node.role_id, role_name=node.role_name,
                skill_id=node.skill_id, skill_name=node.skill_name,
                cosine=round(float(sim_arr[i, j]), 4), keyword_overlap=round(float(kw_matrix[i, j]), 4),
                final_score=round(float(final_matrix[i, j]), 4),
            )
            for i, course in enumerate(courses)
        ]
        scored.sort(key=lambda c: c.final_score, reverse=True)
        out[(node.role_id, node.skill_id)] = scored[:top_k]
    return out


def select_rescue_candidates(
    node_keys: set[tuple[str, str]],
    confident_counts: dict[tuple[str, str], int],
    pending_by_node: dict[tuple[str, str], list[Candidate]],
    remaining_by_node: dict[tuple[str, str], list[Candidate]],
    min_courses: int,
    quality_topup: int = 0,
) -> list[Candidate]:
    """CR-1 fix: coverage rescue used to be purely COUNT-gated -- the
    instant a node's confident+pending count reached min_courses, every
    remaining (non-suspected, i.e. final_score <= mid_confidence_low)
    candidate for that node was skipped without ever being looked at,
    even if it scored higher than one of the candidates already counted
    toward the floor. Since courses are only escalated in whatever order
    they happen to be processed, a genuinely strong course could lose a
    Tier-3 slot to a weaker one purely because the weaker one crossed
    mid_confidence_low a little earlier (or the stronger one landed a
    hair below it) -- the exact shape of the Andrew Ng "Supervised
    Machine Learning" course bug: its best candidate scored just under
    mid_confidence_low, its target nodes already had min_courses' worth
    of pending candidates from other courses, so it was silently and
    permanently dropped despite being a clearly relevant course.

    This keeps the floor-filling behavior unchanged (a node still gets
    escalated up to min_courses candidates if it's short) but adds a
    second, bounded pass: once a node's floor is nominally met, if any
    remaining candidate outscores the WEAKEST already-pending (not yet
    LLM-verified -- confident/auto-accepted candidates are untouched)
    candidate for that node, it gets escalated too, up to quality_topup
    extra per node. This never bypasses Tier-3 verification or any
    relevance floor -- it only changes which candidates get a genuine
    LLM look, so it can't introduce a false-positive mapping; it can
    only stop a real one from being silently discarded.

    Set quality_topup=0 to restore the old strictly-count-gated
    behavior.
    """
    rescued: list[Candidate] = []
    for key in node_keys:
        pool = list(remaining_by_node.get(key, []))
        if not pool:
            continue
        pool.sort(key=lambda c: c.final_score, reverse=True)

        confident = confident_counts.get(key, 0)
        pending = pending_by_node.get(key, [])
        total = confident + len(pending)
        needed = min_courses - total
        if needed > 0:
            take = pool[:needed]
            rescued.extend(take)
            pool = pool[len(take):]

        if quality_topup <= 0 or not pending or not pool:
            continue
        weakest_pending_score = min(c.final_score for c in pending)
        topped_up = 0
        for c in pool:
            if topped_up >= quality_topup:
                break
            if c.final_score > weakest_pending_score:
                rescued.append(c)
                topped_up += 1

    return rescued


def flag_suspected_pairs(candidates: list[Candidate], nodes: list[TaxonomyNodeIn]) -> list[Candidate]:
    """Two triggers only:
      1. Mid-confidence band.
      2. Skill-name collision across roles -- but only when there's real
         signal (top_score >= min_signal_for_collision). Near-zero scores
         across every role aren't a tie, they're irrelevance to all of
         them, and flagging them wastes Tier-3 budget on noise."""
    skill_groups = _nodes_by_skill_name(nodes)

    by_course: dict[str, list[Candidate]] = {}
    for c in candidates:
        by_course.setdefault(c.course_id, []).append(c)

    for course_candidates in by_course.values():
        for c in course_candidates:
            if settings.mid_confidence_low <= c.final_score <= settings.mid_confidence_high:
                c.suspected = True
                c.suspect_reason = "mid_confidence"

        by_skill_name: dict[str, list[Candidate]] = {}
        for c in course_candidates:
            by_skill_name.setdefault(c.skill_name.lower(), []).append(c)

        for skill_name, group in by_skill_name.items():
            if len(skill_groups.get(skill_name, [])) < 2 or len(group) < 2:
                continue
            group.sort(key=lambda c: c.final_score, reverse=True)
            top_score = group[0].final_score
            if top_score < settings.min_signal_for_collision:
                continue
            for c in group:
                if top_score - c.final_score <= settings.collision_margin:
                    c.suspected = True
                    c.suspect_reason = (c.suspect_reason + "+skill_collision").lstrip("+")

    return candidates