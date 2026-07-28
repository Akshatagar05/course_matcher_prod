from __future__ import annotations

from collections import defaultdict

from course_matcher.config import settings
from course_matcher.db import repository as repo
from course_matcher.db.engine import session_scope
from course_matcher.db.models import PipelineRun
from course_matcher.domain.models import MappingRow
from course_matcher.logging_config import get_logger
from course_matcher.matching import candidate_gen
from course_matcher.matching.budget_governor import (
    build_guarantee_request,
    build_verification_batch_request,
    govern_batch,
    pack_courses_into_batches,
    resolve_guarantee_batch,
    submit_and_collect,
)
from course_matcher.matching.candidate_gen import Candidate
from course_matcher.matching.crosswalk import apply_crosswalk
from course_matcher.matching.embedder import get_embedder
from course_matcher.ranking.provider_authority import merged_instructor_table, merged_provider_table
from course_matcher.ranking.scoring import build_top5

log = get_logger(__name__)


def run_pipeline(taxonomy_version: str = "v1") -> dict:
    """
    One full incremental run:
      Tier 1 (crosswalk, all courses needing match)
      Tier 2 (embedding+keyword, on what Tier 1 didn't resolve)
      Suspected-pair detection
      Tier 3 (budget-guided LLM, skipping pairs Tier 1 already resolved)
      Ranking + top-5 + coverage gaps

    Returns a summary dict; full detail is persisted (mapping_rows,
    recommendations, coverage_gaps, pipeline_runs) and queryable after.
    """
    with session_scope() as session:
        run_record = PipelineRun(taxonomy_version=taxonomy_version)
        session.add(run_record)
        session.flush()  # populate run_record.id without committing yet
        run_id = run_record.id
        # Commit immediately instead of leaving this insert's write lock
        # held for the rest of the run. Tier 3 (submit_and_collect /
        # resolve_guarantee_batch) opens its own concurrent DB sessions
        # to persist DailyUsageTracker's daily-usage counter on every
        # call -- with SQLite's single-writer lock, those would otherwise
        # collide with this still-open transaction and fail with
        # "database is locked" on every single call, which silently
        # breaks the cross-run daily budget cap (session stays usable
        # afterward: expire_on_commit=False on SessionLocal).
        session.commit()

        try:
            nodes = repo.load_taxonomy(session, taxonomy_version)
            if not nodes:
                raise ValueError(f"no taxonomy nodes found for version {taxonomy_version!r} -- ingest taxonomy first")

            # DQ-1 fix: re-evaluate duplicate/near-duplicate course
            # groups (see repository.detect_and_flag_duplicates) before
            # loading courses for this run, so is_duplicate/
            # duplicate_of_course_id are current before ranking excludes
            # flagged duplicates from candidate consideration.
            duplicates_flagged = repo.detect_and_flag_duplicates(session)
            if duplicates_flagged:
                log.info("duplicate_courses_flagged", extra={"run_id": run_id, "count": duplicates_flagged})

            # CG-2 fix: previously did two separate full-table scans +
            # full CourseIn-validation passes over the entire catalog
            # here (get_courses_needing_match() then load_courses()).
            # load_all_and_stale_courses() does the scan/validation once
            # and returns both views.
            all_courses, stale_courses = repo.load_all_and_stale_courses(session, taxonomy_version)
            courses_by_id = {c.course_id: c for c in all_courses}
            run_record.courses_considered = len(all_courses)
            run_record.courses_reprocessed = len(stale_courses)
            run_record.courses_skipped_unchanged = len(all_courses) - len(stale_courses)
            log.info(
                "pipeline_scope",
                extra={"run_id": run_id, "total_courses": len(all_courses), "to_reprocess": len(stale_courses)},
            )

            total_candidates_considered = 0
            # Defaults for when there's nothing suspected to submit to
            # Tier 3 this run at all (including "no stale courses") --
            # kept defined either way so the final pipeline summary at
            # the bottom of this function never hits a NameError.
            tier3_total_batches = 0
            tier3_successful_batches = 0
            tier3_quota_skipped_batches = 0
            tier3_fallback_candidates = 0
            tier3_avg_batch_size = 0
            tier3_avg_estimated_tokens = 0

            if not stale_courses:
                log.info("pipeline_nothing_to_do", extra={"run_id": run_id})
                mapping_rows = repo.load_mapping_rows(session, taxonomy_version)
                stale_course_id_set: set[str] = set()
                stale_course_ids_with_rows: set[str] = set()
            else:
                crosswalk = repo.load_crosswalk(session)
                node_by_pair = {(n.role_id, n.skill_id): n for n in nodes}

                # ---- Tier 1 ----------------------------------------------------
                new_mapping_rows: list[MappingRow] = []
                tier1_pairs: set[tuple[str, str, str]] = set()
                for course in stale_courses:
                    for role_id, skill_id in apply_crosswalk(course, crosswalk):
                        if (role_id, skill_id) not in node_by_pair:
                            continue
                        node = node_by_pair[(role_id, skill_id)]
                        new_mapping_rows.append(
                            MappingRow(
                                course_id=course.course_id, role_id=role_id, role_name=node.role_name,
                                skill_id=skill_id, skill_name=node.skill_name, relevance_score=0.95,
                                method="crosswalk", taxonomy_version=taxonomy_version,
                            )
                        )
                        tier1_pairs.add((course.course_id, role_id, skill_id))

                # ---- Tier 2 ------------------------------------------------------
                candidates = candidate_gen.generate_candidates(stale_courses, nodes)
                candidates = candidate_gen.flag_suspected_pairs(candidates, nodes)
                # Don't waste Tier 3 budget re-litigating what Tier 1 already resolved
                candidates = [c for c in candidates if (c.course_id, c.role_id, c.skill_id) not in tier1_pairs]
                total_candidates_considered = len(candidates)

                # confident_counts / confident_courses_by_node track courses
                # already confidently resolved (Tier 1 crosswalk + high-
                # confidence Tier 2 embedding) per node, so the rescue step
                # below knows both how many more are needed and which
                # courses to skip (already counted, don't rescue again).
                confident_counts: dict[tuple[str, str], int] = {}
                confident_courses_by_node: dict[tuple[str, str], set[str]] = {}
                for cid, rid, sid in tier1_pairs:
                    key = (rid, sid)
                    confident_counts[key] = confident_counts.get(key, 0) + 1
                    confident_courses_by_node.setdefault(key, set()).add(cid)

                for course in stale_courses:
                    course_candidates = [c for c in candidates if c.course_id == course.course_id]
                    by_node: dict[tuple[str, str], list] = {}
                    for c in course_candidates:
                        by_node.setdefault((c.role_id, c.skill_id), []).append(c)
                    for (role_id, skill_id), group in by_node.items():
                        group.sort(key=lambda c: c.final_score, reverse=True)
                        best = group[0]
                        # RE-2 fix: see candidate_gen.is_confidently_matched()
                        # for the full explanation. Auto-accept as
                        # method="embedding" (skipping Tier-3 LLM
                        # verification) now requires cosine similarity AND
                        # keyword overlap to each individually clear their
                        # own floor, not just the blended final_score.
                        if candidate_gen.is_confidently_matched(best):
                            new_mapping_rows.append(
                                MappingRow(
                                    course_id=course.course_id, role_id=best.role_id, role_name=best.role_name,
                                    skill_id=best.skill_id, skill_name=best.skill_name,
                                    relevance_score=best.final_score, method="embedding",
                                    taxonomy_version=taxonomy_version,
                                )
                            )
                            key = (role_id, skill_id)
                            confident_counts[key] = confident_counts.get(key, 0) + 1
                            confident_courses_by_node.setdefault(key, set()).add(course.course_id)
                        elif not best.suspected and best.final_score > settings.mid_confidence_high:
                            # Cleared the blended threshold but failed one
                            # of the new per-signal floors above -- e.g.
                            # a near-zero keyword_overlap propped up by a
                            # very high cosine (or vice versa). Previously
                            # this candidate simply auto-accepted; now it
                            # must NOT just be dropped either (that would
                            # reintroduce the exact "confidently irrelevant
                            # so it silently disappears" failure mode this
                            # project's coverage-rescue mechanism exists to
                            # close). Flag it for Tier-3 so the LLM -- not
                            # a threshold a polluted signal cleared by
                            # accident -- makes the actual call.
                            best.suspected = True
                            best.suspect_reason = (best.suspect_reason + "+embedding_signal_disagreement").lstrip("+")

                # Nodes that already have a mid-confidence/skill-collision
                # candidate queued for Tier 3 count toward the threshold too
                # -- they're not confirmed yet, but they're already going to
                # get an LLM look, so we shouldn't also rescue on top of them
                # unless the total (confident + already-pending) is still
                # short of the target.
                pending_counts: dict[tuple[str, str], int] = {}
                pending_by_node: dict[tuple[str, str], list[Candidate]] = {}
                for c in candidates:
                    if c.suspected:
                        key = (c.role_id, c.skill_id)
                        pending_counts[key] = pending_counts.get(key, 0) + 1
                        pending_by_node.setdefault(key, []).append(c)

                # ---- Coverage rescue (the bug fix, generalized) -------------------
                # A candidate scoring <= mid_confidence_low is neither a
                # confident embedding match nor "suspected" -- by design
                # that band is supposed to mean "confidently irrelevant".
                # With a weak similarity signal that assumption is wrong
                # often enough that real matches fall in it too, and the
                # pair just disappears: no mapping row, no LLM check, not
                # even counted as a deliberate gap. That's the mechanism
                # behind near-100% coverage gaps on specific/niche skill
                # names. Fix: any node whose confirmed-or-pending course
                # count is still below settings.coverage_rescue_min_courses
                # after Tier 1 + Tier 2 gets as many of its best remaining
                # candidates escalated into Tier 3 as needed to reach that
                # count (courses already confidently matched to the node
                # are skipped so we don't rescue a duplicate), so the LLM --
                # not a static score cutoff -- makes the final call on
                # thinly-covered nodes before they're reported as a real gap.
                run_record.coverage_rescue_candidates = 0
                if settings.coverage_rescue_enabled:
                    remaining_by_node: dict[tuple[str, str], list[Candidate]] = {}
                    for c in candidates:
                        if c.suspected:
                            continue
                        key = (c.role_id, c.skill_id)
                        if c.course_id in confident_courses_by_node.get(key, set()):
                            continue
                        remaining_by_node.setdefault(key, []).append(c)

                    node_keys = set(confident_counts) | set(pending_counts) | set(remaining_by_node)
                    # CR-1 fix: see candidate_gen.select_rescue_candidates for
                    # the full explanation. The old inline version stopped
                    # looking at a node's remaining candidates the instant
                    # confident+pending count reached the floor, with no
                    # comparison against what was already counted -- so a
                    # stronger candidate arriving "too late" (in processing
                    # order, not in relevance) was silently dropped forever.
                    rescued = candidate_gen.select_rescue_candidates(
                        node_keys,
                        confident_counts,
                        pending_by_node,
                        remaining_by_node,
                        settings.coverage_rescue_min_courses,
                        settings.coverage_rescue_quality_topup,
                    )

                    for c in rescued:
                        c.suspected = True
                        c.suspect_reason = (c.suspect_reason + "+coverage_rescue").lstrip("+")
                    run_record.coverage_rescue_candidates = len(rescued)
                    if rescued:
                        log.info(
                            "coverage_rescue_candidates_flagged",
                            extra={"run_id": run_id, "n_rescued": len(rescued)},
                        )

                # ---- Tier 3 ------------------------------------------------------
                gov = govern_batch(candidates)
                run_record.llm_estimated_cost_usd = gov.estimated_cost
                run_record.llm_target_exceeded = gov.exceeded_target

                if gov.submitted:
                    # Group courses into Tier-3 verification calls by
                    # ESTIMATED PROMPT TOKENS, not a fixed course count
                    # (see pack_courses_into_batches / TASK 1) -- a flat
                    # llm_verification_batch_size courses/call let prompt
                    # size vary uncontrollably with course-text length and
                    # candidate count, regularly exceeding Groq's free-tier
                    # 8,000 TPM ceiling in a single request (observed:
                    # 9967, 11059 estimated tokens) with no amount of
                    # retrying able to fix it. gov.submitted is already
                    # priority-ordered; pack_courses_into_batches preserves
                    # that order, it never reorders courses to pack tighter.
                    submitted_items = list(gov.submitted.items())
                    course_batches = pack_courses_into_batches(
                        [(cid, cands, courses_by_id[cid].match_text) for cid, cands in submitted_items]
                    )
                    requests = [
                        build_verification_batch_request(f"tier3_batch_{i}", batch)
                        for i, batch in enumerate(course_batches)
                    ]
                    run_record.llm_calls_submitted = len(requests)
                    # Commit right here, not earlier -- autoflush means any
                    # attribute set on run_record since the last commit (e.g.
                    # llm_calls_submitted above) reopens a write transaction
                    # the instant the next query runs, even without an
                    # explicit session.add()/flush(). submit_and_collect()
                    # is about to open its own concurrent sessions to persist
                    # DailyUsageTracker's per-call usage counter, so this
                    # session must not be holding SQLite's single write lock
                    # when that happens (see the run_record.flush() commit
                    # above for the full explanation).
                    session.commit()
                    collection = submit_and_collect(requests)
                    run_record.llm_calls_completed = collection.calls_completed
                    run_record.llm_daily_limit_reached = collection.daily_limit_reached
                    if collection.daily_limit_reached:
                        log.warning(
                            "tier3_stopped_early_daily_limit",
                            extra={
                                "run_id": run_id,
                                "calls_completed": collection.calls_completed,
                                "calls_skipped": collection.calls_skipped_daily_limit,
                                "requests_used_today": collection.requests_used_today,
                            },
                        )
                    if collection.rate_limit_circuit_tripped:
                        # Not persisted to run_record (no DB column for this --
                        # unlike daily_limit_reached, this isn't meant to be a
                        # steady-state condition worth tracking across runs,
                        # it's a live signal that llm_free_tier_requests_per_minute
                        # / llm_free_tier_tokens_per_minute in config.py need
                        # fixing). See _RateLimitCircuitBreaker in
                        # budget_governor.py for the full explanation.
                        log.warning(
                            "tier3_stopped_early_rate_limit_circuit",
                            extra={
                                "run_id": run_id,
                                "calls_completed": collection.calls_completed,
                                "calls_skipped": collection.calls_skipped_daily_limit,
                            },
                        )
                    for _batch_id, scored in collection.results.items():
                        for entry in scored:
                            # id is "course_id::role_id::skill_id" -- a batch
                            # covers several courses, so the course id has to
                            # come from the entry itself now, not from
                            # batch_id (which just names the call).
                            parts = entry.get("id", "").split("::")
                            if len(parts) != 3:
                                continue
                            cid, role_id, skill_id = parts
                            if (role_id, skill_id) not in node_by_pair:
                                continue
                            node = node_by_pair[(role_id, skill_id)]
                            new_mapping_rows.append(
                                MappingRow(
                                    course_id=cid, role_id=role_id, role_name=node.role_name,
                                    skill_id=skill_id, skill_name=node.skill_name,
                                    relevance_score=float(entry.get("relevance_score", 0.5)),
                                    method="llm", taxonomy_version=taxonomy_version,
                                )
                            )

                    # ---- TASK 2/3: LLM-skipped fallback -------------------
                    # Any batch that wasn't dispatched (daily limit/circuit
                    # already tripped) or that failed/was quota-skipped
                    # (HTTP 413, TPM/RPM/RPD exceeded, context length,
                    # unparseable response) contributes zero rows from the
                    # loop above -- without this, every course in that batch
                    # would silently end up with NO mapping row at all
                    # (suspected candidates only get one from Tier 1/2 when
                    # confidently matched; see is_confidently_matched above),
                    # surfacing as a false coverage gap instead of a real,
                    # already-computed recommendation. This keeps the
                    # pipeline finishing end-to-end on the existing non-LLM
                    # confidence score for exactly the courses Tier 3
                    # couldn't verify -- ranking/thresholds/floors downstream
                    # (build_top5) are untouched: a fallback row is subject
                    # to the exact same min_relevance_floor as any other.
                    requests_by_id = {r["custom_id"]: r for r in requests}
                    fallback_candidate_rows = 0
                    for custom_id, outcome in collection.outcomes.items():
                        if outcome.success:
                            continue
                        req = requests_by_id.get(custom_id)
                        if req is None:
                            continue
                        for cid in req.get("course_ids", []):
                            for c in gov.submitted.get(cid, []):
                                new_mapping_rows.append(
                                    MappingRow(
                                        course_id=cid, role_id=c.role_id, role_name=c.role_name,
                                        skill_id=c.skill_id, skill_name=c.skill_name,
                                        relevance_score=c.final_score,
                                        method="embedding_fallback", taxonomy_version=taxonomy_version,
                                    )
                                )
                                fallback_candidate_rows += 1

                    # ---- TASK 4: Tier-3 run summary -----------------------
                    tier3_total_batches = len(collection.outcomes)
                    tier3_successful_batches = sum(1 for o in collection.outcomes.values() if o.success)
                    tier3_quota_skipped_batches = sum(1 for o in collection.outcomes.values() if o.quota_skipped)
                    tier3_fallback_candidates = fallback_candidate_rows
                    tier3_avg_batch_size = (
                        round(sum(o.n_courses for o in collection.outcomes.values()) / tier3_total_batches, 2)
                        if tier3_total_batches else 0
                    )
                    tier3_avg_estimated_tokens = (
                        round(sum(o.estimated_tokens for o in collection.outcomes.values()) / tier3_total_batches, 1)
                        if tier3_total_batches else 0
                    )
                    log.info(
                        "tier3_run_summary",
                        extra={
                            "run_id": run_id,
                            "total_candidates": len(candidates),
                            "total_llm_batches": tier3_total_batches,
                            "successful_llm_batches": tier3_successful_batches,
                            "skipped_due_to_quota": tier3_quota_skipped_batches,
                            "fallback_candidates": tier3_fallback_candidates,
                            "average_batch_size": tier3_avg_batch_size,
                            "average_estimated_tokens": tier3_avg_estimated_tokens,
                        },
                    )

                repo.save_mapping_rows(session, new_mapping_rows)
                # CR-3 fix: previously marked EVERY stale course as matched
                # here, regardless of whether it produced any mapping row at
                # all. A course that scored just under a threshold (see the
                # Andrew Ng "Supervised Machine Learning" trace in
                # candidate_gen.select_rescue_candidates) ended this run with
                # zero mapping rows but was still stamped last_matched_*, so
                # it would never be reconsidered by Tier 1/2/3 on any future
                # run -- only the guarantee step (which also skips nodes
                # already at their floor) ever looked at it again. Marking is
                # now deferred until after the guarantee step below, and only
                # covers stale courses that ended up with >= 1 real mapping
                # row (Tier 1/2/3 here, or guarantee below); anything with
                # zero rows stays stale so it's re-evaluated from scratch
                # next run instead of being silently and permanently skipped.
                stale_course_ids_with_rows: set[str] = {r.course_id for r in new_mapping_rows}
                stale_course_id_set = {c.course_id for c in stale_courses}
                mapping_rows = repo.load_mapping_rows(session, taxonomy_version)
                # Same reason as the commit right after the run_record insert
                # above: the guarantee-coverage step below can call
                # resolve_guarantee_batch() -> submit_and_collect(), which
                # writes to llm_usage_daily from its own concurrent sessions.
                # Don't leave this write transaction open going into that.
                session.commit()

            # ---- Ranking -----------------------------------------------------------
            authority_map = repo.load_authority_map(session)
            provider_table = merged_provider_table(repo.load_provider_authority_map(session))
            instructor_table = merged_instructor_table(repo.load_instructor_authority_map(session))
            ranked, gaps = build_top5(mapping_rows, courses_by_id, authority_map, provider_table, instructor_table)

            # ---- Guarantee minimum coverage -----------------------------------
            # Everything above -- Tier 1/2/3, coverage rescue -- still leaves a
            # node with zero results if nothing clears min_relevance_floor, even
            # after an LLM look. That's the deliberate "gap beats a padded slot"
            # design. This step overrides it: no role/skill node should come out
            # of a run with fewer than settings.guarantee_min_courses courses.
            # It runs against the FULL catalog (not just this run's stale
            # courses), since a thin node can be thin regardless of what just
            # changed, and uses one batched node-targeted reverse search (see
            # candidate_gen.generate_candidates_for_nodes) so it isn't limited
            # to whatever course-centric Tier 2 already happened to surface --
            # and isn't a separate embedder fit per node, which doesn't scale.
            guarantee_new_rows: list[MappingRow] = []
            if settings.guarantee_min_courses > 0:
                covered_counts: dict[tuple[str, str], int] = defaultdict(int)
                for r in ranked:
                    covered_counts[(r.role_id, r.skill_id)] += 1

                under_covered = [
                    (node, covered_counts.get((node.role_id, node.skill_id), 0))
                    for node in nodes
                    if covered_counts.get((node.role_id, node.skill_id), 0) < settings.guarantee_min_courses
                ]

                if under_covered and all_courses:
                    already_mapped: dict[tuple[str, str], set[str]] = defaultdict(set)
                    for row in mapping_rows:
                        already_mapped[(row["role_id"], row["skill_id"])].add(row["course_id"])

                    under_covered_nodes = [node for node, _ in under_covered]
                    # Pool a bit larger than guarantee_candidate_pool so there's
                    # still room after already-mapped courses are filtered out
                    # per node below.
                    fetch_k = settings.guarantee_candidate_pool + settings.guarantee_min_courses
                    node_pools: dict[tuple[str, str], list] = {}
                    batch_size = max(1, settings.guarantee_node_batch_size)

                    # Build the embedder and embed all_courses ONCE here,
                    # rather than letting generate_candidates_for_nodes()
                    # do it fresh on every chunk below. all_courses is the
                    # same full catalog on every iteration of this loop --
                    # only the node chunk changes -- so re-fitting/re-
                    # embedding it per chunk was pure waste: on the
                    # sentence-transformer backend it reloads the whole
                    # model from scratch each time on top of the repeat
                    # embedding work. Fitting on the FULL under-covered
                    # node set (not just one chunk) also keeps the
                    # TF-IDF backend's vocabulary consistent across chunks,
                    # instead of being refit differently per chunk.
                    guarantee_course_texts = [c.match_text for c in all_courses]
                    guarantee_node_texts = [n.node_context_text for n in under_covered_nodes]
                    guarantee_embedder = get_embedder(settings.embedding_backend, settings.sentence_transformer_model)
                    guarantee_embedder.fit(guarantee_course_texts + guarantee_node_texts)
                    guarantee_course_vecs = guarantee_embedder.embed(guarantee_course_texts, is_query=False)

                    for i in range(0, len(under_covered_nodes), batch_size):
                        chunk = under_covered_nodes[i : i + batch_size]
                        node_pools.update(
                            candidate_gen.generate_candidates_for_nodes(
                                all_courses, chunk, fetch_k,
                                embedder=guarantee_embedder, course_vecs=guarantee_course_vecs,
                            )
                        )

                    guarantee_requests = []
                    pools_by_key: dict[tuple[str, str], tuple] = {}
                    for node, have in under_covered:
                        key = (node.role_id, node.skill_id)
                        needed = settings.guarantee_min_courses - have
                        exclude = already_mapped.get(key, set())
                        pool = [c for c in node_pools.get(key, []) if c.course_id not in exclude][: settings.guarantee_candidate_pool]
                        if not pool:
                            continue
                        pools_by_key[key] = (node, needed, pool)
                        guarantee_requests.append(
                            build_guarantee_request(node.role_id, node.skill_id, node.role_name, node.skill_name, pool, courses_by_id)
                        )

                    if guarantee_requests:
                        log.info(
                            "guarantee_min_coverage_requests",
                            extra={"run_id": run_id, "n_nodes": len(guarantee_requests)},
                        )
                        guarantee_results = resolve_guarantee_batch(guarantee_requests)
                        for _key, (node, needed, pool) in pools_by_key.items():
                            scored_entries = guarantee_results.get(f"{node.role_id}::{node.skill_id}", [])
                            score_by_course = {e["id"]: float(e.get("relevance_score", 0.0)) for e in scored_entries if "id" in e}
                            # If the LLM dropped a candidate (or the call itself
                            # failed) fall back to raw similarity ranking, so a
                            # guarantee slot is never left short just because a
                            # response was malformed or partial.
                            ranked_pool = sorted(
                                pool,
                                key=lambda c: score_by_course.get(c.course_id, c.final_score),
                                reverse=True,
                            )
                            for c in ranked_pool[:needed]:
                                score = score_by_course.get(c.course_id, c.final_score)
                                # RE-1 fix: previously every candidate here
                                # became a mapping row unconditionally --
                                # build_top5's old filter bypassed
                                # min_relevance_floor entirely for
                                # method="llm_guaranteed", so there was
                                # nothing downstream to catch a very-low-
                                # score forced pick either. Applying
                                # guarantee_min_relevance_floor here too
                                # (not just in build_top5) keeps the
                                # mapping_rows table itself free of picks
                                # judged not worth showing, so this node
                                # correctly surfaces as a genuine coverage
                                # gap instead of a padded, worthless slot.
                                if score < settings.guarantee_min_relevance_floor:
                                    continue
                                guarantee_new_rows.append(
                                    MappingRow(
                                        course_id=c.course_id, role_id=node.role_id, role_name=node.role_name,
                                        skill_id=node.skill_id, skill_name=node.skill_name,
                                        relevance_score=score,
                                        method="llm_guaranteed", taxonomy_version=taxonomy_version,
                                    )
                                )

                    if guarantee_new_rows:
                        repo.save_mapping_rows(session, guarantee_new_rows)
                        stale_course_ids_with_rows |= {
                            r.course_id for r in guarantee_new_rows if r.course_id in stale_course_id_set
                        }
                        mapping_rows = repo.load_mapping_rows(session, taxonomy_version)
                        ranked, gaps = build_top5(mapping_rows, courses_by_id, authority_map, provider_table, instructor_table)

            # CR-3 fix (continued): only stamp last_matched_* for stale
            # courses that ended this run with a real mapping row --
            # Tier 1/2/3 above, or the guarantee step just above. A stale
            # course with zero rows either way stays stale, so it's given
            # a fresh, full look (Tier 1/2/3 and coverage rescue, not just
            # the guarantee fallback) on the next run instead of being
            # permanently skipped.
            if stale_course_id_set:
                repo.mark_courses_matched(session, sorted(stale_course_ids_with_rows), taxonomy_version)

            repo.replace_recommendations(
                session,
                taxonomy_version,
                [
                    {
                        "role_id": r.role_id, "role_name": r.role_name, "skill_id": r.skill_id, "skill_name": r.skill_name,
                        "rank": r.rank, "course_id": r.course_id, "title": r.title, "source_type": r.source_type,
                        "relevance_score": r.relevance_score, "authority_score": r.authority_score,
                        "provider_authority_score": r.provider_authority_score,
                        "engagement_score": r.engagement_score, "composite_score": r.composite_score,
                        "reserved_slot": r.reserved_slot,
                    }
                    for r in ranked
                ],
            )
            repo.replace_coverage_gaps(
                session,
                taxonomy_version,
                [
                    {"role_id": rid, "role_name": rname, "skill_id": sid, "skill_name": sname}
                    for rid, rname, sid, sname in gaps
                ],
            )
            run_record.coverage_gaps_found = len(gaps)
            run_record.status = "succeeded"

        except Exception as e:
            run_record.status = "failed"
            run_record.error_message = str(e)
            log.error("pipeline_failed", extra={"run_id": run_id, "error": str(e)})
            raise
        finally:
            from datetime import datetime, timezone

            run_record.finished_at = datetime.now(timezone.utc)

        summary = {
            "run_id": run_id,
            "status": run_record.status,
            "courses_considered": run_record.courses_considered,
            "courses_reprocessed": run_record.courses_reprocessed,
            "courses_skipped_unchanged": run_record.courses_skipped_unchanged,
            "llm_calls_submitted": run_record.llm_calls_submitted,
            "llm_calls_completed": run_record.llm_calls_completed,
            "llm_daily_limit_reached": run_record.llm_daily_limit_reached,
            "llm_estimated_cost_usd": run_record.llm_estimated_cost_usd,
            "llm_target_exceeded": run_record.llm_target_exceeded,
            "coverage_rescue_candidates": run_record.coverage_rescue_candidates,
            "coverage_gaps_found": run_record.coverage_gaps_found,
            "guarantee_rows_added": len(guarantee_new_rows),
            # TASK 4: final Tier-3 pipeline statistics -- see
            # tier3_run_summary above for the same numbers logged right
            # after Tier 3 runs; repeated here so the single
            # "pipeline_completed" line is a complete end-of-run report.
            "total_candidates": total_candidates_considered,
            "total_llm_batches": tier3_total_batches,
            "successful_llm_batches": tier3_successful_batches,
            "skipped_due_to_quota": tier3_quota_skipped_batches,
            "fallback_candidates": tier3_fallback_candidates,
            "average_batch_size": tier3_avg_batch_size,
            "average_estimated_tokens": tier3_avg_estimated_tokens,
        }
        log.info("pipeline_completed", extra=summary)
        log.info("Pipeline completed successfully", extra={"run_id": run_id, "status": run_record.status})
        return summary