"""
Tier 3 -- Budget-Guided LLM Arbitration (Llama 4 Scout via Groq, free tier).

Three things distinguish this from a naive "just call the model" version:
  1. Real retry/backoff around each call (tenacity), because a transient
     network error or a 429 shouldn't take down a scheduled run.
  2. A rate limiter that paces requests to stay under the free tier's
     requests-per-minute (and tokens-per-minute) ceiling, since the free
     tier has no batch/async endpoint -- that's a paid/Developer-tier-only
     feature, so this can't submit one bulk job and poll for it the way a
     real batch API would.
  3. A small bounded worker pool (settings.llm_max_concurrent_requests)
     that dispatches several requests concurrently instead of blocking
     the whole batch on each call's full round trip in turn. Dispatch is
     still paced to the exact same RPM/TPM ceiling as before -- this
     doesn't submit faster than Groq's limits allow -- it just lets
     multiple in-flight calls' network + generation latency overlap
     instead of stack serially, and stops one slow/retrying call from
     stalling every call queued behind it. _RateLimiter and
     _TokenRateLimiter are lock-protected so concurrent callers pace
     correctly instead of racing each other; DailyUsageTracker is
     likewise lock-protected around its in-memory counters.
  4. Courses are grouped several-at-a-time into a single verification
     call (settings.llm_verification_batch_size, see
     build_verification_batch_request) instead of one call per course.
     This is the more direct lever on wall-clock time and on the daily
     request ceiling: N courses per call means roughly N times fewer
     round trips, on top of whatever concurrency saves per round trip.
     Each course's candidates are still scored independently inside the
     shared prompt.

settings.llm_request_budget_per_run is the expected steady-state call
count per run, not a wall. It's ranked by priority and allowed to exceed
the target -- llm_request_hard_ceiling is the thing that can actually
stop submission early, and (unlike the old Gemini setup) it now defaults
to 950, not None: Groq's free tier enforces a hard 1,000-requests-per-day
cap for llama-4-scout, and unlike RPM there's no way to "wait it out"
within a single run once you hit it. Set it to None to remove the
ceiling if you're on a paid Groq tier.

That ceiling is enforced twice, at two different points:
  1. govern_batch() applies it as a static pre-filter, ranking suspected
     pairs by priority and only *planning* to submit up to the ceiling
     -- this doesn't know about other runs today, it's just "don't plan
     more than N calls this run."
  2. submit_and_collect() applies it for real, via DailyUsageTracker,
     which reads/writes a persisted counter in the llm_usage_daily table
     (see db/models.py). This is what actually protects the account: if
     another run (or another process) already used up today's quota,
     this run's tracker sees that on startup and stops submitting new
     requests immediately, even if its own count is 0 -- rather than
     each run only ever knowing about its own calls, which was the old
     per-run-only behavior. Each worker checks the tracker right before
     it dispatches, so once the ceiling is hit no *new* call is started
     -- but with a bounded pool, up to llm_max_concurrent_requests calls
     may already be in flight and are allowed to finish rather than
     aborted, so the daily count can overshoot the ceiling by a small,
     bounded amount (never more than the pool size) rather than landing
     exactly on it. Given the default ceiling already carries headroom
     under Groq's hard wall (950 of 1,000; 480,000 of 500,000 tokens),
     that's an acceptable trade for not discarding in-flight work. When
     it stops, whatever wasn't yet submitted is simply left out of the
     results -- the rest of the pipeline (ranking, export, coverage-gap
     detection) proceeds normally on whatever Tier 3 did manage to
     resolve.

To monitor usage outside of a run, call get_todays_llm_usage() (also
wired up as `course-matcher llm-usage` in cli.py).
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone

from groq import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from course_matcher.alerting import send_alert
from course_matcher.config import settings
from course_matcher.db import repository as repo
from course_matcher.db.engine import session_scope
from course_matcher.logging_config import get_logger
from course_matcher.matching.candidate_gen import Candidate

log = get_logger(__name__)

_CANDIDATE_LINE = re.compile(r"- id=(?P<id>\S+) \| role=(?P<role>[^|]+) \| skill=(?P<skill>[^|]+) \| prior_score=(?P<score>[\d.]+)")


def priority_score(course_candidates: list[Candidate]) -> float:
    suspected = [c for c in course_candidates if c.suspected]
    if not suspected:
        return 0.0
    ambiguity = max(1.0 - abs(0.6 - c.final_score) for c in suspected)
    collision_bonus = 0.2 if any("skill_collision" in c.suspect_reason for c in suspected) else 0.0
    # A coverage-rescue candidate is the *only* chance this taxonomy node
    # has of not being reported as a gap -- prioritize it over ordinary
    # mid-confidence ambiguity so a budget-constrained run spends its
    # calls closing real gaps first.
    rescue_bonus = 0.3 if any("coverage_rescue" in c.suspect_reason for c in suspected) else 0.0
    return ambiguity + collision_bonus + rescue_bonus


def group_suspected_by_course(candidates: list[Candidate]) -> dict[str, list[Candidate]]:
    grouped: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        if c.suspected:
            grouped[c.course_id].append(c)
    return dict(grouped)


@dataclass
class GovernorResult:
    submitted: dict[str, list[Candidate]]
    deferred: dict[str, list[Candidate]]
    estimated_cost: float
    target_usd: float
    exceeded_target: bool


def govern_batch(candidates: list[Candidate]) -> GovernorResult:
    """Ranks suspected pairs by priority and decides how many courses
    this run sends to Tier 3. Groq's free tier is $0, so 'budget' here
    really means 'how many calls, given the RPM/RPD ceiling and how long
    we're willing to let this run take' -- estimated_cost/target_usd are
    kept at 0.0 for backward-compatible reporting, not because cost is
    the real constraint anymore.

    llm_request_hard_ceiling is a cap on real API calls/day, not on
    courses -- and since courses are grouped
    llm_verification_batch_size-at-a-time into a single call (see
    build_verification_batch_request), the two are no longer the same
    thing. The ceiling check below counts in call/batch units (ceil(n
    courses so far / batch_size)) so it stays an accurate stand-in for
    "how many real Groq requests would this submit," not an
    unnecessarily conservative one-course-per-call estimate that would
    throw away the whole point of batching."""
    grouped = group_suspected_by_course(candidates)
    ranked_course_ids = sorted(grouped.keys(), key=lambda cid: priority_score(grouped[cid]), reverse=True)

    submitted: dict[str, list[Candidate]] = {}
    deferred: dict[str, list[Candidate]] = {}
    target = settings.llm_request_budget_per_run
    ceiling = settings.llm_request_hard_ceiling
    batch_size = max(1, settings.llm_verification_batch_size)
    exceeded_target = False

    for i, cid in enumerate(ranked_course_ids):
        n_courses = i + 1
        n_calls = -(-n_courses // batch_size)  # ceil division: real API calls this many courses would take
        if n_courses > target and not exceeded_target:
            exceeded_target = True
            log.info("llm_budget_target_exceeded", extra={"target_requests": target, "courses_so_far": n_courses})
        if ceiling is not None and n_calls > ceiling:
            deferred[cid] = grouped[cid]
            continue
        submitted[cid] = grouped[cid]

    log.info(
        "llm_batch_governed",
        extra={
            "submitted_courses": len(submitted),
            "deferred_courses": len(deferred),
            "estimated_calls": -(-len(submitted) // batch_size),
            "target_requests": target,
        },
    )
    return GovernorResult(submitted, deferred, 0.0, 0.0, exceeded_target)


def _estimate_course_block_tokens(course_id: str, candidates: list[Candidate], course_text: str) -> int:
    """Rough incremental cost (input chars/4, plus this course's share of
    the batch's output-token ceiling) of adding ONE course to a Tier-3
    verification batch -- used only to pack courses into a token-bounded
    batch (see pack_courses_into_batches below). Mirrors the block
    build_verification_batch_request actually emits for one course
    closely enough for packing purposes; the authoritative estimate used
    for TPM pacing is still _estimate_prompt_tokens() run against the
    fully-assembled prompt after packing, not this."""
    candidate_lines = "\n".join(
        f"  - id={course_id}::{c.role_id}::{c.skill_id} | role={c.role_name} | skill={c.skill_name} | prior_score={c.final_score}"
        for c in candidates
    )
    block = (
        f"Course id={course_id}:\n{course_text}\n"
        f"Candidate (role, skill) pairs for THIS course -- score each independently:\n{candidate_lines}"
    )
    input_tokens = len(block) // 4
    output_tokens = len(candidates) * settings.llm_output_tokens_per_candidate
    return input_tokens + output_tokens


# Rough fixed cost of the instructions/wrapper text build_verification_batch_request
# wraps every batch's course blocks in (the "You are verifying..." preamble
# and the "Respond with ONLY a JSON object..." footer) -- added once per
# batch on top of each course's own block cost, so packing doesn't
# silently run a whole batch's estimate a couple hundred tokens hot.
_BATCH_PROMPT_OVERHEAD_TOKENS = 200


def pack_courses_into_batches(
    courses: list[tuple[str, list[Candidate], str]],
    max_estimated_tokens: int | None = None,
    max_courses: int | None = None,
) -> list[list[tuple[str, list[Candidate], str]]]:
    """Groups courses into Tier-3 verification batches by ESTIMATED PROMPT
    TOKENS (settings.llm_max_batch_estimated_tokens) instead of a fixed
    course count. The old count-based chunking (a flat
    settings.llm_verification_batch_size courses per call) let prompt
    size vary uncontrollably with course-text length and candidate count,
    regularly producing batches Groq's free tier rejected outright
    (observed in production: 9967 and 11059 estimated tokens against an
    8,000 TPM ceiling) -- an oversized request fails the exact same way
    no matter how many times it's retried, since nothing about its size
    changes between attempts.

    Ordering is preserved -- courses are packed in the order given (which
    is govern_batch's priority order), never reordered to fit better, so
    batch membership stays deterministic and priority-respecting. Greedy
    first-fit: keep adding courses to the current batch while the running
    estimate stays within budget; once the next course would tip it over,
    close the current batch and start a new one with that course (an
    oversized batch is automatically split into multiple smaller ones).
    A single course whose own estimate already exceeds the whole budget
    still gets its own one-course batch rather than being dropped or
    forced into company -- it can't be split any smaller, and it's
    genuinely worth attempting alone (a warning is logged so this is
    visible, since that batch may still legitimately fail token limits).
    max_courses (defaults to settings.llm_verification_batch_size) is
    kept as a secondary cap so a batch of many small/short courses can't
    grow unboundedly large in count just because token estimates stay
    low.
    """
    max_estimated_tokens = max_estimated_tokens or settings.llm_max_batch_estimated_tokens
    max_courses = max_courses or max(1, settings.llm_verification_batch_size)

    batches: list[list[tuple[str, list[Candidate], str]]] = []
    current: list[tuple[str, list[Candidate], str]] = []
    current_tokens = _BATCH_PROMPT_OVERHEAD_TOKENS

    for course_id, candidates, course_text in courses:
        course_tokens = _estimate_course_block_tokens(course_id, candidates, course_text)
        if course_tokens + _BATCH_PROMPT_OVERHEAD_TOKENS > max_estimated_tokens:
            log.warning(
                "llm_single_course_exceeds_batch_token_budget",
                extra={
                    "course_id": course_id,
                    "estimated_tokens": course_tokens + _BATCH_PROMPT_OVERHEAD_TOKENS,
                    "budget": max_estimated_tokens,
                },
            )
        would_be_tokens = current_tokens + course_tokens
        if current and (would_be_tokens > max_estimated_tokens or len(current) >= max_courses):
            batches.append(current)
            current = []
            current_tokens = _BATCH_PROMPT_OVERHEAD_TOKENS
        current.append((course_id, candidates, course_text))
        current_tokens += course_tokens

    if current:
        batches.append(current)
    return batches


def build_verification_batch_request(batch_id: str, courses: list[tuple[str, list[Candidate], str]]) -> dict:
    """Groups multiple courses into a single Tier-3 verification call
    instead of one call per course -- called once per chunk of
    settings.llm_verification_batch_size courses (chunking happens in
    pipeline/run.py, which is what decides batch membership by priority
    order). `courses` is a list of (course_id, candidates, course_text)
    -- candidates are that course's suspected (role, skill) pairs from
    govern_batch, course_text is courses_by_id[course_id].match_text.

    Each course gets its own labeled section and the prompt explicitly
    tells the model to score every course's candidates independently,
    so batching multiple *unrelated* courses together doesn't let one
    course's content bleed into another's score. The id scheme
    (course_id::role_id::skill_id) keeps every course's candidates
    distinguishable in the single flat results list the model returns.
    max_output_tokens scales with the batch's total candidate count so a
    bigger batch's response isn't truncated by a ceiling sized for one
    course."""
    sections = []
    n_candidates = 0
    for course_id, candidates, course_text in courses:
        candidate_lines = "\n".join(
            f"  - id={course_id}::{c.role_id}::{c.skill_id} | role={c.role_name} | skill={c.skill_name} | prior_score={c.final_score}"
            for c in candidates
        )
        n_candidates += len(candidates)
        sections.append(
            f"Course id={course_id}:\n{course_text}\n"
            f"Candidate (role, skill) pairs for THIS course -- score each independently:\n{candidate_lines}"
        )
    courses_block = "\n\n".join(sections)

    prompt = f"""You are verifying whether each course genuinely teaches a skill in the context of a specific role.

This request batches {len(courses)} unrelated courses together purely to save round trips -- treat every
course's candidates completely independently. Nothing about one course's content, quality, or candidates
should affect any other course's scores.

{courses_block}

For each candidate listed under any course above, decide how well THAT SPECIFIC course actually serves someone
learning that skill FOR THAT ROLE (not just whether the skill name appears). A "Python" course aimed at data
analysis should NOT score well against a Backend Engineer / Python pair, even though the skill name matches.

Respond with ONLY a JSON object of this exact shape, with one entry per candidate id listed above, using the id
exactly as given (course_id::role_id::skill_id):
{{"results": [{{"id": "<course_id>::<role_id>::<skill_id>", "relevance_score": <0.0-1.0>}}]}}"""

    max_output_tokens = max(settings.llm_max_output_tokens, n_candidates * settings.llm_output_tokens_per_candidate)
    course_ids = [course_id for course_id, _candidates, _course_text in courses]
    return {
        "custom_id": batch_id,
        "prompt": prompt,
        "max_output_tokens": max_output_tokens,
        # Metadata below isn't used by the Groq call itself -- it rides
        # along on the request dict so submit_and_collect() can log
        # per-batch details (Task 4: batch number, courses, estimated
        # tokens) and pipeline/run.py can build embedding-fallback rows
        # for exactly the right courses if this batch is skipped or
        # fails, without re-deriving either from the prompt text.
        "course_ids": course_ids,
        "estimated_tokens": _estimate_prompt_tokens(prompt, max_output_tokens),
    }


def build_guarantee_request(role_id: str, skill_id: str, role_name: str, skill_name: str, candidates: list[Candidate], courses_by_id: dict) -> dict:
    """Unlike build_verification_batch_request (which asks 'does this course
    genuinely teach the skill', and can honestly answer 'not well
    enough'), this is a forced-choice prompt used only for nodes that
    would otherwise end up below settings.guarantee_min_courses after
    every other tier -- including ordinary coverage rescue -- has had
    its normal shot. The candidate pool here comes from
    candidate_gen.generate_candidates_for_node(), a node-targeted
    reverse search, so it's genuinely the best the catalog has to offer
    for this node, not a random sample."""
    candidate_lines = "\n".join(
        f"- id={c.course_id} | title={courses_by_id[c.course_id].title} | prior_similarity={c.final_score}\n"
        f"  description={courses_by_id[c.course_id].description[:300]}"
        for c in candidates
    )
    prompt = f"""You are choosing the best AVAILABLE courses for a role/skill pairing. None of these candidates may be
a great fit -- that's expected. Your job is not to reject them; it is to rank the ones given and score each
honestly, so the person still gets a usable recommendation instead of nothing.

Role: {role_name}
Skill: {skill_name}

Candidate courses -- this is the full pool considered, there is no better option outside this list:
{candidate_lines}

Score each candidate's usefulness to someone in the "{role_name}" role trying to learn "{skill_name}" (0.0-1.0).
Low scores (e.g. 0.15-0.35) are fine and expected if the fit is weak -- but you MUST include every candidate
id listed above in your response. Do not omit any of them, and do not return an empty list.

Respond with ONLY a JSON object of this exact shape:
{{"results": [{{"id": "<course_id>", "relevance_score": <0.0-1.0>}}]}}"""
    return {"custom_id": f"{role_id}::{skill_id}", "prompt": prompt}


_GUARANTEE_LINE = re.compile(r"- id=(?P<id>\S+) \| title=[^\n]*\| prior_similarity=(?P<score>[\d.]+)")


def _mock_guarantee(request: dict) -> list[dict]:
    """Mirrors _mock_verify's dev/CI fallback, but for the guarantee
    prompt's candidate-line format (course id + prior_similarity rather
    than role::skill id + prior_score) -- _mock_verify's regex won't
    match these lines, so a dedicated one is needed."""
    parsed = [{"id": m.group("id"), "prior_score": float(m.group("score"))} for m in _GUARANTEE_LINE.finditer(request["prompt"])]
    return [{"id": p["id"], "relevance_score": round(min(p["prior_score"], 0.95), 3)} for p in parsed]


def resolve_guarantee_batch(requests: list[dict]) -> dict[str, list[dict]]:
    """Same transport as submit_and_collect (Groq call, retry/backoff,
    rate limiting, and the persisted daily-quota tracker are all shared
    -- guarantee calls count against the same free-tier ceiling as
    ordinary Tier 3 calls) but with the guarantee-specific mock above
    for the no-API-key dev/CI path, since submit_and_collect's built-in
    mock (_mock_verify) doesn't recognize this prompt's line format and
    would silently return an empty list for every request."""
    if not settings.groq_api_key:
        log.warning("llm_no_api_key_mock_guarantee", extra={"n_requests": len(requests)})
        return {req["custom_id"]: _mock_guarantee(req) for req in requests}
    return submit_and_collect(requests).results


# Groq structured outputs (json_schema, strict mode) require an object at
# the top level -- not a bare array -- so results are wrapped in a
# "results" key here and unwrapped again in submit_and_collect(). Strict
# mode then guarantees the model's output always matches this shape
# exactly, which is why _call_groq() below no longer needs the manual
# json.JSONDecodeError handling the old free-form Gemini prompt did.
_VERIFICATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "candidate_verification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "relevance_score": {"type": "number"},
                        },
                        "required": ["id", "relevance_score"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["results"],
            "additionalProperties": False,
        },
    },
}


# Groq's json_schema structured-output mode (both strict: true and
# strict: false) is only available on a specific, short list of models
# -- see https://console.groq.com/docs/structured-outputs#supported-models.
# Everything else 400s on response_format=json_schema entirely (not a
# rate limit or a transient failure -- confirmed directly against a live
# 400 "This model does not support response format `json_schema`" from
# qwen/qwen3.6-27b). Models outside this set fall back to json_object
# mode in _call_groq() below: still guaranteed-valid JSON, but no schema
# enforcement, which is why the verification prompts above already spell
# out the exact JSON shape in plain text ("Respond with ONLY a JSON
# object of this exact shape: ...") -- json_object mode requires the
# desired format to be stated in the prompt itself, not just declared as
# an API parameter. _process_one_request()'s existing
# json.JSONDecodeError/KeyError handling already covers the case where a
# json_object-mode response doesn't quite match that shape (it did
# before strict mode existed here too), so no new error handling is
# needed for the fallback -- only the response_format selection itself.
_JSON_SCHEMA_SUPPORTED_MODELS = {"openai/gpt-oss-20b", "openai/gpt-oss-120b", "openai/gpt-oss-safeguard-20b"}


def _response_format_for(model: str) -> dict:
    if model in _JSON_SCHEMA_SUPPORTED_MODELS:
        return _VERIFICATION_SCHEMA
    return {"type": "json_object"}


class DailyUsageTracker:
    """Enforces the free-tier daily request cap for real, across pipeline
    runs -- not just within one. Backed by the llm_usage_daily table:
    one row per (UTC date, provider, model), read once at startup and
    incremented immediately after every real API call this process
    makes (record_call()), success or failure alike, since a failed call
    still consumes quota against the provider's daily count.

    daily_limit=None disables the check entirely (unlimited / paid tier).
    """

    def __init__(self, provider: str, model: str, daily_limit: int | None, daily_token_limit: int | None = None) -> None:
        self._provider = provider
        self._model = model
        self._daily_limit = daily_limit
        self._daily_token_limit = daily_token_limit
        self._today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        # Guards _used/_tokens_used only -- record_call() still hits the DB
        # once per call, outside the lock is not needed there since each
        # call opens its own session (see engine.py's check_same_thread
        # override + per-call session_scope()), but the in-memory counters
        # below are read-checked-then-written by every worker thread and
        # need to stay consistent with each other.
        self._lock = threading.Lock()
        with session_scope() as session:
            self._used = repo.get_llm_usage(session, self._today, provider, model)
            self._tokens_used = repo.get_llm_token_usage(session, self._today, provider, model)
        log.info(
            "llm_daily_usage_loaded",
            extra={
                "provider": provider,
                "model": model,
                "usage_date": self._today,
                "used_today": self._used,
                "daily_limit": daily_limit,
                "tokens_used_today": self._tokens_used,
                "daily_token_limit": daily_token_limit,
            },
        )

    @property
    def used_today(self) -> int:
        with self._lock:
            self._maybe_rollover_locked()
            return self._used

    @property
    def tokens_used_today(self) -> int:
        with self._lock:
            self._maybe_rollover_locked()
            return self._tokens_used

    def remaining_today(self) -> int | None:
        if self._daily_limit is None:
            return None
        with self._lock:
            self._maybe_rollover_locked()
            return max(self._daily_limit - self._used, 0)

    def remaining_tokens_today(self) -> int | None:
        if self._daily_token_limit is None:
            return None
        with self._lock:
            self._maybe_rollover_locked()
            return max(self._daily_token_limit - self._tokens_used, 0)

    def limit_reached(self) -> bool:
        with self._lock:
            self._maybe_rollover_locked()
            request_limit_hit = self._daily_limit is not None and self._used >= self._daily_limit
            token_limit_hit = self._daily_token_limit is not None and self._tokens_used >= self._daily_token_limit
            return request_limit_hit or token_limit_hit

    def _maybe_rollover_locked(self) -> None:
        """BL-1 fix: self._today used to be computed once at construction
        and reused for the tracker's entire lifetime, including inside a
        ThreadPoolExecutor batch that can run long given the 28 RPM pacing.
        A run spanning UTC midnight either kept writing to yesterday's
        usage bucket while the real provider quota had already reset
        (falsely reporting "limit reached" with headroom actually
        available), or undercounted cross-run usage for the new day as
        seen by other concurrently-running processes.

        Called at the top of every read/check/write, under self._lock (the
        same lock guarding _used/_tokens_used) so a date change and a
        concurrent record_call() can never interleave inconsistently. When
        the UTC date has changed since this tracker last checked, it rolls
        its in-memory counters over to the new day by re-reading the
        persisted per-day counters (0 if nothing else has used today yet),
        exactly as __init__ does on startup -- so this tracker (and any
        other process sharing the same llm_usage_daily table) stays
        correct across a midnight boundary without needing to be
        re-constructed.
        """
        current = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if current == self._today:
            return
        previous_day, previous_used = self._today, self._used
        self._today = current
        with session_scope() as session:
            self._used = repo.get_llm_usage(session, self._today, self._provider, self._model)
            self._tokens_used = repo.get_llm_token_usage(session, self._today, self._provider, self._model)
        log.info(
            "llm_daily_usage_rolled_over",
            extra={
                "provider": self._provider,
                "model": self._model,
                "previous_date": previous_day,
                "previous_used": previous_used,
                "new_date": self._today,
                "used_today": self._used,
                "tokens_used_today": self._tokens_used,
            },
        )

    def record_call(self, tokens: int = 0) -> None:
        with self._lock:
            self._maybe_rollover_locked()
            self._used += 1
            self._tokens_used += tokens
        try:
            with session_scope() as session:
                repo.increment_llm_usage(session, self._today, self._provider, self._model, 1, tokens)
        except Exception:
            # Usage-tracking is bookkeeping, not correctness-critical. The
            # in-memory counters above already reflect this call for the
            # rest of *this* run's own limit checks, so losing the
            # persisted increment here only means a later run's daily-
            # limit check under-counts by one call -- a cheap, self-
            # correcting problem (get_llm_usage just reads a slightly
            # stale total next time).
            #
            # The alternative is far worse: letting this exception
            # propagate kills submit_and_collect() mid-batch, which is
            # called from inside run_pipeline()'s single outer
            # transaction -- so it discards every already-completed,
            # already-billed Tier 3 LLM result accumulated so far this
            # run, all because an unrelated write to llm_usage_daily hit
            # a transient lock (e.g. another process briefly holding the
            # sqlite file open). That's real API spend thrown away for a
            # bookkeeping row. So this failure is swallowed and logged
            # instead of raised.
            log.warning(
                "llm_usage_record_failed",
                extra={"provider": self._provider, "model": self._model, "usage_date": self._today},
                exc_info=True,
            )


def get_todays_llm_usage(provider: str = "groq", model: str | None = None) -> dict:
    """Read-only usage check -- how many Tier-3 calls (and tokens) have
    already gone out today, without making any API call or affecting
    the count. Used by `course-matcher llm-usage` (cli.py) so you can
    monitor consumption against the daily caps from outside a pipeline
    run."""
    model = model or settings.llm_model
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with session_scope() as session:
        used = repo.get_llm_usage(session, today, provider, model)
        tokens_used = repo.get_llm_token_usage(session, today, provider, model)
    limit = settings.llm_request_hard_ceiling
    token_limit = settings.llm_daily_token_ceiling
    return {
        "usage_date": today,
        "provider": provider,
        "model": model,
        "requests_used": used,
        "daily_limit": limit,
        "remaining": None if limit is None else max(limit - used, 0),
        "limit_reached": limit is not None and used >= limit,
        "tokens_used": tokens_used,
        "daily_token_limit": token_limit,
        "tokens_remaining": None if token_limit is None else max(token_limit - tokens_used, 0),
        "token_limit_reached": token_limit is not None and tokens_used >= token_limit,
    }


class _RateLimiter:
    """Paces calls to stay under a requests-per-minute ceiling. The free
    tier has no batch endpoint, so this -- plus concurrent dispatch from
    a bounded worker pool -- is what stands in for one. Thread-safe: wait()
    is called from multiple worker threads, and the lock makes each
    caller's "sleep until my slot, then reserve the next one" atomic, so
    concurrent callers queue up for their turn instead of racing to read
    _last_call, all sleeping the same amount, and bursting out together
    over the RPM ceiling."""

    def __init__(self, requests_per_minute: int) -> None:
        self._min_interval = 60.0 / max(requests_per_minute, 1)
        self._last_call: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            if self._last_call is not None:
                elapsed = time.monotonic() - self._last_call
                remaining = self._min_interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)
            self._last_call = time.monotonic()


class _TokenRateLimiter:
    """Paces calls to stay under a tokens-per-minute ceiling. RPM alone
    doesn't protect this: a verification prompt's input size varies with
    course text + candidate count, so a run can stay comfortably under
    30 RPM while still bursting well past 30,000 TPM if individual
    prompts are large. This tracks token usage in a rolling 60s window
    and sleeps before a call if submitting it would likely blow the
    window.

    Thread-safe for concurrent dispatch: wait() reserves its estimated
    token count in the window *under lock* before returning, so a second
    concurrent caller sees that reservation immediately and paces against
    it too, rather than every worker checking the same stale total and
    all bursting past the limit together. record_usage() then corrects
    that reservation to the real, provider-reported count once the call
    completes (estimates are necessarily rough -- chars/4 -- so without
    this correction a run of underestimated prompts could silently drift
    over the real TPM ceiling)."""

    def __init__(self, tokens_per_minute: int, window_seconds: float = 60.0) -> None:
        self._limit = max(tokens_per_minute, 1)
        self._window_seconds = window_seconds
        self._events: list[list] = []  # [monotonic timestamp, tokens] -- tokens mutated in place by record_usage()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self._window_seconds
        self._events = [e for e in self._events if e[0] >= cutoff]

    def _tokens_in_window(self, now: float) -> int:
        self._prune(now)
        return sum(e[1] for e in self._events)

    def wait(self, estimated_tokens: int) -> list:
        """Blocks until there's room for `estimated_tokens` in the
        window, reserves it, and returns a handle -- pass that handle to
        record_usage() once the call's real token count is known."""
        while True:
            with self._lock:
                now = time.monotonic()
                used = self._tokens_in_window(now)
                if used + estimated_tokens <= self._limit or not self._events:
                    # Either there's room, or a single call already
                    # exceeds the whole limit -- nothing to wait for
                    # either way, so reserve and go.
                    event = [now, estimated_tokens]
                    self._events.append(event)
                    return event
                oldest_ts = self._events[0][0]
                sleep_for = (oldest_ts + self._window_seconds) - now
            # Sleep outside the lock so other threads can still check in
            # and pace their own waits; re-check from the top afterward
            # since a concurrent caller may have already claimed the
            # room that just freed up.
            if sleep_for > 0:
                time.sleep(sleep_for)

    def record_usage(self, event: list, tokens: int) -> None:
        with self._lock:
            event[1] = tokens


@retry(
    reraise=True,
    stop=stop_after_attempt(settings.llm_retry_max_attempts),
    wait=wait_exponential(multiplier=1, min=settings.llm_retry_wait_min_seconds, max=settings.llm_retry_wait_max_seconds),
    # Only retry errors that can plausibly succeed on a later attempt
    # WITHOUT the request itself changing: 5xx (Groq-side transient
    # failure) and connection/timeout errors. A 400 (bad model name,
    # unsupported response_format -- see _response_format_for), 401 (bad
    # key), 404, etc. will fail exactly the same way on every retry since
    # nothing about the request changes between attempts -- retrying
    # those just burns ~4 backoff cycles (up to llm_retry_wait_max_seconds
    # each) per request for zero chance of success.
    #
    # RateLimitError (429) is deliberately EXCLUDED here even though it
    # used to be retried: on the free tier it almost always means a real
    # quota wall -- TPM, RPM, or RPD -- not a mistimed-but-otherwise-fine
    # request, and the batch's size/timing doesn't change between
    # attempts either. Retrying an over-TPM batch four times with
    # exponential backoff doesn't fix its size; it just burns ~1-2
    # minutes per batch failing the identical way every time, and (see
    # _RateLimitCircuitBreaker) repeatedly hitting this same wall trips
    # the circuit breaker and aborts the rest of the run's Tier-3 work
    # entirely. _process_one_request below now catches RateLimitError
    # (and other quota/token-limit style errors) directly and marks the
    # batch LLM-skipped immediately instead, so the pipeline falls back
    # to the existing non-LLM confidence for that batch and keeps moving
    # rather than stalling in a retry loop that can't succeed.
    retry=retry_if_exception_type((InternalServerError, APIConnectionError, APITimeoutError)),
)
def _call_groq(client, model: str, prompt: str, max_output_tokens: int) -> tuple[str, int]:
    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=max_output_tokens,
        response_format=_response_format_for(model),
        temperature=0.2,  # low temperature: this is a scoring/arbitration task, not creative generation
        stream=False,
    )
    # Only reasoning-capable models (Qwen3.x, GPT-OSS) accept
    # reasoning_effort at all -- passing it to a non-reasoning model is
    # unverified and may error, so this is opt-in via settings rather
    # than always sent. Default is "none" (see llm_reasoning_effort in
    # config.py): reasoning tokens are generated *before* the JSON
    # answer and billed against the same max_completion_tokens ceiling
    # this call is sized to, so leaving reasoning on risks truncating
    # the actual verification JSON before it's produced. If you
    # deliberately turn reasoning on (e.g. "default" for Qwen), also
    # force reasoning_format="hidden" so the reasoning trace never lands
    # in .content -- response_format=json_schema already disallows the
    # "raw" format Groq-side (400 error if forced), but this makes the
    # guarantee explicit rather than relying on Groq's implicit default.
    if settings.llm_reasoning_effort:
        kwargs["reasoning_effort"] = settings.llm_reasoning_effort
        if settings.llm_reasoning_effort != "none":
            kwargs["reasoning_format"] = "hidden"
    completion = client.chat.completions.create(**kwargs)
    # Real token count (prompt + completion) as billed by Groq, used to
    # keep the TPM/TPD trackers accurate instead of estimating from
    # prompt length alone. total_tokens is always present on a
    # completed (non-streaming) response; fall back to 0 defensively so
    # a provider response-shape change degrades to "untracked" rather
    # than crashing an otherwise-successful call.
    tokens_used = getattr(completion.usage, "total_tokens", 0) if completion.usage else 0
    return completion.choices[0].message.content, tokens_used


def _estimate_prompt_tokens(prompt: str, max_output_tokens: int) -> int:
    """Rough pre-call estimate (chars/4, a standard approximation for
    English text) used only to decide whether the TPM limiter should
    pace *before* a call goes out -- actual usage from the response is
    what's recorded afterward and what the daily cap is enforced
    against. Includes the request's own output ceiling (which varies
    per-request now that batched verification calls size it to the
    batch's candidate count -- see build_verification_batch_request)
    since that's also billed against TPM/TPD."""
    return (len(prompt) // 4) + max_output_tokens


class _RateLimitCircuitBreaker:
    """Trips after `threshold` consecutive requests fail with a real,
    retry-exhausted RateLimitError from Groq, so a misconfigured (too
    generous) RPM/TPM setting doesn't burn through an entire run's worth
    of requests one at a time -- each already paying the full
    retry/backoff cost in _call_groq's @retry decorator only to fail the
    exact same way, since nothing about being rate-limited changes
    between one request and the next if the pacing config itself is
    wrong. Once tripped, no *new* request is dispatched (already
    in-flight ones still finish) -- exactly the same "stop starting new
    work, let what's running finish" pattern DailyUsageTracker.limit_reached()
    already uses for the count-based daily ceiling, just triggered by a
    live signal from Groq instead of a persisted counter.

    A single success resets the counter rather than the trip itself,
    since one request getting through doesn't undo an already-tripped
    circuit for this run -- if the pacing really is wrong, occasional
    successes (e.g. a lull in a shared org-wide quota) don't mean it's
    fixed. This deliberately does NOT persist across runs/processes the
    way DailyUsageTracker does: a bad RPM/TPM guess is a config problem
    to go fix (see llm_free_tier_requests_per_minute /
    llm_free_tier_tokens_per_minute in config.py), not something to keep
    silently working around run after run.
    """

    def __init__(self, threshold: int) -> None:
        self._threshold = threshold
        self._consecutive_failures = 0
        self._tripped = False
        self._lock = threading.Lock()

    def tripped(self) -> bool:
        with self._lock:
            return self._tripped

    def record_rate_limit_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._threshold:
                self._tripped = True

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0


# Substrings that identify a PERMANENT, non-retryable quota/token-limit
# style failure -- retrying the exact same request cannot fix any of
# these, since none is about mistiming, they're about the request itself
# being too big or the account being out of quota. Matched case-
# insensitively against the exception's type name, an HTTP status_code
# attribute when present, and its string message, since the groq SDK
# doesn't guarantee a distinct exception subclass per condition (a TPM
# overage and a request-size-based 413 can both surface differently
# depending on where in Groq's stack the request is rejected).
_QUOTA_ERROR_TEXT_MARKERS = (
    "413",
    "payload too large",
    "tokens_per_minute",
    "token_per_minute",
    "rate_limit_exceeded",
    "quota exceeded",
    "quota_exceeded",
    "context_length_exceeded",
    "context length exceeded",
)


def _classify_quota_error(exc: Exception) -> str | None:
    """Returns a short machine-readable reason if `exc` is a permanent
    quota/token-limit style failure (HTTP 413, TPM/RPM/RPD exceeded,
    context length exceeded) that should be skipped rather than retried,
    or None if it's some other kind of error (unrelated, or already
    handled elsewhere as transient)."""
    status_code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status_code == 413:
        return "http_413_payload_too_large"
    haystack = f"{type(exc).__name__} {exc}".lower()
    if isinstance(exc, RateLimitError) or "rate_limit_exceeded" in haystack or "tokens_per_minute" in haystack or "token_per_minute" in haystack:
        return "rate_limit_exceeded"
    if "context_length_exceeded" in haystack or "context length exceeded" in haystack:
        return "context_length_exceeded"
    if "413" in haystack or "payload too large" in haystack:
        return "http_413_payload_too_large"
    if "quota" in haystack:
        return "quota_exceeded"
    return None


@dataclass
class RequestOutcome:
    """Per-batch result of _process_one_request, rich enough to drive
    both Task 4's per-batch logging and pipeline/run.py's embedding-
    fallback row construction without either needing to re-derive
    anything from the raw request/response."""

    custom_id: str
    parsed: list[dict]
    dispatched: bool  # False = never sent (daily limit / circuit breaker already tripped)
    success: bool  # True = got a usable parsed response back from Groq
    quota_skipped: bool  # True = hit a permanent quota/token-limit error; not retried
    reason: str | None  # short machine-readable reason when not a plain success
    n_courses: int
    estimated_tokens: int


@dataclass
class CollectionResult:
    results: dict[str, list[dict]]
    calls_completed: int
    calls_skipped_daily_limit: int
    daily_limit_reached: bool
    requests_used_today: int
    rate_limit_circuit_tripped: bool = False
    # custom_id -> RequestOutcome for every request submit_and_collect was
    # given, dispatched or not. Lets pipeline/run.py build embedding-
    # fallback rows for exactly the courses in a skipped/failed batch,
    # and print the Task 4 summary stats without re-deriving any of it.
    outcomes: dict[str, RequestOutcome] = field(default_factory=dict)


def _process_one_request(
    client,
    req: dict,
    limiter: _RateLimiter,
    token_limiter: _TokenRateLimiter,
    tracker: DailyUsageTracker,
    circuit: _RateLimitCircuitBreaker,
) -> RequestOutcome:
    """Runs a single verification request end-to-end: daily-limit check,
    rate-limited dispatch, the retried Groq call, parsing, and usage
    bookkeeping. Pulled out of submit_and_collect so a bounded
    ThreadPoolExecutor can run several of these concurrently -- each
    call's network + generation latency then overlaps with the others'
    instead of the whole batch waiting on one call at a time.

    Every path through this function logs exactly one "llm_batch_result"
    line (Task 4: batch number, courses, estimated tokens, LLM success,
    LLM skipped, fallback used, reason) before returning, so every batch
    -- dispatched or not, successful or not -- is accounted for once.
    quota_skipped=True on the returned RequestOutcome means a permanent,
    non-retryable quota/token-limit error (HTTP 413, TPM/RPM/RPD, context
    length) was hit -- the request was NOT retried, and the caller should
    fall back to each course's existing non-LLM confidence score rather
    than treat it as lost work to redo.
    """
    custom_id = req["custom_id"]
    n_courses = req.get("n_courses") or len(req.get("course_ids", [])) or 1
    max_output_tokens = req.get("max_output_tokens", settings.llm_max_output_tokens)
    estimated_tokens = req.get("estimated_tokens") or _estimate_prompt_tokens(req["prompt"], max_output_tokens)

    def _finish(*, parsed: list[dict], dispatched: bool, success: bool, quota_skipped: bool, reason: str | None) -> RequestOutcome:
        outcome = RequestOutcome(
            custom_id=custom_id, parsed=parsed, dispatched=dispatched, success=success,
            quota_skipped=quota_skipped, reason=reason, n_courses=n_courses, estimated_tokens=estimated_tokens,
        )
        log.info(
            "llm_batch_result",
            extra={
                "batch": custom_id,
                "courses": n_courses,
                "estimated_tokens": estimated_tokens,
                "llm_success": success,
                "llm_skipped": (not dispatched) or quota_skipped,
                "fallback_used": not success,
                "reason": reason,
            },
        )
        return outcome

    if tracker.limit_reached() or circuit.tripped():
        return _finish(parsed=[], dispatched=False, success=False, quota_skipped=False, reason="daily_limit_or_circuit_already_tripped")

    limiter.wait()
    token_event = token_limiter.wait(estimated_tokens)
    tokens_used = 0
    try:
        text, tokens_used = _call_groq(client, settings.llm_model, req["prompt"], max_output_tokens)
        parsed = json.loads(text)["results"]
        circuit.record_success()
        return _finish(parsed=parsed, dispatched=True, success=True, quota_skipped=False, reason=None)
    except (json.JSONDecodeError, KeyError, TypeError):
        log.error("llm_response_unparseable", extra={"custom_id": custom_id})
        return _finish(parsed=[], dispatched=True, success=False, quota_skipped=False, reason="unparseable_response")
    except Exception as e:
        # RateLimitError is no longer in _call_groq's retry set (see its
        # decorator), so a 429 reaches here without having been retried
        # at all; other quota-style errors (413, context length) were
        # never retryable to begin with. record_rate_limit_failure() is
        # still tracked for real RateLimitErrors specifically -- that's
        # the circuit breaker's own separate signal for "the configured
        # RPM/TPM pacing itself is wrong", independent of whether this
        # particular oversized/quota-exceeded batch gets retried.
        if isinstance(e, RateLimitError):
            circuit.record_rate_limit_failure()
        quota_reason = _classify_quota_error(e)
        if quota_reason is not None:
            # Task 2: permanent quota/token-limit failure -- skip
            # immediately rather than retry (retrying an unchanged
            # request can't succeed), and let the caller fall back to
            # the existing non-LLM confidence score for these courses.
            log.warning("llm_batch_skipped_quota", extra={"custom_id": custom_id, "reason": quota_reason, "error": str(e)})
            return _finish(parsed=[], dispatched=True, success=False, quota_skipped=True, reason=quota_reason)
        log.error("llm_request_failed_after_retries", extra={"custom_id": custom_id, "error": str(e)})
        return _finish(parsed=[], dispatched=True, success=False, quota_skipped=False, reason="transient_failure_after_retries")
    finally:
        # Recorded even on failure/unparseable response -- the request
        # still went out and counted against Groq's daily quota
        # regardless of what came back. tokens_used stays 0 if the call
        # itself raised before returning any usage.
        token_limiter.record_usage(token_event, tokens_used)
        tracker.record_call(tokens_used)


def submit_and_collect(requests: list[dict]) -> CollectionResult:
    """
    Real path: calls the Groq API from a small bounded worker pool
    (settings.llm_max_concurrent_requests), paced to the free tier's
    requests-per-minute AND tokens-per-minute ceilings, retrying each
    call on transient failure. A single course's arbitration failing
    after retries is logged and skipped (empty result) rather than
    aborting the whole run -- one bad call shouldn't take down everything
    else this run already resolved.

    Also checks the persisted DailyUsageTracker before every dispatch. If
    today's request count (across ALL runs, not just this one) has
    already reached settings.llm_request_hard_ceiling, no *new* call is
    started -- though with a bounded pool, a small number of calls may
    already be in flight and are allowed to finish rather than aborted
    (see DailyUsageTracker's docstring for why that overshoot is an
    acceptable trade). Everything not dispatched is left out of
    `results` entirely (not attempted, not retried) and
    calls_skipped_daily_limit/daily_limit_reached report what happened.
    The rest of the pipeline (ranking, export, coverage-gap detection)
    still runs normally on whatever Tier 3 did manage to resolve --
    unresolved pairs just don't get an LLM-verified mapping row this
    run and fall through to being reported as a gap or picked up again
    on a later run once the daily quota resets.

    Falls back to a labeled mock (confirms the strongest prior candidate)
    only when no API key is configured, so the pipeline stays runnable in
    dev/CI without one -- the daily limit does not apply to the mock path.
    """
    if not settings.groq_api_key:
        log.warning("llm_no_api_key_mock_arbitration", extra={"n_requests": len(requests)})
        mock_results = {req["custom_id"]: _mock_verify(req) for req in requests}
        mock_outcomes = {
            req["custom_id"]: RequestOutcome(
                custom_id=req["custom_id"],
                parsed=mock_results[req["custom_id"]],
                dispatched=True,
                success=True,
                quota_skipped=False,
                reason=None,
                n_courses=req.get("n_courses") or len(req.get("course_ids", [])) or 1,
                estimated_tokens=req.get("estimated_tokens") or 0,
            )
            for req in requests
        }
        return CollectionResult(mock_results, len(requests), 0, False, 0, outcomes=mock_outcomes)

    from groq import Groq

    client = Groq(api_key=settings.groq_api_key)
    limiter = _RateLimiter(settings.llm_free_tier_requests_per_minute)
    token_limiter = _TokenRateLimiter(settings.llm_free_tier_tokens_per_minute)
    tracker = DailyUsageTracker(
        "groq", settings.llm_model, settings.llm_request_hard_ceiling, settings.llm_daily_token_ceiling
    )
    circuit = _RateLimitCircuitBreaker(settings.llm_rate_limit_circuit_threshold)

    results: dict[str, list[dict]] = {}
    outcomes: dict[str, RequestOutcome] = {}
    calls_completed = 0

    # ThreadPoolExecutor is the right primitive here rather than asyncio:
    # groq's SDK exposes a sync client, _call_groq's tenacity retry/sleep
    # is blocking, and requests are independent (no shared state besides
    # the lock-protected limiter/tracker above) -- a small OS-thread pool
    # gets the concurrency without needing an async client or event loop.
    max_workers = max(1, min(settings.llm_max_concurrent_requests, len(requests)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_process_one_request, client, req, limiter, token_limiter, tracker, circuit): req
            for req in requests
        }
        for future in as_completed(futures):
            outcome = future.result()
            outcomes[outcome.custom_id] = outcome
            if not outcome.success:
                continue
            results[outcome.custom_id] = outcome.parsed
            calls_completed += 1

    # Two independent, distinguishable reasons a request could have been
    # skipped rather than dispatched -- checked directly against each
    # tracker/breaker's own final state rather than inferred from the
    # generic any_skipped flag above, so a run that hit ONLY the circuit
    # breaker doesn't get mislabeled as a daily-limit event (or vice
    # versa) in the logs and in run_record.llm_daily_limit_reached.
    daily_limit_reached = tracker.limit_reached()
    rate_limit_circuit_tripped = circuit.tripped()
    if rate_limit_circuit_tripped:
        log.warning(
            "llm_rate_limit_circuit_tripped_stopping_early",
            extra={
                "threshold": settings.llm_rate_limit_circuit_threshold,
                "requests_completed_this_run": calls_completed,
                "requests_remaining_in_batch": len(requests) - calls_completed,
                "hint": (
                    "Groq is returning sustained 429s even after retries -- "
                    "llm_free_tier_requests_per_minute/llm_free_tier_tokens_per_minute "
                    "in config.py are probably set higher than this model's real "
                    "free-tier limit. Check https://console.groq.com/settings/limits "
                    "and lower them rather than re-running as-is."
                ),
            },
        )
        # ARCH-2 fix: this event previously only produced a log line --
        # a sustained 429 storm stopping Tier-3 arbitration early was
        # only visible to someone manually reading logs. send_alert()
        # keeps the log line and additionally reaches a real alerting
        # channel when one is configured.
        send_alert(
            "llm_rate_limit_circuit_tripped",
            "LLM rate-limit circuit breaker tripped -- stopping Tier-3 arbitration early this run",
            severity="warning",
            requests_completed_this_run=calls_completed,
            requests_remaining_in_batch=len(requests) - calls_completed,
        )
    if daily_limit_reached:
        log.warning(
            "llm_daily_limit_reached_stopping_early",
            extra={
                "requests_used_today": tracker.used_today,
                "daily_limit": settings.llm_request_hard_ceiling,
                "tokens_used_today": tracker.tokens_used_today,
                "daily_token_limit": settings.llm_daily_token_ceiling,
                "requests_completed_this_run": calls_completed,
                "requests_remaining_in_batch": len(requests) - calls_completed,
            },
        )
        # ARCH-2 fix: see the matching comment on the circuit-breaker
        # branch above -- daily quota exhaustion previously only
        # produced a log line.
        send_alert(
            "llm_daily_limit_reached",
            "LLM daily request/token quota reached -- stopping Tier-3 arbitration early this run",
            severity="warning",
            requests_used_today=tracker.used_today,
            daily_limit=settings.llm_request_hard_ceiling,
            requests_remaining_in_batch=len(requests) - calls_completed,
        )

    calls_skipped = len(requests) - calls_completed
    log.info(
        "llm_calls_completed",
        extra={
            "n_requests": len(requests),
            "calls_completed": calls_completed,
            "calls_skipped_daily_limit": calls_skipped,
            "requests_used_today": tracker.used_today,
            "tokens_used_today": tracker.tokens_used_today,
        },
    )

    # Task 4: end-of-collection summary across every batch this call was
    # given (successful, quota-skipped, or otherwise failed/not
    # dispatched) -- one place to see the shape of the whole run's Tier-3
    # arbitration, not just per-batch lines.
    quota_skipped_batches = sum(1 for o in outcomes.values() if o.quota_skipped)
    fallback_batches = sum(1 for o in outcomes.values() if not o.success)
    fallback_candidates = sum(o.n_courses for o in outcomes.values() if not o.success)
    total_batches = len(outcomes)
    avg_batch_size = round(sum(o.n_courses for o in outcomes.values()) / total_batches, 2) if total_batches else 0
    avg_estimated_tokens = round(sum(o.estimated_tokens for o in outcomes.values()) / total_batches, 1) if total_batches else 0
    log.info(
        "llm_collection_summary",
        extra={
            "total_llm_batches": total_batches,
            "successful_llm_batches": calls_completed,
            "skipped_due_to_quota": quota_skipped_batches,
            "fallback_batches": fallback_batches,
            "fallback_candidates": fallback_candidates,
            "average_batch_size": avg_batch_size,
            "average_estimated_tokens": avg_estimated_tokens,
        },
    )

    return CollectionResult(
        results, calls_completed, calls_skipped, daily_limit_reached, tracker.used_today,
        rate_limit_circuit_tripped, outcomes=outcomes,
    )


def _mock_verify(request: dict) -> list[dict]:
    parsed = [{"id": m.group("id"), "prior_score": float(m.group("score"))} for m in _CANDIDATE_LINE.finditer(request["prompt"])]
    if not parsed:
        return []
    parsed.sort(key=lambda p: p["prior_score"], reverse=True)
    out = []
    for i, p in enumerate(parsed):
        score = min(p["prior_score"] * 1.3, 0.93) if i == 0 else round(p["prior_score"] * 0.35, 3)
        out.append(
            {
                "id": p["id"],
                "relevance_score": round(score, 3),
            }
        )
    return out