"""
All tunables live here, sourced from environment variables / .env — not
scattered as module-level constants. Changing a threshold in production is
a config change, not a code edit and redeploy.
"""
from __future__ import annotations

import os

from pydantic_settings import BaseSettings, SettingsConfigDict

# CFG-4 fix: previously a single flat Settings class sourced from one
# .env drove dev, test, and production alike -- no notion of
# environment-scoped overrides or separate secrets per environment. That
# made it easy to accidentally run a test/dev workload against
# production data or a shared production API quota/budget (compounding
# CFG-1's blast radius: a leaked key is worse when every environment
# shares it), with no safe way to have different LLM budgets/thresholds
# per environment.
#
# COURSE_MATCHER_ENV selects a profile: set it to "production" or
# "staging" (or any name you like) and, if a matching .env.<profile>
# file exists next to .env, its values are layered on top of .env's
# (later files in the tuple override earlier ones -- unset variables in
# the profile file simply fall through to .env's value, and anything
# neither file sets falls through to the class default below). Missing
# profile files are silently skipped, so this is a no-op if
# COURSE_MATCHER_ENV isn't set or no matching file exists -- existing
# single-.env setups are unaffected. See .env.production.example /
# .env.staging.example for the intended per-environment secrets/budget
# split (neither ships with real secrets -- copy and fill in locally,
# same as .env.example).
_ENV_PROFILE = os.environ.get("COURSE_MATCHER_ENV", "").strip().lower()
_ENV_FILES: tuple[str, ...] = (".env", f".env.{_ENV_PROFILE}") if _ENV_PROFILE else (".env",)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILES, env_prefix="COURSE_MATCHER_", extra="ignore")

    # --- Persistence ---
    # SQLite by default (zero setup, fine for dev/CI). Point at Postgres in
    # production: postgresql+psycopg://user:pass@host:5432/course_matcher
    database_url: str = "sqlite:///course_matcher.db"

    # ARCH-2 fix: real alerting wiring -- see alerting.py::send_alert().
    # Point this at a Slack incoming webhook, PagerDuty Events API URL,
    # or any endpoint that accepts a JSON POST. Unset (the default)
    # means alerts are logged only, matching the previous print()-stub
    # behavior's actual reach (nothing left the process either way) --
    # so this is safe to leave unset for local/dev/CI use.
    alert_webhook_url: str | None = None
    alert_webhook_timeout_seconds: float = 5.0

    # --- Tier 2: embedding + keyword scoring ---
    # "sentence_transformer" (real semantic embeddings, local, no API
    # key) is the default now -- TF-IDF was the root cause of most
    # coverage gaps: it's pure lexical overlap, so a course that
    # genuinely teaches "Kotlin" but whose blurb never says the literal
    # word scores ~0 against an "Android Developer / Kotlin" node no
    # matter how relevant it actually is. Needs
    # pip install "course-matcher[embeddings]"; falls back to "tfidf"
    # automatically (with a logged warning) if that package isn't
    # installed, so CI/tests/zero-setup runs still work.
    embedding_backend: str = "sentence_transformer"  # "sentence_transformer" | "tfidf"
    # bge-base-en-v1.5 (BAAI): stronger semantic separation than
    # all-MiniLM-L6-v2, at the cost of a bigger download (~440MB vs
    # ~80MB) and somewhat slower CPU encoding. It's an *asymmetric*
    # retrieval model -- best quality needs a query-side instruction
    # prefix that plain documents don't get -- which embedder.py and
    # candidate_gen.py now apply automatically (node/taxonomy text is
    # the "query" side, course text is the "passage" side). Swapping
    # back to a plain symmetric model like all-MiniLM-L6-v2 or
    # all-mpnet-base-v2 is still just a config change -- the instruction
    # prefix is a no-op for any model name that isn't BGE-family.
    sentence_transformer_model: str = "BAAI/bge-base-en-v1.5"
    score_alpha: float = 0.7  # weight on embedding similarity
    score_beta: float = 0.3  # weight on keyword overlap
    # CR-2 fix: was 8. generate_candidates() is course-centric -- top_k
    # is how many of the ~2,400+ taxonomy nodes a SINGLE course is even
    # considered against, out of the full node set. At 8, a real-catalog
    # audit found hundreds of nodes never appeared in ANY course's
    # shortlist at all (not "scored low" -- literally never evaluated),
    # because a handful of generic/popular nodes (Python, Machine
    # Learning-adjacent skills) crowd out every course's top slots at
    # the expense of more specific-but-still-relevant nodes. Raising
    # this doesn't change any threshold or ranking logic -- it only
    # gives more of a course's genuinely-relevant nodes a chance to be
    # evaluated at all before anything downstream (thresholds, rescue,
    # Tier 3) gets a say. 20 keeps the O(n) cost per course modest while
    # meaningfully widening that window; tune based on taxonomy size.
    top_k_candidates: int = 20

    # --- RM-1 / E-1 / M-1: skill-category-aware context ---
    # Caps how many same-category sibling skills are folded into a node's
    # embedding query text (node_context_text) and keyword-overlap
    # secondary token set (see TaxonomyNodeIn.related_other_skills in
    # domain/models.py). Without a cap, a role with many same-category
    # siblings (e.g. a "Cloud Engineer" role listing a dozen AWS
    # services) could still dilute context/keyword signal even after
    # cross-category noise (the flagship E-1/M-1 bug) is filtered out.
    taxonomy_max_context_siblings: int = 6
    # Weight given to primary (skill_name) vs. secondary (filtered sibling)
    # tokens in the weighted keyword-overlap denominator (see
    # matching.candidate_gen.weighted_keyword_overlap). Sibling tokens are
    # real disambiguating signal (that's the whole point of other_skills)
    # but must never be able to outweigh the skill's own name the way the
    # unweighted, unfiltered version could.
    keyword_primary_weight: float = 1.0
    keyword_secondary_weight: float = 0.25

    # --- Suspected-pair detector ---
    mid_confidence_low: float = 0.45
    mid_confidence_high: float = 0.75
    collision_margin: float = 0.08
    min_signal_for_collision: float = 0.15
    # --- RE-2 fix ---
    # mid_confidence_high alone used to be sufficient for a Tier-2
    # candidate to auto-accept as method="embedding", completely skipping
    # Tier-3 LLM verification -- the one safety net designed to catch a
    # topically-wrong course that a polluted embedding/keyword score (see
    # E-1/M-1) ranked highest. A single blended final_score clearing 0.75
    # said nothing about whether *both* underlying signals actually agreed
    # the course was relevant. These two floors require the embedding
    # similarity AND the keyword overlap to individually clear a minimum
    # before a candidate can bypass Tier-3.
    #
    # These defaults are deliberately set ABOVE the minimum each signal
    # could mathematically contribute on its own to cross
    # mid_confidence_high, given score_alpha/score_beta above -- not just
    # copied from an illustrative example. With alpha=0.7/beta=0.3, ANY
    # candidate whose blended final_score exceeds 0.75 already has
    # cosine >= (0.75 - beta*1.0)/alpha ~= 0.643 and
    # keyword_overlap >= (0.75 - alpha*1.0)/beta ~= 0.167 as hard
    # mathematical lower bounds of the blend formula itself -- a floor
    # set below those values (e.g. a literal "kw >= 0.05") can never
    # actually reject anything; it would be dead code that looks like a
    # fix but never fires. Setting mid_confidence_min_cosine/
    # mid_confidence_min_keyword just above those natural minimums means
    # the gate has real teeth: it rejects exactly the borderline
    # candidates that only clear the blended threshold because one
    # signal is scraping its mathematical floor -- e.g. a course whose
    # keyword_overlap is a diluted M-1-style near-minimum value, propped
    # up to "confident" purely by cosine similarity. If score_alpha/
    # score_beta are changed, revisit both of these together -- they are
    # only meaningful relative to that blend, not as absolute constants.
    mid_confidence_min_cosine: float = 0.65
    mid_confidence_min_keyword: float = 0.2

    # --- Coverage-gap rescue ---
    # The bug: a candidate scoring <= mid_confidence_low is treated as
    # "confidently irrelevant" and gets no mapping row at all -- not an
    # embedding-tier row (needs > mid_confidence_high), not a Tier-3 LLM
    # check (needs to be "suspected", i.e. >= mid_confidence_low). With a
    # weak similarity signal that assumption is false far too often, and
    # the pair just vanishes -- never verified, never deliberately marked
    # a gap, just silently dropped. This flag closes that hole: any node
    # with zero resolved candidates after Tier 1 + Tier 2 gets its single
    # best remaining candidate force-escalated into Tier 3, so the LLM --
    # not a confidence-band cutoff -- gets the final say before it's
    # reported as a real coverage gap.
    coverage_rescue_enabled: bool = True
    # Generalizes the rescue beyond pure zero-coverage nodes: any node
    # whose count of confirmed-or-pending courses (Tier 1 + confident
    # Tier 2 + already-queued Tier 3 candidates) is below this number
    # gets its best remaining candidate(s) escalated too, up to this
    # many total. Set to 1 to restore the old zero-coverage-only behavior.
    # CR-2 fix: was 2. That's a legitimate coverage-rescue lever (feeds
    # MORE candidates into genuine, LLM-verified Tier 3 -- unlike
    # guarantee_min_courses below, which bypasses verification entirely
    # for whatever's left over), not a substitute for fixing the
    # mechanism itself. Raised modestly so more of a node's real
    # candidate pool gets an actual LLM look instead of falling straight
    # through to the guarantee-tier floor-bypass.
    coverage_rescue_min_courses: int = 3
    # CR-1 fix: the rescue loop used to be strictly count-gated -- once
    # a node's confident+pending count reached coverage_rescue_min_courses,
    # every other remaining candidate for that node was dropped without
    # comparison, even if it clearly outscored one already counted (see
    # candidate_gen.select_rescue_candidates for the full explanation --
    # this is the exact mechanism that dropped the Andrew Ng "Supervised
    # Machine Learning" course). This caps a second, bounded pass: once
    # a node's floor is nominally met, up to this many EXTRA candidates
    # per node get escalated to Tier 3 if they outscore the weakest
    # already-pending (not yet LLM-verified) candidate for that node.
    # Set to 0 to restore the old strictly-count-gated behavior. This
    # only changes which candidates get a genuine LLM look -- it can't
    # introduce a false positive, only stop a real match from being
    # silently discarded in favor of a weaker one that happened to be
    # processed first.
    coverage_rescue_quality_topup: int = 2

    # --- Guaranteed minimum coverage ---
    # Coverage rescue above still leaves a node with zero results if
    # nothing -- not even the LLM -- scores it above min_relevance_floor.
    # That's the old "a visible gap beats a padded slot" philosophy. This
    # setting overrides that: after ranking, any node with fewer than
    # this many courses gets a dedicated LLM call asking it to pick the
    # best AVAILABLE courses regardless of fit quality (see
    # build_guarantee_request in budget_governor.py), and those picks
    # bypass min_relevance_floor. Set to 0 to restore the old behavior
    # where a node can end up in coverage_gaps with zero courses.
    guarantee_min_courses: int = 2
    # --- RE-1 fix ---
    # Previously, method="llm_guaranteed" rows bypassed min_relevance_floor
    # *entirely* -- build_top5's filter was `... or method == "llm_guaranteed"`,
    # with no lower bound at all. Combined with a candidate pool drawn from
    # the same polluted embedding/keyword pipeline (E-1/M-1), a node with no
    # genuine coverage could surface a wildly-off-topic top-ranked course as
    # a guaranteed, floor-bypassing recommendation instead of a legitimate,
    # visible coverage gap. This is a genuine floor, not just a lower
    # min_relevance_floor for this tier: below it, the recommendation is
    # judged worse than reporting the gap honestly, so the row is dropped
    # rather than shown.
    guarantee_min_relevance_floor: float = 0.15
    # Pool size for the node-targeted retrieval pass that feeds the
    # guarantee LLM call -- this is a *reverse* search (all courses vs.
    # one node) so it can surface courses that never made it into any
    # course's own top_k_candidates shortlist during normal Tier 2.
    guarantee_candidate_pool: int = 6
    # Nodes processed per generate_candidates_for_nodes() call in the
    # guarantee step. Chunking bounds peak memory on large taxonomies --
    # each call still embeds the FULL course catalog, but only this many
    # node vectors at once, regardless of how many nodes are under-
    # covered in a given run.
    guarantee_node_batch_size: int = 200


    # --- Tier 3: LLM arbitration (Qwen 3.6 27B via Groq, free tier) ---
    # Groq's free tier also has no batch endpoint for chat completions --
    # requests are synchronous, rate-limited per-minute AND per-day, on
    # BOTH requests and tokens (unlike Gemini, Groq enforces a hard daily
    # request cap on the free tier too).
    #
    # llama-3.1-8b-instant (the previous default here) was deprecated by
    # Groq on 2026-06-17, along with llama-3.3-70b-versatile, qwen3-32b,
    # and llama-4-scout -- Groq's own migration guidance lists
    # qwen/qwen3.6-27b as a recommended replacement
    # (https://console.groq.com/docs/deprecations). Qwen 3.6 27B is a
    # reasoning model though, which the previous defaults were not --
    # see llm_reasoning_effort below, that matters for correctness here,
    # not just cost/speed.
    #
    # UNVERIFIED: unlike the previous two models this config has used,
    # I could not confirm Groq's actual published free-tier RPM/TPM/RPD
    # for qwen/qwen3.6-27b specifically -- it isn't listed anywhere I
    # could find (the Developer-tier card shows 1K RPM / 250K TPM, which
    # is NOT the free-tier number). The values below are a conservative
    # placeholder borrowed from Groq's other flagship-bracket free model
    # (gpt-oss-120b: 30 RPM / 1,000 RPD / 8,000 TPM / 200,000 TPD), not a
    # confirmed number for this model. Check your account's real limits
    # at https://console.groq.com/settings/limits before a real run and
    # adjust these four values to match -- getting this wrong risks 429s
    # (too conservative just wastes throughput; too generous starts
    # failing calls mid-run once the real ceiling is hit).
    #
    # NOTE: llm_request_budget_per_run is a *per-run* soft target, but
    # Groq's binding constraint is often the daily token cap, not the
    # daily request cap -- TPM is usually the tight per-minute wall, not
    # RPM. Both request and token budgets are tracked and enforced
    # independently (see DailyUsageTracker / _TokenRateLimiter in
    # budget_governor.py) -- track this across runs yourself (e.g. in
    # the DAG) if you schedule this frequently.
    llm_model: str = "qwen/qwen3.6-27b"
    # Qwen models accept "none" (reasoning off) or "default" (reasoning
    # on) for reasoning_effort; GPT-OSS models accept "low"/"medium"/
    # "high" instead -- if you swap llm_model to something else, revisit
    # this too, not just llm_model itself. "none" is deliberate here,
    # not just a cost/speed default: Tier 3 is a low-temperature
    # scoring/classification task with no need for step-by-step
    # reasoning, and reasoning tokens are generated *before* the JSON
    # answer while counting against the same max_completion_tokens
    # ceiling that answer has to fit in -- leaving reasoning on risks
    # truncating the actual verification JSON. Set to None (not "none")
    # to omit the parameter entirely, e.g. if llm_model is swapped to a
    # model that doesn't support reasoning_effort at all.
    llm_reasoning_effort: str | None = "none"
    llm_free_tier_requests_per_minute: int = 28  # 30 RPM cap (UNVERIFIED for this model -- see note above), 2 RPM headroom for jitter/clock skew
    llm_free_tier_tokens_per_minute: int = 7200  # 8,000 TPM cap (UNVERIFIED for this model -- see note above), 10% headroom for estimation error
    # There's still no true batch/async endpoint on the free tier -- this
    # does NOT raise the 28 RPM / 7,200 TPM ceiling above, Groq will
    # still throttle/429 past those regardless of how many requests are
    # in flight. What it changes is *how* the ceiling is spent: previously
    # each call fully round-tripped (network + generation latency) before
    # the next one was even dispatched, so a run's wall-clock time was
    # ~N * max(60/RPM, per-call latency) -- for slower or retried calls
    # that's latency-bound, not RPM-bound. With a small worker pool,
    # dispatch is still paced to the same RPM/TPM limiters (now
    # thread-safe -- see _RateLimiter/_TokenRateLimiter), but multiple
    # calls' response latency overlaps instead of stacking serially, and
    # one call's retry/backoff no longer stalls every call behind it.
    # 6 is conservative headroom against 28 RPM (dispatch is still paced
    # one every ~2.1s either way); raise it only if per-call latency is
    # consistently well above that interval.
    llm_max_concurrent_requests: int = 6
    llm_request_budget_per_run: int = 200  # soft target; ranked by priority, allowed to exceed
    llm_request_hard_ceiling: int | None = 950  # stay under the 1,000 RPD free-tier wall (UNVERIFIED for this model -- see note above) by default
    llm_daily_token_ceiling: int | None = 190000  # stay under the 200,000 TPD free-tier wall (UNVERIFIED for this model -- see note above) by default
    llm_max_output_tokens: int = 500
    # After this many CONSECUTIVE requests fail with a retry-exhausted
    # 429 from Groq (not just any failure -- see
    # _RateLimitCircuitBreaker in budget_governor.py), stop dispatching
    # new Tier-3 requests for the rest of this run rather than paying
    # the full retry/backoff cost on every remaining one only to fail
    # the same way. This is a symptom of llm_free_tier_requests_per_minute
    # / llm_free_tier_tokens_per_minute above being set higher than the
    # model's real free-tier limit -- fix those, this is just what stops
    # a wrong guess from being expensive rather than a substitute for
    # getting the numbers right.
    llm_rate_limit_circuit_threshold: int = 3
    # Number of courses grouped into a single Tier-3 verification call
    # (see build_verification_batch_request in budget_governor.py). Each
    # course's candidates are still scored independently within the
    # shared prompt -- the model is explicitly told not to let one
    # course's content influence another's score -- but grouping cuts the
    # number of separate LLM round trips by roughly this factor, on top
    # of whatever concurrent dispatch already saves (see
    # llm_max_concurrent_requests above). It also means
    # llm_request_hard_ceiling, a real cap on Groq requests/day, now
    # covers proportionally more courses per run for the same call
    # budget -- govern_batch's ceiling check accounts for this (counts
    # batches, not courses).
    llm_verification_batch_size: int = 5
    # Hard cap on ESTIMATED prompt tokens (see _estimate_prompt_tokens in
    # budget_governor.py) packed into a single Tier-3 verification
    # request, regardless of how many courses that ends up being.
    # llm_verification_batch_size above is still used as a secondary cap
    # on course *count* per batch, but token estimate is now the primary
    # packing criterion -- course match_text length and candidate count
    # both vary per course, so a fixed course-count batch can (and did,
    # in production: observed estimates of 9967 and 11059 tokens against
    # an 8,000 TPM free-tier ceiling) balloon well past what a single
    # request can carry, guaranteeing an immediate 413/tokens_per_minute
    # failure no amount of retrying can fix. 6000 keeps meaningful
    # headroom below llm_free_tier_tokens_per_minute (7200, itself 10%
    # under Groq's real 8,000 TPM) so estimation error (chars/4 is rough)
    # doesn't still tip a "safely under budget" batch over the real wall.
    llm_max_batch_estimated_tokens: int = 6000
    # Rough per-candidate output budget (JSON entry + formatting
    # overhead) used to size a batched verification call's
    # max_completion_tokens, so a bigger batch's response doesn't get
    # silently truncated by a flat ceiling calibrated for one course at
    # a time. llm_max_output_tokens is still the floor/default for
    # everything else (mock path, guarantee calls).
    llm_output_tokens_per_candidate: int = 60
    llm_retry_max_attempts: int = 4
    llm_retry_wait_min_seconds: int = 2
    llm_retry_wait_max_seconds: int = 30
    groq_api_key: str | None = None

    # --- Ranking ---
    # provider_authority is the new signal: prestige of the *provider/
    # instructor* behind an aggregator listing (e.g. a Coursera course built
    # by Google or taught by a recognized instructor outranks an unbranded
    # one on the same topic). It only ever applies to aggregator rows -- see
    # ranking/provider_authority.py -- so official rows simply drop it and
    # composite_score() renormalizes across their remaining active signals.
    # Weight taken proportionally from relevance/authority/engagement/recency
    # so the five still sum to 1.0.
    ranking_weight_relevance: float = 0.35
    ranking_weight_authority: float = 0.25
    ranking_weight_provider_authority: float = 0.15
    ranking_weight_engagement: float = 0.15
    ranking_weight_recency: float = 0.10
    min_relevance_floor: float = 0.3
    min_relevance_for_reserved_slot: float = 0.5
    top_n: int = 10

    # --- Ops ---
    log_level: str = "INFO"
    log_json: bool = True

    @property
    def ranking_weights(self) -> dict[str, float]:
        return {
            "relevance": self.ranking_weight_relevance,
            "authority": self.ranking_weight_authority,
            "provider_authority": self.ranking_weight_provider_authority,
            "engagement": self.ranking_weight_engagement,
            "recency": self.ranking_weight_recency,
        }


settings = Settings()