from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tenacity import (
    retry,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from course_matcher.alerting import send_alert
from course_matcher.exceptions import EmbeddingError
from course_matcher.logging_config import get_logger

log = get_logger(__name__)

# E-2 fix: unlike Tier-3 LLM calls (which have full retry/backoff via
# tenacity -- see matching/budget_governor.py), model loading and
# .encode()/.transform() calls previously had no timeout, retry, or
# fallback-on-failure handling beyond the one-time
# ImportError -> TF-IDF cascade in get_embedder(). A slow/failed model
# download or a transient encode() failure (e.g. a momentary OOM,
# a flaky filesystem read of the cached model weights) would hang or
# crash the entire pipeline run with no recovery path. This applies the
# same bounded retry/backoff pattern used for the Groq integration to
# model construction and every embed() call, on both backends.
_EMBED_RETRY_ATTEMPTS = 3
_EMBED_RETRY_WAIT_MIN = 1
_EMBED_RETRY_WAIT_MAX = 10

_embed_retry = retry(
    reraise=True,
    stop=stop_after_attempt(_EMBED_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=1, min=_EMBED_RETRY_WAIT_MIN, max=_EMBED_RETRY_WAIT_MAX),
    # ImportError (package not installed) is never transient -- retrying
    # it just burns the same wait/backoff for a guaranteed-identical
    # failure, so it's excluded here and left to the ImportError ->
    # TF-IDF cascade in get_embedder() below, same as before this fix.
    retry=retry_if_exception_type(Exception) & retry_if_not_exception_type(ImportError),
)

# BGE-family models (BAAI/bge-*) are trained for *asymmetric* retrieval:
# the query side wants an instruction prefix, the document/passage side
# doesn't. Using them symmetrically (no prefix on either side, like a
# plain MiniLM/mpnet model) still works but leaves quality on the table
# -- this is the standard instruction BAAI publishes for their English
# models. Keyed by substring match on the model name so swapping to a
# different BGE variant (large/small) still picks it up automatically,
# and swapping to a non-BGE model (MiniLM, mpnet, ...) is a no-op --
# nothing gets prefixed, same behavior as before.
_QUERY_INSTRUCTIONS = {
    "bge-": "Represent this sentence for searching relevant passages: ",
}


def _query_instruction_for(model_name: str) -> str | None:
    lowered = model_name.lower()
    for key, instruction in _QUERY_INSTRUCTIONS.items():
        if key in lowered:
            return instruction
    return None


class TfidfEmbedder:
    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
        self._fitted = False

    def fit(self, corpus: list[str]) -> TfidfEmbedder:
        if not corpus:
            raise EmbeddingError("cannot fit embedder on an empty corpus")
        self._vectorizer.fit(corpus)
        self._fitted = True
        return self

    @_embed_retry
    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        # is_query is accepted for interface parity with
        # SentenceTransformerEmbedder (candidate_gen.py calls both the
        # same way) but has no effect here -- TF-IDF has no concept of
        # query vs. passage.
        if not self._fitted:
            raise EmbeddingError("call .fit(corpus) once before .embed(texts)")
        # Stay sparse here -- .toarray() on a real catalog is a memory
        # bomb. With a (1,2)-ngram vocabulary of tens of thousands of
        # terms, densifying an (n_docs x vocab) TF-IDF matrix costs
        # n_docs * vocab_size * 8 bytes: a few thousand courses against a
        # few thousand taxonomy nodes routinely needs multiple GB for a
        # single call, and generate_candidates() makes several such calls
        # per run. cosine_similarity (below) accepts sparse input
        # directly, so nothing downstream needs a dense array.
        return self._vectorizer.transform(texts)

    @staticmethod
    def similarity_matrix(a, b) -> np.ndarray:
        # cosine_similarity handles sparse x sparse natively -- no need
        # to densify either side first.
        return cosine_similarity(a, b)


class SentenceTransformerEmbedder:
    """Real semantic embeddings, computed locally -- no API key, no
    network call, no rate limit, no per-request cost. This is now the
    default backend (COURSE_MATCHER_EMBEDDING_BACKEND=sentence_transformer),
    using BAAI/bge-base-en-v1.5 by default.

    This is what actually fixes most coverage gaps that plain TF-IDF
    produces: TF-IDF is pure lexical overlap, so "Android app development
    with Jetpack Compose" scores ~0 against a taxonomy node literally
    named "Kotlin" even though it's exactly the right course -- there's
    no shared token. A semantic embedding places both in the same
    neighborhood because it understands the *relationship*, not just the
    characters.

    BGE-family models want an instruction prefix on the query side only
    (see _QUERY_INSTRUCTIONS above) -- pass is_query=True when embedding
    the "search side" of a comparison (here: taxonomy node text, since
    that's conceptually "what are we looking for a course to satisfy")
    and leave it False for the "content side" (course text). For a
    non-BGE model this is a no-op either way.

    Needs: pip install "course-matcher[embeddings]" (installs
    sentence-transformers). The model itself (~440MB for the default
    bge-base-en-v1.5) downloads once from Hugging Face on first use and
    is cached locally after that -- no ongoing network dependency, no
    per-request cost, no rate limit to pace against.
    """

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise EmbeddingError(
                "sentence-transformers is not installed. `pip install \"course-matcher[embeddings]\"` to use this backend."
            ) from e
        self._model = self._load_model(SentenceTransformer, model_name)
        self._query_instruction = _query_instruction_for(model_name)
        if self._query_instruction:
            log.info(
                "embedder_using_query_instruction",
                extra={"model": model_name, "instruction": self._query_instruction},
            )

    @_embed_retry
    def _load_model(self, model_cls, model_name: str):
        # E-2 fix: a slow/failed model download (or a transient read
        # failure against the local HF cache) used to hang or crash the
        # entire pipeline run with no recovery path -- there was no
        # retry/backoff around model construction at all, unlike Tier-3's
        # LLM calls. Bounded retry with backoff gives a transient network
        # blip or filesystem hiccup a real chance to resolve on its own.
        return model_cls(model_name)

    def fit(self, corpus: list[str]) -> SentenceTransformerEmbedder:
        return self

    @_embed_retry
    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self._query_instruction:
            texts = [self._query_instruction + t for t in texts]
        return self._model.encode(texts, normalize_embeddings=True)

    @staticmethod
    def similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return cosine_similarity(a, b)


def get_embedder(backend: str, sentence_transformer_model: str = "BAAI/bge-base-en-v1.5"):
    if backend == "sentence_transformer":
        try:
            return SentenceTransformerEmbedder(sentence_transformer_model)
        except EmbeddingError as e:
            # Local backend, package not installed -- cascade to TF-IDF
            # rather than crash the whole run.
            log.warning(
                "sentence_transformer_unavailable_falling_back_to_tfidf",
                extra={"hint": str(e)},
            )
            send_alert(
                "embedding_backend_fallback",
                "sentence-transformers unavailable -- silently degraded to TF-IDF for this run",
                severity="warning",
                hint=str(e),
            )
            return TfidfEmbedder()
        except Exception as e:
            # E-2 fix: previously only ImportError triggered the TF-IDF
            # fallback -- a retry-exhausted model-load failure (bad
            # download, corrupted cache, transient filesystem error) had
            # no fallback at all and crashed the whole run. _load_model
            # above already retried this several times with backoff; if
            # it still failed, degrade to TF-IDF (logged, not fatal)
            # rather than losing the entire run to a Tier-2 backend issue.
            log.warning(
                "sentence_transformer_load_failed_falling_back_to_tfidf",
                extra={"hint": str(e)},
                exc_info=True,
            )
            # ARCH-2 fix: an embedding-backend fallback silently degrades
            # recommendation quality for the rest of the run (TF-IDF has
            # no semantic understanding, only lexical overlap) -- this
            # deserves more visibility than a log line alone.
            send_alert(
                "embedding_backend_fallback",
                "sentence-transformer model load failed after retries -- silently degraded to TF-IDF for this run",
                severity="warning",
                hint=str(e),
            )
            return TfidfEmbedder()
    if backend == "tfidf":
        return TfidfEmbedder()
    raise EmbeddingError(f"unknown embedding backend: {backend!r}. Valid options: 'sentence_transformer', 'tfidf'.")
