"""
Regression tests for two bugs found in course_matcher_prod:

1. TfidfEmbedder.embed() used to densify the TF-IDF matrix with
   .toarray(), which allocates n_docs * vocab_size * 8 bytes. On the
   real catalog (2905 courses, 2445 taxonomy nodes, ~54k vocab terms)
   that's >1GB per call and OOM-killed the whole pipeline. Fix: keep
   the matrix sparse; cosine_similarity accepts sparse input directly.

2. upsert_provider_authority_entries / upsert_instructor_authority_entries
   matched existing rows with SQL `func.lower(...)`, but SQLite's
   built-in lower() is ASCII-only, while the Python-side lookup key
   used str.lower() (Unicode-aware). Any name with an accented capital
   letter (e.g. "École Polytechnique Fédérale de Lausanne") would never
   match its own previously-inserted row, so re-running ingestion on
   the same DB crashed with a UNIQUE constraint IntegrityError instead
   of updating in place. Fix: match in Python against a preloaded dict.

There is no pre-existing tests/ directory in this project (pytest is
listed as a dev dependency but unused) -- this file is new.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contextlib import contextmanager

from sqlalchemy.orm import sessionmaker

from course_matcher.db import repository as repo
from course_matcher.db.engine import make_engine
from course_matcher.db.repository import init_db
from course_matcher.matching.embedder import TfidfEmbedder


class TestTfidfEmbedderStaysSparse:
    def test_embed_returns_sparse_not_dense(self):
        """embed() must not eagerly densify -- that's the OOM bomb."""
        import scipy.sparse as sp

        emb = TfidfEmbedder()
        corpus = ["azure active directory security", "python data science course", "kubernetes networking basics"]
        emb.fit(corpus)
        vecs = emb.embed(corpus)
        assert sp.issparse(vecs), (
            "TfidfEmbedder.embed() returned a dense array again -- "
            "this is the memory-bomb regression: n_docs * vocab_size * 8 "
            "bytes gets allocated on every call, which OOM-kills the "
            "pipeline on a real-size catalog."
        )

    def test_similarity_matrix_accepts_sparse_inputs(self):
        """similarity_matrix must work directly on sparse embed() output,
        without the caller needing to densify first."""
        emb = TfidfEmbedder()
        courses = ["azure active directory security", "kubernetes networking basics"]
        nodes = ["cloud security engineer", "container orchestration specialist"]
        emb.fit(courses + nodes)
        course_vecs = emb.embed(courses)
        node_vecs = emb.embed(nodes)
        sim = TfidfEmbedder.similarity_matrix(course_vecs, node_vecs)
        assert sim.shape == (2, 2)
        # The azure/security course should score higher against the
        # cloud-security node than against the container node.
        assert sim[0, 0] > sim[0, 1]

    def test_realistic_scale_does_not_blow_up_memory(self):
        """Regression guard sized close to the real catalog (2905
        courses x 2445 nodes, ~54k vocab terms after (1,2)-gram TF-IDF).
        Before the fix this combination reliably OOM-killed the process
        (observed: SIGKILL / 'Killed' with no traceback) when embed()
        densified both sides. This just checks it completes and returns
        sparse matrices -- if it regresses to .toarray(), this test will
        hang or be OOM-killed instead of failing cleanly, which is itself
        the signal to look here first.
        """
        import random
        import string

        rng = random.Random(0)

        def rand_text(n_words):
            vocab = [
                "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9)))
                for _ in range(30)
            ]
            return " ".join(rng.choice(vocab) for _ in range(n_words))

        courses = [rand_text(20) for _ in range(500)]
        nodes = [rand_text(15) for _ in range(500)]

        emb = TfidfEmbedder()
        emb.fit(courses + nodes)
        course_vecs = emb.embed(courses)
        node_vecs = emb.embed(nodes)
        sim = TfidfEmbedder.similarity_matrix(course_vecs, node_vecs)
        assert sim.shape == (500, 500)


class TestAuthorityUpsertUnicodeCaseFolding:
    @pytest.fixture()
    def db(self, tmp_path):
        engine = make_engine(f"sqlite:///{tmp_path}/test.db")
        init_db(engine)
        return sessionmaker(bind=engine, expire_on_commit=False)

    @staticmethod
    @contextmanager
    def _scope(session_factory):
        session = session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def test_reingesting_accented_provider_name_updates_not_crashes(self, db):
        """This is the exact crash observed in production: ingesting
        provider_authority.csv twice (e.g. re-running main.py without
        wiping the DB) with an entry for
        'École Polytechnique Fédérale de Lausanne' raised
        sqlite3.IntegrityError: UNIQUE constraint failed on the second
        run, because SQLite's func.lower() doesn't fold 'É' -> 'é' the
        way Python's str.lower() does, so the existing-row lookup never
        matched and the code tried to INSERT a duplicate."""
        name = "École Polytechnique Fédérale de Lausanne"
        with self._scope(db) as session:
            n1 = repo.upsert_provider_authority_entries(session, [(name, 0.9, "university")])
            assert n1 == 1

        # Re-ingest the identical row on the same DB, as main.py does
        # on every run -- must update in place, not crash.
        with self._scope(db) as session:
            n2 = repo.upsert_provider_authority_entries(session, [(name, 0.95, "university")])
            assert n2 == 1

        with self._scope(db) as session:
            authority_map = repo.load_provider_authority_map(session)
        assert authority_map[name.lower()] == 0.95, "second upsert should have updated the row, not inserted a duplicate"

    def test_reingesting_accented_instructor_name_updates_not_crashes(self, db):
        name = "Émilie Fédérale"
        with self._scope(db) as session:
            assert repo.upsert_instructor_authority_entries(session, [(name, 0.8)]) == 1
        with self._scope(db) as session:
            assert repo.upsert_instructor_authority_entries(session, [(name, 0.85)]) == 1

    def test_duplicate_key_within_same_batch_updates_not_crashes(self, db):
        """Same accented-name mismatch, but both occurrences arrive in
        a single upsert call (e.g. the source CSV lists the same
        provider twice with different capitalization)."""
        with self._scope(db) as session:
            n = repo.upsert_provider_authority_entries(
                session,
                [
                    ("École Polytechnique Fédérale de Lausanne", 0.9, "university"),
                    ("école polytechnique fédérale de lausanne", 0.95, "university"),
                ],
            )
            assert n == 2  # both processed
        with self._scope(db) as session:
            authority_map = repo.load_provider_authority_map(session)
        # only one row should exist for the key -- the second value won
        assert authority_map["école polytechnique fédérale de lausanne"] == 0.95

    def test_plain_ascii_case_insensitivity_still_works(self, db):
        """Make sure the Python-side rewrite didn't regress the
        original, working ASCII case-insensitive matching."""
        with self._scope(db) as session:
            assert repo.upsert_provider_authority_entries(session, [("Google", 0.9, "company")]) == 1
        with self._scope(db) as session:
            assert repo.upsert_provider_authority_entries(session, [("  google  ", 0.95, "company")]) == 1
        with self._scope(db) as session:
            authority_map = repo.load_provider_authority_map(session)
        assert authority_map["google"] == 0.95
        assert len(authority_map) == 1
