"""Tests for the relevance floor.

The rule is cosine similarity alone, and the two things it deliberately does
*not* consult each have a reason that lives in another module's docstring.
BM25 magnitude is caller-dependent, because BM25's corpus statistics are
computed over what each caller may see. BM25 *presence* was tried and
measured as worse than useless — stopwords score, so an unrelated question
matches more strongly than a relevant one. These tests pin both down, since
nothing else would notice either being undone.
"""

import pytest

from warrant.authz import Principal
from warrant.documents import Chunk, ChunkState
from warrant.embedding import HashingEmbedder
from warrant.index import InMemoryChunkStore, SearchHit
from warrant.index.ranking import bm25_scores
from warrant.retrieval import RelevanceFloor

FLOOR = RelevanceFloor(min_vector_score=0.5)


def chunk(
    chunk_id: str,
    text: str = "Refunds over 500 need approval.",
    *,
    document_id: str = "doc_a",
    ordinal: int = 0,
    groups: frozenset[str] = frozenset({"*"}),
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_version=1,
        ordinal=ordinal,
        text=text,
        min_clearance=0,
        allowed_groups=groups,
        state=ChunkState.ACTIVE,
    )


def hit(chunk_id: str, *, keyword=None, vector=None) -> SearchHit:
    return SearchHit(
        chunk=chunk(chunk_id), score=0.5, keyword_score=keyword, vector_score=vector
    )


# --- the rule --------------------------------------------------------------


def test_a_weak_vector_match_with_no_term_in_common_is_dropped():
    """The France case: nothing supports this hit but its position in a list
    that had to have a first element."""
    assert not FLOOR.admits(hit("c0", vector=0.1))


def test_a_strong_vector_match_is_kept():
    assert FLOOR.admits(hit("c0", vector=0.9))


def test_the_threshold_is_inclusive():
    """A hit exactly at the floor is admitted. Stated because a floor someone
    calibrated to a measured value should admit the value they measured."""
    assert FLOOR.admits(hit("c0", vector=0.5))


def test_a_keyword_match_does_not_rescue_a_weak_similarity():
    """The rejected alternative, kept as a test so it is not quietly
    reinstated. Stopwords make keyword presence near-universal, so deferring
    to it would admit everything — see ADR 0004."""
    assert not FLOOR.admits(hit("c0", keyword=99.0, vector=-1.0))


def test_a_hit_with_no_vector_score_is_kept():
    """Absence of a measurement is not a measurement of distance. A store
    whose vector leg returns only its own top k says nothing about the rest,
    and reading that silence as "far away" drops hits on no evidence."""
    assert FLOOR.admits(hit("c0", vector=None))


def test_a_hit_with_neither_score_is_kept():
    """Cannot arise from fusion, and still must not be invented as a
    rejection: a floor only ever rejects on a score it was given."""
    assert FLOOR.admits(hit("c0"))


def test_a_keyword_only_hit_survives_any_floor():
    """What saves the identifier case in a store whose vector leg returns
    only its own top k: those hits carry no similarity to be below a floor."""
    assert RelevanceFloor(min_vector_score=1.0).admits(hit("c0", keyword=2.0))


# --- the caller-independence the rule exists to protect --------------------


def test_the_rule_never_reads_keyword_magnitude():
    """The load-bearing property. BM25 magnitude depends on which other
    documents the caller can read, so two callers must not get different
    verdicts for the same chunk and query."""
    quiet = hit("c0", keyword=0.001, vector=0.9)
    loud = hit("c0", keyword=99.0, vector=0.9)
    assert FLOOR.admits(quiet) is FLOOR.admits(loud) is True

    below_quiet = hit("c0", keyword=0.001, vector=0.1)
    below_loud = hit("c0", keyword=99.0, vector=0.1)
    assert FLOOR.admits(below_quiet) is FLOOR.admits(below_loud) is False


def test_the_verdict_depends_only_on_the_hit():
    """No set-relative comparison anywhere: a hit's admissibility cannot
    change because of what it was retrieved alongside."""
    alone = FLOOR.partition([hit("c0", vector=0.1)])
    crowded = FLOOR.partition(
        [hit("c0", vector=0.1), hit("c1", vector=0.99), hit("c2", vector=0.98)]
    )
    assert len(alone.kept) == 0
    assert [h.chunk.chunk_id for h in crowded.kept] == ["c1", "c2"]


# --- partitioning and reporting --------------------------------------------


def test_the_dropped_hits_are_kept_for_reporting():
    """Thin results are the symptom a floor shares with an access bug.
    Telling them apart later is impossible if the drops were never recorded."""
    report = FLOOR.partition([hit("c0", vector=0.9), hit("c1", vector=0.1)])
    assert [h.chunk.chunk_id for h in report.kept] == ["c0"]
    assert [h.chunk.chunk_id for h in report.dropped] == ["c1"]


def test_everything_dropped_is_distinguishable_from_nothing_found():
    assert FLOOR.partition([hit("c0", vector=0.1)]).is_empty
    assert not FLOOR.partition([]).is_empty


def test_order_is_preserved_rather_than_rescored():
    """A floor decides what is admissible, not what is best. Doing both would
    make two independent decisions hard to tell apart when results look odd."""
    hits = [hit("c2", vector=0.6), hit("c0", vector=0.1), hit("c1", vector=0.9)]
    assert [h.chunk.chunk_id for h in FLOOR.apply(hits)] == ["c2", "c1"]


def test_an_empty_result_set_stays_empty():
    assert FLOOR.apply([]) == []


# --- configuration errors ---------------------------------------------------


@pytest.mark.parametrize("value", [70.0, -2.0, 1.5])
def test_a_threshold_outside_cosine_range_is_refused(value):
    """70 rather than 0.7 would silently drop every result, and present as a
    corpus that has gone missing."""
    with pytest.raises(ValueError, match="cosine"):
        RelevanceFloor(min_vector_score=value)


@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0])
def test_the_bounds_themselves_are_allowed(value):
    assert RelevanceFloor(min_vector_score=value).min_vector_score == value


# --- the floor against a real search ---------------------------------------


READER = Principal.build("r@example.test", groups=["finance"], clearance=5)


@pytest.fixture
def store():
    store = InMemoryChunkStore()
    embedder = HashingEmbedder(dimensions=512)
    chunks = [
        chunk("c0", "Refunds over 500 require manager approval.", ordinal=0),
        chunk("c1", "Expense reports are filed monthly.", ordinal=1),
    ]
    store.upsert(chunks, embedder.embed_documents([c.searchable_text for c in chunks]))
    store.activate("doc_a", 1)
    return store, embedder


def search(store, embedder, query):
    return store.search(
        principal=READER, query=query, query_vector=embedder.embed_query(query)
    )


def test_an_unrelated_question_still_returns_everything_without_a_floor(store):
    """The gap, demonstrated rather than described. Something always ranks
    first, so an unrelated question is answered from the corpus anyway."""
    hits = search(*store, "what is the capital of France")
    assert hits  # nothing in the system registers a problem


def test_a_calibrated_floor_separates_the_unrelated_from_the_relevant(store):
    """0.1 is measured against this fixture, not a recommendation: with
    HashingEmbedder these cosines come from shared tokens, not meaning. The
    point is that *some* threshold separates them, which is what makes the
    mechanism worth having once a real model supplies real similarities."""
    floor = RelevanceFloor(min_vector_score=0.1)

    assert floor.partition(search(*store, "refund approval")).kept
    assert floor.partition(search(*store, "what is the capital of France")).is_empty


def test_keyword_presence_is_the_inverted_signal_the_floor_refuses_to_use():
    """The measurement that removed the keyword escape hatch, pinned where the
    claim actually lives. An unrelated question outscores a relevant one on
    stopwords alone, so "BM25 matched it" cannot mean "this is evidence"."""
    corpus = {
        "oncall": "A weekend page counts as an out-of-hours callout.",
        "expenses": "An out-of-hours callout is reimbursed at the flat rate.",
    }
    unrelated = bm25_scores("what is the capital of France", corpus)
    relevant = bm25_scores("weekend page", corpus)

    assert set(unrelated) == {"oncall", "expenses"}  # everything "matched"
    assert unrelated["expenses"] > relevant["oncall"]


def test_flooring_cannot_introduce_a_hit(store):
    """It only ever removes. Worth pinning: a filter that can add a result
    could add one the caller may not see, and the ACL check happened upstream
    of here."""
    hits = search(*store, "refund approval")
    kept = RelevanceFloor(min_vector_score=0.2).apply(hits)
    assert set(h.chunk.chunk_id for h in kept) <= set(h.chunk.chunk_id for h in hits)


def test_the_most_permissive_floor_cannot_readmit_a_forbidden_chunk(store):
    """A floor of -1.0 drops nothing, which is the strongest version of this
    claim: even admitting everything it was given, it was never given the
    chunk the caller may not read."""
    indexed, embedder = store
    text = "Board compensation review."
    restricted = chunk("c9", text, document_id="doc_b", groups=frozenset({"legal"}))
    indexed.upsert([restricted], embedder.embed_documents([restricted.searchable_text]))
    indexed.activate("doc_b", 1)

    hits = search(indexed, embedder, "board compensation review")
    kept = RelevanceFloor(min_vector_score=-1.0).apply(hits)

    assert len(kept) == len(hits)
    assert "c9" not in {h.chunk.chunk_id for h in kept}
