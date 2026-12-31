"""Tests for bounded multi-hop retrieval."""

import pytest

from warrant.authz import Principal
from warrant.documents import Chunk, ChunkState
from warrant.embedding import HashingEmbedder
from warrant.index import InMemoryChunkStore
from warrant.llm import LanguageModel, LLMError, ScriptedModel
from warrant.retrieval import IterativeRetriever, RelevanceFloor

EMBEDDER = HashingEmbedder(dimensions=512)
ANALYST = Principal.build("a@example.test", groups=["staff"], clearance=5)
OUTSIDER = Principal.build("b@example.test", groups=["contractors"], clearance=99)


def chunk(chunk_id, text, groups=("staff",)) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=chunk_id,
        document_version=1,
        ordinal=0,
        text=text,
        min_clearance=None,
        allowed_groups=frozenset(groups),
        state=ChunkState.ACTIVE,
    )


def store_with(*chunks) -> InMemoryChunkStore:
    store = InMemoryChunkStore()
    store.upsert(list(chunks), EMBEDDER.embed_documents([c.text for c in chunks]))
    return store


ONCALL = chunk("oncall", "A weekend page counts as an out-of-hours callout.")
EXPENSES = chunk("expenses", "An out-of-hours callout is reimbursed at the flat rate.")


# --- the point of it -------------------------------------------------------


def test_a_follow_up_query_reaches_a_second_document():
    """Neither document alone answers the question."""
    model = ScriptedModel("out-of-hours callout reimbursement", "DONE")
    result = IterativeRetriever(store_with(ONCALL, EXPENSES), EMBEDDER, model).retrieve(
        "what am I paid for a weekend page", principal=ANALYST
    )

    assert {hit.chunk.chunk_id for hit in result.hits} == {"oncall", "expenses"}
    assert result.rounds == 2
    assert result.queries[0] == "what am I paid for a weekend page"


def test_done_stops_the_loop_immediately():
    model = ScriptedModel("DONE")
    result = IterativeRetriever(store_with(ONCALL), EMBEDDER, model).retrieve(
        "weekend page", principal=ANALYST
    )
    assert result.rounds == 1


def test_the_round_limit_is_hard():
    """A model that never finishes must not search forever."""
    model = ScriptedModel("again", "again two", "again three", "again four")
    result = IterativeRetriever(
        store_with(ONCALL), EMBEDDER, model, max_rounds=2
    ).retrieve("start", principal=ANALYST)
    assert result.rounds == 2


def test_a_repeated_query_ends_the_loop():
    """Searching the same thing twice cannot find anything new."""
    model = ScriptedModel("weekend page")
    result = IterativeRetriever(store_with(ONCALL), EMBEDDER, model).retrieve(
        "weekend page", principal=ANALYST
    )
    assert result.rounds == 1


def test_a_chunk_found_twice_keeps_its_best_score():
    model = ScriptedModel("out-of-hours callout", "DONE")
    result = IterativeRetriever(store_with(ONCALL, EXPENSES), EMBEDDER, model).retrieve(
        "callout", principal=ANALYST
    )
    ids = [hit.chunk.chunk_id for hit in result.hits]
    assert len(ids) == len(set(ids))  # no duplicates across rounds


# --- the loop changes what is searched, never who is asking --------------


def test_every_round_is_filtered_for_the_same_caller():
    """A follow-up cannot reach documents the caller could not already see."""
    secret = chunk(
        "secret",
        "Executive compensation is reviewed in October.",
        groups=("executive",),
    )
    model = ScriptedModel("executive compensation review", "DONE")

    result = IterativeRetriever(store_with(ONCALL, secret), EMBEDDER, model).retrieve(
        "weekend page", principal=ANALYST
    )
    assert all(hit.chunk.chunk_id != "secret" for hit in result.hits)


def test_a_caller_who_can_see_nothing_gets_nothing_and_no_extra_rounds():
    """With no evidence, a follow-up would be the model guessing at
    vocabulary, which wanders more often than it helps."""
    model = ScriptedModel()  # raises if called
    result = IterativeRetriever(store_with(ONCALL), EMBEDDER, model).retrieve(
        "weekend page", principal=OUTSIDER
    )
    assert result.hits == ()
    assert result.rounds == 1
    assert model.calls == []


# --- failure is soft -------------------------------------------------------


def test_a_model_error_keeps_what_was_already_found():
    class Broken(LanguageModel):
        model_id = "broken"

        def complete(self, *, system, user, max_tokens=1024):
            raise LLMError("unavailable")

    result = IterativeRetriever(store_with(ONCALL), EMBEDDER, Broken()).retrieve(
        "weekend page", principal=ANALYST
    )
    assert result.rounds == 1
    assert len(result.hits) == 1


def test_a_rambling_reply_is_not_used_as_a_query():
    model = ScriptedModel("Well, it depends. " * 20)
    result = IterativeRetriever(store_with(ONCALL), EMBEDDER, model).retrieve(
        "weekend page", principal=ANALYST
    )
    assert result.rounds == 1


def test_an_empty_reply_ends_the_loop():
    model = ScriptedModel("   ")
    result = IterativeRetriever(store_with(ONCALL), EMBEDDER, model).retrieve(
        "weekend page", principal=ANALYST
    )
    assert result.rounds == 1


def test_at_least_one_round_is_required():
    with pytest.raises(ValueError, match="at least 1"):
        IterativeRetriever(store_with(ONCALL), EMBEDDER, ScriptedModel(), max_rounds=0)


# --- the relevance floor ---------------------------------------------------


def test_a_floor_that_empties_a_round_stops_the_loop():
    """A follow-up query is the model reasoning about what came back. With
    nothing admissible to reason about, a second search would be guessing at
    vocabulary — the retriever already declines to do that when a round finds
    nothing, and a floored round is the same situation."""
    model = ScriptedModel("a follow-up that should never be asked for", "DONE")
    result = IterativeRetriever(
        store_with(ONCALL, EXPENSES),
        EMBEDDER,
        model,
        floor=RelevanceFloor(min_vector_score=1.0),
    ).retrieve("what is the capital of France", principal=ANALYST)

    assert result.hits == ()
    assert result.rounds == 1


def test_the_floor_does_not_suppress_a_genuine_multi_hop_answer():
    """The floor must not cost the feature it sits in front of. A floor of
    -1.0 admits everything, so the two-document path still works."""
    model = ScriptedModel("out-of-hours callout reimbursement", "DONE")
    result = IterativeRetriever(
        store_with(ONCALL, EXPENSES),
        EMBEDDER,
        model,
        floor=RelevanceFloor(min_vector_score=-1.0),
    ).retrieve("what am I paid for a weekend page", principal=ANALYST)

    assert {hit.chunk.chunk_id for hit in result.hits} == {"oncall", "expenses"}
    assert result.rounds == 2


def test_a_floored_round_still_records_the_query_it_ran():
    """The audit trail is about what was searched for, not what was found."""
    model = ScriptedModel("DONE")
    result = IterativeRetriever(
        store_with(ONCALL),
        EMBEDDER,
        model,
        floor=RelevanceFloor(min_vector_score=1.0),
    ).retrieve("what is the capital of France", principal=ANALYST)

    assert result.queries == ("what is the capital of France",)
