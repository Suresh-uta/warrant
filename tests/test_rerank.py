"""Tests for reranking and version de-duplication.

The de-duplication tests matter more than the ordering ones. ADR 0003 trades
a brief duplicate-version window for a write path with no leak and no outage,
and the trade is only sound if something removes the duplicate. Until this
module existed, nothing did.
"""

import pytest

from warrant.documents import Chunk
from warrant.index import SearchHit
from warrant.retrieval import (
    Reranker,
    ScoreBlendReranker,
    dedupe_versions,
    normalize,
)


def hit(
    chunk_id: str,
    *,
    document_id: str = "doc_a",
    version: int = 1,
    score: float = 0.5,
    keyword: float | None = None,
    vector: float | None = None,
) -> SearchHit:
    return SearchHit(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            document_version=version,
            ordinal=0,
            text="text",
            min_clearance=None,
            allowed_groups=frozenset({"finance"}),
        ),
        score=score,
        keyword_score=keyword,
        vector_score=vector,
    )


def ids(hits) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


# --- version de-duplication ------------------------------------------------


def test_a_superseded_version_is_dropped():
    """The duplicate ADR 0003 promised would be removed here."""
    hits = [hit("v1", version=1), hit("v2", version=2)]
    assert ids(dedupe_versions(hits)) == ["v2"]


def test_a_document_keeps_all_of_its_chunks():
    """Deduplicating by document_id does NOT mean one hit per document.

    A document answers a question with several of its chunks. Keeping one
    would discard most of the evidence behind every multi-part answer — the
    misreading this would be the worst possible outcome of.
    """
    hits = [hit("a0"), hit("a1"), hit("a2")]
    assert ids(dedupe_versions(hits)) == ["a0", "a1", "a2"]


def test_each_document_is_judged_on_its_own_versions():
    hits = [
        hit("a-old", document_id="doc_a", version=1),
        hit("a-new", document_id="doc_a", version=2),
        hit("b-only", document_id="doc_b", version=1),
    ]
    assert ids(dedupe_versions(hits)) == ["a-new", "b-only"]


def test_several_chunks_of_the_newest_version_all_survive():
    hits = [
        hit("old-0", version=1),
        hit("new-0", version=2),
        hit("old-1", version=1),
        hit("new-1", version=2),
    ]
    assert ids(dedupe_versions(hits)) == ["new-0", "new-1"]


def test_order_is_preserved():
    hits = [hit("c"), hit("a"), hit("b")]
    assert ids(dedupe_versions(hits)) == ["c", "a", "b"]


def test_nothing_in_nothing_out():
    assert dedupe_versions([]) == []


# --- the de-duplication cannot be skipped ----------------------------------


class Reversing(Reranker):
    """A reranker that only reorders, and never thinks about versions."""

    def rerank(self, query, hits):
        return list(reversed(hits))


def test_apply_dedupes_even_when_the_subclass_never_does():
    """The reason apply is concrete. An implementer cannot forget this."""
    hits = [hit("v1", version=1), hit("v2", version=2)]
    assert ids(Reversing().apply("q", hits)) == ["v2"]


def test_apply_truncates_to_the_limit():
    hits = [hit(f"c{i}") for i in range(5)]
    assert len(Reversing().apply("q", hits, limit=2)) == 2


def test_apply_rejects_a_limit_below_one():
    with pytest.raises(ValueError, match="at least 1"):
        Reversing().apply("q", [hit("a")], limit=0)


def test_apply_passes_the_survivors_to_the_subclass():
    hits = [hit("v1", version=1), hit("v2", version=2), hit("b", document_id="doc_b")]
    assert ids(Reversing().apply("q", hits)) == ["b", "v2"]


# --- normalization ---------------------------------------------------------


def test_normalize_maps_onto_zero_to_one():
    assert normalize({"a": 2.0, "b": 4.0, "c": 6.0}) == {"a": 0.0, "b": 0.5, "c": 1.0}


def test_identical_scores_separate_nothing():
    """All 1.0, so the ordering is left to the other leg and to fusion."""
    assert normalize({"a": 3.0, "b": 3.0}) == {"a": 1.0, "b": 1.0}


def test_normalizing_nothing_is_empty():
    assert normalize({}) == {}


def test_a_single_score_normalizes_to_one():
    assert normalize({"a": 7.0}) == {"a": 1.0}


# --- blending the leg scores -----------------------------------------------


def test_the_stronger_candidate_on_both_legs_wins():
    hits = [
        hit("weak", keyword=1.0, vector=0.1),
        hit("strong", keyword=9.0, vector=0.9),
    ]
    assert ids(ScoreBlendReranker().apply("q", hits))[0] == "strong"


def test_a_reranked_hit_carries_the_blended_score():
    hits = [hit("a", keyword=0.0, vector=0.0), hit("b", keyword=1.0, vector=1.0)]
    reranked = ScoreBlendReranker().apply("q", hits)
    assert reranked[0].score == 1.0
    assert reranked[1].score == 0.0


def test_the_leg_scores_survive_reranking():
    """Rewriting score must not destroy what produced it."""
    hits = [hit("a", keyword=2.0, vector=0.2), hit("b", keyword=8.0, vector=0.8)]
    reranked = ScoreBlendReranker().apply("q", hits)
    assert (reranked[0].keyword_score, reranked[0].vector_score) == (8.0, 0.8)


def test_a_missing_keyword_score_counts_as_zero_for_that_leg():
    """A chunk found only semantically shares no query term. Treating the
    absence as "no opinion" would promote every chunk the keyword leg never
    saw."""
    hits = [
        hit("semantic-only", keyword=None, vector=1.0),
        hit("both", keyword=5.0, vector=1.0),
    ]
    assert ids(ScoreBlendReranker().apply("q", hits)) == ["both", "semantic-only"]


def test_the_weight_decides_which_leg_rules():
    hits = [
        hit("keyword-strong", keyword=9.0, vector=0.1),
        hit("vector-strong", keyword=1.0, vector=0.9),
    ]
    by_keyword = ScoreBlendReranker(keyword_weight=1.0).apply("q", hits)
    by_vector = ScoreBlendReranker(keyword_weight=0.0).apply("q", hits)
    assert ids(by_keyword)[0] == "keyword-strong"
    assert ids(by_vector)[0] == "vector-strong"


def test_an_out_of_range_weight_is_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        ScoreBlendReranker(keyword_weight=1.5)


def test_a_tie_keeps_the_order_fusion_gave_it():
    """Fusion broke that tie on two legs agreeing, which is better evidence
    than anything left at this stage."""
    hits = [
        hit("first", keyword=1.0, vector=1.0),
        hit("second", keyword=1.0, vector=1.0),
    ]
    assert ids(ScoreBlendReranker().apply("q", hits)) == ["first", "second"]


def test_a_single_candidate_is_returned_unchanged():
    hits = [hit("only", keyword=3.0, vector=0.3)]
    assert ScoreBlendReranker().apply("q", hits) == hits


def test_reranking_adds_and_drops_nothing():
    """Withholding a candidate would make recall unmeasurable: the harness
    could not tell a bad rank from an absent passage."""
    hits = [hit(f"c{i}", keyword=float(i), vector=i / 10) for i in range(6)]
    reranked = ScoreBlendReranker().apply("q", hits, limit=99)
    assert sorted(ids(reranked)) == sorted(ids(hits))


def test_blending_still_dedupes():
    hits = [
        hit("old", version=1, keyword=9.0, vector=0.9),
        hit("new", version=2, keyword=1.0, vector=0.1),
    ]
    # The stale chunk scores better and is still removed: de-duplication is
    # not a tie-break, it runs before any scoring.
    assert ids(ScoreBlendReranker().apply("q", hits)) == ["new"]
