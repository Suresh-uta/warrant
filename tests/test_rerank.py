"""Tests for version de-duplication, and that it cannot be skipped.

ADR 0003 trades a brief duplicate-version window for a write path with no
leak and no outage, and the trade is only sound if something removes the
duplicate. Until this module existed, nothing did.
"""

import pytest

from warrant.documents import Chunk
from warrant.index import SearchHit
from warrant.retrieval import Reranker, dedupe_versions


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
