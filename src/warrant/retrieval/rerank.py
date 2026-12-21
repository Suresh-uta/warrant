"""Reranking, and the de-duplication ADR 0003 assumed would be here.

Retrieval returns candidates ordered by rank fusion. Fusion is good at
*finding* things and poor at *ordering* them, because reciprocal rank fusion
throws away score magnitude: a chunk ranked first by both legs scores
identically whether it was a perfect match or the least bad of three bad
options. Reranking is where the magnitude comes back.

The de-duplication is not optional
----------------------------------
ADR 0003 accepts a window in which two versions of a document are briefly
both active, on the explicit promise that the duplicate is removed at rerank
time. That promise was never kept — this module keeps it, and keeps it where
an adapter cannot forget to.

``Reranker.apply`` is concrete and does the de-duplication itself before
handing anything to the subclass. A reranker implementation cannot skip it,
for the same reason ``ChunkStore.search`` takes a ``Principal`` instead of a
filter: the safe thing should not be something each implementer has to
remember.

What "deduplicate by document_id" does not mean
-----------------------------------------------
ADR 0003 says duplicates are "deduplicated by ``document_id``, keeping the
higher version". Read carelessly that means *one hit per document*, which
would be a severe recall bug — a document answers a question with several of
its chunks, and keeping one would discard most of the evidence for every
multi-part answer.

What it means is one *version* per document: for each document, keep the hits
belonging to the newest version present, and drop hits belonging to a version
that has been superseded. A document can still contribute as many chunks as
it has.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..index import SearchHit


def dedupe_versions(hits: Sequence[SearchHit]) -> list[SearchHit]:
    """Drop hits belonging to a superseded version of their document.

    Order is preserved. One version per document, not one hit — see the
    module docstring on why that distinction matters.

    Note this works from the hits in hand, so "newest" means the newest
    version *in this result set*. That is the right scope: the problem being
    solved is one result set showing the same content twice, and consulting
    the index for the true newest version would add a lookup per document to
    fix something the candidates already describe.
    """
    newest: dict[str, int] = {}
    for hit in hits:
        document_id = hit.chunk.document_id
        if hit.chunk.document_version > newest.get(document_id, -1):
            newest[document_id] = hit.chunk.document_version
    return [
        hit
        for hit in hits
        if hit.chunk.document_version == newest[hit.chunk.document_id]
    ]


class Reranker(ABC):
    """Reorders retrieved candidates, after a fixed de-duplication step.

    Subclasses implement ``rerank``. Callers use ``apply``, which runs the
    de-duplication first and truncates afterwards, so neither can be lost by
    an implementation that only meant to change the ordering.
    """

    def apply(
        self, query: str, hits: Sequence[SearchHit], *, limit: int = 10
    ) -> list[SearchHit]:
        """De-duplicate, rerank, truncate. The entry point callers use."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        return self.rerank(query, dedupe_versions(hits))[:limit]

    @abstractmethod
    def rerank(self, query: str, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Return the hits in a better order. Must not add or drop any.

        Dropping belongs to ``apply``'s truncation and to a relevance floor,
        neither of which is a reranker's business: a reranker that silently
        withholds a candidate makes recall unmeasurable, because the harness
        cannot tell a passage that ranked badly from one that was never
        offered.
        """
