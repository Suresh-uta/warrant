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
from collections.abc import Mapping, Sequence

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


def normalize(values: Mapping[str, float]) -> dict[str, float]:
    """Min-max each score into 0..1 across the candidate set.

    Needed because the two legs are not on one scale: BM25 is unbounded and
    corpus-dependent, cosine similarity sits in a fixed range. Adding them
    raw would let the keyword leg's units decide the weighting.

    What this does **not** give you is a relevance floor. Normalising within
    the candidate set forces the best candidate to 1.0 however bad it is, so
    a threshold on these numbers would mean something different for every
    query. An absolute floor needs calibration against a real corpus, which
    is still the eval harness's job.
    """
    if not values:
        return {}
    low, high = min(values.values()), max(values.values())
    span = high - low
    if span == 0:
        # Every candidate scored alike on this leg, so the leg separates
        # nothing. Giving them all 1.0 leaves the ordering to the other leg
        # and to the incoming fused order, rather than inventing a split.
        return {key: 1.0 for key in values}
    return {key: (value - low) / span for key, value in values.items()}


class ScoreBlendReranker(Reranker):
    """Reorders by the per-leg scores that rank fusion discarded.

    Not a cross-encoder — it adds no model and no network, and it is the
    local default for the same reason every other adapter has a deterministic
    stand-in: tests must never need credentials. What it recovers is real
    information that fusion drops, which is why ``SearchHit`` carries the leg
    scores at all.

    Args:
        keyword_weight: How much of the blend comes from the keyword leg,
            0 to 1. The default splits it evenly. See below for why it is
            still 0.5 despite a probe that favours something higher.

    On not tuning the weight yet
    ----------------------------
    A four-question probe over a synthetic corpus put the right passage
    first at a weight of 0.75 and 1.0, and reproduced fusion's order — wrong
    top hit included — at 0.5 and below. That looks like an argument for
    weighting the keyword leg more heavily. It is not one, for a reason that
    applies to every eval run with the local defaults:

    ``HashingEmbedder`` has no semantics. Its similarity is hash-collision
    noise, so the vector leg contributes nothing but a deterministic
    shuffle, and *any* shift of weight onto the keyword leg will appear to
    help. The result measures the stand-in, not the ranking strategy. With a
    real embedding model the balance could invert.

    So the weight stays at the uninformative midpoint until the harness has
    been run against real embeddings on a real corpus, which is one of the
    two open questions the README names.
    """

    def __init__(self, *, keyword_weight: float = 0.5) -> None:
        if not 0.0 <= keyword_weight <= 1.0:
            raise ValueError("keyword_weight must be between 0 and 1")
        self.keyword_weight = keyword_weight

    def rerank(self, query: str, hits: Sequence[SearchHit]) -> list[SearchHit]:
        if len(hits) < 2:
            return list(hits)

        keyword = normalize(
            {
                hit.chunk.chunk_id: hit.keyword_score
                for hit in hits
                if hit.keyword_score is not None
            }
        )
        vector = normalize(
            {
                hit.chunk.chunk_id: hit.vector_score
                for hit in hits
                if hit.vector_score is not None
            }
        )

        def blended(hit: SearchHit) -> float:
            # A missing leg score is a genuine zero for that leg: the chunk
            # was not a result of it. For the keyword leg that is the common
            # case — a chunk found only semantically shares no query term —
            # and treating it as absent instead would quietly promote every
            # chunk the keyword leg never saw.
            chunk_id = hit.chunk.chunk_id
            return self.keyword_weight * keyword.get(chunk_id, 0.0) + (
                1.0 - self.keyword_weight
            ) * vector.get(chunk_id, 0.0)

        scored = [
            SearchHit(
                chunk=hit.chunk,
                score=blended(hit),
                keyword_score=hit.keyword_score,
                vector_score=hit.vector_score,
            )
            for hit in hits
        ]
        # A stable sort, so candidates the blend cannot separate keep the
        # order fusion gave them. Fusion already broke those ties on two
        # legs' agreement, which is better evidence than anything left here.
        return sorted(scored, key=lambda hit: -hit.score)
