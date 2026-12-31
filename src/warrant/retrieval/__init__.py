"""Retrieval strategies above a single search.

``IterativeRetriever`` handles questions whose answer spans two documents.
See ``iterative.py`` for what the loop can change (what is searched for) and
what it cannot (who is asking).

``rerank`` reorders candidates once they are found, and carries out the
version de-duplication ADR 0003 depends on.

``floor`` decides which candidates are admissible at all — the difference
between "nothing matched" and "here is the least bad thing I have". Off unless
configured, and see that module on why no default threshold is supplied.
"""

from .floor import COSINE_RANGE, FloorReport, RelevanceFloor
from .iterative import IterativeRetriever, RetrievalResult
from .rerank import Reranker, ScoreBlendReranker, dedupe_versions, normalize

__all__ = [
    "COSINE_RANGE",
    "FloorReport",
    "IterativeRetriever",
    "RelevanceFloor",
    "Reranker",
    "RetrievalResult",
    "ScoreBlendReranker",
    "dedupe_versions",
    "normalize",
]
