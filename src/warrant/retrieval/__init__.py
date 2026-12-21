"""Retrieval strategies above a single search.

``IterativeRetriever`` handles questions whose answer spans two documents.
See ``iterative.py`` for what the loop can change (what is searched for) and
what it cannot (who is asking).

``rerank`` reorders candidates once they are found, and carries out the
version de-duplication ADR 0003 depends on.
"""

from .iterative import IterativeRetriever, RetrievalResult
from .rerank import Reranker, ScoreBlendReranker, dedupe_versions, normalize

__all__ = [
    "IterativeRetriever",
    "Reranker",
    "RetrievalResult",
    "ScoreBlendReranker",
    "dedupe_versions",
    "normalize",
]
