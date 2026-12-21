"""Retrieval strategies above a single search.

``IterativeRetriever`` handles questions whose answer spans two documents.
See ``iterative.py`` for what the loop can change (what is searched for) and
what it cannot (who is asking).

``rerank`` carries out the version de-duplication ADR 0003 depends on, and
defines the interface a reranker implements.
"""

from .iterative import IterativeRetriever, RetrievalResult
from .rerank import Reranker, dedupe_versions

__all__ = [
    "IterativeRetriever",
    "Reranker",
    "RetrievalResult",
    "dedupe_versions",
]
