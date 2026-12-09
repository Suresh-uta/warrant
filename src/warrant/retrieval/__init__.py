"""Retrieval strategies above a single search.

``IterativeRetriever`` handles questions whose answer spans two documents.
See ``iterative.py`` for what the loop can change (what is searched for) and
what it cannot (who is asking).
"""

from .iterative import IterativeRetriever, RetrievalResult

__all__ = ["IterativeRetriever", "RetrievalResult"]
