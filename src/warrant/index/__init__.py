"""The chunk store: where chunks live and searches are answered.

See ``base.py`` for the interface and why ``search`` takes a Principal rather
than a filter. ``InMemoryChunkStore`` is the reference implementation every
other adapter must match.
"""

from .base import ChunkStore, SearchHit
from .memory import InMemoryChunkStore
from .opensearch import OpenSearchChunkStore
from .ranking import bm25_scores, fuse, rank, tokenize

__all__ = [
    "ChunkStore",
    "InMemoryChunkStore",
    "OpenSearchChunkStore",
    "SearchHit",
    "bm25_scores",
    "fuse",
    "rank",
    "tokenize",
]
