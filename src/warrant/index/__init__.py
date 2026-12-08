"""The chunk store: where chunks live and searches are answered.

See ``base.py`` for the interface and why ``search`` takes a Principal rather
than a filter. ``InMemoryChunkStore`` is the reference implementation every
other adapter must match.
"""

from .base import ChunkStore, SearchHit
from .memory import InMemoryChunkStore

__all__ = ["ChunkStore", "InMemoryChunkStore", "SearchHit"]
