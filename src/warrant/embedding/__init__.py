"""Embedding: text in, normalized vectors out.

See ``base.py`` for the interface and why documents and queries are embedded
by separate methods. ``HashingEmbedder`` is a deterministic stand-in for
tests; a Bedrock-backed provider follows once an embedding model is chosen by
measurement rather than argument.
"""

from .base import EmbeddingError, EmbeddingProvider, Vector
from .bedrock import CohereEmbedder, TitanEmbedder
from .hashing import HashingEmbedder, cosine

__all__ = [
    "CohereEmbedder",
    "EmbeddingError",
    "EmbeddingProvider",
    "HashingEmbedder",
    "TitanEmbedder",
    "Vector",
    "cosine",
]
