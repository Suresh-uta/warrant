"""A deterministic embedder that needs no model, no network, no credentials.

Built on the hashing trick: hash each word to a dimension, add a signed one
there, normalize. Two texts sharing words land on the same dimensions and come
out with a high cosine similarity.

**What it is for.** Running the whole pipeline in CI. Indexing, filtering,
ranking, and the access checks around them can all be exercised end to end,
in milliseconds, with no AWS account. Boundaries and orderings become
assertable.

**What it is not for.** It matches words, not meaning. "refund" and
"reimbursement" are unrelated to it, which is precisely the gap a real
embedding model exists to close. So it can prove retrieval *works* and never
that retrieval is *good* — any claim about quality has to come from the eval
harness run against a real model.

Keeping that line sharp matters more than it sounds. A fake that quietly
looked good enough would invite someone to tune ranking against it, and every
conclusion drawn that way would be about word overlap rather than relevance.
"""

import re
from collections.abc import Sequence
from hashlib import blake2b
from math import sqrt

from .base import EmbeddingError, EmbeddingProvider, Vector

#: Words, loosely. Keeps digits so identifiers like "ERR-4012" survive as
#: "err" and "4012" rather than vanishing.
WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder(EmbeddingProvider):
    """Deterministic lexical embeddings via the hashing trick.

    Args:
        dimensions: Vector length. Smaller means more hash collisions between
            unrelated words, which shows up as spurious similarity.
        max_input_tokens: Enforced so tests can exercise the over-limit path
            without a real model's limit.
    """

    model_id = "warrant.hashing-v1"

    def __init__(self, dimensions: int = 256, max_input_tokens: int = 8192) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self.dimensions = dimensions
        self.max_input_tokens = max_input_tokens

    # -- the interface -----------------------------------------------------

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        """Identical to document embedding — this model is symmetric.

        Written out rather than aliased so the asymmetry an adapter like
        Cohere needs has an obvious place to go.
        """
        return self._embed(text)

    # -- internals ---------------------------------------------------------

    def _embed(self, text: str) -> Vector:
        words = WORD.findall(text.lower())

        # Approximated the same way everything else does before a real
        # tokenizer is wired in; exact enough to exercise the limit.
        if len(words) > self.max_input_tokens:
            raise EmbeddingError(
                f"input is about {len(words)} tokens, over the "
                f"{self.max_input_tokens} limit for {self.model_id}"
            )

        vector = [0.0] * self.dimensions
        for word in words:
            index, sign = self._slot(word)
            vector[index] += sign

        return _normalize(vector)

    def _slot(self, word: str) -> tuple[int, float]:
        """Map a word to a dimension and a sign.

        The sign is the hashing trick's standard trick-within-a-trick: without
        it, two colliding words always reinforce each other and every text
        drifts toward the same corner of the space. With it, collisions cancel
        as often as they add, so the error stays noise instead of becoming
        bias.
        """
        digest = blake2b(word.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dimensions, 1.0 if value >> 63 else -1.0


def _normalize(vector: Vector) -> Vector:
    """Scale to unit length so cosine similarity is a dot product.

    An all-zero vector — empty text, or text with no word characters — is
    returned unchanged rather than divided by zero. It has similarity 0 to
    everything, which is the right answer for a chunk with nothing in it.
    """
    magnitude = sqrt(sum(value * value for value in vector))
    if magnitude == 0.0:
        return vector
    return [value / magnitude for value in vector]


def cosine(left: Vector, right: Vector) -> float:
    """Similarity between two vectors from this module.

    Valid only for normalized vectors, which is every vector an
    ``EmbeddingProvider`` returns — hence a plain dot product.
    """
    if len(left) != len(right):
        raise ValueError(f"dimension mismatch: {len(left)} vs {len(right)}")
    return sum(a * b for a, b in zip(left, right, strict=True))
