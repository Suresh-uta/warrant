"""The embedding interface.

An embedding provider turns text into a vector. That is all it does — no
batching policy, no retries against a specific cloud, no chunking.

Three decisions are baked into this interface, each because reversing it later
is expensive:

**Documents and queries are embedded by different methods.** Some models embed
them asymmetrically: a passage being stored and a question being asked do not
look alike, and telling the model which is which measurably improves
retrieval. Models that ignore the distinction simply implement both the same
way. Designing a single ``embed()`` would cost nothing today and force a
change at every call site the first time we used a model that cares.

**Providers report their own identity.** ``model_id`` and ``dimensions`` feed
the ingest config hash. Mixing vectors from two models in one index does not
error — rankings just quietly become meaningless — so the index has to be able
to tell what produced its contents.

**Vectors are L2-normalized.** With unit vectors, cosine similarity is a dot
product, so a store never needs to know which provider wrote a row.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

#: A single embedding. A plain list rather than a numpy array so the core has
#: no numeric dependency; adapters that want numpy can convert at their edge.
Vector = list[float]


class EmbeddingError(Exception):
    """Raised when text cannot be embedded.

    Notably raised for input over ``max_input_tokens`` rather than truncating
    it. A truncated embedding is the worst available outcome: retrieval would
    match against half a table while the stored text contains all of it, so
    the chunk that was found and the chunk that gets quoted disagree, and
    nothing anywhere reports a problem.
    """


class EmbeddingProvider(ABC):
    """Turns text into normalized vectors."""

    #: Identifies the model, e.g. ``"amazon.titan-embed-text-v2:0"``. Part of
    #: the ingest config hash.
    model_id: str = ""

    #: Length of every vector this provider returns.
    dimensions: int = 0

    #: Largest input accepted, in that model's own tokens.
    max_input_tokens: int = 0

    @property
    def fingerprint(self) -> str:
        """Identity for the config hash.

        Includes dimensions because a model configured for 256 dimensions and
        the same model at 1024 produce incompatible indexes.
        """
        return f"{self.model_id}:{self.dimensions}"

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages for storage, in order.

        Batched because ingestion embeds a whole document at once and most
        providers charge and rate-limit per request rather than per text.

        Raises:
            EmbeddingError: If any text exceeds ``max_input_tokens``.
        """

    @abstractmethod
    def embed_query(self, text: str) -> Vector:
        """Embed one question for searching.

        Separate from ``embed_documents`` so asymmetric models can tell the
        two apart. For symmetric models this is the single-text case of the
        same operation.
        """
