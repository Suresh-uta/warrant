"""Embedding providers backed by Amazon Bedrock.

Two of them, because the choice between them has not been made and should not
be made by argument. Titan is cheaper, available in every Bedrock region
without a model-access request, and supports configurable dimensions. Cohere
publishes its tokenizer and — more importantly — embeds documents and queries
*differently*, which usually matters more for retrieval than any
model-ranking difference.

The eval harness settles it. Until then both exist, the interface hides which
one is in use, and switching is configuration.

The client is injected rather than constructed here, so tests run against a
stub with no credentials, no network, and no boto3 installed.
"""

import json
from collections.abc import Sequence
from typing import Any

from .base import EmbeddingError, EmbeddingProvider, Vector


def _bedrock_client(region: str) -> Any:
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ImportError(
            "Bedrock providers need boto3: pip install 'warrant[bedrock]'"
        ) from exc
    return boto3.client("bedrock-runtime", region_name=region)


def _normalize(vector: Vector) -> Vector:
    """Scale to unit length.

    Applied even when the provider claims to normalize already, because the
    store relies on cosine being a dot product and a provider that quietly
    stops normalizing would degrade ranking without erring.
    """
    magnitude = sum(value * value for value in vector) ** 0.5
    if magnitude == 0.0:
        return vector
    return [value / magnitude for value in vector]


class TitanEmbedder(EmbeddingProvider):
    """Amazon Titan Text Embeddings V2.

    Dimensions are configurable — 256, 512 or 1024 — and the choice is
    permanent per index: it is part of ``fingerprint``, and changing it
    invalidates every stored vector. 1024 is the default because shipping
    full quality and offering the cheaper options is recoverable, while
    silently capping quality is not.

    Titan does not publish a tokenizer, so input length can only be
    approximated. ``max_input_tokens`` is therefore a conservative figure
    rather than an exact one.
    """

    max_input_tokens = 8192

    def __init__(
        self,
        *,
        dimensions: int = 1024,
        region: str = "us-east-1",
        client: Any | None = None,
        model_id: str = "amazon.titan-embed-text-v2:0",
    ) -> None:
        if dimensions not in (256, 512, 1024):
            raise ValueError("Titan supports 256, 512 or 1024 dimensions")
        self.dimensions = dimensions
        self.model_id = model_id
        self._client = client if client is not None else _bedrock_client(region)

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        # Titan embeds one text per call; there is no batch endpoint. The
        # loop is explicit so nobody assumes a batch is happening.
        return [self._invoke(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        """Identical to document embedding — Titan is symmetric.

        Spelled out rather than aliased so the difference from Cohere is
        visible at the point it matters.
        """
        return self._invoke(text)

    def _invoke(self, text: str) -> Vector:
        body = json.dumps(
            {"inputText": text, "dimensions": self.dimensions, "normalize": True}
        )
        try:
            response = self._client.invoke_model(modelId=self.model_id, body=body)
            payload = json.loads(response["body"].read())
            vector = payload["embedding"]
        except Exception as exc:
            raise EmbeddingError(f"{self.model_id} failed: {exc}") from exc

        if len(vector) != self.dimensions:
            # A silent dimension mismatch corrupts an index without erroring,
            # so it is checked rather than trusted.
            raise EmbeddingError(
                f"{self.model_id} returned {len(vector)} dimensions, "
                f"expected {self.dimensions}"
            )
        return _normalize(vector)


class CohereEmbedder(EmbeddingProvider):
    """Cohere Embed on Bedrock.

    The reason to prefer it: ``input_type`` tells the model whether it is
    embedding a stored passage or an asked question, and those do not look
    alike. A question is short and interrogative; the passage answering it is
    neither. Embedding both the same way — which every symmetric model does —
    throws that signal away.

    This is the concrete payoff for ``EmbeddingProvider`` having separate
    ``embed_documents`` and ``embed_query`` methods rather than one ``embed``.
    """

    dimensions = 1024
    max_input_tokens = 512

    #: Cohere on Bedrock caps a batch at 96 texts.
    MAX_BATCH = 96

    def __init__(
        self,
        *,
        region: str = "us-east-1",
        client: Any | None = None,
        model_id: str = "cohere.embed-english-v3",
    ) -> None:
        self.model_id = model_id
        self._client = client if client is not None else _bedrock_client(region)

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self.MAX_BATCH):
            batch = list(texts[start : start + self.MAX_BATCH])
            vectors.extend(self._invoke(batch, "search_document"))
        return vectors

    def embed_query(self, text: str) -> Vector:
        return self._invoke([text], "search_query")[0]

    def _invoke(self, texts: list[str], input_type: str) -> list[Vector]:
        body = json.dumps({"texts": texts, "input_type": input_type})
        try:
            response = self._client.invoke_model(modelId=self.model_id, body=body)
            payload = json.loads(response["body"].read())
            embeddings = payload["embeddings"]
        except Exception as exc:
            raise EmbeddingError(f"{self.model_id} failed: {exc}") from exc

        if len(embeddings) != len(texts):
            raise EmbeddingError(
                f"{self.model_id} returned {len(embeddings)} vectors for "
                f"{len(texts)} texts"
            )
        return [_normalize(vector) for vector in embeddings]
