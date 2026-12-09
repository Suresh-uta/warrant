"""Tests for the Bedrock-backed providers.

Everything runs against injected stubs. The point of these tests is the
request that gets built and the response handling around it — the parts that
fail silently or expensively — not that AWS works.
"""

import json
from dataclasses import dataclass
from io import BytesIO

import pytest

from warrant.embedding import CohereEmbedder, EmbeddingError, TitanEmbedder
from warrant.llm import BedrockLanguageModel, LLMError
from warrant.llm.bedrock import CACHEABLE_CHARS


class FakeBedrock:
    """Records invoke_model calls and replays canned payloads."""

    def __init__(self, *payloads: dict):
        self.payloads = list(payloads)
        self.calls: list[dict] = []

    def invoke_model(self, *, modelId: str, body: str):
        self.calls.append({"modelId": modelId, "body": json.loads(body)})
        payload = self.payloads.pop(0) if self.payloads else {}
        return {"body": BytesIO(json.dumps(payload).encode())}


# --- Titan -----------------------------------------------------------------


def titan(dimensions=1024, *payloads):
    client = FakeBedrock(*payloads)
    return TitanEmbedder(dimensions=dimensions, client=client), client


def test_titan_sends_the_configured_dimensions():
    embedder, client = titan(256, {"embedding": [1.0] + [0.0] * 255})
    embedder.embed_query("a question")
    assert client.calls[0]["body"]["dimensions"] == 256
    assert client.calls[0]["body"]["inputText"] == "a question"


def test_titan_vectors_come_back_normalized():
    embedder, _ = titan(256, {"embedding": [3.0, 4.0] + [0.0] * 254})
    vector = embedder.embed_query("x")
    assert sum(v * v for v in vector) == pytest.approx(1.0)


def test_titan_rejects_a_dimension_mismatch():
    """A silent mismatch corrupts an index without raising anything."""
    embedder, _ = titan(1024, {"embedding": [0.1] * 512})
    with pytest.raises(EmbeddingError, match="512 dimensions"):
        embedder.embed_query("x")


def test_titan_only_offers_the_dimensions_it_supports():
    with pytest.raises(ValueError, match="256, 512 or 1024"):
        TitanEmbedder(dimensions=768, client=FakeBedrock())


def test_dimensions_are_part_of_the_fingerprint():
    """Same model at two sizes produces incompatible indexes."""
    small, _ = titan(256)
    large, _ = titan(1024)
    assert small.fingerprint != large.fingerprint


def test_a_provider_failure_becomes_an_embedding_error():
    class Broken:
        def invoke_model(self, **kwargs):
            raise RuntimeError("throttled")

    with pytest.raises(EmbeddingError, match="throttled"):
        TitanEmbedder(client=Broken()).embed_query("x")


# --- Cohere ----------------------------------------------------------------


def test_cohere_tells_the_model_which_side_it_is_embedding():
    """The reason to prefer Cohere, and the reason the interface has two
    methods rather than one."""
    client = FakeBedrock({"embeddings": [[1.0, 0.0]]}, {"embeddings": [[0.0, 1.0]]})
    embedder = CohereEmbedder(client=client)

    embedder.embed_documents(["a stored passage"])
    embedder.embed_query("an asked question")

    assert client.calls[0]["body"]["input_type"] == "search_document"
    assert client.calls[1]["body"]["input_type"] == "search_query"


def test_cohere_splits_large_batches():
    texts = [f"text {i}" for i in range(200)]
    client = FakeBedrock(
        {"embeddings": [[1.0, 0.0]] * 96},
        {"embeddings": [[1.0, 0.0]] * 96},
        {"embeddings": [[1.0, 0.0]] * 8},
    )
    assert len(CohereEmbedder(client=client).embed_documents(texts)) == 200
    assert len(client.calls) == 3


def test_cohere_rejects_a_short_batch_response():
    client = FakeBedrock({"embeddings": [[1.0, 0.0]]})
    with pytest.raises(EmbeddingError, match="1 vectors for 2 texts"):
        CohereEmbedder(client=client).embed_documents(["a", "b"])


# --- Claude on Bedrock -----------------------------------------------------


@dataclass
class FakeBlock:
    text: str
    type: str = "text"


@dataclass
class FakeUsage:
    input_tokens: int = 10
    output_tokens: int = 5


@dataclass
class FakeMessage:
    content: list
    stop_reason: str = "end_turn"
    usage: FakeUsage = None

    def __post_init__(self):
        self.usage = self.usage or FakeUsage()


class FakeMessages:
    def __init__(self, message):
        self.message = message
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.message


class FakeAnthropic:
    def __init__(self, message):
        self.messages = FakeMessages(message)


def test_the_bedrock_model_id_prefix_is_added_when_missing():
    """A bare id returns a 400 on Bedrock."""
    client = FakeAnthropic(FakeMessage([FakeBlock("ok")]))
    model = BedrockLanguageModel("claude-sonnet-5", client=client)
    assert model.model_id == "anthropic.claude-sonnet-5"
    model.complete(system="s", user="u")
    assert client.messages.calls[0]["model"] == "anthropic.claude-sonnet-5"


def test_an_already_prefixed_id_is_left_alone():
    model = BedrockLanguageModel("anthropic.claude-opus-5", client=FakeAnthropic(None))
    assert model.model_id == "anthropic.claude-opus-5"


def test_a_long_system_prompt_gets_a_cache_breakpoint():
    """Bedrock has no automatic caching; this is what makes enrichment
    affordable, since it reuses one system prompt across many chunks."""
    client = FakeAnthropic(FakeMessage([FakeBlock("ok")]))
    BedrockLanguageModel(client=client).complete(system="x" * CACHEABLE_CHARS, user="u")
    assert client.messages.calls[0]["system"][0]["cache_control"] == {
        "type": "ephemeral"
    }


def test_a_short_system_prompt_gets_none():
    """Below the minimum a breakpoint does nothing, so none is written."""
    client = FakeAnthropic(FakeMessage([FakeBlock("ok")]))
    BedrockLanguageModel(client=client).complete(system="short", user="u")
    assert "cache_control" not in client.messages.calls[0]["system"][0]


def test_caching_can_be_turned_off():
    client = FakeAnthropic(FakeMessage([FakeBlock("ok")]))
    BedrockLanguageModel(client=client, cache_system=False).complete(
        system="x" * CACHEABLE_CHARS, user="u"
    )
    assert "cache_control" not in client.messages.calls[0]["system"][0]


def test_text_blocks_are_joined_and_usage_is_reported():
    client = FakeAnthropic(
        FakeMessage(
            [FakeBlock("first "), FakeBlock("second")], stop_reason="max_tokens"
        )
    )
    completion = BedrockLanguageModel(client=client).complete(system="s", user="u")

    assert completion.text == "first second"
    assert completion.truncated is True
    assert completion.input_tokens == 10


def test_an_empty_response_raises_rather_than_returning_nothing():
    """Otherwise every caller invents its own meaning for empty output."""
    client = FakeAnthropic(FakeMessage([], stop_reason="refusal"))
    with pytest.raises(LLMError, match="no text"):
        BedrockLanguageModel(client=client).complete(system="s", user="u")
