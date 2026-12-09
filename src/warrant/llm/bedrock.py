"""Claude on Amazon Bedrock.

Uses the Anthropic SDK's Bedrock client rather than calling
``bedrock-runtime`` directly: the SDK already handles the message format,
error types, and retries, and hand-rolling ``invoke_model`` means
reimplementing all three slightly differently.

Model ids on Bedrock carry an ``anthropic.`` prefix — ``anthropic.claude-
sonnet-5``, not ``claude-sonnet-5``. Passing the bare id returns a 400, so
the prefix is added automatically if it is missing rather than left as a
papercut.

Prompt caching
--------------
Bedrock supports explicit cache breakpoints but **not** automatic caching, so
a ``cache_control`` marker has to be placed by hand. This adapter puts one on
the system prompt when it is long enough to be worth caching.

That is what makes enrichment affordable. Enrichment sends the same document
as the system prompt once per chunk, so a 50-chunk document would pay for the
document 50 times; with a breakpoint it pays full price once and a fraction
thereafter. The system/user split in ``ContextualEnricher`` exists for this
reason, and this is the half that collects on it.

Below the model's cache minimum a breakpoint does nothing at all — no error,
no warning, just full price — which is why the enricher takes a different
path for small documents rather than relying on this.
"""

from typing import Any

from .base import Completion, LanguageModel, LLMError

#: Rough token estimate below which a cache breakpoint is pointless. The real
#: minimum varies by model; this is the common floor and deliberately
#: conservative, since a missing breakpoint costs money and a useless one
#: costs nothing.
CACHEABLE_CHARS = 4096


class BedrockLanguageModel(LanguageModel):
    """Claude, via Bedrock.

    Args:
        model_id: With or without the ``anthropic.`` prefix.
        client: Injected so tests run without credentials or the SDK. In
            production, leave it unset and pass a region.
        cache_system: Place a cache breakpoint on the system prompt when it
            is large. Worth leaving on for enrichment, which reuses one
            system prompt across many calls; harmless for answering, where
            the system prompt is short enough that no breakpoint is written.
    """

    def __init__(
        self,
        model_id: str = "anthropic.claude-sonnet-5",
        *,
        region: str = "us-east-1",
        client: Any | None = None,
        cache_system: bool = True,
    ) -> None:
        self.model_id = model_id if "." in model_id else f"anthropic.{model_id}"
        self.cache_system = cache_system
        self._client = client if client is not None else _bedrock_client(region)

    def complete(self, *, system: str, user: str, max_tokens: int = 1024) -> Completion:
        try:
            message = self._client.messages.create(
                model=self.model_id,
                max_tokens=max_tokens,
                system=self._system_blocks(system),
                messages=[{"role": "user", "content": user}],
            )
        except Exception as exc:
            raise LLMError(f"{self.model_id} failed: {exc}") from exc

        text = "".join(
            block.text
            for block in message.content
            if getattr(block, "type", "") == "text"
        )
        if not text.strip():
            # A refusal or an empty response is a failure from this layer's
            # point of view. Returning "" would make every caller invent its
            # own interpretation of nothing.
            raise LLMError(
                f"{self.model_id} returned no text "
                f"(stop_reason={getattr(message, 'stop_reason', None)})"
            )

        usage = getattr(message, "usage", None)
        return Completion(
            text=text,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            stop_reason=getattr(message, "stop_reason", None),
        )

    def _system_blocks(self, system: str) -> list[dict[str, Any]]:
        """The system prompt, with a cache breakpoint when it earns one."""
        block: dict[str, Any] = {"type": "text", "text": system}
        if self.cache_system and len(system) >= CACHEABLE_CHARS:
            block["cache_control"] = {"type": "ephemeral"}
        return [block]


def _bedrock_client(region: str) -> Any:
    try:
        from anthropic import AnthropicBedrockMantle
    except ImportError as exc:  # pragma: no cover - depends on install
        raise ImportError(
            "Bedrock needs the Anthropic SDK: pip install 'warrant[bedrock]'"
        ) from exc
    return AnthropicBedrockMantle(aws_region=region)
