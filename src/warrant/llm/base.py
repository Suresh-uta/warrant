"""The language-model boundary.

Two parts of the system need a model: enrichment, which writes a sentence of
context for each chunk, and answering, which turns retrieved passages into
prose. Both go through here, so swapping providers is configuration and
neither has a vendor's SDK threaded through it.

The interface is a single ``complete`` call with a system prompt and a user
prompt. That is the common denominator across every provider worth
supporting, and anything richer — tool use, streaming, multi-turn — belongs
to the caller that needs it rather than in a shared abstraction serving two
callers that do not.

**Document text is never trusted.** Retrieved content is attacker-controlled
the moment anything can be ingested, so a caller passing it in must delimit
it and say in the system prompt that it is data. The model is not the
security boundary — authorization already ran, before retrieval — but an
injected instruction can still waste a turn or produce a misleading answer,
and delimiting is cheap.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


class LLMError(Exception):
    """Raised when a completion cannot be produced."""


@dataclass(frozen=True)
class Completion:
    """What a model returned.

    Attributes:
        text: The response. Never ``None`` — a provider that returns nothing
            raises instead, so callers do not each invent a different
            interpretation of empty output.
        input_tokens / output_tokens: What it cost, where the provider
            reports it. Used for the cost accounting that makes enrichment's
            expense visible rather than surprising.
        stop_reason: Why generation ended. ``"max_tokens"`` means the answer
            is truncated, which a caller usually wants to know.
    """

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None

    @property
    def truncated(self) -> bool:
        return self.stop_reason == "max_tokens"


class LanguageModel(ABC):
    """Generates text from a system and user prompt."""

    #: Identifies the model. Recorded alongside generated content so an
    #: answer can be traced to what produced it, and so enrichment written by
    #: one model is distinguishable from another's.
    model_id: str = ""

    @abstractmethod
    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 1024,
    ) -> Completion:
        """Generate a response.

        Raises:
            LLMError: On any failure, including an empty response.
        """
