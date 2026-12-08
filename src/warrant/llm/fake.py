"""Models that need no network, for tests and local runs.

Two of them, because the two things worth testing are different.

``ScriptedModel`` returns prepared responses in order. Use it when the test
is about what the *caller* does — how a prompt is assembled, how a response
is parsed, what happens when the model returns something unusable.

``ExtractiveModel`` answers by quoting the passages it was given. Use it when
the test needs an answer that is genuinely grounded in the retrieved content,
without a real model. It cannot reason, paraphrase, or synthesise across
passages — so it exercises the pipeline around an answer, never the quality
of one.
"""

import re

from .base import Completion, LanguageModel, LLMError

#: Matches the passage blocks the answer service delimits its context with.
PASSAGE = re.compile(r"<passage[^>]*>\s*(.*?)\s*</passage>", re.DOTALL)


class ScriptedModel(LanguageModel):
    """Returns prepared responses in order.

    Raises once the script runs out rather than repeating the last response:
    a test that makes more calls than expected has found something, and
    silently serving the same text again would hide it.
    """

    model_id = "warrant.scripted"

    def __init__(self, *responses: str) -> None:
        self._responses = list(responses)
        self._calls: list[tuple[str, str]] = []

    @property
    def calls(self) -> list[tuple[str, str]]:
        """Every ``(system, user)`` pair received, for assertions."""
        return list(self._calls)

    def complete(self, *, system: str, user: str, max_tokens: int = 1024) -> Completion:
        self._calls.append((system, user))
        if not self._responses:
            raise LLMError(
                f"ScriptedModel ran out of responses on call {len(self._calls)}"
            )
        return Completion(text=self._responses.pop(0), stop_reason="end_turn")


class ExtractiveModel(LanguageModel):
    """Answers by quoting the first passage it was given.

    Deterministic and grounded by construction, which makes it useful for
    testing citation and groundedness plumbing. It is not an answer — it is
    the first sentence of the most relevant passage, returned verbatim.
    """

    model_id = "warrant.extractive"

    def __init__(self, sentences: int = 1) -> None:
        self._sentences = max(1, sentences)

    def complete(self, *, system: str, user: str, max_tokens: int = 1024) -> Completion:
        passages = PASSAGE.findall(user)
        if not passages:
            return Completion(
                text="I could not find anything relevant.", stop_reason="end_turn"
            )

        parts = re.split(r"(?<=[.!?])\s+", passages[0].strip())
        return Completion(
            text=" ".join(parts[: self._sentences]).strip(), stop_reason="end_turn"
        )
