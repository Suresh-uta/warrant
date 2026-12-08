"""Counting tokens.

Chunk sizes are measured in tokens rather than characters because that is the
unit the limits are actually expressed in — an embedding model's input cap and
an answer prompt's budget are both token counts. Characters are a proxy that
drifts: in a small sample of this project's own text the ratio ranged from 4.2
characters per token for a Markdown table to 4.9 for code, so a
character-based target silently produces chunks 15% off in either direction
depending on what they contain.

The awkward part is that the *correct* tokenizer is whichever one the chosen
embedding model uses, and that model has not been chosen yet. So this module
defines the interface and ships a default, rather than hard-coding one:

    TokenCounter          the interface everything else depends on
    TiktokenCounter       the default — a good approximation, see below
    ApproximateCounter    characters / 4, dependency-free, for tests

Swapping to the real tokenizer later is a one-line change at the call site,
and nothing downstream knows the difference.
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    """Anything that can say how many tokens a string is."""

    def count(self, text: str) -> int: ...


class TiktokenCounter:
    """Counts with ``tiktoken``, OpenAI's tokenizer.

    An approximation, and deliberately labelled as one. Modern tokenizers are
    trained on similar corpora and land within roughly 10-15% of each other on
    ordinary prose, which is close enough to size chunks against — the target
    is a soft budget, not a hard cap.

    It is the wrong tokenizer to use for a *hard* limit. When an embedding
    model is chosen, replace this with that model's own tokenizer, because
    being 12% under a hard cap is fine and being 12% over is a rejected
    request.
    """

    def __init__(self, encoding: str = "cl100k_base") -> None:
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ImportError(
                "TiktokenCounter needs tiktoken: pip install 'warrant[chunking]'. "
                "For a rough count with no dependency, use ApproximateCounter."
            ) from exc
        self._encoding = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))


class ApproximateCounter:
    """Counts as characters divided by a fixed ratio.

    Exists so tests can assert chunk boundaries without a tokenizer
    dependency, and so the chunker still runs in an environment where one is
    not installed. Accurate to roughly ±25%, which is useless for a hard limit
    and fine for a unit test that just needs a deterministic size function.
    """

    def __init__(self, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self._ratio = chars_per_token

    def count(self, text: str) -> int:
        return max(1, round(len(text) / self._ratio)) if text else 0


def default_counter() -> TokenCounter:
    """The counter to use when the caller has no opinion.

    Prefers a real tokenizer and falls back to the approximation rather than
    failing — chunking with a rough size is far better than not chunking. The
    fallback is visible in the returned type, so code that needs to know can
    check.
    """
    try:
        return TiktokenCounter()
    except ImportError:
        return ApproximateCounter()
