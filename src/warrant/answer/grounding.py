"""Checking that an answer came from the passages it was given.

What this does: measures how much of the answer's distinctive vocabulary
appears in the retrieved text. An answer built from the passages scores high;
one that invents a number, a name, or a threshold scores lower, because the
invented terms are not in the source.

**What this does not do: judge whether the answer is correct.** It is lexical
overlap, not entailment. An answer can be perfectly grounded by this measure
and still misread the passage it quotes, and a well-paraphrased correct
answer will score lower than a clumsy one that copies wording.

So it is a smoke alarm, not an inspector. It catches the blatant case — a
confident figure that appears nowhere in the sources — which is the failure
worth catching cheaply and deterministically, on every answer, with no second
model call.

A model-based entailment check is strictly better and belongs here later. It
costs another round trip per answer, so it is worth adding once there are
evals to show what it buys.
"""

import re
from collections.abc import Iterable

WORD = re.compile(r"[a-z0-9]+")

#: Words too common to tell you anything about where an answer came from.
#: Deliberately short: a long stop list starts removing domain vocabulary,
#: and the measure is about distinctive terms rather than perfect English.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def content_terms(text: str) -> set[str]:
    """The distinctive words of a text."""
    return {word for word in WORD.findall(text.lower()) if word not in STOPWORDS}


def groundedness(answer: str, passages: Iterable[str]) -> float:
    """Fraction of the answer's distinctive terms present in the passages.

    Returns 1.0 for an answer with nothing distinctive to check — a refusal,
    or "I don't know". Scoring those as ungrounded would fire the alarm on
    exactly the responses that are behaving correctly.
    """
    claimed = content_terms(answer)
    if not claimed:
        return 1.0

    supported: set[str] = set()
    for passage in passages:
        supported |= content_terms(passage)

    return len(claimed & supported) / len(claimed)


def ungrounded_terms(answer: str, passages: Iterable[str]) -> set[str]:
    """The answer's distinctive terms that appear in no passage.

    What to show a reviewer when the score is low. A bare number says an
    answer is suspect; this says which words are unaccounted for, which is
    usually enough to see at a glance whether it matters.
    """
    supported: set[str] = set()
    for passage in passages:
        supported |= content_terms(passage)
    return content_terms(answer) - supported
