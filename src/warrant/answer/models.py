"""What an answer is.

An ``Answer`` is deliberately more than a string. A bare string cannot be
checked, cannot be traced, and cannot warn you that the policy it quotes
expired last year — and a system whose output cannot be checked is only
usable for questions that did not matter.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    """Where one passage of an answer came from.

    Attributes:
        locator: The human-readable form, e.g.
            ``Refund Policy § Approval limits (p. 4)``.
        text: The passage itself, verbatim. Carried so a reader can check the
            claim without a second round trip, and so the quoted text is the
            chunk's own ``text`` rather than its ``searchable_text`` —
            generated context helps a chunk be *found* and must never be
            quotable as if it came from the source.
    """

    chunk_id: str
    document_id: str
    locator: str
    text: str
    expired: bool = False


@dataclass(frozen=True)
class Answer:
    """A response, with everything needed to judge it.

    Attributes:
        text: The prose.
        citations: Sources, in the order they were given to the model.
        warnings: Things the reader must be told — an expired source, a
            truncated response, a weakly grounded claim. Computed, never left
            to the model to volunteer.
        groundedness: How much of the answer is traceable to the retrieved
            passages, 0 to 1. See ``grounding.py`` for what it does and does
            not measure.
        truncated: Whether generation hit the token ceiling.
    """

    text: str
    citations: tuple[Citation, ...] = ()
    warnings: tuple[str, ...] = ()
    groundedness: float = 0.0
    truncated: bool = False

    @property
    def has_citations(self) -> bool:
        return bool(self.citations)

    @property
    def cites_expired_sources(self) -> bool:
        return any(citation.expired for citation in self.citations)
