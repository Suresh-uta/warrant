"""The parser interface.

A parser turns raw bytes into ``Block`` objects. That is its whole job — no
chunking, no network, no access rules. It reads a file and reports what is in
it and where.

The contract every parser must honour:

1. **Reading order.** ``Block.order`` must reflect the order a human reads the
   document in. Chunking depends on it entirely, and a format where reading
   order cannot be established (an unlabelled two-column scan, say) cannot be
   parsed usefully — better to fail than to emit interleaved nonsense.

2. **Heading paths.** Every block carries the headings above it. A heading
   block carries its *ancestors*, not itself.

3. **Atomic blocks stay whole.** A table or code block is emitted as one
   ``Block``. Splitting it is the chunker's problem to avoid, but the parser
   must not do the splitting for it.

4. **Pages where they exist.** 1-indexed. ``None`` for formats without pages.

A parser may drop content that carries no meaning — page furniture, repeated
headers and footers, navigation chrome. It must not reorder, summarise, or
reword anything it keeps.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..documents import Block


class ParseError(Exception):
    """Raised when a document cannot be parsed into blocks.

    Failing loudly matters more here than in most places. A parser that
    silently returns garbage produces a document that is indexed, searchable,
    and wrong — and nothing downstream can tell. An exception stops the
    document at ingestion, where someone can see it.
    """


class Parser(ABC):
    """Turns the bytes of one document into an ordered list of blocks."""

    #: Media types this parser handles, e.g. ``{"text/markdown"}``.
    media_types: frozenset[str] = frozenset()

    #: File extensions this parser handles, lowercase, with the dot.
    extensions: frozenset[str] = frozenset()

    #: True when the input is a binary container rather than readable text.
    #: A connector must not decode these, and the conventions that only work
    #: on text — front matter, for one — do not apply to them.
    binary: bool = False

    @abstractmethod
    def parse(self, data: bytes, *, source_uri: str | None = None) -> list[Block]:
        """Parse ``data`` into blocks in reading order.

        Args:
            data: The document's raw bytes.
            source_uri: Where it came from. Used only to make errors
                traceable; a parser must not fetch it or branch on it.

        Raises:
            ParseError: If the document cannot be read.
        """

    def handles(
        self, *, media_type: str | None = None, extension: str | None = None
    ) -> bool:
        """Whether this parser claims the given media type or extension."""
        if media_type and media_type.split(";")[0].strip().lower() in self.media_types:
            return True
        return bool(extension and extension.lower() in self.extensions)


@dataclass
class HeadingStack:
    """Tracks which headings are open, so every block knows its ancestry.

    Shared by every parser because getting it wrong is subtle and the bug is
    quiet. The stack stores ``(level, title)`` pairs rather than titles alone:
    position and heading level only agree in a document that starts at the
    top level and never skips one. A file beginning at ``##``, or jumping from
    ``#`` to ``###``, has a stack shorter than its deepest level — and
    truncating by position there silently files a heading under its own
    sibling.
    """

    _open: list[tuple[int, str]] = field(default_factory=list)

    @property
    def path(self) -> tuple[str, ...]:
        """Titles of the currently open headings, outermost first."""
        return tuple(title for _, title in self._open)

    def enter(self, level: int, title: str) -> tuple[str, ...]:
        """Open a heading. Returns the ancestors it sits under.

        A heading carries its *ancestors*, not itself — "Approval limits"
        under "Refunds" has path ``("Refunds",)`` — while blocks that follow
        it carry both. So the ancestry is captured after closing siblings and
        before this heading is pushed.
        """
        while self._open and self._open[-1][0] >= level:
            self._open.pop()
        ancestors = self.path
        self._open.append((level, title))
        return ancestors
