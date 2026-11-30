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
