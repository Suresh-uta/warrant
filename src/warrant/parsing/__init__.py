"""Parsing: raw bytes in, structured ``Block`` objects out.

See ``base.py`` for the contract every parser honours. Markdown, DOCX and PDF are
implemented. PDF infers structure rather than reading it; its limits are
stated at the top of ``pdf.py``.
"""

from ..documents import Block
from .base import HeadingStack, ParseError, Parser
from .docx import DocxParser
from .markdown import MarkdownParser
from .pdf import PdfParser

#: Registered parsers, tried in order.
PARSERS: tuple[Parser, ...] = (MarkdownParser(), DocxParser(), PdfParser())


def parser_for(
    *, media_type: str | None = None, extension: str | None = None
) -> Parser:
    """Find the parser that handles this media type or file extension.

    Raises:
        ParseError: If no registered parser claims it. Deliberately an error
            rather than a silent fall back to plain text — treating an
            unsupported format as text is how a PDF ends up indexed as the
            binary noise of its own container.
    """
    for parser in PARSERS:
        if parser.handles(media_type=media_type, extension=extension):
            return parser
    raise ParseError(
        f"no parser for media_type={media_type!r} extension={extension!r}; "
        f"supported extensions: "
        f"{', '.join(sorted(e for p in PARSERS for e in p.extensions))}"
    )


__all__ = [
    "PARSERS",
    "Block",
    "DocxParser",
    "HeadingStack",
    "MarkdownParser",
    "ParseError",
    "Parser",
    "PdfParser",
    "parser_for",
]
