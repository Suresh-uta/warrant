"""A DOCX parser.

Word documents carry their structure explicitly — a heading is a paragraph
with a "Heading 2" style, not a line that happens to look bold — so this sits
between Markdown and PDF in difficulty: the information is there, it is just
buried in XML.

One trap dominates the implementation. ``python-docx`` exposes
``document.paragraphs`` and ``document.tables`` as **separate lists**, and
reading them in that order silently destroys the document's actual sequence:
every table ends up after every paragraph. In a refund policy that means the
approval table is detached from the section explaining it, and the chunks
look fine right up until someone asks a question about them.

So this walks ``document.element.body`` instead, dispatching on each child
element in document order. It is more code than ``for p in doc.paragraphs``
and it is the only version that is correct.

**No page numbers.** A DOCX has no pages until something renders it —
pagination depends on the fonts, paper size, and renderer. Citations from
Word documents therefore locate a section and not a page. That is a real
limitation rather than an omission, and the alternative (guessing at page
breaks) would produce citations that look precise and are wrong.
"""

from typing import Any

from ..documents import Block, BlockType
from .base import HeadingStack, ParseError, Parser

#: Word's namespace for the elements we dispatch on.
W_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

#: Paragraph styles mapped to block types. Matched on a lowercase prefix,
#: because Word themes rename freely — "List Bullet", "List Paragraph" and
#: "List Number" are all lists, and a template may add more.
STYLE_PREFIXES: tuple[tuple[str, BlockType], ...] = (
    ("list", BlockType.LIST),
    ("quote", BlockType.QUOTE),
    ("intense quote", BlockType.QUOTE),
    ("caption", BlockType.PARAGRAPH),
    ("code", BlockType.CODE),
    ("html preformatted", BlockType.CODE),
)


def heading_level(style_name: str) -> int | None:
    """The outline level of a style, or None if it is not a heading.

    ``Title`` is level 0, above every ``Heading N``. Mapping it to 1 would
    make it a sibling of the document's first real section rather than its
    parent, so the title would be closed by the first heading beneath it
    instead of containing it.
    """
    name = style_name.strip().lower()
    if name == "title":
        return 0
    if name.startswith("heading"):
        tail = name.removeprefix("heading").strip()
        if tail.isdigit():
            return min(int(tail), 9)
    return None


def block_type_for(style_name: str) -> BlockType:
    name = style_name.strip().lower()
    for prefix, block_type in STYLE_PREFIXES:
        if name.startswith(prefix):
            return block_type
    return BlockType.PARAGRAPH


def render_table(table: Any) -> str:
    """Render a table as pipe-delimited rows, one row per line.

    Kept as text rather than a structured type because every consumer — the
    chunker, the embedder, the model reading it back — works on strings. What
    matters is only that a row stays on one line, so the pairing between a
    cell and its heading survives into the chunk.
    """
    lines = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class DocxParser(Parser):
    """Parses Word documents, preserving reading order and section structure."""

    media_types = frozenset(
        {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
    )
    extensions = frozenset({".docx"})
    binary = True

    def parse(self, data: bytes, *, source_uri: str | None = None) -> list[Block]:
        try:
            import docx
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ParseError(
                "DOCX parsing needs python-docx: pip install 'warrant[parsing]'"
            ) from exc

        from io import BytesIO

        try:
            document = docx.Document(BytesIO(data))
        except Exception as exc:
            raise ParseError(
                f"could not read {source_uri or 'document'}: {exc}"
            ) from exc

        return _Walker(document).run()


class _Walker:
    """Walks the document body in order, emitting blocks."""

    def __init__(self, document: Any) -> None:
        self.document = document
        self.blocks: list[Block] = []
        self.headings = HeadingStack()
        #: Consecutive list paragraphs accumulate here and emit as one block,
        #: so a five-item list is one chunk candidate rather than five.
        self.pending_list: list[str] = []

    def run(self) -> list[Block]:
        # Index the body's children by identity so a paragraph or table
        # element can be mapped back to the python-docx object wrapping it.
        paragraphs = {p._element: p for p in self._all_paragraphs()}
        tables = {t._element: t for t in self.document.tables}

        for element in self.document.element.body:
            tag = element.tag
            if tag == f"{W_NAMESPACE}p" and element in paragraphs:
                self._paragraph(paragraphs[element])
            elif tag == f"{W_NAMESPACE}tbl" and element in tables:
                self._flush_list()
                self._emit(BlockType.TABLE, render_table(tables[element]))

        self._flush_list()
        return self.blocks

    def _all_paragraphs(self) -> list[Any]:
        return list(self.document.paragraphs)

    def _paragraph(self, paragraph: Any) -> None:
        text = " ".join(paragraph.text.split())
        if not text:
            # A blank paragraph is Word's spacing, not content — but it does
            # end a run of list items.
            self._flush_list()
            return

        style = paragraph.style.name if paragraph.style is not None else "Normal"
        level = heading_level(style)

        if level is not None:
            self._flush_list()
            ancestors = self.headings.enter(level, text)
            self._emit(BlockType.HEADING, text, heading_path=ancestors)
            return

        block_type = block_type_for(style)
        if block_type is BlockType.LIST:
            self.pending_list.append(text)
            return

        self._flush_list()
        self._emit(block_type, text)

    def _flush_list(self) -> None:
        if self.pending_list:
            self._emit(BlockType.LIST, "\n".join(self.pending_list))
            self.pending_list = []

    def _emit(
        self,
        block_type: BlockType,
        text: str,
        heading_path: tuple[str, ...] | None = None,
    ) -> None:
        order = len(self.blocks)
        self.blocks.append(
            Block(
                block_id=f"blk_{order:04d}",
                type=block_type,
                text=text,
                order=order,
                heading_path=(
                    self.headings.path if heading_path is None else heading_path
                ),
                page=None,  # see the module docstring: a DOCX has no pages
            )
        )
