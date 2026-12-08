"""A Markdown parser.

Markdown is deliberately the first format implemented. Its structure is
explicit — a heading is a heading because it starts with ``#``, not because it
happens to be bold and 14pt — so the ``Block`` shape can be settled against an
input where the right answer is never in doubt. PDF is where the inference
starts, and it is much easier to debug inference when the target shape is
already known to be correct.

Markdown's block structure is line-oriented, so this is a line scanner rather
than a full parser. It deliberately handles **block** structure only:
headings, paragraphs, tables, fenced code, lists, blockquotes. Inline
formatting — bold, links, emphasis — is left in the text untouched, because
nothing downstream needs it parsed and stripping it would change what a
citation quotes.

Not handled, as a deliberate scope choice: setext headings (``===`` underlines),
nested block structures inside list items, and HTML embedded in Markdown. Each
is rare in the documents this is aimed at, and each would roughly double the
size of this file.
"""

import re

from ..documents import Block, BlockType
from .base import Parser

#: ``## Heading`` — one to six hashes, a space, then the text.
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")

#: ``- item`` / ``* item`` / ``1. item``
LIST_ITEM = re.compile(r"^\s{0,3}(?:[-*+]\s+|\d+[.)]\s+)")

#: Opening or closing fence: ``` or ~~~, optionally followed by a language.
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*(\S*)")


class MarkdownParser(Parser):
    """Parses Markdown into blocks, preserving headings and keeping tables whole."""

    media_types = frozenset({"text/markdown", "text/x-markdown"})
    extensions = frozenset({".md", ".markdown", ".mdown"})

    def parse(self, data: bytes, *, source_uri: str | None = None) -> list[Block]:
        text = data.decode("utf-8", errors="replace")
        return _Scanner(text).run()


class _Scanner:
    """Walks the document line by line, emitting a block each time one ends.

    Kept as a class rather than a function because the scan carries three
    pieces of state — the blocks emitted so far, the heading stack, and the
    lines of the block currently being accumulated — and threading those
    through a chain of functions reads worse than holding them as fields.
    """

    def __init__(self, text: str) -> None:
        self.lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        self.blocks: list[Block] = []
        #: Open headings as ``(level, title)``, outermost first.
        #:
        #: The level is stored rather than inferred from position because the
        #: two disagree the moment a document does anything irregular. A file
        #: that starts at ``##`` with no ``#``, or jumps from ``#`` to ``###``,
        #: has a stack shorter than its deepest level — so "drop everything
        #: at or below this level" is only answerable if the levels are kept.
        self.heading_stack: list[tuple[int, str]] = []
        self.index = 0

    @property
    def heading_path(self) -> tuple[str, ...]:
        """The titles of the currently open headings, outermost first."""
        return tuple(title for _, title in self.heading_stack)

    # -- emitting ----------------------------------------------------------

    def emit(self, block_type: BlockType, lines: list[str]) -> None:
        """Append a block, unless it is empty after trimming."""
        text = "\n".join(lines).strip()
        if not text:
            return
        order = len(self.blocks)
        self.blocks.append(
            Block(
                block_id=f"blk_{order:04d}",
                type=block_type,
                text=text,
                order=order,
                heading_path=self.heading_path,
                page=None,  # Markdown has no pages
            )
        )

    # -- the scan ----------------------------------------------------------

    def run(self) -> list[Block]:
        while self.index < len(self.lines):
            line = self.lines[self.index]

            if not line.strip():
                self.index += 1
            elif FENCE.match(line):
                self.take_fenced_code()
            elif HEADING.match(line):
                self.take_heading()
            elif line.lstrip().startswith("|"):
                self.take_while(BlockType.TABLE, lambda ln: ln.lstrip().startswith("|"))
            elif line.lstrip().startswith(">"):
                self.take_while(BlockType.QUOTE, lambda ln: ln.lstrip().startswith(">"))
            elif LIST_ITEM.match(line):
                self.take_list()
            else:
                self.take_paragraph()

        return self.blocks

    def take_heading(self) -> None:
        """Emit a heading and update the ancestry stack.

        The emitted block carries its *ancestors* as ``heading_path``, not
        itself — "Approval limits" under "Refunds" has path ``("Refunds",)``.
        Blocks that follow it carry both.
        """
        match = HEADING.match(self.lines[self.index])
        assert match is not None  # guarded by the caller
        level, title = len(match.group(1)), match.group(2)

        # Close every heading at or below this level — a sibling or shallower
        # heading ends them. What remains is this heading's ancestry, which is
        # what the heading block itself carries.
        while self.heading_stack and self.heading_stack[-1][0] >= level:
            self.heading_stack.pop()

        self.emit(BlockType.HEADING, [title])
        self.heading_stack.append((level, title))
        self.index += 1

    def take_fenced_code(self) -> None:
        """Consume a fenced code block, including its fences' contents verbatim.

        Checked before every other rule: inside a fence, a line starting with
        ``#`` is a comment, not a heading, and a line starting with ``|`` is
        not a table. Scanning the fence first is what keeps code from being
        shredded into other block types.
        """
        opening = FENCE.match(self.lines[self.index])
        assert opening is not None
        marker = opening.group(1)[0] * 3
        body: list[str] = []
        self.index += 1

        while self.index < len(self.lines):
            line = self.lines[self.index]
            closing = FENCE.match(line)
            if closing and closing.group(1).startswith(marker):
                self.index += 1
                break
            body.append(line)
            self.index += 1
        # An unclosed fence runs to end of document, which is what a Markdown
        # renderer does too.

        self.emit(BlockType.CODE, body)

    def take_while(self, block_type: BlockType, predicate) -> None:
        """Consume consecutive lines matching ``predicate`` as one block."""
        body: list[str] = []
        while self.index < len(self.lines) and predicate(self.lines[self.index]):
            body.append(self.lines[self.index])
            self.index += 1
        self.emit(block_type, body)

    def take_list(self) -> None:
        """Consume a list, including wrapped continuation lines.

        A list ends at a blank line or at something that is clearly a
        different block. Indented continuation lines belong to the item above
        them, so they are absorbed rather than starting a paragraph.
        """
        body: list[str] = []
        while self.index < len(self.lines):
            line = self.lines[self.index]
            if not line.strip():
                break
            is_item = LIST_ITEM.match(line)
            is_continuation = line.startswith((" ", "\t")) and bool(body)
            if not (is_item or is_continuation):
                break
            body.append(line)
            self.index += 1
        self.emit(BlockType.LIST, body)

    def take_paragraph(self) -> None:
        """Consume lines up to a blank line or the start of another block."""
        body: list[str] = []
        while self.index < len(self.lines):
            line = self.lines[self.index]
            if not line.strip():
                break
            if HEADING.match(line) or FENCE.match(line) or LIST_ITEM.match(line):
                break
            if line.lstrip().startswith(("|", ">")):
                break
            body.append(line)
            self.index += 1
        self.emit(BlockType.PARAGRAPH, body)
