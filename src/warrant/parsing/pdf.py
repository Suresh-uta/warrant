"""A PDF parser.

The hard one, and the only parser here that *infers* structure rather than
reading it. A PDF has no headings, no paragraphs, and no tables — it has
glyphs at coordinates. Everything this module produces beyond raw text is a
guess, so the guesses are deliberately conservative: a wrong heading corrupts
the section path of every block after it, which is worse than no heading at
all.

What it gets right
------------------
**Page numbers.** The one thing PDFs give freely, and the thing that makes a
citation checkable — *"Refund Policy, p. 4"* rather than *"somewhere in the
refund policy"*. Markdown and DOCX cannot offer this.

**Repeated furniture is removed.** A running header or footer appears on
every page, and left alone it lands in every chunk, where it dilutes
embeddings and clutters quotes. Lines that recur across most pages are
dropped, with digits normalised first so "Page 3 of 12" is recognised as the
same furniture as "Page 4 of 12".

What it gets wrong, on purpose
------------------------------
**Only numbered and ALL-CAPS headings are detected.** Title Case headings are
left as paragraphs. Detecting them properly means reading font size and
weight, which needs a layout-aware extractor; guessing from capitalisation
alone turns every short sentence fragment into a heading, and a false heading
is contagious — everything beneath it inherits the wrong section.

**Tables are detected by column spacing, badly.** This is the honest weak
point. A PDF table is text positioned in columns, and the only signal
available here is runs of whitespace. The heuristic keeps obviously tabular
runs of lines together as one atomic block, which preserves the row-to-value
pairing that matters. It will miss tables with single-space separation and
occasionally group aligned prose.

If tables matter — and for the documents this project exists to serve, they
usually do — this parser is not good enough and a layout-aware extractor
belongs here instead. That is a real gap, stated plainly rather than left for
someone to discover from a wrong answer.
"""

import re
from collections import Counter
from io import BytesIO

from ..documents import Block, BlockType
from .base import HeadingStack, ParseError, Parser

#: ``2.1 Approval limits`` — the digits give the nesting depth directly.
NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+(\S.*)$")

#: Two or more spaces, which in extracted PDF text usually means a column gap.
COLUMN_GAP = re.compile(r"\S {2,}\S")

#: Digits collapsed so "Page 3 of 12" and "Page 4 of 12" compare equal.
DIGITS = re.compile(r"\d+")

#: Punctuation that ends a sentence, so a line ending in one is not a heading
#: and does not continue onto the next line.
SENTENCE_ENDING = (".", "!", "?", ";", ",")

MAX_HEADING_CHARS = 90
MAX_HEADING_WORDS = 12

#: A line needs this many column gaps to look tabular. One, because a
#: two-column table has exactly one gap per row — requiring two would detect
#: only tables of three columns or more.
MIN_COLUMN_GAPS = 1


def heading_level(line: str) -> int | None:
    """The nesting depth of a line read as a heading, or None.

    Conservative by design — see the module docstring. Returns a level only
    for explicit numbering or for a short all-caps line.
    """
    if len(line) > MAX_HEADING_CHARS or line.endswith(SENTENCE_ENDING):
        return None

    numbered = NUMBERED_HEADING.match(line)
    if numbered:
        return min(len(numbered.group(1).split(".")), 6)

    words = line.split()
    if line.isupper() and 0 < len(words) <= MAX_HEADING_WORDS:
        return 1

    return None


def looks_tabular(line: str) -> bool:
    """Whether a line looks like a row of columns.

    Two signals together, because either alone is far too eager. A column gap
    can appear in justified prose where the extractor preserved the spacing,
    so a candidate row must *also* not end in sentence punctuation — table
    cells rarely do and sentences usually do. The caller adds a third
    requirement: at least two such lines in a row.
    """
    stripped = line.strip()
    if not stripped or stripped.endswith(SENTENCE_ENDING):
        return False
    return len(COLUMN_GAP.findall(line)) >= MIN_COLUMN_GAPS


def find_furniture(pages: list[list[str]]) -> set[str]:
    """Normalised lines that recur across pages — headers, footers, stamps.

    Only the first and last few lines of each page are considered. A sentence
    that happens to repeat in the body of a long document is not furniture,
    and dropping it would delete real content.
    """
    if len(pages) < 2:
        return set()

    counts: Counter[str] = Counter()
    for lines in pages:
        edges = lines[:2] + lines[-2:]
        counts.update({DIGITS.sub("#", line) for line in edges if line.strip()})

    threshold = max(2, int(len(pages) * 0.6))
    return {line for line, count in counts.items() if count >= threshold}


class PdfParser(Parser):
    """Extracts text per page and infers what structure it safely can."""

    media_types = frozenset({"application/pdf"})
    extensions = frozenset({".pdf"})
    binary = True

    def parse(self, data: bytes, *, source_uri: str | None = None) -> list[Block]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ParseError(
                "PDF parsing needs pypdf: pip install 'warrant[parsing]'"
            ) from exc

        try:
            reader = PdfReader(BytesIO(data))
            pages = [
                [line.rstrip() for line in (page.extract_text() or "").splitlines()]
                for page in reader.pages
            ]
        except Exception as exc:
            raise ParseError(
                f"could not read {source_uri or 'document'}: {exc}"
            ) from exc

        if not any(any(line.strip() for line in page) for page in pages):
            # A scanned PDF is an image; there is no text to extract and
            # pretending otherwise indexes an empty document that looks fine.
            raise ParseError(
                f"{source_uri or 'document'} contains no extractable text; "
                "it is probably a scan and needs OCR before ingestion"
            )

        return _Reader(pages).run()


class _Reader:
    """Turns per-page lines into blocks."""

    def __init__(self, pages: list[list[str]]) -> None:
        self.pages = pages
        self.furniture = find_furniture(pages)
        self.blocks: list[Block] = []
        self.headings = HeadingStack()

    def run(self) -> list[Block]:
        for number, lines in enumerate(self.pages, start=1):
            self._page([ln for ln in lines if not self._is_furniture(ln)], number)
        return self.blocks

    def _is_furniture(self, line: str) -> bool:
        return DIGITS.sub("#", line) in self.furniture

    def _page(self, lines: list[str], page: int) -> None:
        buffer: list[str] = []
        tabular: list[str] = []

        def flush_prose() -> None:
            if buffer:
                self._emit(BlockType.PARAGRAPH, " ".join(buffer), page)
                buffer.clear()

        def flush_table() -> None:
            # One tabular-looking line is a coincidence; several in a row are
            # a table. Emitting a single line as a table would make ordinary
            # spaced prose atomic for no reason.
            if len(tabular) >= 2:
                self._emit(BlockType.TABLE, "\n".join(tabular), page)
            elif tabular:
                buffer.extend(tabular)
            tabular.clear()

        for raw in lines:
            line = raw.strip()

            if not line:
                flush_table()
                flush_prose()
                continue

            if looks_tabular(raw):
                flush_prose()
                tabular.append(raw.rstrip())
                continue

            flush_table()

            level = heading_level(line)
            if level is not None:
                flush_prose()
                ancestors = self.headings.enter(level, line)
                self._emit(BlockType.HEADING, line, page, heading_path=ancestors)
                continue

            buffer.append(line)
            # A line ending in sentence punctuation ends the paragraph. One
            # that does not is a wrapped line and continues — which is how
            # extracted PDF text represents a paragraph when the extractor
            # gives no blank lines between them.
            if line.endswith(SENTENCE_ENDING[:3]):
                flush_prose()

        flush_table()
        flush_prose()

    def _emit(
        self,
        block_type: BlockType,
        text: str,
        page: int,
        heading_path: tuple[str, ...] | None = None,
    ) -> None:
        if not text.strip():
            return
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
                page=page,
            )
        )
