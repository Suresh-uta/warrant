"""Structure-aware chunking.

Parsing established where a document's boundaries are. Chunking's job is to
respect them.

The rules, in priority order:

1. **Never cross a section boundary.** A chunk that is half refund limits and
   half exceptions answers neither question well.
2. **Never split an atomic block.** A table or code block is emitted whole
   even when that pushes a chunk over budget. Half a table still reads as a
   whole table and is wrong, which is worse than a chunk being large.
3. **Keep a heading with what it introduces.** A chunk containing only the
   words "Approval limits" is noise in the index.
4. **Otherwise pack up to a target size**, and split an oversized paragraph at
   sentence ends.

No overlap. Fixed-size chunkers overlap neighbouring chunks so that a sentence
cut in half appears intact in at least one of them — but cutting at block
boundaries means no sentence is ever cut, so overlap would only duplicate
content, inflate the index, and surface the same passage twice at rerank.
"""

import re

from ..documents import Block, BlockType, ChunkDraft
from ..tokens import TokenCounter, default_counter

#: Sentence end followed by whitespace. Deliberately simple: this only runs on
#: a paragraph already too large to keep whole, where the cost of splitting at
#: a slightly wrong place is low. A full sentence segmenter is not worth a
#: dependency for that.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def section_key(block: Block) -> tuple[str, ...]:
    """The section a block belongs to.

    A heading's own ``heading_path`` holds its *ancestors*, so a heading and
    the text beneath it have different paths — ``("Refund Policy",)`` for the
    heading "Approval limits", and ``("Refund Policy", "Approval limits")``
    for the paragraph under it.

    Grouping on the path alone would therefore split every heading away from
    its own content. Treating a heading as belonging to the section it *opens*
    puts them back together, and makes "has the section changed?" a plain
    equality check.
    """
    if block.type is BlockType.HEADING:
        return (*block.heading_path, block.text)
    return block.heading_path


class StructuralChunker:
    """Groups blocks into chunks along the document's own structure.

    Args:
        target_tokens: Soft budget. A chunk is closed once adding the next
            block would exceed this.
        max_tokens: The point at which a single non-atomic block is split
            internally rather than emitted whole. Atomic blocks ignore this —
            see rule 2.
        counter: How tokens are counted. Injected so the tokenizer can be
            matched to the embedding model once one is chosen.
    """

    def __init__(
        self,
        target_tokens: int = 512,
        max_tokens: int = 1024,
        counter: TokenCounter | None = None,
    ) -> None:
        if target_tokens < 1:
            raise ValueError("target_tokens must be positive")
        if max_tokens < target_tokens:
            raise ValueError("max_tokens must be at least target_tokens")
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.counter = counter or default_counter()

    # -- public ------------------------------------------------------------

    def chunk(self, blocks: list[Block]) -> list[ChunkDraft]:
        """Group blocks into drafts, in reading order."""
        drafts: list[ChunkDraft] = []
        pending: list[Block] = []
        pending_tokens = 0

        def flush() -> None:
            nonlocal pending, pending_tokens
            if pending:
                # A section containing only its own heading carries no
                # content — the heading already reaches search through every
                # child section's path. Emitting it produces a two-word chunk
                # that BM25's length normalisation then ranks above the chunk
                # holding the actual answer.
                if not all(b.type is BlockType.HEADING for b in pending):
                    drafts.append(self._draft(pending))
                pending = []
                pending_tokens = 0

        for block in sorted(blocks, key=lambda b: b.order):
            if not block.text.strip():
                continue

            # Rule 1: a new section always starts a new chunk.
            if pending and section_key(block) != section_key(pending[0]):
                flush()

            size = self.counter.count(block.text)

            # Rule 4: an oversized paragraph is split; an oversized atomic
            # block (rule 2) falls through and is emitted whole.
            if size > self.max_tokens and not block.is_atomic:
                flush()
                for piece in self._split_oversized(block):
                    drafts.append(self._draft([block], text_override=piece))
                continue

            if pending and pending_tokens + size > self.target_tokens:
                flush()

            pending.append(block)
            pending_tokens += size

        flush()
        if not drafts and blocks:
            # A document that is nothing but headings still has to produce
            # something, or it would ingest to zero chunks and look like a
            # parse failure.
            drafts = [self._draft([block]) for block in blocks if block.text.strip()]
        return drafts

    # -- internals ---------------------------------------------------------

    def _split_oversized(self, block: Block) -> list[str]:
        """Split one too-large block at sentence ends, packing to target size."""
        pieces: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for sentence in SENTENCE_END.split(block.text):
            if not sentence.strip():
                continue
            size = self.counter.count(sentence)
            if current and current_tokens + size > self.target_tokens:
                pieces.append(" ".join(current))
                current, current_tokens = [], 0
            current.append(sentence.strip())
            current_tokens += size

        if current:
            pieces.append(" ".join(current))
        # A single sentence longer than the budget is left intact rather than
        # cut mid-clause: an oversized chunk is a cost, a severed sentence is
        # a wrong answer.
        return pieces or [block.text]

    def _draft(
        self, blocks: list[Block], text_override: str | None = None
    ) -> ChunkDraft:
        """Build a draft from the blocks that will make up one chunk.

        The heading path comes from ``section_key``, so a chunk that opens
        with a heading is filed under the section that heading introduces
        rather than under its parent.
        """
        pages = [b.page for b in blocks if b.page is not None]
        return ChunkDraft(
            text=text_override
            if text_override is not None
            else "\n\n".join(b.text for b in blocks),
            heading_path=section_key(blocks[0]),
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
            block_ids=tuple(b.block_id for b in blocks),
        )
