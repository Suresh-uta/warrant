"""Tests for structure-aware chunking.

An ApproximateCounter with a fixed ratio is used throughout so chunk
boundaries are deterministic and assertable. The real tokenizer is exercised
separately in ``test_tokens.py``; what matters here is *where the cuts land*,
not how precisely tokens are counted.
"""

from warrant.authz import DocumentACL
from warrant.chunking import StructuralChunker, section_key
from warrant.documents import (
    Block,
    BlockType,
    Document,
    chunks_for,
    content_hash_of,
    make_document_id,
)
from warrant.parsing import MarkdownParser
from warrant.tokens import ApproximateCounter


def chunker(target: int = 50, maximum: int | None = None) -> StructuralChunker:
    return StructuralChunker(
        target_tokens=target,
        max_tokens=maximum if maximum is not None else target * 2,
        counter=ApproximateCounter(),
    )


def md(text: str) -> list[Block]:
    return MarkdownParser().parse(text.encode())


# --- rule 1: sections are never merged ------------------------------------


def test_a_chunk_never_spans_two_sections():
    """Half refund limits and half exceptions answers neither question."""
    drafts = chunker().chunk(
        md("## Approval limits\n\nShort.\n\n## Exceptions\n\nAlso short.\n")
    )
    assert len(drafts) == 2
    assert drafts[0].heading_path == ("Approval limits",)
    assert drafts[1].heading_path == ("Exceptions",)


def test_small_sections_are_not_packed_together():
    """Even well under target, a section boundary still closes the chunk."""
    drafts = chunker(target=10_000).chunk(md("# A\n\nx\n\n# B\n\ny\n"))
    assert len(drafts) == 2


# --- rule 3: a heading stays with what it introduces -----------------------


def test_a_heading_is_filed_with_its_own_content():
    drafts = chunker().chunk(md("## Approval limits\n\nManager approves.\n"))
    assert len(drafts) == 1
    assert "Approval limits" in drafts[0].text
    assert "Manager approves." in drafts[0].text


def test_section_key_puts_a_heading_in_the_section_it_opens():
    heading = Block(
        "b0",
        BlockType.HEADING,
        "Approval limits",
        order=0,
        heading_path=("Refund Policy",),
    )
    body = Block(
        "b1",
        BlockType.PARAGRAPH,
        "text",
        order=1,
        heading_path=("Refund Policy", "Approval limits"),
    )
    assert section_key(heading) == section_key(body)


def test_a_chunk_is_filed_under_the_section_not_its_parent():
    drafts = chunker().chunk(md("# Refund Policy\n\n## Approval limits\n\nText.\n"))
    assert drafts[-1].heading_path == ("Refund Policy", "Approval limits")


# --- rule 2: atomic blocks are never split ---------------------------------


def test_an_oversized_table_is_kept_whole():
    """The refund-table failure. A large chunk beats a severed table."""
    rows = "\n".join(f"| row {i} | approver {i} |" for i in range(80))
    drafts = chunker(target=20, maximum=30).chunk(md(f"## Limits\n\n{rows}\n"))

    tables = [d for d in drafts if "row 79" in d.text]
    assert len(tables) == 1
    assert "row 0" in tables[0].text  # first and last row in the same chunk
    assert tables[0].text.count("\n") == 79


def test_an_oversized_code_block_is_kept_whole():
    body = "\n".join(f"line_{i} = {i}" for i in range(60))
    drafts = chunker(target=20, maximum=30).chunk(md(f"```\n{body}\n```\n"))
    code = [d for d in drafts if "line_59" in d.text]
    assert len(code) == 1
    assert "line_0" in code[0].text


# --- rule 4: packing and splitting -----------------------------------------


def test_small_blocks_in_one_section_are_packed_together():
    drafts = chunker(target=10_000).chunk(
        md("## S\n\nOne.\n\nTwo.\n\nThree.\n\nFour.\n")
    )
    assert len(drafts) == 1
    assert all(w in drafts[0].text for w in ("One.", "Two.", "Three.", "Four."))


def test_packing_stops_at_the_target():
    paragraphs = "\n\n".join("word " * 30 for _ in range(6))
    drafts = chunker(target=40, maximum=10_000).chunk(md(f"## S\n\n{paragraphs}\n"))
    assert len(drafts) > 1


def test_an_oversized_paragraph_is_split_at_sentence_ends():
    sentences = " ".join(f"Sentence number {i} says something." for i in range(40))
    drafts = chunker(target=30, maximum=40).chunk(md(f"## S\n\n{sentences}\n"))

    assert len(drafts) > 1
    # Every piece ends at a sentence boundary, not mid-clause.
    bodies = [d.text for d in drafts if "Sentence number" in d.text]
    assert all(b.rstrip().endswith(".") for b in bodies)


def test_a_single_huge_sentence_is_left_intact():
    """An oversized chunk is a cost; a severed sentence is a wrong answer."""
    one = "word " * 400
    drafts = chunker(target=20, maximum=30).chunk(md(f"## S\n\n{one}\n"))
    assert len([d for d in drafts if "word" in d.text]) == 1


# --- provenance carried down ----------------------------------------------


def test_block_ids_are_recorded_on_the_chunk():
    drafts = chunker(target=10_000).chunk(md("## S\n\nOne.\n\nTwo.\n"))
    assert drafts[0].block_ids == ("blk_0000", "blk_0001", "blk_0002")


def test_page_range_spans_the_blocks_in_the_chunk():
    blocks = [
        Block("b0", BlockType.PARAGRAPH, "a", order=0, page=4),
        Block("b1", BlockType.PARAGRAPH, "b", order=1, page=5),
    ]
    draft = chunker(target=10_000).chunk(blocks)[0]
    assert (draft.page_start, draft.page_end) == (4, 5)


def test_pageless_formats_leave_the_range_unset():
    draft = chunker().chunk(md("## S\n\ntext\n"))[0]
    assert draft.page_start is None and draft.page_end is None


def test_blank_blocks_are_dropped():
    blocks = [
        Block("b0", BlockType.PARAGRAPH, "   ", order=0),
        Block("b1", BlockType.PARAGRAPH, "real", order=1),
    ]
    drafts = chunker().chunk(blocks)
    assert len(drafts) == 1 and drafts[0].text == "real"


def test_blocks_are_chunked_in_reading_order_regardless_of_input_order():
    blocks = [
        Block("b1", BlockType.PARAGRAPH, "second", order=1),
        Block("b0", BlockType.PARAGRAPH, "first", order=0),
    ]
    draft = chunker(target=10_000).chunk(blocks)[0]
    assert draft.text == "first\n\nsecond"


def test_no_blocks_produces_no_chunks():
    assert chunker().chunk([]) == []


# --- end to end: parse, chunk, stamp --------------------------------------


def test_parse_chunk_and_stamp_produces_indexable_chunks():
    source = (
        "# Refund Policy\n\n"
        "Applies to all customer refunds.\n\n"
        "## Approval limits\n\n"
        "| Amount    | Who approves |\n"
        "|-----------|--------------|\n"
        "| Over 500  | Manager      |\n\n"
        "## Exceptions\n\n"
        "- Damaged goods\n"
    )
    document = Document(
        document_id=make_document_id("s3", "s3://docs/refunds.md"),
        version=1,
        source_type="s3",
        source_uri="s3://docs/refunds.md",
        acl=DocumentACL.build(["finance"], min_clearance=3),
        content_hash=content_hash_of(source.encode()),
        title="Refund Policy",
    )

    drafts = chunker(target=10_000).chunk(md(source))
    chunks = chunks_for(document, drafts)

    assert [c.heading_path for c in chunks] == [
        ("Refund Policy",),
        ("Refund Policy", "Approval limits"),
        ("Refund Policy", "Exceptions"),
    ]
    # Every chunk carries the document's access rule, and none is live yet.
    assert all(c.min_clearance == 3 for c in chunks)
    assert all(c.allowed_groups == frozenset({"finance"}) for c in chunks)
    assert all(c.state == "pending" for c in chunks)
    # The table survived into a chunk that can be cited.
    table_chunk = chunks[1]
    assert "| Over 500  | Manager      |" in table_chunk.text
    # The document's H1 is also its title, so it is not repeated.
    assert table_chunk.citation("Refund Policy") == ("Refund Policy § Approval limits")
