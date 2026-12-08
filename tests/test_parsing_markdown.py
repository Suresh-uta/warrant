"""Tests for the Markdown parser.

The job of these tests is to pin the parser's contract: reading order,
heading ancestry, and — most importantly — that atomic blocks come out whole.
"""

import pytest

from warrant.documents import BlockType
from warrant.parsing import MarkdownParser, ParseError, parser_for


def parse(markdown: str):
    return MarkdownParser().parse(markdown.encode("utf-8"))


def types_of(blocks):
    return [b.type for b in blocks]


# --- headings and ancestry -------------------------------------------------


def test_heading_carries_its_ancestors_but_not_itself():
    blocks = parse("# Refunds\n\n## Approval limits\n\nSome text.\n")
    top, sub, para = blocks

    assert top.type is BlockType.HEADING
    assert top.heading_path == ()  # top level has no ancestors
    assert sub.heading_path == ("Refunds",)  # its parent, not itself
    assert para.heading_path == ("Refunds", "Approval limits")


def test_a_sibling_heading_replaces_rather_than_nests():
    blocks = parse("# A\n\n## A1\n\n## A2\n\ntext\n")
    assert blocks[-1].heading_path == ("A", "A2")


def test_returning_to_a_shallower_level_truncates_the_path():
    blocks = parse("# A\n\n## A1\n\n### A1a\n\n# B\n\ntext\n")
    assert blocks[-1].heading_path == ("B",)


def test_sibling_headings_do_not_nest_when_there_is_no_top_level():
    """Regression: a document starting at ## had its second ## nest under
    the first, because the heading stack was indexed by push order while
    being truncated by heading level. Those agree only for documents that
    start at # and never skip a level."""
    blocks = parse("## Approval limits\n\ntext A\n\n## Exceptions\n\ntext B\n")
    paragraphs = [b for b in blocks if b.type is BlockType.PARAGRAPH]

    assert paragraphs[0].heading_path == ("Approval limits",)
    assert paragraphs[1].heading_path == ("Exceptions",)  # sibling, not child


def test_a_skipped_heading_level_does_not_leave_a_stale_ancestor():
    """An h3 directly under an h1 is common in real documents."""
    blocks = parse("# A\n\n### Deep\n\ntext\n")
    assert blocks[-1].heading_path == ("A", "Deep")


# --- atomic blocks survive -------------------------------------------------


def test_a_table_is_one_block_and_is_atomic():
    """The refund-table failure, as a test."""
    blocks = parse(
        "## Approval limits\n\n"
        "| Amount    | Who approves |\n"
        "|-----------|--------------|\n"
        "| Under 100 | Anyone       |\n"
        "| Over 500  | Manager      |\n"
    )
    table = next(b for b in blocks if b.type is BlockType.TABLE)

    assert table.is_atomic is True
    # The pairing that matters is still intact, on one line, in one block.
    assert "| Over 500  | Manager      |" in table.text
    assert table.text.count("\n") == 3  # all four rows, one block


def test_code_fences_are_one_atomic_block():
    blocks = parse("```python\nx = 1\ny = 2\n```\n")
    assert len(blocks) == 1
    assert blocks[0].type is BlockType.CODE
    assert blocks[0].is_atomic is True
    assert blocks[0].text == "x = 1\ny = 2"


def test_markdown_inside_a_code_fence_is_not_interpreted():
    """A `#` inside code is a comment; a `|` is not a table."""
    blocks = parse("```\n# not a heading\n| not | a table |\n```\n\nAfter.\n")

    assert types_of(blocks) == [BlockType.CODE, BlockType.PARAGRAPH]
    assert "# not a heading" in blocks[0].text
    assert blocks[1].heading_path == ()  # the fake heading changed nothing


def test_an_unclosed_fence_runs_to_the_end():
    blocks = parse("```\nstill code\nand more\n")
    assert len(blocks) == 1
    assert blocks[0].type is BlockType.CODE


# --- the other block types -------------------------------------------------


def test_blank_lines_separate_paragraphs():
    blocks = parse("First para\nwrapped onto two lines.\n\nSecond para.\n")
    assert types_of(blocks) == [BlockType.PARAGRAPH, BlockType.PARAGRAPH]
    assert blocks[0].text == "First para\nwrapped onto two lines."


def test_a_list_is_one_block_including_wrapped_lines():
    blocks = parse("- first\n- second\n  continued here\n- third\n")
    assert types_of(blocks) == [BlockType.LIST]
    assert "continued here" in blocks[0].text


@pytest.mark.parametrize("marker", ["-", "*", "+", "1.", "2)"])
def test_list_markers(marker):
    assert types_of(parse(f"{marker} an item\n")) == [BlockType.LIST]


def test_blockquotes_are_their_own_type():
    assert types_of(parse("> quoted\n> more\n")) == [BlockType.QUOTE]


def test_a_paragraph_ends_when_another_block_starts_without_a_blank_line():
    blocks = parse("Some prose\n| a | table |\n")
    assert types_of(blocks) == [BlockType.PARAGRAPH, BlockType.TABLE]


# --- ordering and ids ------------------------------------------------------


def test_order_is_sequential_and_matches_position():
    blocks = parse("# A\n\npara\n\n- item\n\n> quote\n")
    assert [b.order for b in blocks] == [0, 1, 2, 3]
    assert [b.block_id for b in blocks] == [
        "blk_0000",
        "blk_0001",
        "blk_0002",
        "blk_0003",
    ]


def test_markdown_has_no_pages():
    assert all(b.page is None for b in parse("# A\n\ntext\n"))


def test_empty_input_produces_no_blocks():
    assert parse("") == []
    assert parse("\n\n   \n") == []


def test_windows_line_endings_are_handled():
    blocks = parse("# A\r\n\r\ntext\r\n")
    assert types_of(blocks) == [BlockType.HEADING, BlockType.PARAGRAPH]
    assert blocks[0].text == "A"


# --- the registry ----------------------------------------------------------


def test_parser_is_found_by_extension_and_media_type():
    assert isinstance(parser_for(extension=".md"), MarkdownParser)
    assert isinstance(parser_for(media_type="text/markdown"), MarkdownParser)
    assert isinstance(
        parser_for(media_type="text/markdown; charset=utf-8"), MarkdownParser
    )


def test_an_unsupported_format_raises_rather_than_guessing():
    """Treating a spreadsheet as text would index the noise of its container."""
    with pytest.raises(ParseError, match="no parser"):
        parser_for(extension=".xlsx")


# --- end to end ------------------------------------------------------------


def test_a_realistic_document_parses_into_the_expected_shape():
    blocks = parse(
        "# Refund Policy\n"
        "\n"
        "Applies to all customer refunds.\n"
        "\n"
        "## Approval limits\n"
        "\n"
        "| Amount    | Who approves |\n"
        "|-----------|--------------|\n"
        "| Over 500  | Manager      |\n"
        "\n"
        "## Exceptions\n"
        "\n"
        "- Damaged goods\n"
        "- Duplicate charges\n"
    )

    assert [(b.type, b.section) for b in blocks] == [
        (BlockType.HEADING, ""),
        (BlockType.PARAGRAPH, "Refund Policy"),
        (BlockType.HEADING, "Refund Policy"),
        (BlockType.TABLE, "Refund Policy > Approval limits"),
        (BlockType.HEADING, "Refund Policy"),
        (BlockType.LIST, "Refund Policy > Exceptions"),
    ]
