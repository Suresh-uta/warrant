"""Tests for the DOCX parser."""

from io import BytesIO

import docx
import pytest

from warrant.documents import BlockType
from warrant.parsing import DocxParser, ParseError, parser_for


def build(fill) -> bytes:
    document = docx.Document()
    fill(document)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def parse(fill):
    return DocxParser().parse(build(fill))


def types_of(blocks):
    return [b.type for b in blocks]


# --- reading order, which is the whole difficulty -------------------------


def test_a_table_stays_between_the_sections_it_sits_between():
    """python-docx exposes paragraphs and tables as separate lists. Reading
    them in that order puts every table after every paragraph, which detaches
    an approval table from the section explaining it."""

    def fill(document):
        document.add_heading("Approval limits", level=1)
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "Over 500", "Manager"
        document.add_heading("Exceptions", level=1)
        document.add_paragraph("Damaged goods are refunded in full.")

    assert types_of(parse(fill)) == [
        BlockType.HEADING,
        BlockType.TABLE,
        BlockType.HEADING,
        BlockType.PARAGRAPH,
    ]


def test_order_is_sequential():
    def fill(document):
        document.add_heading("A", level=1)
        document.add_paragraph("one")
        document.add_paragraph("two")

    assert [b.order for b in parse(fill)] == [0, 1, 2]


# --- structure from styles ------------------------------------------------


def test_heading_levels_come_from_the_style_name():
    def fill(document):
        document.add_heading("Refund Policy", level=1)
        document.add_heading("Approval limits", level=2)
        document.add_paragraph("Manager approves.")

    blocks = parse(fill)
    assert blocks[0].heading_path == ()
    assert blocks[1].heading_path == ("Refund Policy",)
    assert blocks[2].heading_path == ("Refund Policy", "Approval limits")


def test_a_title_counts_as_the_top_level():
    """Otherwise every section of a titled document is parentless."""

    def fill(document):
        document.add_heading("Employee Handbook", level=0)  # Word's "Title"
        document.add_heading("Leave", level=1)
        document.add_paragraph("Request it in advance.")

    assert parse(fill)[-1].heading_path == ("Employee Handbook", "Leave")


def test_sibling_headings_do_not_nest():
    def fill(document):
        document.add_heading("A", level=2)
        document.add_paragraph("under a")
        document.add_heading("B", level=2)
        document.add_paragraph("under b")

    blocks = parse(fill)
    paragraphs = [b for b in blocks if b.type is BlockType.PARAGRAPH]
    assert paragraphs[0].heading_path == ("A",)
    assert paragraphs[1].heading_path == ("B",)


def test_consecutive_list_items_become_one_block():
    def fill(document):
        document.add_paragraph("Damaged goods", style="List Bullet")
        document.add_paragraph("Duplicate charges", style="List Bullet")
        document.add_paragraph("Not a list item.")

    blocks = parse(fill)
    assert types_of(blocks) == [BlockType.LIST, BlockType.PARAGRAPH]
    assert blocks[0].text == "Damaged goods\nDuplicate charges"


def test_quote_styles_are_recognised():
    def fill(document):
        document.add_paragraph("As stated elsewhere.", style="Quote")

    assert types_of(parse(fill)) == [BlockType.QUOTE]


# --- tables ----------------------------------------------------------------


def test_a_table_is_atomic_with_one_row_per_line():
    def fill(document):
        table = document.add_table(rows=3, cols=2)
        for row, (left, right) in enumerate(
            [
                ("Amount", "Who approves"),
                ("Under 100", "Anyone"),
                ("Over 500", "Manager"),
            ]
        ):
            table.cell(row, 0).text, table.cell(row, 1).text = left, right

    block = parse(fill)[0]
    assert block.type is BlockType.TABLE
    assert block.is_atomic is True
    assert "| Over 500 | Manager |" in block.text
    assert block.text.count("\n") == 2  # three rows, one block


# --- limitations, asserted so they stay deliberate ------------------------


def test_docx_blocks_have_no_page_numbers():
    """A DOCX has no pages until something renders it. Citations locate a
    section instead, rather than guessing at a page and being precisely wrong."""

    def fill(document):
        document.add_heading("A", level=1)
        document.add_paragraph("text")

    assert all(b.page is None for b in parse(fill))


# --- edges -----------------------------------------------------------------


def test_blank_paragraphs_are_dropped():
    def fill(document):
        document.add_paragraph("")
        document.add_paragraph("   ")
        document.add_paragraph("real content")

    assert len(parse(fill)) == 1


def test_an_empty_document_produces_no_blocks():
    assert parse(lambda document: None) == []


def test_a_file_that_is_not_a_docx_raises():
    with pytest.raises(ParseError, match="could not read"):
        DocxParser().parse(b"this is not a zip archive", source_uri="file://x.docx")


def test_the_registry_finds_it_by_extension_and_media_type():
    assert isinstance(parser_for(extension=".docx"), DocxParser)
    assert isinstance(
        parser_for(
            media_type=(
                "application/vnd.openxmlformats-officedocument"
                ".wordprocessingml.document"
            )
        ),
        DocxParser,
    )
