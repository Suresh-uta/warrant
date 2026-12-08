"""Tests for the PDF parser.

PDF is the only format here whose structure is inferred rather than read, so
these tests pin down both what is detected and — just as deliberately — what
is not. A test asserting that Title Case headings are *missed* looks odd
until you remember that the alternative is a false heading, which silently
reassigns the section of every block beneath it.
"""

import pytest

from tests.support.pdfbuild import make_pdf
from warrant.documents import BlockType
from warrant.parsing import ParseError, PdfParser, parser_for


def parse(pages: list[list[str]]):
    return PdfParser().parse(make_pdf(pages))


def types_of(blocks):
    return [b.type for b in blocks]


# --- the thing PDFs uniquely give us --------------------------------------


def test_every_block_records_its_page():
    """The reason a PDF citation can say "p. 2" when Markdown cannot."""
    blocks = parse([["FIRST PAGE", "Some content here."], ["SECOND PAGE", "More."]])
    assert {b.page for b in blocks} == {1, 2}
    assert [b.page for b in blocks] == sorted(b.page for b in blocks)


# --- repeated furniture ----------------------------------------------------


def test_a_running_footer_is_removed_from_every_page():
    """Left alone it lands in every chunk and dilutes every embedding."""
    blocks = parse(
        [
            ["Content of page one.", "Confidential - Internal"],
            ["Content of page two.", "Confidential - Internal"],
            ["Content of page three.", "Confidential - Internal"],
        ]
    )
    assert all("Confidential" not in b.text for b in blocks)
    assert len(blocks) == 3


def test_page_numbers_are_recognised_as_the_same_furniture():
    """ "Page 1 of 3" and "Page 2 of 3" differ textually and are one header."""
    blocks = parse(
        [
            ["Page 1 of 3", "Body one."],
            ["Page 2 of 3", "Body two."],
            ["Page 3 of 3", "Body three."],
        ]
    )
    assert all("Page" not in b.text for b in blocks)


def test_a_single_page_document_keeps_everything():
    """With one page there is no repetition, so nothing is furniture."""
    blocks = parse([["Confidential - Internal", "The only content."]])
    assert any("Confidential" in b.text for b in blocks)


def test_body_text_that_merely_repeats_is_not_removed():
    """Only the first and last two lines of a page are candidates, so a
    sentence genuinely in the body survives however often it recurs."""
    repeated = "This sentence appears in the middle of every page."
    blocks = parse(
        [
            [f"TOP {n}", "Lead in.", repeated, "Filler line.", "Tail two.", f"END {n}"]
            for n in ("ONE", "TWO", "THREE")
        ]
    )
    assert sum(repeated in b.text for b in blocks) == 3


# --- headings that are detected -------------------------------------------


def test_numbered_headings_give_their_nesting_depth():
    blocks = parse(
        [
            [
                "1. Refunds",
                "Intro text here.",
                "1.2 Approval limits",
                "Manager approves large refunds.",
            ]
        ]
    )
    last = blocks[-1]
    assert last.heading_path == ("1. Refunds", "1.2 Approval limits")


def test_an_all_caps_line_is_a_top_level_heading():
    blocks = parse([["REFUND POLICY", "Applies to all refunds."]])
    assert blocks[0].type is BlockType.HEADING
    assert blocks[1].heading_path == ("REFUND POLICY",)


def test_a_long_all_caps_line_is_not_treated_as_a_heading():
    shouting = " ".join(["WORD"] * 20)
    assert types_of(parse([[shouting]])) == [BlockType.PARAGRAPH]


# --- headings that are deliberately missed --------------------------------


def test_title_case_headings_are_left_as_paragraphs():
    """Detecting these properly needs font size. Guessing from capitalisation
    turns short sentence fragments into headings, and a false heading
    reassigns the section of everything beneath it."""
    blocks = parse([["Approval Limits", "Manager approves large refunds."]])
    assert types_of(blocks) == [BlockType.PARAGRAPH]


# --- paragraphs ------------------------------------------------------------


def test_wrapped_lines_are_joined_into_one_paragraph():
    blocks = parse([["Refunds are processed within five", "working days of approval."]])
    assert len(blocks) == 1
    assert (
        blocks[0].text == "Refunds are processed within five working days of approval."
    )


def test_a_sentence_ending_closes_the_paragraph():
    blocks = parse([["First sentence here.", "Second paragraph starts."]])
    assert len(blocks) == 2


# --- tables, with their caveats -------------------------------------------


def test_aligned_columns_are_kept_together_as_one_atomic_block():
    blocks = parse(
        [
            [
                "1. Limits",
                "Amount       Who approves",
                "Under 100    Anyone",
                "Over 500     Manager",
            ]
        ]
    )
    table = next(b for b in blocks if b.type is BlockType.TABLE)
    assert table.is_atomic is True
    assert "Over 500     Manager" in table.text
    assert table.text.count("\n") == 2


def test_one_spaced_line_alone_is_not_a_table():
    """A single aligned line is a coincidence; a run of them is a table."""
    blocks = parse([["Amount       Who approves", "Then ordinary prose follows."]])
    assert BlockType.TABLE not in types_of(blocks)


def test_prose_ending_in_punctuation_is_never_tabular():
    """Justified text can keep multi-space gaps after extraction."""
    blocks = parse(
        [["A sentence  with odd  spacing.", "Another sentence  like  this."]]
    )
    assert BlockType.TABLE not in types_of(blocks)


# --- failures --------------------------------------------------------------


def test_a_pdf_with_no_extractable_text_is_rejected():
    """A scan is an image. Indexing it silently produces an empty document
    that looks successfully ingested."""
    with pytest.raises(ParseError, match="needs OCR"):
        PdfParser().parse(make_pdf([[]]), source_uri="file://scan.pdf")


def test_a_file_that_is_not_a_pdf_raises():
    with pytest.raises(ParseError):
        PdfParser().parse(b"not a pdf at all", source_uri="file://x.pdf")


def test_the_registry_finds_it():
    assert isinstance(parser_for(extension=".pdf"), PdfParser)
    assert isinstance(parser_for(media_type="application/pdf"), PdfParser)
