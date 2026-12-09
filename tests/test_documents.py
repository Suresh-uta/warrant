"""Tests for the document model.

These are shape tests, not logic tests — the module has almost no logic. What
they pin down is the handful of properties the rest of the pipeline will
assume: that ids are stable, that hashes separate content from access, that a
chunk's copied access rule still answers to ``authorize``, and that structure
survives from block to chunk.
"""

from datetime import date

import pytest

from warrant.authz import DocumentACL, Principal, authorize
from warrant.documents import (
    Block,
    BlockType,
    Chunk,
    ChunkState,
    Document,
    chunks_for,
    content_hash_of,
    make_document_id,
)


def a_document(**overrides) -> Document:
    defaults = dict(
        document_id=make_document_id("s3", "s3://docs/refunds.pdf"),
        version=1,
        source_type="s3",
        source_uri="s3://docs/refunds.pdf",
        acl=DocumentACL.build(["finance"], min_clearance=3),
        content_hash=content_hash_of(b"hello"),
        title="Refund Policy",
    )
    return Document(**{**defaults, **overrides})


# --- identity --------------------------------------------------------------


def test_document_id_is_stable_across_calls():
    """Re-ingesting the same source must resolve to the same document."""
    assert make_document_id("s3", "s3://a/b.pdf") == make_document_id(
        "s3", "s3://a/b.pdf"
    )


def test_document_id_differs_by_uri_and_by_source_type():
    assert make_document_id("s3", "s3://a/b.pdf") != make_document_id(
        "s3", "s3://a/c.pdf"
    )
    assert make_document_id("s3", "s3://a/b.pdf") != make_document_id(
        "wiki", "s3://a/b.pdf"
    )


def test_document_id_requires_both_parts():
    with pytest.raises(ValueError):
        make_document_id("", "s3://a/b.pdf")


# --- hashes separate content from access -----------------------------------


def test_acl_hash_changes_when_the_rule_changes():
    before = a_document()
    after = a_document(acl=DocumentACL.build(["finance", "legal"], min_clearance=3))
    assert before.acl_hash != after.acl_hash


def test_acl_hash_is_unchanged_by_group_ordering():
    """Reordering the group list is not a change and must not look like one."""
    one = a_document(acl=DocumentACL.build(["finance", "legal"]))
    two = a_document(acl=DocumentACL.build(["legal", "finance"]))
    assert one.acl_hash == two.acl_hash


def test_content_and_acl_hashes_are_independent():
    """An edit to the text must not disturb the ACL hash, and vice versa."""
    base = a_document()
    edited_text = a_document(content_hash=content_hash_of(b"different"))
    edited_rule = a_document(acl=DocumentACL.build(["legal"]))

    assert edited_text.acl_hash == base.acl_hash
    assert edited_text.content_hash != base.content_hash
    assert edited_rule.content_hash == base.content_hash
    assert edited_rule.acl_hash != base.acl_hash


def test_version_starts_at_one():
    with pytest.raises(ValueError):
        a_document(version=0)


# --- staleness is computed, never inferred ---------------------------------


def test_expiry_is_compared_not_guessed():
    doc = a_document(expiry_date=date(2020, 1, 1))
    assert doc.is_expired(on=date(2026, 1, 1)) is True
    assert doc.is_expired(on=date(2019, 1, 1)) is False


def test_document_without_expiry_never_expires():
    assert a_document().is_expired(on=date(2099, 1, 1)) is False


# --- blocks keep structure -------------------------------------------------


def test_tables_and_code_are_atomic():
    """A chunker must not split these; half a table reads as whole and is wrong."""
    table = Block("b1", BlockType.TABLE, "| amount | approver |", order=0)
    prose = Block("b2", BlockType.PARAGRAPH, "Refunds are processed...", order=1)
    assert table.is_atomic is True
    assert prose.is_atomic is False


def test_block_section_renders_the_heading_path():
    block = Block(
        "b1",
        BlockType.PARAGRAPH,
        "...",
        order=0,
        heading_path=("Refunds", "Approval limits"),
    )
    assert block.section == "Refunds > Approval limits"


# --- chunks carry the access rule -----------------------------------------


def a_chunk(**overrides) -> Chunk:
    defaults = dict(
        chunk_id="c1",
        document_id="doc_x",
        document_version=1,
        ordinal=0,
        text="Refunds over 500 require manager approval.",
        min_clearance=3,
        allowed_groups=frozenset({"finance"}),
    )
    return Chunk(**{**defaults, **overrides})


def test_chunk_acl_round_trips_through_authorize():
    """A chunk's copied rule must still answer the real policy."""
    chunk = a_chunk()
    permitted = Principal.build("u@example.test", groups=["finance"], clearance=5)
    refused = Principal.build("v@example.test", groups=["engineering"], clearance=99)

    assert authorize(permitted, chunk.acl).allowed is True
    assert authorize(refused, chunk.acl).allowed is False


def test_chunks_inherit_the_documents_rule():
    doc = a_document(acl=DocumentACL.build(["legal"], min_clearance=7))
    stamped = chunks_for(doc, [a_chunk(min_clearance=None, allowed_groups=frozenset())])

    assert stamped[0].min_clearance == 7
    assert stamped[0].allowed_groups == frozenset({"legal"})
    assert stamped[0].document_id == doc.document_id
    assert stamped[0].document_version == doc.version
    assert stamped[0].state is ChunkState.PENDING


def test_chunks_are_written_pending_not_active():
    """New chunks must be invisible to search until explicitly activated."""
    stamped = chunks_for(a_document(), [a_chunk(), a_chunk()])
    assert all(c.state is ChunkState.PENDING for c in stamped)
    assert [c.ordinal for c in stamped] == [0, 1]


# --- search text vs quotable text -----------------------------------------


def test_context_is_prepended_for_search_only():
    """Generated context helps a chunk be found; the text is what gets quoted."""
    plain = a_chunk()
    enriched = a_chunk(context="From the refund policy's approval limits table.")

    assert plain.searchable_text == plain.text
    assert enriched.searchable_text.startswith("From the refund policy")
    assert enriched.searchable_text.endswith(enriched.text)
    assert enriched.text == plain.text


# --- citations -------------------------------------------------------------


def test_citation_includes_title_section_and_page():
    chunk = a_chunk(heading_path=("Refunds", "Approval limits"), page_start=4)
    assert chunk.citation("Refund Policy") == (
        "Refund Policy § Refunds > Approval limits (p. 4)"
    )


def test_citation_renders_a_page_range_when_a_chunk_spans_pages():
    chunk = a_chunk(page_start=4, page_end=5)
    assert chunk.citation("Refund Policy") == "Refund Policy (pp. 4-5)"


def test_citation_falls_back_to_the_chunk_id():
    """Never return an empty locator — an uncitable chunk is still traceable."""
    assert a_chunk().citation() == "c1"


def test_a_title_repeated_as_the_top_heading_is_not_printed_twice():
    """An H1 and the title are normally the same words."""
    chunk = a_chunk(heading_path=("Refund Policy", "Approval limits"))
    assert chunk.citation("Refund Policy") == "Refund Policy § Approval limits"


def test_a_section_path_that_does_not_start_with_the_title_is_untouched():
    chunk = a_chunk(heading_path=("Refunds", "Approval limits"))
    assert chunk.citation("Refund Policy") == (
        "Refund Policy § Refunds > Approval limits"
    )


def test_a_locator_without_a_title_does_not_open_with_a_section_mark():
    """The mark separates a title from a path; with no title it reads as if
    something went missing."""
    chunk = a_chunk(heading_path=("Refunds", "Approval limits"))
    assert chunk.citation() == "Refunds > Approval limits"
