"""Tests for source connectors."""

import pytest

from warrant.sources import (
    FileSystemSource,
    SourceError,
    acl_from,
    parse_front_matter,
)


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "refunds.md").write_text(
        "---\n"
        "title: Refund Policy\n"
        "allowed_groups: [finance, legal]\n"
        "min_clearance: 3\n"
        "expiry_date: 2026-12-31\n"
        "---\n"
        "\n"
        "# Refund Policy\n"
        "\n"
        "Refunds over 500 require manager approval.\n"
    )
    (tmp_path / "forgotten.md").write_text("# No front matter here\n")
    (tmp_path / "notes.txt").write_text("ignored: wrong extension\n")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "deep.md").write_text(
        "---\nallowed_groups: [support]\n---\n\n# Deep\n"
    )
    return tmp_path


# --- front matter ----------------------------------------------------------


def test_front_matter_is_split_from_the_body():
    fields, body = parse_front_matter("---\ntitle: X\n---\n\n# Heading\n")
    assert fields == {"title": "X"}
    assert body.strip() == "# Heading"


def test_a_document_without_front_matter_is_unchanged():
    fields, body = parse_front_matter("# Just a heading\n")
    assert fields == {}
    assert body == "# Just a heading\n"


def test_front_matter_is_only_recognised_at_the_very_top():
    """A --- rule in the middle of a document is not metadata."""
    text = "# Heading\n\n---\ntitle: not metadata\n---\n"
    fields, body = parse_front_matter(text)
    assert fields == {}
    assert body == text


def test_lists_are_read_bracketed_or_bare():
    assert acl_from({"allowed_groups": "[finance, legal]"}).allowed_groups == frozenset(
        {"finance", "legal"}
    )
    assert acl_from({"allowed_groups": "finance"}).allowed_groups == frozenset(
        {"finance"}
    )


# --- deny by default -------------------------------------------------------


def test_a_document_with_no_groups_is_denied_to_everyone(corpus):
    """Not an error and not public — invisible. Recoverable; the opposite isn't."""
    acl = FileSystemSource(corpus).resolve_acl("file://forgotten.md")
    assert acl.allowed_groups == frozenset()
    assert acl.is_public() is False


def test_public_requires_the_explicit_wildcard():
    assert acl_from({"allowed_groups": "[*]"}).is_public() is True
    assert acl_from({}).is_public() is False


# --- fetching --------------------------------------------------------------


def test_fetch_returns_content_metadata_and_the_rule(corpus):
    document = FileSystemSource(corpus).fetch("file://refunds.md")

    assert document.title == "Refund Policy"
    assert document.acl.allowed_groups == frozenset({"finance", "legal"})
    assert document.acl.min_clearance == 3
    assert document.expiry_date.isoformat() == "2026-12-31"
    assert document.media_type == "text/markdown"
    # Front matter is stripped; it is metadata, not content to be indexed.
    assert b"allowed_groups" not in document.data
    assert b"# Refund Policy" in document.data


def test_a_title_falls_back_to_the_filename(corpus):
    assert FileSystemSource(corpus).fetch("file://forgotten.md").title == "forgotten"


def test_a_bad_date_is_rejected_rather_than_ignored(tmp_path):
    (tmp_path / "bad.md").write_text("---\nexpiry_date: next tuesday\n---\n# X\n")
    with pytest.raises(SourceError, match="YYYY-MM-DD"):
        FileSystemSource(tmp_path).fetch("file://bad.md")


def test_a_bad_clearance_is_rejected(tmp_path):
    (tmp_path / "bad.md").write_text("---\nmin_clearance: high\n---\n# X\n")
    with pytest.raises(SourceError, match="whole number"):
        FileSystemSource(tmp_path).fetch("file://bad.md")


# --- listing, which is what makes deletion detectable ---------------------


def test_list_finds_known_formats_recursively_and_skips_others(corpus):
    uris = {ref.uri for ref in FileSystemSource(corpus).list()}
    assert uris == {"file://refunds.md", "file://forgotten.md", "file://nested/deep.md"}


def test_version_token_changes_when_the_file_does(corpus):
    source = FileSystemSource(corpus)
    before = next(r for r in source.list() if r.uri == "file://refunds.md")
    (corpus / "refunds.md").write_text(
        "---\nallowed_groups: [finance]\n---\n# Changed\n"
    )
    after = next(r for r in source.list() if r.uri == "file://refunds.md")
    assert before.version_token != after.version_token


def test_since_filters_out_unmodified_documents(corpus):
    source = FileSystemSource(corpus)
    latest = max(ref.modified_at for ref in source.list())
    assert list(source.list(since=latest)) == []


# --- containment -----------------------------------------------------------


def test_a_uri_cannot_escape_the_root(corpus):
    with pytest.raises(SourceError, match="outside the source root"):
        FileSystemSource(corpus).fetch("file://../../../etc/passwd")


def test_a_missing_document_raises(corpus):
    with pytest.raises(SourceError, match="does not exist"):
        FileSystemSource(corpus).fetch("file://nope.md")


def test_the_root_must_be_a_directory(tmp_path):
    target = tmp_path / "a-file.md"
    target.write_text("x")
    with pytest.raises(SourceError, match="not a directory"):
        FileSystemSource(target)


# --- binary documents ------------------------------------------------------
#
# These exist because the DOCX and PDF parsers were committed, with passing
# unit tests, while this connector still offered only Markdown — so neither
# could ever be reached from a folder. Caught by running the CLI, not by a
# test, which is why the tests are here now.


def test_the_connector_offers_every_registered_parsers_extensions():
    """A hand-maintained second list is what drifted in the first place."""
    from warrant.parsing import PARSERS
    from warrant.sources.filesystem import KNOWN_EXTENSIONS

    for parser in PARSERS:
        for extension in parser.extensions:
            assert extension in KNOWN_EXTENSIONS, (
                f"{type(parser).__name__} handles {extension} but the "
                f"filesystem connector will never list it"
            )


def test_a_binary_document_is_listed(tmp_path):
    (tmp_path / "handbook.pdf").write_bytes(b"%PDF-1.7\nnot really\n")
    refs = list(FileSystemSource(tmp_path).list())
    assert [r.uri for r in refs] == ["file://handbook.pdf"]


def test_a_binary_document_is_fetched_as_bytes_not_mangled_text(tmp_path):
    """read_text(errors="replace") does not fail on a DOCX — it silently
    returns something that is no longer the file."""
    original = b"PK\x03\x04\x14\x00\x00\x00\x08\x00\xff\xfe\xfd binary"
    (tmp_path / "policy.docx").write_bytes(original)

    fetched = FileSystemSource(tmp_path).fetch("file://policy.docx")
    assert fetched.data == original


def test_a_sidecar_supplies_the_access_rule_for_a_binary_document(tmp_path):
    (tmp_path / "handbook.pdf").write_bytes(b"%PDF-1.7\n")
    (tmp_path / "handbook.pdf.meta").write_text(
        "title: Engineering Handbook\n"
        "allowed_groups: [engineering, legal]\n"
        "min_clearance: 4\n"
    )
    fetched = FileSystemSource(tmp_path).fetch("file://handbook.pdf")

    assert fetched.title == "Engineering Handbook"
    assert fetched.acl.allowed_groups == frozenset({"engineering", "legal"})
    assert fetched.acl.min_clearance == 4


def test_a_binary_document_with_no_sidecar_is_denied_to_everyone(tmp_path):
    (tmp_path / "handbook.pdf").write_bytes(b"%PDF-1.7\n")
    fetched = FileSystemSource(tmp_path).fetch("file://handbook.pdf")
    assert fetched.acl.allowed_groups == frozenset()


def test_a_sidecar_is_not_itself_a_document(tmp_path):
    (tmp_path / "handbook.pdf").write_bytes(b"%PDF-1.7\n")
    (tmp_path / "handbook.pdf.meta").write_text("allowed_groups: [legal]\n")
    refs = list(FileSystemSource(tmp_path).list())
    assert [r.uri for r in refs] == ["file://handbook.pdf"]


# --- nothing disappears quietly -------------------------------------------


def test_an_unparseable_file_is_recorded_as_ignored(tmp_path):
    (tmp_path / "notes.md").write_text("---\nallowed_groups: [legal]\n---\n\ntext\n")
    (tmp_path / "budget.xlsx").write_bytes(b"PK\x03\x04")

    source = FileSystemSource(tmp_path)
    uris = [r.uri for r in source.list()]

    assert uris == ["file://notes.md"]
    assert [p.name for p in source.ignored] == ["budget.xlsx"]


def test_sidecars_and_dotfiles_are_not_reported_as_missing_documents(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.7\n")
    (tmp_path / "a.pdf.meta").write_text("allowed_groups: [legal]\n")
    (tmp_path / ".DS_Store").write_bytes(b"\x00")

    source = FileSystemSource(tmp_path)
    list(source.list())
    assert source.ignored == []


def test_the_ignored_list_resets_between_scans(tmp_path):
    (tmp_path / "budget.xlsx").write_bytes(b"PK")
    source = FileSystemSource(tmp_path)
    list(source.list())
    list(source.list())
    assert len(source.ignored) == 1
