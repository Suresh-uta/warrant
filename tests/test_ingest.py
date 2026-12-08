"""Tests for the ingest pipeline."""

import pytest

from warrant.authz import Principal
from warrant.embedding import HashingEmbedder
from warrant.index import InMemoryChunkStore
from warrant.ingest import IngestPipeline, Outcome
from warrant.sources import FileSystemSource

EMBEDDER = HashingEmbedder(dimensions=512)

ANALYST = Principal.build("a@example.test", groups=["finance"], clearance=5)
ENGINEER = Principal.build("b@example.test", groups=["engineering"], clearance=99)

REFUNDS = """---
title: Refund Policy
allowed_groups: [finance]
---

# Refund Policy

## Approval limits

Refunds over 500 require manager approval.
"""


@pytest.fixture
def setup(tmp_path):
    (tmp_path / "refunds.md").write_text(REFUNDS)
    store = InMemoryChunkStore()
    pipeline = IngestPipeline(FileSystemSource(tmp_path), store, EMBEDDER)
    return tmp_path, store, pipeline


def search(store, principal, query="who approves refunds"):
    return store.search(
        principal=principal, query=query, query_vector=EMBEDDER.embed_query(query)
    )


# --- the happy path --------------------------------------------------------


def test_a_document_becomes_searchable(setup):
    _, store, pipeline = setup
    result = pipeline.ingest("file://refunds.md")

    assert result.outcome is Outcome.INDEXED
    assert result.version == 1
    assert result.chunks > 0
    assert len(search(store, ANALYST)) > 0


def test_the_access_rule_from_front_matter_is_enforced(setup):
    _, store, pipeline = setup
    pipeline.ingest("file://refunds.md")
    assert search(store, ENGINEER) == []


def test_chunks_are_active_not_pending_when_ingest_returns(setup):
    """Activation is part of the operation, not a step the caller must know."""
    _, store, pipeline = setup
    pipeline.ingest("file://refunds.md")
    assert len(search(store, ANALYST)) > 0


# --- doing nothing is the common case -------------------------------------


def test_re_ingesting_an_unchanged_document_is_a_no_op(setup):
    """An at-least-once queue redelivers; that must cost nothing."""
    _, store, pipeline = setup
    first = pipeline.ingest("file://refunds.md")
    before = len(store)

    second = pipeline.ingest("file://refunds.md")

    assert second.outcome is Outcome.UNCHANGED
    assert second.version == first.version
    assert len(store) == before  # no duplicates


def test_an_edit_produces_a_new_version_and_drops_the_old(setup):
    root, store, pipeline = setup
    pipeline.ingest("file://refunds.md")
    (root / "refunds.md").write_text(REFUNDS.replace("500", "750"))

    result = pipeline.ingest("file://refunds.md")

    assert result.outcome is Outcome.INDEXED
    assert result.version == 2
    assert all(c.document_version == 2 for c in store.scan_all())
    assert any("750" in h.chunk.text for h in search(store, ANALYST))


def test_a_config_change_reprocesses_untouched_content(setup):
    """Swapping the embedding model must not leave two models' vectors."""
    root, store, _ = setup
    source = FileSystemSource(root)
    IngestPipeline(source, store, HashingEmbedder(dimensions=512)).ingest(
        "file://refunds.md"
    )

    result = IngestPipeline(source, store, HashingEmbedder(dimensions=256)).ingest(
        "file://refunds.md"
    )
    assert result.outcome is Outcome.INDEXED
    assert result.version == 2


# --- the rule is applied first --------------------------------------------


def test_an_acl_only_change_is_cheap_and_immediate(setup):
    root, store, pipeline = setup
    pipeline.ingest("file://refunds.md")
    assert len(search(store, ANALYST)) > 0

    (root / "refunds.md").write_text(REFUNDS.replace("[finance]", "[executive]"))
    result = pipeline.ingest("file://refunds.md")

    assert result.outcome is Outcome.ACL_UPDATED
    assert result.version == 1  # no new version: the text never moved
    assert search(store, ANALYST) == []


def test_narrowing_takes_effect_even_if_later_stages_would_fail(setup):
    """The rule is applied before content work, so it lands regardless."""
    root, store, pipeline = setup
    pipeline.ingest("file://refunds.md")

    (root / "refunds.md").write_text(
        REFUNDS.replace("[finance]", "[executive]").replace("500", "750")
    )
    pipeline.ingest("file://refunds.md")

    assert search(store, ANALYST) == []


# --- deletion and reconciliation ------------------------------------------


def test_deleting_removes_everything(setup):
    _, store, pipeline = setup
    pipeline.ingest("file://refunds.md")

    result = pipeline.delete("file://refunds.md")

    assert result.outcome is Outcome.DELETED
    assert search(store, ANALYST) == []
    assert list(store.scan_documents()) == []


def test_reconcile_removes_documents_gone_from_the_source(setup):
    """The only way a deletion at the origin is ever noticed."""
    root, store, pipeline = setup
    pipeline.ingest("file://refunds.md")
    (root / "refunds.md").unlink()

    report = pipeline.reconcile()

    assert report.deleted == ("file://refunds.md",)
    assert search(store, ANALYST) == []


def test_reconcile_leaves_live_documents_alone(setup):
    _, store, pipeline = setup
    pipeline.ingest("file://refunds.md")

    report = pipeline.reconcile()

    assert report.is_clean
    assert len(search(store, ANALYST)) > 0


def test_ingest_all_walks_the_source(setup):
    root, _store, pipeline = setup
    (root / "second.md").write_text("---\nallowed_groups: [finance]\n---\n\n# Second\n")

    results = pipeline.ingest_all()

    assert len(results) == 2
    assert all(r.ok for r in results)


# --- failures are reported, not raised ------------------------------------


def test_a_missing_document_fails_without_raising(setup):
    _, _, pipeline = setup
    result = pipeline.ingest("file://nope.md")
    assert result.outcome is Outcome.FAILED
    assert result.ok is False


def test_a_document_with_no_groups_indexes_but_is_invisible(setup):
    """Deny by default, end to end: findable by nobody, not an ingest error."""
    root, store, pipeline = setup
    (root / "orphan.md").write_text("# Orphan\n\nSome content about refunds.\n")

    result = pipeline.ingest("file://orphan.md")

    assert result.outcome is Outcome.INDEXED
    everyone = Principal.build(
        "c@example.test", groups=["finance", "executive"], clearance=99
    )
    assert all(
        h.chunk.document_id != result.document_id for h in search(store, everyone)
    )
