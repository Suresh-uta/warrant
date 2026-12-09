"""Tests for the chunk store.

The important ones are at the bottom: that search and the policy agree on
every input, and that the write path never opens a window in which the old,
broader rule is still live.
"""

import pytest

from warrant.authz import DocumentACL, Principal, authorize
from warrant.documents import Chunk
from warrant.embedding import HashingEmbedder
from warrant.index import InMemoryChunkStore

EMBEDDER = HashingEmbedder(dimensions=512)


def caller(groups=("finance",), clearance=5) -> Principal:
    return Principal.build("u@example.test", groups=groups, clearance=clearance)


def chunk(
    chunk_id="c1",
    text="Refunds over 500 require manager approval.",
    groups=("finance",),
    clearance=3,
    document_id="doc_a",
    version=1,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_version=version,
        ordinal=0,
        text=text,
        min_clearance=clearance,
        allowed_groups=frozenset(groups),
    )


def store_with(*chunks, activate=True) -> InMemoryChunkStore:
    store = InMemoryChunkStore()
    store.upsert(list(chunks), EMBEDDER.embed_documents([c.text for c in chunks]))
    if activate:
        for document_id in {c.document_id for c in chunks}:
            for version in {c.document_version for c in chunks}:
                store.activate(document_id, version)
    return store


def search(store, principal, query="who approves a refund", limit=100):
    return store.search(
        principal=principal,
        query=query,
        query_vector=EMBEDDER.embed_query(query),
        limit=limit,
    )


# --- pending chunks are invisible -----------------------------------------


def test_pending_chunks_are_never_returned():
    store = store_with(chunk(), activate=False)
    assert search(store, caller()) == []
    assert len(store) == 1  # stored, just not visible


def test_activation_makes_them_visible():
    store = store_with(chunk(), activate=False)
    assert store.activate("doc_a", 1) == 1
    assert len(search(store, caller())) == 1


def test_activating_only_affects_the_named_version():
    store = store_with(
        chunk(chunk_id="v1", version=1),
        chunk(chunk_id="v2", version=2),
        activate=False,
    )
    store.activate("doc_a", 2)
    assert [h.chunk.chunk_id for h in search(store, caller())] == ["v2"]


# --- the filter is applied, on both the search and the fetch path ---------


def test_a_caller_in_the_wrong_group_sees_nothing():
    store = store_with(chunk(groups=("executive",)))
    assert search(store, caller(groups=("finance",))) == []


def test_high_clearance_does_not_override_the_group():
    store = store_with(chunk(groups=("executive",), clearance=3))
    assert search(store, caller(groups=("finance",), clearance=99)) == []


def test_fetching_by_id_re_checks_permission():
    """The obvious way past a filtered search is a lookup that does not check."""
    store = store_with(chunk(chunk_id="secret", groups=("executive",)))
    assert store.get("secret", principal=caller(groups=("finance",))) is None
    assert store.get("secret", principal=caller(groups=("executive",))) is not None


def test_a_forbidden_chunk_is_indistinguishable_from_a_missing_one():
    store = store_with(chunk(chunk_id="secret", groups=("executive",)))
    assert store.get("secret", principal=caller()) is None
    assert store.get("no-such-chunk", principal=caller()) is None


def test_scan_all_is_unfiltered_and_says_so_in_its_name():
    """Reindexing needs every chunk; the capability exists under its own name."""
    store = store_with(chunk(groups=("executive",)))
    assert len(list(store.scan_all())) == 1
    assert search(store, caller(groups=("finance",))) == []


# --- ranking ---------------------------------------------------------------


def test_results_come_back_best_first():
    store = store_with(
        chunk(chunk_id="refunds", text="Refunds over 500 require manager approval."),
        chunk(chunk_id="laptops", text="Request a replacement laptop from IT."),
    )
    hits = search(store, caller(), query="who approves a refund over 500")
    assert hits[0].chunk.chunk_id == "refunds"
    assert hits[0].score > hits[1].score


def test_limit_truncates_after_ranking():
    store = store_with(
        *(chunk(chunk_id=f"c{i}", text=f"refund rule {i}") for i in range(5))
    )
    assert len(search(store, caller(), limit=2)) == 2


def test_ordering_is_stable_for_equal_scores():
    """An eval suite's numbers must not move on their own between runs."""
    store = store_with(
        chunk(chunk_id="b", text="identical text"),
        chunk(chunk_id="a", text="identical text"),
    )
    assert [h.chunk.chunk_id for h in search(store, caller())] == ["a", "b"]


# --- the write path: ADR 0003 ---------------------------------------------


def test_narrowing_the_rule_takes_effect_immediately():
    store = store_with(chunk(groups=("finance", "engineering")))
    engineer = caller(groups=("engineering",))
    assert len(search(store, engineer)) == 1

    store.update_acl("doc_a", DocumentACL.build(["finance"]))
    assert search(store, engineer) == []


def test_narrowing_also_covers_pending_chunks():
    """Otherwise activation itself would reopen the window this closes."""
    store = store_with(chunk(chunk_id="v1", version=1), activate=True)
    store.upsert(
        [chunk(chunk_id="v2", version=2, groups=("finance", "engineering"))],
        EMBEDDER.embed_documents(["new text"]),
    )
    store.update_acl("doc_a", DocumentACL.build(["finance"]))
    store.activate("doc_a", 2)

    assert search(store, caller(groups=("engineering",))) == []


def test_the_safe_update_sequence_never_exposes_the_old_rule():
    """Narrow in place, write pending, activate, delete old — checked at every step."""
    store = store_with(
        chunk(chunk_id="v1", version=1, groups=("finance", "engineering"))
    )
    engineer = caller(groups=("engineering",))

    store.update_acl("doc_a", DocumentACL.build(["finance"]))  # 1. narrow first
    assert search(store, engineer) == []

    store.upsert(
        [chunk(chunk_id="v2", version=2, groups=("finance",))],
        EMBEDDER.embed_documents(["revised text"]),
    )
    assert search(store, engineer) == []  # 2. write pending

    store.activate("doc_a", 2)
    assert search(store, engineer) == []  # 3. activate

    store.delete_document("doc_a", keep_version=2)
    assert search(store, engineer) == []  # 4. drop the old version
    assert len(search(store, caller(groups=("finance",)))) == 1


def test_deleting_a_document_removes_it_entirely():
    store = store_with(
        chunk(document_id="doc_a"), chunk(chunk_id="c2", document_id="doc_b")
    )
    assert store.delete_document("doc_a") == 1
    assert [h.chunk.document_id for h in search(store, caller())] == ["doc_b"]


def test_upsert_rejects_mismatched_vector_counts():
    store = InMemoryChunkStore()
    with pytest.raises(ValueError, match="must correspond"):
        store.upsert([chunk(), chunk(chunk_id="c2")], EMBEDDER.embed_documents(["one"]))


# --- the property that matters most ---------------------------------------

CASES = [
    (("finance",), 5, ("finance",), 3),
    (("finance",), 2, ("finance",), 7),
    (("engineering",), 99, ("executive",), 7),
    (("finance-treasury", "finance"), 5, ("finance",), None),
    (("finance",), 5, ("finance-treasury",), None),
    (("x",), None, ("x",), 3),
    (("x",), 4, ("*",), None),
    (("x",), 1, ("*",), 9),
    ((), 5, ("finance",), None),
]


@pytest.mark.parametrize(
    "caller_groups,caller_clearance,doc_groups,doc_clearance", CASES
)
def test_search_returns_exactly_what_the_policy_allows(
    caller_groups, caller_clearance, doc_groups, doc_clearance
):
    """Search results and authorize() must agree on every input.

    Drift one way leaks content; the other way silently drops results the
    caller was entitled to, which reads as a relevance bug and is not one.
    """
    principal = Principal.build(
        "u@example.test", groups=caller_groups, clearance=caller_clearance
    )
    acl = DocumentACL.build(doc_groups, min_clearance=doc_clearance)
    store = store_with(
        chunk(groups=tuple(acl.allowed_groups), clearance=acl.min_clearance)
    )

    policy_allows = authorize(principal, acl).allowed
    found = len(search(store, principal)) == 1
    assert found == policy_allows


# --- the two legs are independently load-bearing --------------------------


def test_the_keyword_leg_finds_what_the_vector_leg_missed():
    """A deliberately useless query vector; BM25 must still surface the chunk.

    This is the ERR-4012 case. With a real semantic embedder the vector leg
    often has no opinion about an exact identifier, and the keyword leg is
    the only thing that retrieves it.
    """
    store = store_with(
        chunk(chunk_id="target", text="Error ERR-4012 means the card was declined."),
        chunk(chunk_id="noise", text="Shipping usually takes three days."),
    )
    hits = store.search(
        principal=caller(),
        query="what does ERR-4012 mean",
        query_vector=EMBEDDER.embed_query("completely unrelated xyzzy plugh"),
        limit=5,
    )
    assert hits[0].chunk.chunk_id == "target"


def test_the_vector_leg_finds_what_the_keyword_leg_missed():
    """A query sharing no words with any chunk; the vector leg carries it."""
    store = store_with(
        chunk(chunk_id="target", text="Refunds over 500 require manager approval."),
        chunk(chunk_id="noise", text="Shipping usually takes three days."),
    )
    hits = store.search(
        principal=caller(),
        query="zzz qqq vvv",  # matches nothing lexically
        query_vector=EMBEDDER.embed_query("refunds over 500 manager approval"),
        limit=5,
    )
    assert hits[0].chunk.chunk_id == "target"


def test_both_legs_are_filtered_not_just_one():
    """A chunk the caller may not see must be invisible to keyword and vector.

    The failure this guards against is a leg added later that reaches into
    storage directly instead of consuming the permitted candidates.
    """
    store = store_with(chunk(chunk_id="secret", groups=("executive",)))
    hits = store.search(
        principal=caller(groups=("finance",)),
        query="refunds manager approval over 500",  # strong keyword match
        query_vector=EMBEDDER.embed_query("refunds manager approval over 500"),
        limit=5,
    )
    assert hits == []


def test_hits_carry_each_legs_score_as_well_as_the_fused_one():
    """The fused score says nothing about match quality; the legs do."""
    store = store_with(
        chunk(chunk_id="match", text="Refunds over 500 require manager approval."),
        chunk(chunk_id="other", text="Shipping takes three days."),
    )
    hits = store.search(
        principal=caller(),
        query="refund approval",
        query_vector=EMBEDDER.embed_query("refund approval"),
        limit=5,
    )
    best = hits[0]
    assert best.chunk.chunk_id == "match"
    assert best.keyword_score is not None and best.keyword_score > 0
    assert best.vector_score is not None
    # Nothing shared a term with "refund approval" in the other chunk.
    worst = next(h for h in hits if h.chunk.chunk_id == "other")
    assert worst.keyword_score is None


# --- snapshots -------------------------------------------------------------


def test_an_index_survives_a_save_and_load(tmp_path):
    """Enough persistence for a CLI session: ingest and ask are separate
    processes, so without this the command line could not work."""
    from warrant.documents import Document, content_hash_of, make_document_id

    document = Document(
        document_id="doc_a",
        version=1,
        source_type="file",
        source_uri="file://a.md",
        acl=DocumentACL.build(["finance"], min_clearance=3),
        content_hash=content_hash_of(b"x"),
        title="Refund Policy",
    )
    before = store_with(chunk())
    before.put_document(document)

    path = tmp_path / "index.json"
    before.save(path)
    after = InMemoryChunkStore.load(path)

    assert len(after) == len(before)
    assert [h.chunk.text for h in search(after, caller())] == [
        h.chunk.text for h in search(before, caller())
    ]
    assert after.get_document("doc_a", principal=caller()).title == "Refund Policy"
    assert make_document_id("file", "file://a.md")  # id helper still importable


def test_loading_a_missing_snapshot_gives_an_empty_store(tmp_path):
    assert len(InMemoryChunkStore.load(tmp_path / "nothing.json")) == 0


def test_a_snapshot_preserves_the_access_rule(tmp_path):
    before = store_with(chunk(groups=("executive",), clearance=7))
    path = tmp_path / "index.json"
    before.save(path)
    after = InMemoryChunkStore.load(path)

    assert search(after, caller(groups=("finance",))) == []
    assert len(search(after, caller(groups=("executive",), clearance=9))) == 1
