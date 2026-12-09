"""Tests for the OpenSearch adapter.

No cluster involved. The whole risk of this adapter is the translation of the
access rule into query DSL, so that is what gets tested — by evaluating the
generated clauses against the same cases ``authorize`` is tested against.

A test that needs a running cluster is a test that does not run, and an
access-control check that is only verified in staging is not verified.
"""

from typing import Any

import pytest

from warrant.authz import DocumentACL, Principal, acl_filter_for, authorize
from warrant.documents import Chunk, ChunkState
from warrant.index.opensearch import (
    OpenSearchChunkStore,
    acl_filter_clause,
    chunk_mapping,
    clearance_clause,
    keyword_query,
    vector_query,
)


class FakeClient:
    """Records requests and returns canned hits."""

    def __init__(self, hits: list[dict[str, Any]] | None = None) -> None:
        self.hits = hits or []
        self.searches: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.deletes: list[dict[str, Any]] = []
        self.bulks: list[list[dict[str, Any]]] = []

    def search(self, *, index: str, body: dict) -> dict:
        self.searches.append({"index": index, "body": body})
        return {"hits": {"hits": self.hits}}

    def update_by_query(self, *, index: str, body: dict, refresh: bool = False) -> dict:
        self.updates.append({"index": index, "body": body})
        return {"updated": 3}

    def delete_by_query(self, *, index: str, body: dict, **kwargs) -> dict:
        self.deletes.append({"index": index, "body": body})
        return {"deleted": 2}

    def bulk(self, *, body: list, refresh: bool = False) -> dict:
        self.bulks.append(body)
        return {"errors": False}

    def index(self, **kwargs) -> dict:
        return {"result": "created"}


def caller(groups=("finance",), clearance=5) -> Principal:
    return Principal.build("u@example.test", groups=groups, clearance=clearance)


# --- the clause that carries all the risk ---------------------------------


def evaluate(clauses: list[dict], chunk_acl: DocumentACL, state: str) -> bool:
    """Evaluate the subset of DSL this adapter emits, against one chunk.

    Hand-written rather than mocked so the test genuinely exercises the
    generated structure. If the adapter starts emitting a clause shape this
    does not understand, the test fails loudly instead of passing vacuously.
    """

    def match(clause: dict) -> bool:
        if "term" in clause:
            field, value = next(iter(clause["term"].items()))
            return {"state": state}.get(field) == value
        if "terms" in clause:
            field, values = next(iter(clause["terms"].items()))
            assert field == "allowed_groups", f"unexpected terms field {field}"
            return bool(chunk_acl.allowed_groups & set(values))
        if "range" in clause:
            bound = clause["range"]["min_clearance"]["lte"]
            return (
                chunk_acl.min_clearance is not None and chunk_acl.min_clearance <= bound
            )
        if "bool" in clause:
            inner = clause["bool"]
            if "must_not" in inner:
                must_not = inner["must_not"]
                items = must_not if isinstance(must_not, list) else [must_not]
                for item in items:
                    if "exists" in item:
                        assert item["exists"]["field"] == "min_clearance"
                        if chunk_acl.min_clearance is not None:
                            return False
                    elif match(item):
                        return False
            if "should" in inner:
                needed = inner.get("minimum_should_match", 1)
                if sum(match(option) for option in inner["should"]) < needed:
                    return False
            if "filter" in inner:
                return all(match(option) for option in inner["filter"])
            return True
        raise AssertionError(f"evaluator does not understand {clause}")

    return all(match(clause) for clause in clauses)


CASES = [
    (("finance",), 5, ("finance",), 3),
    (("finance",), 2, ("finance",), 7),
    (("engineering",), 99, ("executive",), 7),
    (("finance-treasury", "finance"), 5, ("finance",), None),
    (("finance",), 5, ("finance-treasury",), None),
    (("x",), None, ("x",), 3),
    (("x",), None, ("x",), None),
    (("x",), 4, ("*",), None),
    (("x",), 1, ("*",), 9),
    ((), 5, ("finance",), None),
]


@pytest.mark.parametrize(
    "caller_groups,caller_clearance,doc_groups,doc_clearance", CASES
)
def test_the_generated_filter_agrees_with_the_policy(
    caller_groups, caller_clearance, doc_groups, doc_clearance
):
    """The adapter's DSL must admit exactly what authorize() allows.

    Too permissive leaks; too strict drops results the caller was entitled
    to and reads as a relevance bug.
    """
    principal = Principal.build(
        "u@example.test", groups=caller_groups, clearance=caller_clearance
    )
    acl = DocumentACL.build(doc_groups, min_clearance=doc_clearance)
    clauses = acl_filter_clause(acl_filter_for(principal))

    assert evaluate(clauses, acl, "active") == authorize(principal, acl).allowed


def test_a_caller_with_no_clearance_cannot_see_a_gated_chunk():
    """None means "cleared no bar", not "no ceiling". Reading it the other
    way inverts the policy, and is the likeliest mistranslation here."""
    clause = clearance_clause(None)
    gated = DocumentACL.build(["x"], min_clearance=1)
    ungated = DocumentACL.build(["x"])

    assert evaluate([clause], gated, "active") is False
    assert evaluate([clause], ungated, "active") is True


def test_pending_chunks_are_excluded_by_the_filter_itself():
    clauses = acl_filter_clause(acl_filter_for(caller()))
    acl = DocumentACL.build(["finance"])
    assert evaluate(clauses, acl, "active") is True
    assert evaluate(clauses, acl, "pending") is False


def test_the_public_wildcard_is_part_of_the_group_terms():
    clauses = acl_filter_clause(acl_filter_for(caller()))
    terms = next(c["terms"]["allowed_groups"] for c in clauses if "terms" in c)
    assert "*" in terms


# --- where the filter is placed -------------------------------------------


def test_the_knn_query_carries_the_filter_inside_it():
    """Beside it would make this a post-filter: k neighbours returned, then
    the forbidden ones discarded, leaving a restricted caller with a
    fraction of k."""
    body = vector_query([0.1, 0.2], acl_filter_for(caller()), limit=50)
    knn = body["query"]["knn"]["vector"]

    assert knn["k"] == 50
    assert "filter" in knn
    assert knn["filter"]["bool"]["filter"] == acl_filter_clause(
        acl_filter_for(caller())
    )


def test_the_keyword_query_carries_the_same_filter():
    body = keyword_query("refunds", acl_filter_for(caller()), limit=10)
    assert body["query"]["bool"]["filter"] == acl_filter_clause(
        acl_filter_for(caller())
    )
    assert body["query"]["bool"]["must"] == [{"match": {"searchable_text": "refunds"}}]


def test_both_legs_filter_identically():
    acl = acl_filter_for(caller(groups=("a", "b"), clearance=7))
    assert (
        keyword_query("q", acl, 10)["query"]["bool"]["filter"]
        == vector_query([0.0], acl, 10)["query"]["knn"]["vector"]["filter"]["bool"][
            "filter"
        ]
    )


# --- the mapping -----------------------------------------------------------


def test_the_mapping_sizes_the_vector_field_and_enables_filtered_knn():
    mapping = chunk_mapping(256)
    vector = mapping["mappings"]["properties"]["vector"]

    assert vector["dimension"] == 256
    # Lucene is the engine that supports filtering during traversal; without
    # it, pre-filtering is not available and the design falls apart.
    assert vector["method"]["engine"] == "lucene"
    assert mapping["settings"]["index"]["knn"] is True


def test_the_access_fields_are_exact_match_types():
    properties = chunk_mapping(8)["mappings"]["properties"]
    assert properties["allowed_groups"]["type"] == "keyword"
    assert properties["min_clearance"]["type"] == "integer"


def test_the_quotable_text_is_stored_but_not_indexed():
    """Only searchable_text feeds BM25; text exists to be quoted."""
    properties = chunk_mapping(8)["mappings"]["properties"]
    assert properties["searchable_text"]["type"] == "text"
    assert properties["text"]["index"] is False


# --- write operations ------------------------------------------------------


def chunk(**overrides) -> Chunk:
    defaults = dict(
        chunk_id="c1",
        document_id="doc_a",
        document_version=1,
        ordinal=0,
        text="Refunds over 500 require manager approval.",
        min_clearance=3,
        allowed_groups=frozenset({"finance"}),
        state=ChunkState.PENDING,
    )
    return Chunk(**{**defaults, **overrides})


def test_upsert_sends_one_index_action_per_chunk():
    client = FakeClient()
    OpenSearchChunkStore(client, dimensions=2).upsert([chunk()], [[0.1, 0.2]])

    body = client.bulks[0]
    assert body[0]["index"]["_id"] == "c1"
    assert body[1]["allowed_groups"] == ["finance"]
    assert body[1]["vector"] == [0.1, 0.2]


def test_upsert_rejects_mismatched_vector_counts():
    with pytest.raises(ValueError, match="must correspond"):
        OpenSearchChunkStore(FakeClient()).upsert([chunk(), chunk()], [[0.1]])


def test_activate_only_touches_pending_chunks_of_that_version():
    client = FakeClient()
    assert OpenSearchChunkStore(client).activate("doc_a", 2) == 3

    filters = client.updates[0]["body"]["query"]["bool"]["filter"]
    assert {"term": {"document_version": 2}} in filters
    assert {"term": {"state": "pending"}} in filters


def test_update_acl_touches_every_chunk_whatever_its_state():
    """Skipping pending chunks would let activation reopen the window."""
    client = FakeClient()
    OpenSearchChunkStore(client).update_acl("doc_a", DocumentACL.build(["legal"], 7))

    body = client.updates[0]["body"]
    filters = body["query"]["bool"]["filter"]
    assert filters == [{"term": {"document_id": "doc_a"}}]  # no state condition
    assert body["script"]["params"]["allowed_groups"] == ["legal"]
    assert body["script"]["params"]["min_clearance"] == 7


def test_deleting_one_version_keeps_the_other():
    client = FakeClient()
    OpenSearchChunkStore(client).delete_document("doc_a", keep_version=2)
    query = client.deletes[0]["body"]["query"]["bool"]
    assert query["must_not"] == [{"term": {"document_version": 2}}]


def test_a_full_delete_also_removes_the_document_record():
    client = FakeClient()
    OpenSearchChunkStore(client).delete_document("doc_a")
    assert len(client.deletes) == 2
    assert client.deletes[1]["index"] == "warrant-documents"


# --- reading ---------------------------------------------------------------


def test_fetching_by_id_goes_through_the_access_filter():
    """A direct GET would be a retrieval path with no permission check."""
    client = FakeClient()
    OpenSearchChunkStore(client).get("c1", principal=caller())

    filters = client.searches[0]["body"]["query"]["bool"]["filter"]
    assert {"term": {"_id": "c1"}} in filters
    assert any("terms" in clause for clause in filters)


def test_search_issues_both_legs():
    client = FakeClient()
    OpenSearchChunkStore(client).search(
        principal=caller(), query="refunds", query_vector=[0.1, 0.2], limit=10
    )
    assert len(client.searches) == 2
    assert "match" in str(client.searches[0]["body"])
    assert "knn" in str(client.searches[1]["body"])
