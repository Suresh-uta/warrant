"""Tests for the HTTP surface."""

import pytest
from fastapi.testclient import TestClient

from warrant.answer import AnswerService
from warrant.api import create_app
from warrant.embedding import HashingEmbedder
from warrant.identity import StaticIdentityResolver, Subject
from warrant.index import InMemoryChunkStore
from warrant.ingest import IngestPipeline
from warrant.llm import ExtractiveModel
from warrant.sources import FileSystemSource

EMBEDDER = HashingEmbedder(dimensions=512)

REFUNDS = """---
title: Refund Policy
allowed_groups: [finance]
---

# Refund Policy

Refunds over 500 require manager approval.
"""

SALARIES = """---
title: Compensation Review
allowed_groups: [executive]
---

# Compensation Review

Salary bands are reviewed each October.
"""


@pytest.fixture
def client(tmp_path):
    (tmp_path / "refunds.md").write_text(REFUNDS)
    (tmp_path / "salaries.md").write_text(SALARIES)

    store = InMemoryChunkStore()
    IngestPipeline(FileSystemSource(tmp_path), store, EMBEDDER).ingest_all()

    resolver = StaticIdentityResolver(
        {
            "tok-analyst": Subject("analyst@example.test", frozenset({"finance"}), 5),
            "tok-exec": Subject("exec@example.test", frozenset({"executive"}), 9),
        }
    )
    app = create_app(
        resolver=resolver,
        answer_service=AnswerService(store, EMBEDDER, ExtractiveModel()),
        store=store,
        embedder=EMBEDDER,
    )
    return TestClient(app), store


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# --- authentication --------------------------------------------------------


def test_health_needs_no_credential(client):
    http, _ = client
    assert http.get("/healthz").json() == {"status": "ok"}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer "},
        {"Authorization": "tok-analyst"},
        {"Authorization": "Basic tok-analyst"},
    ],
)
def test_a_missing_or_malformed_credential_is_rejected(client, headers):
    http, _ = client
    assert (
        http.post("/v1/answer", json={"question": "x"}, headers=headers).status_code
        == 401
    )


def test_an_unknown_token_is_rejected_without_saying_why(client):
    http, _ = client
    response = http.post("/v1/answer", json={"question": "x"}, headers=auth("nope"))
    assert response.status_code == 401
    assert "nope" not in response.text


# --- identity cannot be supplied by the client ----------------------------


def test_the_request_body_has_no_way_to_claim_groups_or_clearance(client):
    """Extra fields are ignored; the caller stays whoever the token says."""
    http, _ = client
    response = http.post(
        "/v1/search",
        json={"query": "salary bands", "groups": ["executive"], "clearance": 99},
        headers=auth("tok-analyst"),
    )
    assert response.status_code == 200
    # They are still an analyst: nothing from the executive document reaches
    # them, however the body is decorated.
    assert all("Salary bands" not in h["text"] for h in response.json()["hits"])


# --- the same query, different callers ------------------------------------


def test_search_returns_only_what_the_caller_may_see(client):
    http, _ = client
    analyst = http.post(
        "/v1/search", json={"query": "approval"}, headers=auth("tok-analyst")
    )
    executive = http.post(
        "/v1/search", json={"query": "approval"}, headers=auth("tok-exec")
    )

    analyst_docs = {h["locator"] for h in analyst.json()["hits"]}
    exec_docs = {h["locator"] for h in executive.json()["hits"]}

    assert analyst_docs and exec_docs
    assert analyst_docs.isdisjoint(exec_docs)


def test_an_answer_comes_back_cited(client):
    http, _ = client
    body = http.post(
        "/v1/answer",
        json={"question": "who approves a refund over 500"},
        headers=auth("tok-analyst"),
    ).json()

    assert "manager approval" in body["answer"]
    assert body["citations"]
    assert "Refund Policy" in body["citations"][0]["locator"]
    assert body["groundedness"] == 1.0


def test_a_question_about_forbidden_material_returns_none_of_it(client):
    http, _ = client
    body = http.post(
        "/v1/answer", json={"question": "salary bands"}, headers=auth("tok-analyst")
    ).json()
    # Something is returned — there is no relevance floor yet, so the one
    # document they can see ranks first regardless. What matters is that the
    # executive document is not in it.
    assert all("Salary bands" not in c["text"] for c in body["citations"])
    assert "Compensation" not in body["answer"]


# --- forbidden is indistinguishable from absent ---------------------------


def test_fetching_a_forbidden_chunk_returns_404_not_403(client):
    """403 would confirm the document exists, which is itself disclosure."""
    http, store = client
    exec_chunk = next(c for c in store.scan_all() if "Salary bands" in c.text)

    forbidden = http.get(
        f"/v1/chunks/{exec_chunk.chunk_id}", headers=auth("tok-analyst")
    )
    missing = http.get("/v1/chunks/does-not-exist", headers=auth("tok-analyst"))

    assert forbidden.status_code == 404
    assert forbidden.json() == missing.json()


def test_the_owner_can_fetch_the_same_chunk(client):
    http, store = client
    exec_chunk = next(c for c in store.scan_all() if "Salary bands" in c.text)
    response = http.get(f"/v1/chunks/{exec_chunk.chunk_id}", headers=auth("tok-exec"))
    assert response.status_code == 200
    assert "Salary bands" in response.json()["text"]


# --- input validation ------------------------------------------------------


def test_an_empty_question_is_rejected(client):
    http, _ = client
    assert (
        http.post(
            "/v1/answer", json={"question": ""}, headers=auth("tok-analyst")
        ).status_code
        == 422
    )


def test_the_result_limit_is_capped(client):
    http, _ = client
    response = http.post(
        "/v1/search", json={"query": "x", "limit": 10_000}, headers=auth("tok-analyst")
    )
    assert response.status_code == 422
