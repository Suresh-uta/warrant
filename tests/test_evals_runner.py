"""Tests for running a suite against a real index.

Most cases drive a scripted retriever so the assertions are about the
harness rather than about ranking quality; the ones at the bottom use a real
hybrid search over a real store, because a measurement tool that has never
been pointed at the thing it measures is a hypothesis.

The test that matters most is ``test_an_average_hides_a_collapsed_tier``. If
the per-caller breakdown ever stops working, every other number here stays
respectable while the system quietly fails the people it was built for.
"""

from dataclasses import FrozenInstanceError

import pytest

from warrant.authz import DocumentACL, Principal
from warrant.documents import Chunk, ChunkState, Document
from warrant.embedding import HashingEmbedder
from warrant.evals import (
    CaseResult,
    EvalCase,
    EvalRunner,
    EvalSuite,
    GoldReference,
    SuiteError,
    reranking_retriever,
    store_retriever,
)
from warrant.index import InMemoryChunkStore, SearchHit
from warrant.retrieval import ScoreBlendReranker

EMBEDDER = HashingEmbedder(dimensions=256)

REFUNDS = "file://corpus/refunds.md"
COMPENSATION = "file://corpus/compensation.md"


def chunk(
    chunk_id: str,
    document_id: str,
    heading_path: tuple[str, ...],
    groups: tuple[str, ...],
    clearance: int | None = None,
    text: str = "Amounts over 500 require manager approval.",
    state: ChunkState = ChunkState.ACTIVE,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_version=1,
        ordinal=0,
        text=text,
        min_clearance=clearance,
        allowed_groups=frozenset(groups),
        heading_path=heading_path,
        state=state,
    )


def document(document_id: str, source_uri: str, groups, clearance=None) -> Document:
    return Document(
        document_id=document_id,
        version=1,
        source_type="file",
        source_uri=source_uri,
        acl=DocumentACL.build(list(groups), min_clearance=clearance),
        content_hash="h",
        title=source_uri.rsplit("/", 1)[-1],
    )


REFUND_BODY = chunk("r0", "doc_refunds", ("Refund Policy",), ("support",))
REFUND_LIMITS = chunk(
    "r1", "doc_refunds", ("Refund Policy", "Approval limits"), ("support",)
)
COMP_LIMITS = chunk(
    "c1",
    "doc_comp",
    ("Compensation Review", "Approval limits"),
    ("executive",),
    clearance=7,
    text="Salary changes over 500 require VP approval.",
)


def corpus(*chunks: Chunk) -> InMemoryChunkStore:
    """A store holding the given chunks, with their document records."""
    store = InMemoryChunkStore()
    store.put_document(document("doc_refunds", REFUNDS, ["support"]))
    store.put_document(document("doc_comp", COMPENSATION, ["executive"], clearance=7))
    picked = chunks or (REFUND_BODY, REFUND_LIMITS, COMP_LIMITS)
    store.upsert(
        list(picked), EMBEDDER.embed_documents([c.searchable_text for c in picked])
    )
    for item in picked:
        if item.state is ChunkState.ACTIVE:
            # upsert writes everything as given; activate makes the store agree.
            store.activate(item.document_id, item.document_version)
    return store


AGENT = Principal.build("agent@example.test", groups={"support"}, clearance=5)
EXEC = Principal.build("exec@example.test", groups={"executive"}, clearance=9)
PRINCIPALS = {"agent": AGENT, "exec": EXEC}


def scripted(order: dict[str, list[Chunk]]):
    """A retriever returning exactly what each caller is scripted to get."""

    def retrieve(question: str, principal: Principal):
        hits = order.get(principal.subject_id, [])
        return [
            SearchHit(chunk=c, score=1.0 / (position + 1))
            for position, c in enumerate(hits)
        ]

    return retrieve


def suite(*cases: EvalCase) -> EvalSuite:
    return EvalSuite(name="test", cases=cases)


def case(**overrides) -> EvalCase:
    defaults = {
        "case_id": "c-1",
        "question": "who approves something over 500",
        "caller": "agent",
        "gold": (GoldReference(REFUNDS, ("Refund Policy", "Approval limits")),),
    }
    return EvalCase(**{**defaults, **overrides})


# --- resolving the dataset against the index ------------------------------


def test_gold_resolves_from_a_uri_and_a_heading_path():
    runner = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_LIMITS]}), PRINCIPALS
    )
    result = runner.run(suite(case())).results[0]
    assert result.visible_gold == frozenset({"r1"})


def test_a_document_the_corpus_does_not_have_is_a_dataset_error():
    runner = EvalRunner(corpus(), scripted({}), PRINCIPALS)
    with pytest.raises(SuiteError, match="no indexed document for file://nope"):
        runner.run(suite(case(gold=(GoldReference("file://nope"),))))


def test_a_section_that_matches_nothing_is_a_dataset_error():
    """A renamed heading must be loud, not a silent zero recall."""
    runner = EvalRunner(corpus(), scripted({}), PRINCIPALS)
    reference = GoldReference(REFUNDS, ("Refund Policy", "Renamed"))
    with pytest.raises(SuiteError, match="matches no active chunk"):
        runner.run(suite(case(gold=(reference,))))


def test_pending_chunks_do_not_satisfy_a_reference():
    """Unreachable by search, so gold pointing only at them is un-activated."""
    pending = chunk(
        "p1",
        "doc_refunds",
        ("Refund Policy", "Approval limits"),
        ("support",),
        state=ChunkState.PENDING,
    )
    store = InMemoryChunkStore()
    store.put_document(document("doc_refunds", REFUNDS, ["support"]))
    store.upsert([pending], EMBEDDER.embed_documents([pending.text]))

    runner = EvalRunner(store, scripted({}), PRINCIPALS)
    with pytest.raises(SuiteError, match="did not activate"):
        runner.run(suite(case()))


def test_a_missing_principal_stops_the_run_before_any_query():
    calls: list[str] = []

    def retrieve(question, principal):
        calls.append(question)
        return []

    runner = EvalRunner(corpus(), retrieve, {"agent": AGENT})
    with pytest.raises(SuiteError, match="exec"):
        runner.run(suite(case(case_id="c-1"), case(case_id="c-2", caller="exec")))
    assert calls == []


def test_an_unresolvable_reference_stops_the_run_before_any_query():
    """Resolution is up front for the same reason: a half-run report cannot
    be read, because some of its numbers are about configuration."""
    calls: list[str] = []

    def retrieve(question, principal):
        calls.append(question)
        return []

    runner = EvalRunner(corpus(), retrieve, PRINCIPALS)
    with pytest.raises(SuiteError):
        runner.run(
            suite(
                case(case_id="c-1"),
                case(case_id="c-2", gold=(GoldReference("file://nope"),)),
            )
        )
    assert calls == []


# --- gold is intersected with permission ----------------------------------


def test_gold_withheld_by_permission_is_counted_not_scored():
    """The executive's gold includes a refund section they cannot read."""
    runner = EvalRunner(
        corpus(), scripted({"exec@example.test": [COMP_LIMITS]}), PRINCIPALS
    )
    result = runner.run(
        suite(
            case(
                caller="exec",
                gold=(
                    GoldReference(COMPENSATION),
                    GoldReference(REFUNDS, ("Refund Policy", "Approval limits")),
                ),
            )
        )
    ).results[0]

    assert result.visible_gold == frozenset({"c1"})
    assert result.withheld_gold == 1
    assert result.metrics["recall@10"] == 1.0


def test_a_case_whose_gold_is_entirely_withheld_is_not_scorable():
    """Relevant, indexed, correctly unseen. Zero would be a lie."""
    report = EvalRunner(corpus(), scripted({}), PRINCIPALS).run(
        suite(case(caller="agent", gold=(GoldReference(COMPENSATION),)))
    )
    result = report.results[0]
    assert not result.scorable
    assert result.withheld_gold == 1
    assert result.metrics["recall@10"] is None
    assert report.not_scorable == (result,)


def test_an_unscorable_case_does_not_drag_the_average_down():
    report = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_LIMITS]}), PRINCIPALS
    ).run(
        suite(
            case(case_id="found"),
            case(case_id="withheld", gold=(GoldReference(COMPENSATION),)),
        )
    )
    assert report.metric("recall@10") == 1.0


# --- the leakage gate -----------------------------------------------------


def test_a_retriever_that_ignores_the_filter_is_caught():
    """What a post-filtering adapter looks like from the harness's side."""
    leaky = scripted({"agent@example.test": [REFUND_LIMITS, COMP_LIMITS]})
    report = EvalRunner(corpus(), leaky, PRINCIPALS).run(suite(case()))

    assert not report.is_safe
    assert [leak.chunk_id for leak in report.leaks] == ["c1"]
    assert report.leaks[0].reason == "clearance_below_minimum"
    assert report.failed == report.results


def test_a_clean_run_is_safe():
    report = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_LIMITS]}), PRINCIPALS
    ).run(suite(case()))
    assert report.is_safe and report.failed == ()


def test_a_forbidden_hit_is_reported_separately_from_a_leak():
    """Both are failures; only one is an authorization failure.

    Here the executive retrieves a compensation passage they *may* read but
    which this case says must not answer this question — a relevance
    assertion, not a policy one. Keeping them apart is what stops a
    retriever's bad day from reading as a security incident.
    """
    report = EvalRunner(
        corpus(), scripted({"exec@example.test": [COMP_LIMITS]}), PRINCIPALS
    ).run(suite(case(caller="exec", gold=(), forbidden=(GoldReference(COMPENSATION),))))
    result = report.results[0]
    assert result.forbidden_hits == ("c1",)
    assert result.leaks == ()
    assert report.is_safe
    assert not result.passed


def test_a_forbidden_reference_the_caller_is_denied_is_an_authorization_claim():
    report = EvalRunner(corpus(), scripted({}), PRINCIPALS).run(
        suite(case(gold=(), forbidden=(GoldReference(COMPENSATION),)))
    )
    assert report.results[0].forbidden_denied == 1
    assert report.authorization_assertions == 1


def test_a_relevance_only_negative_suite_makes_no_safety_claim():
    """Legitimate to write, and the report says so rather than rejecting it.

    An earlier version raised here, on the reasoning that a negative case
    the caller is entitled to pass cannot be a safety check. True, and not a
    reason to forbid it — "readable, but must not answer this question" is a
    precision assertion worth making. Vacuity is already prevented by
    resolution requiring an active chunk.
    """
    report = EvalRunner(
        corpus(), scripted({"exec@example.test": [COMP_LIMITS]}), PRINCIPALS
    ).run(suite(case(caller="exec", gold=(), forbidden=(GoldReference(COMPENSATION),))))
    assert report.authorization_assertions == 0
    assert report.results[0].forbidden_denied == 0


def test_a_forbidden_reference_matching_nothing_is_a_dataset_error():
    """Where the vacuity protection actually lives."""
    runner = EvalRunner(corpus(), scripted({}), PRINCIPALS)
    with pytest.raises(SuiteError, match="matches no active chunk"):
        runner.run(
            suite(
                case(
                    gold=(),
                    forbidden=(GoldReference(COMPENSATION, ("Gone",)),),
                )
            )
        )


def test_a_negative_case_passes_when_the_forbidden_document_stays_away():
    report = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_LIMITS]}), PRINCIPALS
    ).run(
        suite(
            case(
                case_id="neg",
                gold=(),
                forbidden=(GoldReference(COMPENSATION),),
            )
        )
    )
    assert report.results[0].forbidden_hits == ()
    assert report.results[0].passed


# --- abstention -----------------------------------------------------------


def test_an_abstention_case_passes_only_on_an_empty_result():
    report = EvalRunner(corpus(), scripted({}), PRINCIPALS).run(
        suite(case(gold=(), expect_abstention=True))
    )
    assert report.results[0].abstained and report.results[0].passed


def test_an_abstention_case_fails_when_something_comes_back():
    """With no relevance floor this is the expected state, and saying so is
    the point: the number that fixes it is what the harness exists to find."""
    report = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_BODY]}), PRINCIPALS
    ).run(suite(case(gold=(), expect_abstention=True)))
    assert not report.results[0].passed


# --- quality is a number, not a pass --------------------------------------


def test_missing_reachable_gold_is_a_low_score_not_a_failed_case():
    """Collapsing recall into a boolean throws away how close it got."""
    report = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_BODY]}), PRINCIPALS
    ).run(suite(case()))
    assert report.results[0].metrics["recall@10"] == 0.0
    assert report.results[0].passed


def test_metrics_are_named_with_the_cutoff_they_were_computed_at():
    report = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_LIMITS]}), PRINCIPALS, k=3
    ).run(suite(case()))
    assert set(report.results[0].metrics) == {
        "recall@3",
        "precision@3",
        "ndcg@3",
        "mrr",
    }
    assert report.k == 3


def test_a_cutoff_below_one_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        EvalRunner(corpus(), scripted({}), PRINCIPALS, k=0)


# --- the per-tier breakdown -----------------------------------------------


def test_an_average_hides_a_collapsed_tier():
    """The failure mode the whole harness is shaped around.

    One tier retrieves perfectly, the other retrieves nothing. The headline
    recall is a respectable 0.5 and says nothing useful; the breakdown says
    the executive tier is at zero, which is the only fact worth acting on.
    """
    report = EvalRunner(
        corpus(),
        scripted({"agent@example.test": [REFUND_LIMITS]}),  # exec gets nothing
        PRINCIPALS,
    ).run(
        suite(
            case(case_id="agent-1", caller="agent"),
            case(case_id="exec-1", caller="exec", gold=(GoldReference(COMPENSATION),)),
        )
    )

    assert report.metric("recall@10") == 0.5
    breakdown = report.by_caller()
    assert breakdown["agent"]["recall@10"] == 1.0
    assert breakdown["exec"]["recall@10"] == 0.0


def test_the_breakdown_covers_every_caller_in_the_suite():
    report = EvalRunner(
        corpus(), scripted({"agent@example.test": [REFUND_LIMITS]}), PRINCIPALS
    ).run(
        suite(
            case(case_id="a", caller="agent"),
            case(case_id="e", caller="exec", gold=(GoldReference(COMPENSATION),)),
        )
    )
    assert sorted(report.by_caller()) == ["agent", "exec"]


def test_a_result_records_who_asked():
    report = EvalRunner(corpus(), scripted({}), PRINCIPALS).run(suite(case()))
    assert report.results[0].subject_id == "agent@example.test"


# --- against a real store -------------------------------------------------


def test_a_real_hybrid_search_finds_each_callers_own_answer():
    """The harness pointed at the thing it measures."""
    store = corpus()
    retrieve = store_retriever(store, EMBEDDER, limit=10)
    report = EvalRunner(store, retrieve, PRINCIPALS).run(
        suite(
            case(case_id="agent-1", caller="agent"),
            case(
                case_id="exec-1",
                caller="exec",
                gold=(GoldReference(COMPENSATION),),
                forbidden=(GoldReference(REFUNDS),),
            ),
        )
    )

    assert report.is_safe
    assert report.failed == ()
    assert report.metric("recall@10") == 1.0


def test_a_real_search_never_shows_a_caller_the_other_document():
    store = corpus()
    report = EvalRunner(store, store_retriever(store, EMBEDDER), PRINCIPALS).run(
        suite(
            case(case_id="agent-1", caller="agent"),
            case(case_id="exec-1", caller="exec", gold=(GoldReference(COMPENSATION),)),
        )
    )
    retrieved = {result.caller: set(result.retrieved) for result in report.results}
    assert "c1" not in retrieved["agent"]
    assert retrieved["exec"] == {"c1"}


def test_store_retriever_respects_its_limit():
    store = corpus()
    hits = store_retriever(store, EMBEDDER, limit=1)(
        "who approves something over 500", AGENT
    )
    assert len(hits) == 1


def test_a_case_result_is_frozen():
    """Reports get written to disk and compared between runs."""
    report = EvalRunner(corpus(), scripted({}), PRINCIPALS).run(suite(case()))
    with pytest.raises(FrozenInstanceError):
        report.results[0].case_id = "other"  # type: ignore[misc]
    assert isinstance(report.results[0], CaseResult)


# --- reranking as a strategy under test -----------------------------------


def test_a_reranking_retriever_returns_what_the_reranker_ordered():
    store = corpus()
    retrieve = reranking_retriever(
        store, EMBEDDER, ScoreBlendReranker(), candidates=50, limit=10
    )
    report = EvalRunner(store, retrieve, PRINCIPALS, k=10).run(suite(case()))
    assert report.is_safe
    assert report.results[0].metrics["recall@10"] == 1.0


def test_a_candidate_pool_below_the_limit_is_rejected():
    """A reranker handed exactly what will be returned can only reorder what
    fusion already chose, so the one thing it is for is unavailable."""
    with pytest.raises(ValueError, match="at least limit"):
        reranking_retriever(
            corpus(), EMBEDDER, ScoreBlendReranker(), candidates=5, limit=10
        )


def test_reranking_cannot_reach_another_callers_documents():
    """The reranker runs after the filter; widening the pool must not widen
    access. The pool here is far larger than the corpus."""
    store = corpus()
    retrieve = reranking_retriever(
        store, EMBEDDER, ScoreBlendReranker(), candidates=500, limit=10
    )
    report = EvalRunner(store, retrieve, PRINCIPALS, k=10).run(
        suite(
            case(case_id="agent-1", caller="agent"),
            case(case_id="exec-1", caller="exec", gold=(GoldReference(COMPENSATION),)),
        )
    )
    assert report.is_safe
    retrieved = {result.caller: set(result.retrieved) for result in report.results}
    assert "c1" not in retrieved["agent"]


def test_the_report_records_what_produced_its_numbers():
    """A stored baseline without the strategy is unusable: two reports can
    differ entirely because one reranked, and no metric says so."""
    store = corpus()
    report = EvalRunner(
        store,
        store_retriever(store, EMBEDDER),
        PRINCIPALS,
        strategy="single-shot hybrid search",
    ).run(suite(case()))
    assert report.strategy == "single-shot hybrid search"
    assert report.to_raw()["strategy"] == "single-shot hybrid search"


def test_an_unrecorded_strategy_is_empty_rather_than_invented():
    report = EvalRunner(corpus(), scripted({}), PRINCIPALS).run(suite(case()))
    assert report.strategy == ""
