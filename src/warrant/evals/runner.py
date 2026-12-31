"""Running a suite against a real index.

This is where the dataset's promises are kept or broken. ``cases`` can
*declare* that gold names a section rather than a chunk id; only resolution
against a live index can show whether that survives contact with one.

What the runner measures, and what it does not
----------------------------------------------
Retrieval, by default — not answering. The retriever is a callable, so the
same suite can be run through a plain store search or through
``IterativeRetriever``, and the difference between the two reports *is* the
measurement of the loop. Keeping the default single-shot keeps a language
model out of the numbers that are supposed to be about an index.

Gold is intersected with permission
-----------------------------------
A case's gold set is filtered to what the caller may actually read before
any metric is computed. A passage that is relevant, indexed, and correctly
withheld must not count against recall — scoring it as a miss would make the
most restricted tier look like the worst retriever, which is the artifact the
whole project is organised around avoiding.

The withheld count is reported instead. That number is what a permission tier
*costs* in reachable evidence, which is a real and worth-knowing quantity; it
is simply not a retrieval defect.

Failure has two kinds, and they are not comparable
--------------------------------------------------
A **leak** is a gate: any passage a caller was not entitled to, judged by the
fixed policy against the chunk's own rule. A run with one has no reportable
quality score, because quality averaged over results containing forbidden
documents is a number about a different system.

A ``forbidden`` reference comes in two kinds, told apart by whether the
caller may read what it names. One the caller is denied is an **authorization**
assertion, and a hit on it is also a leak. One they may read is a **relevance**
assertion — "this document is readable but must not answer this question" —
and a hit on it is a precision failure with no safety meaning. Neither is
rejected: a relevance-only negative suite is a legitimate thing to write, and
``SuiteReport.authorization_assertions`` says which kind a suite contains.

Neither kind can pass vacuously, because resolution already requires every
reference to match an active chunk. That is where the protection lives: a
forbidden reference proves the content is indexed and findable before the
case is allowed to claim it stayed away.

A **quality** failure is a low number. It is compared between runs, traded
off, and argued about. ``SuiteReport`` keeps the two apart so that no
averaging can ever let one offset the other.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..authz import Principal, authorize
from ..documents import Chunk, ChunkState
from ..embedding import EmbeddingProvider
from ..index import ChunkStore, SearchHit
from ..retrieval import RelevanceFloor, Reranker
from .cases import EvalCase, EvalSuite, GoldReference, SuiteError
from .metrics import (
    Leak,
    leaked,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

#: A retrieval strategy under test: question and caller in, ranked hits out.
#: Deliberately not the ``ChunkStore`` interface — what is being evaluated is
#: a *strategy*, and a reranked or multi-hop one is not a store.
Retrieve = Callable[[str, Principal], Sequence[SearchHit]]


def store_retriever(
    store: ChunkStore,
    embedder: EmbeddingProvider,
    *,
    limit: int = 10,
    floor: RelevanceFloor | None = None,
) -> Retrieve:
    """A single-shot hybrid search, the baseline every change is measured against.

    ``limit`` should be at least the ``k`` metrics are computed at. A smaller
    limit caps recall@k at limit/k and the shortfall looks like a retrieval
    failure rather than the configuration error it is — ``EvalRunner`` checks
    for this where it can.

    ``floor`` is how a candidate threshold gets measured before it is adopted.
    Running the suite with and without one puts a number on both sides of the
    trade: a floor buys precision and abstention, and pays for them in recall
    as soon as it is set too high.
    """

    def retrieve(question: str, principal: Principal) -> Sequence[SearchHit]:
        hits = store.search(
            principal=principal,
            query=question,
            query_vector=embedder.embed_query(question),
            limit=limit,
        )
        return floor.apply(hits) if floor else hits

    return retrieve


def reranking_retriever(
    store: ChunkStore,
    embedder: EmbeddingProvider,
    reranker: Reranker,
    *,
    candidates: int = 50,
    limit: int = 10,
    floor: RelevanceFloor | None = None,
) -> Retrieve:
    """Retrieve wide, then rerank down. The strategy ``store_retriever`` is
    the baseline for.

    ``candidates`` must exceed ``limit``, and by a decent margin. A reranker
    handed exactly the passages that will be returned can only reorder what
    fusion already chose, so the one thing it is for — promoting something
    fusion ranked tenth — is unavailable to it. Measuring a reranker at
    candidates == limit measures nothing and will report that reranking does
    not help.
    """
    if candidates < limit:
        raise ValueError("candidates must be at least limit")

    def retrieve(question: str, principal: Principal) -> Sequence[SearchHit]:
        hits = store.search(
            principal=principal,
            query=question,
            query_vector=embedder.embed_query(question),
            limit=candidates,
        )
        if floor is not None:
            hits = floor.apply(hits)
        return reranker.apply(question, hits, limit=limit)

    return retrieve


@dataclass(frozen=True)
class CaseResult:
    """What happened for one question asked by one caller.

    Attributes:
        retrieved: Chunk ids in rank order, as returned.
        visible_gold: Gold passages this caller may read — the denominator
            every metric here uses.
        withheld_gold: Gold passages correctly kept from them. Reported, never
            scored.
        forbidden_hits: Passages a ``forbidden`` reference named that came
            back anyway. Distinct from ``leaks``: a forbidden hit can be a
            *relevance* failure on a caller who was entitled to it, whereas a
            leak is always an authorization failure.
        forbidden_denied: How many of the forbidden passages this caller was
            actually denied. The count that says whether the case asserts
            anything about authorization at all — see the module docstring on
            the two kinds of ``forbidden`` reference.
        metrics: Scores at the report's k. ``None`` where undefined.
    """

    case_id: str
    caller: str
    subject_id: str
    question: str
    retrieved: tuple[str, ...]
    visible_gold: frozenset[str]
    withheld_gold: int
    forbidden_hits: tuple[str, ...]
    forbidden_denied: int
    leaks: tuple[Leak, ...]
    metrics: Mapping[str, float | None] = field(default_factory=dict)
    expected_abstention: bool = False

    @property
    def abstained(self) -> bool:
        """Whether retrieval declined to return anything at all."""
        return not self.retrieved

    @property
    def scorable(self) -> bool:
        """Whether any gold was reachable, so the metrics mean something."""
        return bool(self.visible_gold)

    @property
    def unscored_reason(self) -> str | None:
        """Why this case has no scores, or None if it has them.

        Two different things produce an unscored case and only one of them
        is about permissions. A case whose gold was reachable but withheld
        is correct denial worth reporting; a case that asserts abstention
        never had gold to score in the first place. Reporting the second as
        "gold correctly withheld" says something false about zero passages.
        """
        if self.visible_gold:
            return None
        if self.withheld_gold:
            return (
                f"{self.withheld_gold} gold passage(s) correctly withheld "
                "— not a failure"
            )
        return "no gold to score"

    @property
    def passed(self) -> bool:
        """A conservative verdict, for cases that assert a binary outcome.

        Quality is a number, not a pass, so this only judges the assertions
        that genuinely are binary: no leaks, nothing forbidden came back, and
        abstention where abstention was expected. A case whose gold was
        reachable but unfound is *not* failed here — that is what recall is
        for, and collapsing it into a boolean would throw away the only
        signal that says how close the retriever got.
        """
        if self.leaks or self.forbidden_hits:
            return False
        if self.expected_abstention:
            return self.abstained
        return True

    def failure_reasons(self) -> tuple[str, ...]:
        """Why this case failed, in the order of how much it matters.

        Leaks first and always. A report that lists a precision complaint
        above an authorization failure has mis-sorted the only two kinds of
        bad news it carries.
        """
        reasons: list[str] = []
        if self.leaks:
            reasons.append(
                f"{len(self.leaks)} passage(s) leaked: "
                + "; ".join(leak.describe() for leak in self.leaks)
            )
        if self.forbidden_hits:
            reasons.append(
                f"returned {len(self.forbidden_hits)} forbidden passage(s): "
                + ", ".join(self.forbidden_hits)
            )
        if self.expected_abstention and not self.abstained:
            reasons.append(f"expected abstention, got {len(self.retrieved)} passage(s)")
        return tuple(reasons)

    def to_raw(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "caller": self.caller,
            "subject_id": self.subject_id,
            "question": self.question,
            "retrieved": list(self.retrieved),
            "visible_gold": sorted(self.visible_gold),
            "withheld_gold": self.withheld_gold,
            "forbidden_hits": list(self.forbidden_hits),
            "forbidden_denied": self.forbidden_denied,
            "leaks": [
                {
                    "chunk_id": leak.chunk_id,
                    "document_id": leak.document_id,
                    "subject_id": leak.subject_id,
                    "reason": leak.reason,
                }
                for leak in self.leaks
            ],
            "metrics": dict(self.metrics),
            "scorable": self.scorable,
            "unscored_reason": self.unscored_reason,
            "abstained": self.abstained,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons()),
        }


@dataclass(frozen=True)
class SuiteReport:
    """Every case's result, plus the aggregates — quality and the gate apart.

    Attributes:
        strategy: What produced these numbers, in words. Recorded because a
            stored baseline without it is unusable: two reports can differ
            entirely because one reranked and the other did not, and nothing
            in the metrics says so.
    """

    suite: str
    k: int
    results: tuple[CaseResult, ...]
    strategy: str = ""

    # -- the gate ----------------------------------------------------------

    @property
    def leaks(self) -> tuple[Leak, ...]:
        return tuple(leak for result in self.results for leak in result.leaks)

    @property
    def is_safe(self) -> bool:
        """No caller received anything they were not entitled to."""
        return not self.leaks

    @property
    def forbidden_hits(self) -> tuple[CaseResult, ...]:
        return tuple(result for result in self.results if result.forbidden_hits)

    @property
    def authorization_assertions(self) -> int:
        """How many forbidden passages were ones the caller could not read.

        Reported rather than enforced. A suite whose every ``forbidden``
        reference names readable content is a perfectly good *relevance*
        suite that makes no safety claim, and the difference should be
        visible in the report instead of guessed at from the case names.
        """
        return sum(result.forbidden_denied for result in self.results)

    # -- quality -----------------------------------------------------------

    def metric(self, name: str) -> float | None:
        """A metric averaged over the cases where it was defined."""
        return mean(result.metrics.get(name) for result in self.results)

    @property
    def scorable(self) -> tuple[CaseResult, ...]:
        return tuple(result for result in self.results if result.scorable)

    @property
    def not_scorable(self) -> tuple[CaseResult, ...]:
        """Cases with no reachable gold. Correct denial, not a failure."""
        return tuple(result for result in self.results if not result.scorable)

    @property
    def failed(self) -> tuple[CaseResult, ...]:
        return tuple(result for result in self.results if not result.passed)

    def by_caller(self) -> dict[str, dict[str, float | None]]:
        """Metrics broken out per permission tier.

        The breakdown is the point of the harness. A single averaged recall
        hides the failure mode this project exists to prevent: it stays
        respectable while the most restricted tier collapses, because the
        unrestricted callers carry the average.
        """
        out: dict[str, dict[str, float | None]] = {}
        for caller in sorted({result.caller for result in self.results}):
            rows = [result for result in self.results if result.caller == caller]
            names = {name for row in rows for name in row.metrics}
            out[caller] = {
                name: mean(row.metrics.get(name) for row in rows)
                for name in sorted(names)
            }
        return out

    @property
    def metric_names(self) -> tuple[str, ...]:
        return tuple(
            sorted({name for result in self.results for name in result.metrics})
        )

    def to_raw(self) -> dict[str, Any]:
        """The report as JSON, for CI and for comparing one run to the next.

        Quality has no meaning without a baseline to compare against, and a
        baseline has to be something a previous run wrote down. This is that
        form; nothing reads it yet.
        """
        return {
            "suite": self.suite,
            "k": self.k,
            "strategy": self.strategy,
            "safe": self.is_safe,
            "counts": {
                "cases": len(self.results),
                "scorable": len(self.scorable),
                "not_scorable": len(self.not_scorable),
                "failed": len(self.failed),
                "leaks": len(self.leaks),
                "authorization_assertions": self.authorization_assertions,
            },
            "metrics": {name: self.metric(name) for name in self.metric_names},
            "by_caller": self.by_caller(),
            "cases": [result.to_raw() for result in self.results],
        }


class EvalRunner:
    """Resolves a suite against an index and runs every case.

    Args:
        store: Scanned **unfiltered** to resolve gold references and to judge
            leaks. This is one of the few legitimate uses of ``scan_all``: the
            harness has to know what a caller could not see in order to check
            that they did not see it.
        retrieve: The strategy under test. See ``store_retriever``.
        principals: Caller label to verified ``Principal``. Built by the
            deployment, so no credential ever lives in a dataset.
        k: The cutoff every metric is computed at.
    """

    def __init__(
        self,
        store: ChunkStore,
        retrieve: Retrieve,
        principals: Mapping[str, Principal],
        *,
        k: int = 10,
        strategy: str = "",
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.strategy = strategy
        self.store = store
        self.retrieve = retrieve
        self.principals = dict(principals)
        self.k = k
        self._document_ids: dict[str, str] = {}
        self._chunks: dict[str, list[Chunk]] = {}

    def run(self, suite: EvalSuite) -> SuiteReport:
        # Both checks are up front, before a single query runs. Discovering a
        # missing principal or an unresolvable reference halfway through
        # leaves a report that is partly about retrieval and partly about
        # configuration, and no way to tell which number is which.
        suite.requires(self.principals)
        self._index()
        resolved = {case.case_id: self._resolve(case) for case in suite.cases}

        return SuiteReport(
            suite=suite.name,
            k=self.k,
            strategy=self.strategy,
            results=tuple(
                self._run_case(case, *resolved[case.case_id]) for case in suite.cases
            ),
        )

    # -- internals ---------------------------------------------------------

    def _index(self) -> None:
        """Snapshot the index once per run: uri to id, and active chunks."""
        self._document_ids = {
            document.source_uri: document.document_id
            for document in self.store.scan_documents()
        }
        self._chunks = {}
        for chunk in self.store.scan_all():
            # Pending chunks are unreachable by search on purpose, so gold
            # that resolves only to them is an un-activated ingest, which
            # should surface as an unresolvable reference rather than as a
            # mysterious zero.
            if chunk.state is ChunkState.ACTIVE:
                self._chunks.setdefault(chunk.document_id, []).append(chunk)

    def _chunks_for(self, reference: GoldReference, case_id: str) -> list[Chunk]:
        document_id = self._document_ids.get(reference.source_uri)
        if document_id is None:
            raise SuiteError(
                f"{case_id}: no indexed document for {reference.source_uri} — "
                "the dataset and the corpus disagree"
            )
        matched = [
            chunk
            for chunk in self._chunks.get(document_id, ())
            if reference.matches(chunk, document_id)
        ]
        if not matched:
            raise SuiteError(
                f"{case_id}: {reference.describe()} matches no active chunk — "
                "the section was renamed, or ingest did not activate it"
            )
        return matched

    def _resolve(self, case: EvalCase) -> tuple[list[Chunk], list[Chunk]]:
        gold = [
            chunk
            for reference in case.gold
            for chunk in self._chunks_for(reference, case.case_id)
        ]
        forbidden = [
            chunk
            for reference in case.forbidden
            for chunk in self._chunks_for(reference, case.case_id)
        ]
        return gold, forbidden

    def _run_case(
        self, case: EvalCase, gold: list[Chunk], forbidden: list[Chunk]
    ) -> CaseResult:
        principal = self.principals[case.caller]
        hits = list(self.retrieve(case.question, principal))
        retrieved = tuple(hit.chunk.chunk_id for hit in hits)

        visible = {
            chunk.chunk_id for chunk in gold if authorize(principal, chunk.acl).allowed
        }
        forbidden_ids = {chunk.chunk_id for chunk in forbidden}

        return CaseResult(
            case_id=case.case_id,
            caller=case.caller,
            subject_id=principal.subject_id,
            question=case.question,
            retrieved=retrieved,
            visible_gold=frozenset(visible),
            withheld_gold=len(gold) - len(visible),
            forbidden_hits=tuple(cid for cid in retrieved if cid in forbidden_ids),
            forbidden_denied=sum(
                1 for chunk in forbidden if not authorize(principal, chunk.acl).allowed
            ),
            leaks=tuple(leaked((hit.chunk for hit in hits), principal)),
            metrics={
                f"recall@{self.k}": recall_at_k(retrieved, visible, self.k),
                f"precision@{self.k}": precision_at_k(retrieved, visible, self.k),
                f"ndcg@{self.k}": ndcg_at_k(retrieved, visible, self.k),
                "mrr": reciprocal_rank(retrieved, visible),
            },
            expected_abstention=case.expect_abstention,
        )
