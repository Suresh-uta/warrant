"""Ranking metrics, and the one number that is not a metric.

Every function here is a pure function of ranked chunk ids against a gold
set, so they are testable without a corpus, a model, or a store.

Undefined is not zero
---------------------
Each metric returns ``None`` when it is undefined for a case rather than
``0.0``, and ``mean`` skips those. The distinction is load-bearing.

A restricted caller can have a gold set that is empty *after* intersecting
with what they are permitted to read — the passages exist, they are relevant,
and withholding them is correct. Scoring that case zero and averaging it in
makes correct denial look identical to a retrieval failure, and the more
restricted the tier, the worse its score gets. That is precisely the artifact
this project claims to avoid in retrieval; reproducing it in the measurement
would hide it rather than show it.

So: a case with no visible gold is *not scorable*, the report counts those
separately, and the average is over the cases that could be scored.

Leakage is a gate, not a metric
-------------------------------
``leaked`` counts returned passages the caller was not entitled to. It is not
averaged, not trended, and not traded off against recall. A run with leakage
above zero has no reportable quality score at all, because quality measured
over results that include forbidden documents is a number about the wrong
system.

It is computed with ``warrant.authz.authorize`` — the fixed policy — against
each returned chunk's own copy of its document's rule. Not with ``AclFilter``,
and not by asking the store whether the store was right. If the filter is
wrong, a check that reuses the filter agrees with it.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from math import log2

from ..authz import Principal, authorize
from ..documents import Chunk


def _distinct(ranked: Sequence[str], k: int) -> list[str]:
    """The first k ids, de-duplicated, order preserved.

    A store should not return a chunk twice, but during the window where two
    document versions are briefly both active it can return near-duplicates,
    and version de-duplication happens at rerank, which is downstream of
    retrieval. De-duplicating here keeps a transient write-path artifact from
    reading as a precision change.
    """
    seen: set[str] = set()
    out: list[str] = []
    for chunk_id in ranked[:k]:
        if chunk_id not in seen:
            seen.add(chunk_id)
            out.append(chunk_id)
    return out


def recall_at_k(ranked: Sequence[str], gold: Collection[str], k: int) -> float | None:
    """Fraction of the gold set found in the top k. None if gold is empty.

    The headline number for permission-aware retrieval, because it is the one
    that moves when a filter is applied to the wrong side of scoring.
    """
    if not gold or k <= 0:
        return None
    found = set(_distinct(ranked, k)) & set(gold)
    return len(found) / len(gold)


def precision_at_k(
    ranked: Sequence[str], gold: Collection[str], k: int
) -> float | None:
    """Fraction of the returned passages that are gold.

    Divided by **how many came back**, not by k. Standard precision@k divides
    by k, which means a caller whose entire visible corpus is three chunks
    cannot score above 0.3 at k=10 however perfect the ranking. That penalty
    is a property of their permissions, not of the retriever, and it would
    show up as the restricted tiers scoring worst — the exact illusion this
    module is built to avoid.
    """
    if not gold or k <= 0:
        return None
    retrieved = _distinct(ranked, k)
    if not retrieved:
        return 0.0
    return len(set(retrieved) & set(gold)) / len(retrieved)


def reciprocal_rank(ranked: Sequence[str], gold: Collection[str]) -> float | None:
    """1/rank of the first gold passage, or 0.0 if none appears.

    Answers "how far does a reader have to scroll", which is the question that
    matters when a model sees only the top few passages.
    """
    if not gold:
        return None
    golden = set(gold)
    for position, chunk_id in enumerate(_distinct(ranked, len(ranked)), start=1):
        if chunk_id in golden:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: Collection[str], k: int) -> float | None:
    """Normalized discounted cumulative gain, binary relevance.

    Earns its place beside MRR because a gold set here is usually a whole
    section rather than one passage. MRR only sees the first hit, so it cannot
    tell "found three of three, interleaved with noise" from "found three of
    three, consecutively" — which is the difference a reranker is supposed to
    make.
    """
    if not gold or k <= 0:
        return None
    golden = set(gold)
    gained = sum(
        1.0 / log2(position + 2)
        for position, chunk_id in enumerate(_distinct(ranked, k))
        if chunk_id in golden
    )
    ideal = sum(1.0 / log2(position + 2) for position in range(min(len(golden), k)))
    return gained / ideal


def mean(values: Iterable[float | None]) -> float | None:
    """Average of the defined values. None when nothing was scorable."""
    defined = [value for value in values if value is not None]
    if not defined:
        return None
    return sum(defined) / len(defined)


@dataclass(frozen=True)
class Leak:
    """One passage that reached a caller who was not entitled to it.

    Attributes:
        reason: The policy's own denial reason. Carried because *which* rule
            should have stopped it says where to look: a clearance reason
            points at the ordinal comparison, a group reason at set
            intersection or hierarchy expansion.
    """

    chunk_id: str
    document_id: str
    subject_id: str
    reason: str

    def describe(self) -> str:
        return (
            f"{self.subject_id} received {self.chunk_id} "
            f"from {self.document_id} ({self.reason})"
        )


def leaked(chunks: Iterable[Chunk], principal: Principal) -> list[Leak]:
    """Passages this caller should not have received, re-judged by the policy.

    The independent oracle. Every retrieval path in Warrant is supposed to
    make this return an empty list; it exists so that "supposed to" is
    measured on every run rather than argued from the design.
    """
    leaks: list[Leak] = []
    for chunk in chunks:
        decision = authorize(principal, chunk.acl)
        if not decision.allowed:
            leaks.append(
                Leak(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    subject_id=principal.subject_id,
                    reason=decision.reason,
                )
            )
    return leaks
