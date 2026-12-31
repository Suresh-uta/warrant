"""The chunk store interface.

A store holds chunks and answers searches over them. Its whole reason for
existing as an abstraction is that the access filter has to be expressed in
each backend's own query language — a Postgres ``WHERE``, an OpenSearch bool
filter — and that translation is the one place a leak can be introduced
without anything erroring.

So the interface is shaped to make the safe thing the only convenient thing.

**``search`` takes a Principal, not a filter.** The store derives the filter
itself. A caller cannot hand it one they assembled by hand, which removes the
possibility of assembling it wrongly.

**``principal`` is required, with no default and no nullable form.** A search
that forgets to filter does not construct. There is no flag that turns
filtering off.

**Unfiltered access exists, under a name that says so.** Reindexing and
reconciliation genuinely must see every chunk. They call ``scan_all``, which
is documented as unsafe for serving. Separating them means nobody is ever
tempted to add ``search(principal=None)`` — the capability they wanted is
already there, under its own name.

Every adapter must reproduce ``warrant.authz.admits`` exactly. The in-memory
store is the reference; ``tests/test_index.py`` asserts the equivalence
against ``authorize`` directly.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ..authz import DocumentACL, Principal
from ..documents import Chunk, Document
from ..embedding import Vector


@dataclass(frozen=True)
class SearchHit:
    """One result, with the fused score and each leg's contribution.

    The per-leg scores are kept because the fused score carries no
    information about *how good* a match is. Reciprocal rank fusion uses
    positions, so a chunk ranked first by both legs always scores the same
    whether it was a perfect match or merely the least bad of three bad
    options. Only the leg scores can tell those apart.

    That is what ``warrant.retrieval.RelevanceFloor`` reads, and only
    ``vector_score``: BM25's statistics are computed over what each caller may
    see, so a floor on ``keyword_score`` would vary by caller (ADR 0004). A
    search returns everything it found regardless — nothing here applies a
    floor, because a store's job is to report what matched and how well, not
    to decide what was worth matching.

    ``vector_score`` may be ``None`` where the vector leg scored only its own
    top *k*, as a kNN query does. That absence is load-bearing downstream: it
    is the difference between "far away" and "never measured", and the floor
    treats it as the latter.
    """

    chunk: Chunk
    score: float
    keyword_score: float | None = None
    vector_score: float | None = None


class ChunkStore(ABC):
    """Stores chunks and their vectors, and searches them under a filter."""

    # -- writing -----------------------------------------------------------

    @abstractmethod
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        """Store chunks and their vectors, replacing any with the same id.

        Chunks arrive ``PENDING`` from the chunker and stay invisible to
        search until ``activate`` is called. Writing is therefore always safe
        to retry: a redelivered message overwrites rows nobody can see yet.
        """

    @abstractmethod
    def activate(self, document_id: str, version: int) -> int:
        """Make one version's chunks visible to search. Returns how many.

        The flip is per-chunk and not atomic, so two versions can briefly be
        active together. That is a known and accepted gap — it shows a
        duplicate result, deduplicated later at rerank. It is not a security
        gap, because ``update_acl`` has already run (see ADR 0003).
        """

    @abstractmethod
    def update_acl(self, document_id: str, acl: DocumentACL) -> int:
        """Rewrite the access rule on a document's chunks in place.

        The first step of any update that changes permissions, and the reason
        the access fields are stored flat on each chunk rather than joined
        from a documents table. Narrowing is monotonically safe — applying it
        before any content work cannot expose anything — so this closes the
        leak window that both naive update orderings leave open.
        """

    @abstractmethod
    def delete_document(
        self, document_id: str, *, keep_version: int | None = None
    ) -> int:
        """Delete a document's chunks. Returns how many were removed.

        Args:
            keep_version: Spare this version. Used after ``activate`` to drop
                the previous one. Omit to remove the document entirely, which
                is what reconciliation does when a source document is gone.
        """

    # -- reading -----------------------------------------------------------

    @abstractmethod
    def search(
        self,
        *,
        principal: Principal,
        query: str,
        query_vector: Vector,
        limit: int = 100,
    ) -> list[SearchHit]:
        """Find the chunks this caller may see, best first.

        Hybrid: a keyword leg over ``query`` and a vector leg over
        ``query_vector``, combined by rank fusion. Both are needed because
        each fails where the other works — semantic similarity is poor at
        exact identifiers, and keyword matching is blind to paraphrase.

        The caller supplies both forms of the query. The store deliberately
        knows nothing about embedding models, so it cannot produce the vector
        itself.

        The filter is applied inside the query, before scoring — never to the
        results. Post-filtering would leave a restricted caller with far fewer
        than ``limit`` candidates to rerank, degrading their results in
        proportion to how restricted they are.

        Only ``ACTIVE`` chunks are ever returned.
        """

    @abstractmethod
    def put_document(self, document: Document) -> None:
        """Record a document's metadata: title, dates, source, hashes.

        Chunks carry a copy of the *access rule* because the search filter
        has to be an index predicate. Title and expiry are different — they
        are read after retrieval, for a handful of chunks, so a lookup is
        cheap and denormalising them onto every chunk would mean re-stamping
        the whole document to correct a title.
        """

    @abstractmethod
    def get_document(
        self, document_id: str, *, principal: Principal
    ) -> Document | None:
        """Metadata for one document, if this caller may see it.

        Checked against the document's own rule even though it returns no
        content. A title is not nothing: knowing that a document called
        "Executive Compensation Review" exists is itself disclosure.
        """

    @abstractmethod
    def get(self, chunk_id: str, *, principal: Principal) -> Chunk | None:
        """Fetch one chunk by id, if this caller may see it.

        Takes a principal for the same reason ``search`` does: a direct fetch
        is a retrieval path too, and the obvious way to leak past a filtered
        search is a lookup that does not re-check.
        """

    @abstractmethod
    def scan_documents(self) -> Iterator[Document]:
        """Every document record, **unfiltered**. For reconciliation only.

        Reconciliation has to diff what is indexed against what the source
        still has, which means seeing everything regardless of who is asking.
        Named like ``scan_all`` for the same reason.
        """

    @abstractmethod
    def scan_all(self) -> Iterator[Chunk]:
        """Every chunk, in no order, **with no access filtering at all**.

        For reindexing and reconciliation only. Never serve its output to a
        caller. It is deliberately not named ``search`` and deliberately takes
        no principal, so that using it unsafely has to be a decision rather
        than an oversight.
        """
