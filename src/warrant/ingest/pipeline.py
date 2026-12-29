"""The ingest pipeline: a source document becomes searchable chunks.

Every stage built so far, in order, plus the decisions about *whether* to run
them and in what sequence.

Doing nothing is the common case
--------------------------------
Most ingest events are for documents that have not changed. A queue
redelivers, a scheduled crawl re-lists the corpus, someone touches a file
without editing it. Three hashes decide what work is actually needed:

    content_hash   the bytes            → changed? reparse everything
    acl_hash       the access rule      → changed? a cheap in-place update
    config_hash    parser/chunker/model → changed? reprocess, same content

If all three match, the event is a no-op. That is what makes ingestion
idempotent, and it is why an at-least-once queue is safe to point at this.

When something *has* changed, those three hashes only answer whether to
reprocess, not how much of it to redo. ``config_hash`` covers the parser, the
chunker and both models together, so changing the embedding model alone makes
it differ and every document reparses. The optional ``StageCache`` is what
makes the difference: each stage reads and writes its own artifact under a key
covering only the config that stage depends on, so a model swap reuses the
parse. See ``cache.py`` — including why nothing cached may carry an access
rule.

Order is a security property
----------------------------
When an access rule changes, it is applied **first**, in place, before any
content work begins (ADR 0003). Narrowing is monotonically safe — tightening
a rule early cannot expose anything — so doing it first removes the window
that both naive orderings leave open. Content then follows the
pending → activate → delete-old sequence, which is about version consistency
rather than access, and is allowed to be briefly imperfect because a
duplicate result is a cosmetic problem.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from pathlib import PurePosixPath
from typing import TypeVar

from ..chunking import StructuralChunker
from ..documents import (
    Block,
    Chunk,
    ChunkDraft,
    Document,
    chunks_for,
    content_hash_of,
    make_document_id,
)
from ..embedding import EmbeddingProvider, Vector
from ..enrichment import ContextualEnricher
from ..index import ChunkStore
from ..parsing import ParseError, parser_for
from ..sources import SourceConnector, SourceError
from .cache import (
    ArtifactError,
    StageCache,
    StageConfig,
    decode_blocks,
    decode_drafts,
    decode_vectors,
    encode_blocks,
    encode_drafts,
    encode_vectors,
    stage_keys,
)

_Artifact = TypeVar("_Artifact")


class Outcome(StrEnum):
    """What ingesting one document actually did."""

    INDEXED = "indexed"
    UNCHANGED = "unchanged"
    ACL_UPDATED = "acl_updated"
    METADATA_UPDATED = "metadata_updated"
    DELETED = "deleted"
    FAILED = "failed"


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    uri: str
    outcome: Outcome
    version: int | None = None
    chunks: int = 0
    detail: str | None = None

    @property
    def ok(self) -> bool:
        return self.outcome is not Outcome.FAILED


@dataclass(frozen=True)
class ReconcileReport:
    """What a reconciliation pass found."""

    checked: int
    deleted: tuple[str, ...]

    @property
    def is_clean(self) -> bool:
        return not self.deleted


class IngestPipeline:
    """Runs a document from its source into the index.

    Args:
        enricher: Optional. Without it chunks are indexed with no generated
            context — findable by their own words only. Left optional because
            it is the one stage needing a model, and the system should be
            runnable, testable, and demonstrable without credentials.
        cache: Optional. Without it every stage runs on every reprocess,
            which is correct but wasteful. With it, a stage whose inputs and
            config are unchanged is skipped. Optional rather than on by
            default because a cache that is shared, stale, or wrongly scoped
            is a worse failure than the cost it saves — a deployment opts in
            once it has decided where the artifacts live.
    """

    def __init__(
        self,
        source: SourceConnector,
        store: ChunkStore,
        embedder: EmbeddingProvider,
        *,
        chunker: StructuralChunker | None = None,
        enricher: ContextualEnricher | None = None,
        cache: StageCache | None = None,
    ) -> None:
        self.source = source
        self.store = store
        self.embedder = embedder
        self.chunker = chunker or StructuralChunker()
        self.enricher = enricher
        self.cache = cache

    # -- one document ------------------------------------------------------

    def ingest(self, uri: str) -> IngestResult:
        """Bring one document up to date. Safe to call repeatedly."""
        document_id = make_document_id(self.source.source_type, uri)

        try:
            fetched = self.source.fetch(uri)
        except SourceError as error:
            return IngestResult(document_id, uri, Outcome.FAILED, detail=str(error))

        existing = self._existing(document_id)
        content_hash = content_hash_of(fetched.data)
        config = self._stage_config(uri)
        config_hash = config.fingerprint
        acl_hash = sha256(fetched.acl.acl_hash_input().encode()).hexdigest()

        acl_changed = existing is not None and existing.acl_hash != acl_hash
        content_changed = existing is None or existing.content_hash != content_hash
        config_changed = existing is not None and existing.config_hash != config_hash

        # Metadata is compared field by field rather than hashed. Content and
        # config earn a hash because one is large and the other is derived;
        # these four are small and already on the record, so an exact
        # comparison is cheaper to reason about than another hash to keep in
        # step.
        #
        # It has to be compared at all because metadata can change while the
        # content does not. Editing Markdown front matter rewrites the file,
        # so the content hash catches it; a sidecar beside a PDF does not
        # touch the PDF, and before this the new title was simply discarded.
        metadata = {
            "title": fetched.title,
            "effective_date": fetched.effective_date,
            "expiry_date": fetched.expiry_date,
            "last_verified": fetched.last_verified,
        }
        metadata_changed = existing is not None and any(
            getattr(existing, field) != value for field, value in metadata.items()
        )

        # 1. The rule first, always, and before deciding whether to stop.
        #    Applied to pending chunks as well as active ones, so a half
        #    finished update cannot activate the old permissions later.
        if acl_changed:
            self.store.update_acl(document_id, fetched.acl)

        # 2. Nothing else to do? Record the new rule and stop. This is the
        #    path most events take.
        if not (content_changed or config_changed):
            # content_changed is True whenever there is no existing record,
            # so reaching here proves there is one. Asserted because the
            # boolean above hides that from a type checker, and both returns
            # below read existing.version.
            assert existing is not None
            if acl_changed or metadata_changed:
                self.store.put_document(
                    Document(**{**existing.__dict__, "acl": fetched.acl, **metadata})
                )
                # The rule changing is the more serious of the two, so it
                # names the outcome when both did.
                outcome = (
                    Outcome.ACL_UPDATED if acl_changed else Outcome.METADATA_UPDATED
                )
                return IngestResult(document_id, uri, outcome, existing.version)
            return IngestResult(document_id, uri, Outcome.UNCHANGED, existing.version)

        # 3. Content work. A new version, so the old one stays searchable
        #    and correct until the new one is complete.
        version = (existing.version + 1) if existing else 1
        document = Document(
            document_id=document_id,
            version=version,
            source_type=self.source.source_type,
            source_uri=uri,
            acl=fetched.acl,
            content_hash=content_hash,
            config_hash=config_hash,
            title=fetched.title,
            effective_date=fetched.effective_date,
            expiry_date=fetched.expiry_date,
            last_verified=fetched.last_verified,
        )

        keys = stage_keys(content_hash, config)

        try:
            chunks = self._build_chunks(document, fetched.data, uri, keys)
        except ParseError as error:
            return IngestResult(document_id, uri, Outcome.FAILED, detail=str(error))

        if not chunks:
            return IngestResult(
                document_id, uri, Outcome.FAILED, detail="produced no chunks"
            )

        vectors = self._vectors(chunks, keys["embed"])

        # 4. pending → active → drop the old version.
        self.store.upsert(chunks, vectors)
        self.store.put_document(document)
        self.store.activate(document_id, version)
        self.store.delete_document(document_id, keep_version=version)

        return IngestResult(document_id, uri, Outcome.INDEXED, version, len(chunks))

    def delete(self, uri: str) -> IngestResult:
        """Remove a document entirely."""
        document_id = make_document_id(self.source.source_type, uri)
        removed = self.store.delete_document(document_id)
        return IngestResult(document_id, uri, Outcome.DELETED, chunks=removed)

    # -- the whole corpus --------------------------------------------------

    def ingest_all(self) -> list[IngestResult]:
        """Ingest everything the source lists."""
        return [self.ingest(ref.uri) for ref in self.source.list()]

    def reconcile(self) -> ReconcileReport:
        """Remove documents the source no longer has.

        The only way deletion is ever detected. Nothing in an index knows a
        document was removed at its origin; the origin has to be asked what
        still exists, and anything indexed but unlisted has gone.

        Scoped to this connector's own ``source_type``, so reconciling one
        source cannot delete another's documents.
        """
        live = {ref.uri for ref in self.source.list()}
        deleted: list[str] = []

        for document in list(self.store.scan_documents()):
            if document.source_type != self.source.source_type:
                continue
            if document.source_uri not in live:
                self.store.delete_document(document.document_id)
                deleted.append(document.source_uri)

        return ReconcileReport(checked=len(live), deleted=tuple(sorted(deleted)))

    # -- internals ---------------------------------------------------------

    def _existing(self, document_id: str) -> Document | None:
        """Read the stored record.

        Goes through ``scan_documents`` rather than ``get_document`` because
        this is the write path: it must see the record whatever its access
        rule says, and it has no caller whose permissions it could check.
        """
        for document in self.store.scan_documents():
            if document.document_id == document_id:
                return document
        return None

    def _stage_config(self, uri: str) -> StageConfig:
        """Name every setting that affects what a stage produces.

        The single source of truth for both questions the pipeline asks about
        configuration: whether a document needs reprocessing at all
        (``fingerprint``) and which stages of it can be reused
        (``stage_keys``). Deriving both from one object is deliberate — were
        they written separately, a setting added to one and not the other
        would either reprocess for no reason or, far worse, keep serving an
        artifact that no longer matches the configuration that produced it.
        """
        parser = parser_for(extension=PurePosixPath(uri).suffix)
        return StageConfig(
            parser=type(parser).__name__,
            chunker=f"{self.chunker.target_tokens}/{self.chunker.max_tokens}",
            context=self.enricher.model.model_id if self.enricher else "none",
            embedder=self.embedder.fingerprint,
        )

    def _build_chunks(
        self, document: Document, data: bytes, uri: str, keys: dict[str, str]
    ) -> list[Chunk]:
        """Run the content stages and stamp the document's identity on.

        ``chunks_for`` is outside every cache deliberately: it is the step
        that applies the access rule, and it runs on every ingest whether the
        stages before it were computed or reused.
        """
        return chunks_for(document, self._drafts(data, uri, keys))

    # -- the stages, each reusing what it can ------------------------------
    #
    # Read these bottom-up: they walk the chain *backwards*. The most
    # finished artifact that is still valid is the one worth having, because
    # reaching it skips every stage before it. That is where swapping the
    # embedding model stops re-parsing the corpus — only ``embed`` changed, so
    # the walk finds its drafts on the first look and no parser ever runs.

    def _drafts(self, data: bytes, uri: str, keys: dict[str, str]) -> list[ChunkDraft]:
        """Chunk drafts, enriched if there is an enricher."""
        if self.enricher is None:
            # With no enricher the context stage is the identity function, so
            # the chunk artifact is already the finished draft. Its key is
            # untouched by enrichment being off, which means switching an
            # enricher on later still reuses the chunking it reads from.
            return self._chunk_drafts(data, uri, keys)

        cached = self._load(keys["context"], decode_drafts)
        if cached is not None:
            return cached

        drafts = self._chunk_drafts(data, uri, keys)
        if not drafts:
            return drafts

        enriched = self.enricher.enrich(data.decode("utf-8", errors="replace"), drafts)
        self._store(keys["context"], encode_drafts(enriched))
        return enriched

    def _chunk_drafts(
        self, data: bytes, uri: str, keys: dict[str, str]
    ) -> list[ChunkDraft]:
        cached = self._load(keys["chunk"], decode_drafts)
        if cached is not None:
            return cached

        drafts = self.chunker.chunk(self._blocks(data, uri, keys))
        self._store(keys["chunk"], encode_drafts(drafts))
        return drafts

    def _blocks(self, data: bytes, uri: str, keys: dict[str, str]) -> list[Block]:
        cached = self._load(keys["parse"], decode_blocks)
        if cached is not None:
            return cached

        parser = parser_for(extension=PurePosixPath(uri).suffix)
        blocks = parser.parse(data, source_uri=uri)
        self._store(keys["parse"], encode_blocks(blocks))
        return blocks

    def _vectors(self, chunks: list[Chunk], key: str) -> list[Vector]:
        """Embeddings for the chunks, reused when the text is unchanged.

        The key covers the text that gets embedded and nothing else, so the
        same content arriving at a second URI — or a document deleted and
        re-ingested — costs no embedding calls at all.
        """
        # The count is checked as well as the key. It cannot disagree for a
        # key derived as this one is, and it is checked anyway because the
        # consequence of being wrong is unlike the others here: vectors
        # paired with the wrong text retrieve plausible nonsense, and nothing
        # reports an error. A recompute is the cheap side of that trade.
        cached = self._load(key, decode_vectors)
        if cached is not None and len(cached) == len(chunks):
            return cached

        vectors = self.embedder.embed_documents([c.searchable_text for c in chunks])
        self._store(key, encode_vectors(vectors))
        return vectors

    # -- cache access ------------------------------------------------------

    def _load(
        self, key: str, decode: Callable[[bytes], list[_Artifact]]
    ) -> list[_Artifact] | None:
        """A cached artifact, or None to mean "compute it".

        Every failure answers None. A missing cache, a miss, unreadable
        bytes, an artifact written from an older shape, an unreachable
        backend — none of them are ingest failures, and treating any of them
        as one would make an optional cost saving into a hard dependency.

        ``StageCache`` already asks implementations not to raise, and the
        built-in ones do not. ``OSError`` is caught here as well because the
        caches worth having are files and networks, and the contract being
        documented is no use to a corpus that stopped ingesting at 3am. A
        backend raising something else still propagates: this is a guard
        against the usual failure, not a promise about arbitrary ones.

        An empty list is a hit, not a miss: a document that parses to nothing
        does so repeatedly, and re-running the parser to rediscover that
        would mean the documents with least to cache are cached least.
        """
        if self.cache is None:
            return None
        try:
            raw = self.cache.get(key)
            return None if raw is None else decode(raw)
        except (ArtifactError, OSError):
            return None

    def _store(self, key: str, value: bytes) -> None:
        if self.cache is None:
            return
        try:
            self.cache.put(key, value)
        except OSError:
            # Failing to cache is not failing to ingest.
            return
