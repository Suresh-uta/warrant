"""An in-memory chunk store.

The reference implementation. Every other adapter has to reproduce what this
does, so it is written for clarity rather than speed, and its shortcuts are
named rather than hidden.

**Deliberate simplifications**, each correct but wrong at scale:

- *Linear scan.* Every search touches every chunk. Fine for tests and a small
  corpus; a real backend uses an index.
- *No persistence.* Process memory only.

What is **not** simplified is the filtering. The access rule is applied
through ``warrant.authz.admits`` — the same function the equivalence test
checks against ``authorize`` — and it is applied while candidates are being
gathered, not to the results afterwards.
"""

import json
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from ..authz import DocumentACL, Principal, acl_filter_for, admits
from ..documents import Chunk, ChunkState, Document
from ..embedding import Vector, cosine
from .base import ChunkStore, SearchHit
from .ranking import bm25_scores, fuse, rank


class InMemoryChunkStore(ChunkStore):
    """Holds chunks in dictionaries and scans them."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, Vector] = {}
        #: document_id -> its chunk ids, so document-scoped operations do not
        #: have to scan everything.
        self._by_document: dict[str, set[str]] = {}
        self._documents: dict[str, Document] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    # -- writing -----------------------------------------------------------

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"{len(chunks)} chunks but {len(vectors)} vectors; they are "
                "positional and must correspond"
            )
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = vector
            self._by_document.setdefault(chunk.document_id, set()).add(chunk.chunk_id)

    def activate(self, document_id: str, version: int) -> int:
        activated = 0
        for chunk_id in self._by_document.get(document_id, set()):
            chunk = self._chunks[chunk_id]
            if chunk.document_version == version and chunk.state == ChunkState.PENDING:
                self._chunks[chunk_id] = replace(chunk, state=ChunkState.ACTIVE)
                activated += 1
        return activated

    def update_acl(self, document_id: str, acl: DocumentACL) -> int:
        """Rewrite the rule on every chunk of this document, whatever its state.

        Pending chunks are included deliberately. They are not yet visible,
        but they are about to be, and leaving them on the old rule would mean
        activation itself re-opened the window this method exists to close.
        """
        updated = 0
        for chunk_id in self._by_document.get(document_id, set()):
            self._chunks[chunk_id] = replace(
                self._chunks[chunk_id],
                min_clearance=acl.min_clearance,
                allowed_groups=acl.allowed_groups,
            )
            updated += 1
        return updated

    def delete_document(
        self, document_id: str, *, keep_version: int | None = None
    ) -> int:
        doomed = [
            chunk_id
            for chunk_id in self._by_document.get(document_id, set())
            if keep_version is None
            or self._chunks[chunk_id].document_version != keep_version
        ]
        for chunk_id in doomed:
            del self._chunks[chunk_id]
            del self._vectors[chunk_id]
            self._by_document[document_id].discard(chunk_id)

        if not self._by_document.get(document_id):
            self._by_document.pop(document_id, None)
        # A full delete removes the metadata too, so a deleted document
        # leaves nothing behind that reconciliation would keep rediscovering.
        if keep_version is None:
            self._documents.pop(document_id, None)
        return len(doomed)

    # -- reading -----------------------------------------------------------

    def _permitted(self, principal: Principal) -> Iterator[Chunk]:
        """Every chunk this caller may see, and no others.

        The single gate. Both scoring legs consume this generator rather than
        reaching into ``self._chunks``, so there is no code path on which one
        leg is filtered and another is not — which is how the gap would
        actually appear, the first time someone adds a leg and forgets.
        """
        acl_filter = acl_filter_for(principal)
        for chunk in self._chunks.values():
            # == rather than `is`: a StrEnum member and the plain string
            # it serializes to are equal but not identical, and an
            # adapter reading rows back from a database hands us the
            # string. Identity would make those chunks silently
            # invisible — safe, but a debugging nightmare.
            if chunk.state != ChunkState.ACTIVE:
                continue
            if admits(acl_filter, chunk.acl):
                yield chunk

    def search(
        self,
        *,
        principal: Principal,
        query: str,
        query_vector: Vector,
        limit: int = 100,
    ) -> list[SearchHit]:
        # One gate, consumed once. Both legs score this same list, so there
        # is no arrangement of this method in which one of them sees a chunk
        # the other may not.
        candidates = list(self._permitted(principal))
        if not candidates:
            return []

        keyword = bm25_scores(
            query, {chunk.chunk_id: chunk.searchable_text for chunk in candidates}
        )
        vector = {
            chunk.chunk_id: cosine(query_vector, self._vectors[chunk.chunk_id])
            for chunk in candidates
        }

        fused = fuse(rank(keyword), rank(vector))

        by_id = {chunk.chunk_id: chunk for chunk in candidates}
        hits = [
            SearchHit(
                chunk=by_id[chunk_id],
                score=score,
                keyword_score=keyword.get(chunk_id),
                vector_score=vector.get(chunk_id),
            )
            for chunk_id, score in fused.items()
        ]
        # Ties broken by chunk_id so results are stable across runs; an
        # unstable order makes an eval suite's numbers move on their own.
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return hits[:limit]

    def put_document(self, document: Document) -> None:
        self._documents[document.document_id] = document

    def get_document(
        self, document_id: str, *, principal: Principal
    ) -> Document | None:
        document = self._documents.get(document_id)
        if document is None:
            return None
        if not admits(acl_filter_for(principal), document.acl):
            return None
        return document

    def get(self, chunk_id: str, *, principal: Principal) -> Chunk | None:
        chunk = self._chunks.get(chunk_id)
        if chunk is None or chunk.state != ChunkState.ACTIVE:
            return None
        if not admits(acl_filter_for(principal), chunk.acl):
            return None  # indistinguishable from absent, on purpose
        return chunk

    def scan_documents(self) -> Iterator[Document]:
        return iter(list(self._documents.values()))

    def scan_all(self) -> Iterator[Chunk]:
        return iter(list(self._chunks.values()))

    # -- snapshots ---------------------------------------------------------
    #
    # Enough persistence for a command-line session, where ingesting and
    # asking are separate processes. Not a database: the whole index is
    # rewritten on save and read into memory on load, and vectors in JSON are
    # bulky. It exists so the CLI can be real rather than re-ingesting on
    # every command.

    def save(self, path: str | Path) -> None:
        """Write the whole index to one JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunks": [
                {**_chunk_to_dict(chunk), "vector": self._vectors[chunk_id]}
                for chunk_id, chunk in self._chunks.items()
            ],
            "documents": [_document_to_dict(d) for d in self._documents.values()],
        }
        target.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "InMemoryChunkStore":
        """Read an index back, or return an empty store if there is none."""
        source = Path(path)
        store = cls()
        if not source.exists():
            return store

        payload = json.loads(source.read_text(encoding="utf-8"))
        chunks, vectors = [], []
        for record in payload.get("chunks", []):
            vectors.append(record.pop("vector"))
            chunks.append(_chunk_from_dict(record))
        store.upsert(chunks, vectors)
        for record in payload.get("documents", []):
            store.put_document(_document_from_dict(record))
        return store


def _chunk_to_dict(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "document_version": chunk.document_version,
        "ordinal": chunk.ordinal,
        "text": chunk.text,
        "context": chunk.context,
        "heading_path": list(chunk.heading_path),
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "block_ids": list(chunk.block_ids),
        "min_clearance": chunk.min_clearance,
        "allowed_groups": sorted(chunk.allowed_groups),
        "state": str(chunk.state),
    }


def _chunk_from_dict(record: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=record["chunk_id"],
        document_id=record["document_id"],
        document_version=record["document_version"],
        ordinal=record["ordinal"],
        text=record["text"],
        min_clearance=record.get("min_clearance"),
        allowed_groups=frozenset(record.get("allowed_groups") or ()),
        state=ChunkState(record["state"]),
        context=record.get("context"),
        heading_path=tuple(record.get("heading_path") or ()),
        page_start=record.get("page_start"),
        page_end=record.get("page_end"),
        block_ids=tuple(record.get("block_ids") or ()),
    )


def _document_to_dict(document: Document) -> dict[str, Any]:
    return {
        "document_id": document.document_id,
        "version": document.version,
        "source_type": document.source_type,
        "source_uri": document.source_uri,
        "content_hash": document.content_hash,
        "config_hash": document.config_hash,
        "title": document.title,
        "effective_date": _iso(document.effective_date),
        "expiry_date": _iso(document.expiry_date),
        "last_verified": _iso(document.last_verified),
        "min_clearance": document.acl.min_clearance,
        "allowed_groups": sorted(document.acl.allowed_groups),
    }


def _document_from_dict(record: dict[str, Any]) -> Document:
    return Document(
        document_id=record["document_id"],
        version=record["version"],
        source_type=record["source_type"],
        source_uri=record["source_uri"],
        acl=DocumentACL(
            min_clearance=record.get("min_clearance"),
            allowed_groups=frozenset(record.get("allowed_groups") or ()),
        ),
        content_hash=record["content_hash"],
        config_hash=record.get("config_hash"),
        title=record.get("title"),
        effective_date=_parse_date(record.get("effective_date")),
        expiry_date=_parse_date(record.get("expiry_date")),
        last_verified=_parse_date(record.get("last_verified")),
    )


def _iso(value: date | None) -> str | None:
    return value.isoformat() if value else None


def _parse_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None
