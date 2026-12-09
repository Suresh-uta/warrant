"""An OpenSearch-backed chunk store.

The in-memory store is the reference; this has to reproduce it exactly. The
whole risk of the adapter sits in one function — ``acl_filter_clause`` — which
re-expresses ``warrant.authz.admits`` in OpenSearch's query language. A
translation that is slightly too permissive leaks; one slightly too strict
silently drops results a caller was entitled to, and reads as a relevance
complaint.

So the clause builders are pure functions taking plain data and returning
plain dicts. They are tested by evaluating the generated DSL against the same
cases ``authorize`` is tested against, with no server involved, because a
test that needs a cluster is a test that does not run.

Two deliberate choices
----------------------
**The filter goes inside the k-NN query, not beside it.** OpenSearch's
``knn`` query takes its own ``filter``, which the engine applies during graph
traversal. Filtering after the k-NN clause returns k results and *then*
removes the forbidden ones, so a restricted caller gets a fraction of k — the
recall collapse this project exists to avoid, reintroduced by a detail of
query shape.

**Fusion happens client-side.** OpenSearch can fuse hybrid results itself,
but only through a search pipeline that has to be configured on the cluster
before any query works. Issuing the two searches and combining them with the
same ``fuse`` the in-memory store uses costs a second round trip and means
both stores rank identically, which is worth more than the round trip while
ranking is still being tuned.
"""

from collections.abc import Iterator, Sequence
from typing import Any

from ..authz import AclFilter, DocumentACL, Principal, acl_filter_for
from ..documents import Chunk, ChunkState, Document
from ..embedding import Vector
from .base import ChunkStore, SearchHit
from .ranking import fuse, rank

CHUNK_MAPPING: dict[str, Any] = {
    "settings": {"index": {"knn": True}},
    "mappings": {
        "properties": {
            "document_id": {"type": "keyword"},
            "document_version": {"type": "integer"},
            "ordinal": {"type": "integer"},
            "state": {"type": "keyword"},
            # Indexed for BM25 and stored for quoting. The chunk's own text
            # is kept separately from searchable_text, because an answer must
            # quote the source and never the generated context.
            "searchable_text": {"type": "text"},
            "text": {"type": "text", "index": False},
            "context": {"type": "text", "index": False},
            "heading_path": {"type": "keyword"},
            "page_start": {"type": "integer"},
            "page_end": {"type": "integer"},
            "block_ids": {"type": "keyword"},
            # The denormalised access rule. keyword and integer so both legs
            # of the filter are exact-match index lookups.
            "min_clearance": {"type": "integer"},
            "allowed_groups": {"type": "keyword"},
        }
    },
}


def chunk_mapping(dimensions: int) -> dict[str, Any]:
    """The index mapping, with the vector field sized for one embedder.

    Dimensions are fixed per index, which is the structural reason changing
    embedding model forces a rebuild rather than a migration.
    """
    mapping = {
        "settings": CHUNK_MAPPING["settings"],
        "mappings": {"properties": dict(CHUNK_MAPPING["mappings"]["properties"])},
    }
    mapping["mappings"]["properties"]["vector"] = {
        "type": "knn_vector",
        "dimension": dimensions,
        # Lucene supports filtering during traversal, which is what makes
        # pre-filtering possible at all. An engine without it would force
        # post-filtering and defeat the design.
        "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"},
    }
    return mapping


def clearance_clause(ceiling: int | None) -> dict[str, Any]:
    """Documents whose clearance bar this caller clears.

    The ``None`` case is the dangerous one. A caller with no clearance has
    cleared no bar, so every chunk carrying a ``min_clearance`` is excluded.
    Reading ``None`` as "no ceiling, allow everything" inverts the policy,
    and is the single mistranslation most likely to be made here.
    """
    missing_bar = {"bool": {"must_not": {"exists": {"field": "min_clearance"}}}}
    if ceiling is None:
        return missing_bar
    return {
        "bool": {
            "should": [missing_bar, {"range": {"min_clearance": {"lte": ceiling}}}],
            "minimum_should_match": 1,
        }
    }


def acl_filter_clause(acl_filter: AclFilter) -> list[dict[str, Any]]:
    """The full access predicate, as filter clauses.

    Three conditions, ANDed, matching ``authz.admits`` plus the rule that
    only active chunks are ever visible.
    """
    return [
        {"term": {"state": ChunkState.ACTIVE.value}},
        {"terms": {"allowed_groups": sorted(acl_filter.group_terms)}},
        clearance_clause(acl_filter.clearance_ceiling),
    ]


def keyword_query(query: str, acl_filter: AclFilter, limit: int) -> dict[str, Any]:
    """BM25 over the searchable text, filtered."""
    return {
        "size": limit,
        "query": {
            "bool": {
                "must": [{"match": {"searchable_text": query}}],
                "filter": acl_filter_clause(acl_filter),
            }
        },
    }


def vector_query(
    query_vector: Vector, acl_filter: AclFilter, limit: int
) -> dict[str, Any]:
    """k-NN over the embedding, with the filter *inside* the knn clause.

    Placing it alongside instead would make this a post-filter: the engine
    would return k neighbours and the filter would then discard the
    forbidden ones, leaving a restricted caller with far fewer than k.
    """
    return {
        "size": limit,
        "query": {
            "knn": {
                "vector": {
                    "vector": list(query_vector),
                    "k": limit,
                    "filter": {"bool": {"filter": acl_filter_clause(acl_filter)}},
                }
            }
        },
    }


class OpenSearchChunkStore(ChunkStore):
    """Stores chunks in OpenSearch.

    Args:
        client: An ``opensearchpy.OpenSearch``. Injected so the query
            builders can be tested without a cluster.
        dimensions: Vector length, fixed for the life of the index.
    """

    def __init__(
        self,
        client: Any,
        *,
        dimensions: int = 1024,
        chunk_index: str = "warrant-chunks",
        document_index: str = "warrant-documents",
    ) -> None:
        self.client = client
        self.dimensions = dimensions
        self.chunk_index = chunk_index
        self.document_index = document_index

    # -- setup -------------------------------------------------------------

    def create_indices(self) -> None:
        """Create both indices if they are absent."""
        if not self.client.indices.exists(index=self.chunk_index):
            self.client.indices.create(
                index=self.chunk_index, body=chunk_mapping(self.dimensions)
            )
        if not self.client.indices.exists(index=self.document_index):
            self.client.indices.create(index=self.document_index)

    # -- writing -----------------------------------------------------------

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(
                f"{len(chunks)} chunks but {len(vectors)} vectors; they are "
                "positional and must correspond"
            )
        operations: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            operations.append(
                {"index": {"_index": self.chunk_index, "_id": chunk.chunk_id}}
            )
            operations.append(_chunk_body(chunk, vector))
        if operations:
            self.client.bulk(body=operations, refresh=True)

    def activate(self, document_id: str, version: int) -> int:
        response = self.client.update_by_query(
            index=self.chunk_index,
            refresh=True,
            body={
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"document_id": document_id}},
                            {"term": {"document_version": version}},
                            {"term": {"state": ChunkState.PENDING.value}},
                        ]
                    }
                },
                "script": {
                    "source": "ctx._source.state = params.state",
                    "params": {"state": ChunkState.ACTIVE.value},
                },
            },
        )
        return int(response.get("updated", 0))

    def update_acl(self, document_id: str, acl: DocumentACL) -> int:
        """Rewrite the rule on every chunk of this document, any state.

        Pending chunks included: leaving them on the old rule would mean
        activation reopened the window this closes.
        """
        response = self.client.update_by_query(
            index=self.chunk_index,
            refresh=True,
            body={
                "query": {"bool": {"filter": [{"term": {"document_id": document_id}}]}},
                "script": {
                    "source": (
                        "ctx._source.min_clearance = params.min_clearance; "
                        "ctx._source.allowed_groups = params.allowed_groups"
                    ),
                    "params": {
                        "min_clearance": acl.min_clearance,
                        "allowed_groups": sorted(acl.allowed_groups),
                    },
                },
            },
        )
        return int(response.get("updated", 0))

    def delete_document(
        self, document_id: str, *, keep_version: int | None = None
    ) -> int:
        filters: list[dict[str, Any]] = [{"term": {"document_id": document_id}}]
        query: dict[str, Any] = {"bool": {"filter": filters}}
        if keep_version is not None:
            query["bool"]["must_not"] = [{"term": {"document_version": keep_version}}]

        response = self.client.delete_by_query(
            index=self.chunk_index, refresh=True, body={"query": query}
        )
        if keep_version is None:
            self.client.delete_by_query(
                index=self.document_index,
                refresh=True,
                body={"query": {"term": {"document_id": document_id}}},
                ignore_unavailable=True,
            )
        return int(response.get("deleted", 0))

    def put_document(self, document: Document) -> None:
        self.client.index(
            index=self.document_index,
            id=document.document_id,
            body=_document_body(document),
            refresh=True,
        )

    # -- reading -----------------------------------------------------------

    def search(
        self,
        *,
        principal: Principal,
        query: str,
        query_vector: Vector,
        limit: int = 100,
    ) -> list[SearchHit]:
        acl = acl_filter_for(principal)

        keyword_hits = self._run(keyword_query(query, acl, limit))
        vector_hits = self._run(vector_query(query_vector, acl, limit))

        keyword_scores = {cid: score for cid, score, _ in keyword_hits}
        vector_scores = {cid: score for cid, score, _ in vector_hits}
        sources = {cid: src for cid, _, src in keyword_hits + vector_hits}

        fused = fuse(rank(keyword_scores), rank(vector_scores))
        hits = [
            SearchHit(
                chunk=_chunk_from(sources[chunk_id]),
                score=score,
                keyword_score=keyword_scores.get(chunk_id),
                vector_score=vector_scores.get(chunk_id),
            )
            for chunk_id, score in fused.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return hits[:limit]

    def get(self, chunk_id: str, *, principal: Principal) -> Chunk | None:
        """Fetch by id, re-applying the filter.

        Expressed as a filtered search on ``_id`` rather than a direct GET,
        so the permission check cannot be forgotten: there is no code path
        here that reads a document without the access clause attached.
        """
        body = {
            "size": 1,
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"_id": chunk_id}},
                        *acl_filter_clause(acl_filter_for(principal)),
                    ]
                }
            },
        }
        results = self._run(body)
        return _chunk_from(results[0][2]) if results else None

    def get_document(
        self, document_id: str, *, principal: Principal
    ) -> Document | None:
        body = {
            "size": 1,
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"document_id": document_id}},
                        {
                            "terms": {
                                "allowed_groups": sorted(
                                    acl_filter_for(principal).group_terms
                                )
                            }
                        },
                        clearance_clause(acl_filter_for(principal).clearance_ceiling),
                    ]
                }
            },
        }
        response = self.client.search(index=self.document_index, body=body)
        hits = response.get("hits", {}).get("hits", [])
        return _document_from(hits[0]["_source"]) if hits else None

    def scan_all(self) -> Iterator[Chunk]:
        for source in self._scroll(self.chunk_index):
            yield _chunk_from(source)

    def scan_documents(self) -> Iterator[Document]:
        for source in self._scroll(self.document_index):
            yield _document_from(source)

    # -- internals ---------------------------------------------------------

    def _run(self, body: dict[str, Any]) -> list[tuple[str, float, dict[str, Any]]]:
        response = self.client.search(index=self.chunk_index, body=body)
        return [
            (hit["_id"], float(hit.get("_score") or 0.0), hit["_source"])
            for hit in response.get("hits", {}).get("hits", [])
        ]

    def _scroll(self, index: str) -> Iterator[dict[str, Any]]:
        """Walk an index with search_after, which has no cursor to leak."""
        after: list[Any] | None = None
        while True:
            body: dict[str, Any] = {
                "size": 500,
                "query": {"match_all": {}},
                "sort": [{"_id": "asc"}],
            }
            if after is not None:
                body["search_after"] = after
            response = self.client.search(index=index, body=body)
            hits = response.get("hits", {}).get("hits", [])
            if not hits:
                return
            for hit in hits:
                yield hit["_source"]
            after = hits[-1]["sort"]


# -- serialization ---------------------------------------------------------


def _chunk_body(chunk: Chunk, vector: Vector) -> dict[str, Any]:
    return {
        "document_id": chunk.document_id,
        "document_version": chunk.document_version,
        "ordinal": chunk.ordinal,
        "state": str(chunk.state),
        "text": chunk.text,
        "context": chunk.context,
        "searchable_text": chunk.searchable_text,
        "heading_path": list(chunk.heading_path),
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "block_ids": list(chunk.block_ids),
        "min_clearance": chunk.min_clearance,
        "allowed_groups": sorted(chunk.allowed_groups),
        "vector": list(vector),
    }


def _chunk_from(source: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=f"{source['document_id']}_v{source['document_version']}"
        f"_c{source['ordinal']}",
        document_id=source["document_id"],
        document_version=source["document_version"],
        ordinal=source["ordinal"],
        text=source["text"],
        min_clearance=source.get("min_clearance"),
        allowed_groups=frozenset(source.get("allowed_groups") or ()),
        state=ChunkState(source["state"]),
        context=source.get("context"),
        heading_path=tuple(source.get("heading_path") or ()),
        page_start=source.get("page_start"),
        page_end=source.get("page_end"),
        block_ids=tuple(source.get("block_ids") or ()),
    )


def _document_body(document: Document) -> dict[str, Any]:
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


def _document_from(source: dict[str, Any]) -> Document:
    from datetime import date

    def parse(value: str | None) -> date | None:
        return date.fromisoformat(value) if value else None

    return Document(
        document_id=source["document_id"],
        version=source["version"],
        source_type=source["source_type"],
        source_uri=source["source_uri"],
        acl=DocumentACL(
            min_clearance=source.get("min_clearance"),
            allowed_groups=frozenset(source.get("allowed_groups") or ()),
        ),
        content_hash=source["content_hash"],
        config_hash=source.get("config_hash"),
        title=source.get("title"),
        effective_date=parse(source.get("effective_date")),
        expiry_date=parse(source.get("expiry_date")),
        last_verified=parse(source.get("last_verified")),
    )


def _iso(value: Any) -> str | None:
    return value.isoformat() if value else None
