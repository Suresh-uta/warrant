"""The HTTP surface.

Small on purpose. Everything it does is already implemented behind it; this
layer turns a request into a verified caller and a response into JSON.

The one thing it is responsible for is the boundary itself:

**Identity comes from the Authorization header and nowhere else.** No request
body on this API has a clearance, group, or subject field. There is no
parameter for a client to set and therefore nothing for an injected
instruction to aim at. That is not a validation rule that could be forgotten
— it is the absence of a field.

**Forbidden and absent look identical.** This API never returns 403 for a
document a caller may not see. A 403 confirms the document exists, which is
disclosure: learning that "Executive Compensation Review" is in the corpus is
useful to someone who cannot read it. Search returns no hits, an answer says
nothing was found, and a direct fetch 404s — the same responses a caller
would get if the document genuinely were not there.

**Errors say little.** A failed credential is 401 with a fixed message. Which
part failed belongs in a log, not in a reply to whoever is trying tokens.
"""

from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from ..answer import AnswerService
from ..authz import Principal
from ..documents import Chunk
from ..embedding import EmbeddingProvider
from ..identity import IdentityError, IdentityResolver
from ..index import ChunkStore

UNAUTHENTICATED = "credential missing or could not be verified"


# -- request and response shapes -------------------------------------------
#
# Note what is absent from every request model: clearance, groups, subject.
# There is no field a client could set to influence who it is.


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=10, ge=1, le=100)


class CitationOut(BaseModel):
    chunk_id: str
    document_id: str
    locator: str
    text: str
    expired: bool


class AnswerOut(BaseModel):
    answer: str
    citations: list[CitationOut]
    warnings: list[str]
    groundedness: float
    truncated: bool


class HitOut(BaseModel):
    chunk_id: str
    document_id: str
    locator: str
    text: str
    score: float


class SearchOut(BaseModel):
    hits: list[HitOut]


def locator_for(chunk: Chunk, store: ChunkStore, principal: Principal) -> str:
    """The human-readable locator for a chunk, document title included.

    The title is looked up rather than carried on the chunk, and it is looked
    up *as the caller*, so this cannot become a way to learn the title of a
    document you may not read. The caller already holds the chunk, so there
    is nothing new to disclose — but the check keeps that true if this is ever
    reached another way.

    Shared because /v1/answer included the title while /v1/search and
    /v1/chunks did not, so the same chunk had two different locators
    depending on the route. For a document with no headings at all, the
    titleless form degrades to a bare chunk id, which is not a citation.
    """
    document = store.get_document(chunk.document_id, principal=principal)
    return chunk.citation(document.title if document else None)


def create_app(
    *,
    resolver: IdentityResolver,
    answer_service: AnswerService,
    store: ChunkStore,
    embedder: EmbeddingProvider,
) -> FastAPI:
    """Build the application.

    Dependencies are passed in rather than constructed here, so a deployment
    chooses its own store, model, and identity scheme, and tests can run the
    real routes against fakes.
    """
    app = FastAPI(title="Warrant", version="0.0.1")

    def current_principal(
        authorization: Annotated[str | None, Header()] = None,
    ) -> Principal:
        """Resolve the caller, or refuse the request.

        The only place a Principal enters the HTTP layer. Every route depends
        on this, so a route cannot accidentally be written without one: it
        would have no principal to pass on, and the store would refuse it.
        """
        if not authorization:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, UNAUTHENTICATED)

        scheme, _, credential = authorization.partition(" ")
        if scheme.lower() != "bearer" or not credential:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, UNAUTHENTICATED)

        try:
            return resolver.resolve(credential)
        except IdentityError as error:
            # The resolver's own message is already non-specific; this keeps
            # it that way even if a future resolver is chattier.
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, UNAUTHENTICATED
            ) from error

    Caller = Annotated[Principal, Depends(current_principal)]

    @app.get("/healthz")
    def health() -> dict[str, str]:
        """Unauthenticated, and reports nothing about the corpus."""
        return {"status": "ok"}

    @app.post("/v1/answer", response_model=AnswerOut)
    def ask(request: AskRequest, principal: Caller) -> AnswerOut:
        answer = answer_service.answer(request.question, principal=principal)
        return AnswerOut(
            answer=answer.text,
            citations=[
                CitationOut(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    locator=c.locator,
                    text=c.text,
                    expired=c.expired,
                )
                for c in answer.citations
            ],
            warnings=list(answer.warnings),
            groundedness=answer.groundedness,
            truncated=answer.truncated,
        )

    @app.post("/v1/search", response_model=SearchOut)
    def search(request: SearchRequest, principal: Caller) -> SearchOut:
        hits = store.search(
            principal=principal,
            query=request.query,
            query_vector=embedder.embed_query(request.query),
            limit=request.limit,
        )
        return SearchOut(
            hits=[
                HitOut(
                    chunk_id=hit.chunk.chunk_id,
                    document_id=hit.chunk.document_id,
                    locator=locator_for(hit.chunk, store, principal),
                    text=hit.chunk.text,
                    score=hit.score,
                )
                for hit in hits
            ]
        )

    @app.get("/v1/chunks/{chunk_id}")
    def get_chunk(chunk_id: str, principal: Caller) -> dict[str, str]:
        """Fetch one chunk.

        404 whether the chunk is absent or merely forbidden. Distinguishing
        them would turn this into an oracle for what exists.
        """
        chunk = store.get(chunk_id, principal=principal)
        if chunk is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "not found")
        return {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "locator": locator_for(chunk, store, principal),
            "text": chunk.text,
        }

    return app
