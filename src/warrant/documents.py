"""The document model: what a document, a block, and a chunk are.

Everything downstream depends on these three shapes, so they are defined once,
here, with no logic beyond what is derivable from the fields themselves. No
parsing, no I/O, no database.

    one Document  →  many Blocks  →  many Chunks
       (the file)      (parsing)       (indexing)

A **Document** is a source file and the rules attached to it.
A **Block** is one structural piece of it — a heading, a paragraph, a table.
A **Chunk** is a searchable unit, built from one or more blocks.

Two things in here carry most of the design weight, and both are consequences
of decisions already made:

1. ``Block`` keeps ``page`` and ``heading_path``. Flattening a document into
   undifferentiated text is what produces confident wrong answers and makes
   citation impossible — you can only cite a page if you kept the page.

2. ``Chunk`` carries a *copy* of the document's access rule rather than a
   reference to it. That denormalization is what lets the search filter be a
   plain predicate on the index instead of a join against a documents table.
"""

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from hashlib import sha256

from .authz import DocumentACL

# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------


def make_document_id(source_type: str, source_uri: str) -> str:
    """A stable id for a document, derived from where it came from.

    Derived rather than random so that re-ingesting the same source produces
    the same id. That is what makes ingestion idempotent: a redelivered event
    resolves to a document already in the index instead of a duplicate.

    The id therefore survives content edits, ACL changes, and reprocessing. It
    changes only if the document moves to a different location, which is
    correctly treated as a different document.
    """
    if not source_type or not source_uri:
        raise ValueError("document id requires both source_type and source_uri")
    digest = sha256(f"{source_type}\x00{source_uri}".encode()).hexdigest()
    return f"doc_{digest[:24]}"


def content_hash_of(data: bytes) -> str:
    """Hash of the raw bytes, used to detect whether content actually changed.

    Kept separate from the ACL hash on purpose: an access-rule change must be
    able to trigger a cheap metadata-only update without re-parsing and
    re-embedding a document whose text never moved.
    """
    return sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Blocks — the output of parsing
# --------------------------------------------------------------------------


class BlockType(StrEnum):
    """What kind of structural element a block is.

    ``StrEnum`` means a BlockType serializes as its own value, so these survive
    a round trip through JSON or an index document without conversion.
    """

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    CODE = "code"
    LIST = "list"
    FIGURE = "figure"
    QUOTE = "quote"


#: Blocks that lose their meaning if split. A chunker must keep these whole
#: even when that pushes a chunk over its target size — half a table is worse
#: than a large chunk, because half a table reads as complete and is wrong.
ATOMIC_BLOCK_TYPES = frozenset({BlockType.TABLE, BlockType.CODE, BlockType.FIGURE})


@dataclass(frozen=True)
class Block:
    """One structural element of a parsed document.

    Attributes:
        block_id: Unique within its document.
        type: What kind of element this is.
        text: The element's content, already extracted.
        order: Position in reading order within the document, starting at 0.
            Chunking relies on this; a parser that cannot establish reading
            order cannot produce usable blocks.
        heading_path: The headings above this block, outermost first — e.g.
            ``("Refunds", "Approval limits")``. This is the context a chunk
            would otherwise lose, and half of what makes a citation locatable.
        page: 1-indexed source page, where the format has pages. ``None`` for
            formats that do not (Markdown, wiki pages).
    """

    block_id: str
    type: BlockType
    text: str
    order: int
    heading_path: tuple[str, ...] = ()
    page: int | None = None

    @property
    def is_atomic(self) -> bool:
        """True if splitting this block would destroy its meaning."""
        return self.type in ATOMIC_BLOCK_TYPES

    @property
    def section(self) -> str:
        """The heading path as a readable string, for citations and context."""
        return " > ".join(self.heading_path)


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Document:
    """A source file, its access rule, and the metadata ingestion reasons about.

    Attributes:
        document_id: Stable across versions — see ``make_document_id``.
        version: Increments on each accepted change. Chunks record the version
            they were built from, which is how a half-finished update is
            distinguishable from a complete one.
        source_type: Which connector produced this (``"s3"``, ``"wiki"``, ...).
        source_uri: Where it came from, in that connector's terms.
        acl: The access rule. Copied onto every chunk — see ``Chunk``.
        content_hash: Hash of the raw bytes.
        config_hash: Which pipeline configuration produced this document's
            chunks — parser, chunker settings, context model, embedding
            model. Stored so that changing any of them is *detected*: without
            it, swapping the embedding model leaves an index quietly holding
            two models' vectors, which raises nothing and makes rankings
            meaningless.
        title: Human-readable name, used in citations.
        effective_date: When the content took effect, if stated.
        expiry_date: When it stops being current, if stated. Drives the
            staleness disclosure on answers.
        last_verified: When a human last confirmed this is still accurate.
            Useful for sources that never carry an explicit expiry.
    """

    document_id: str
    version: int
    source_type: str
    source_uri: str
    acl: DocumentACL
    content_hash: str
    config_hash: str | None = None
    title: str | None = None
    effective_date: date | None = None
    expiry_date: date | None = None
    last_verified: date | None = None

    def __post_init__(self) -> None:
        if self.version < 1:
            raise ValueError("document version starts at 1")

    @property
    def acl_hash(self) -> str:
        """Hash of the access rule alone.

        Separate from ``content_hash`` so ingestion can tell "the rule changed"
        apart from "the text changed" and do only the work each requires.
        """
        return sha256(self.acl.acl_hash_input().encode()).hexdigest()

    def is_expired(self, on: date | None = None) -> bool:
        """Whether this document is past its stated expiry.

        Computed here, from metadata, rather than inferred by a model reading
        dates out of the text. A model will sometimes not notice; a comparison
        always will.
        """
        if self.expiry_date is None:
            return False
        return self.expiry_date < (on or date.today())


# --------------------------------------------------------------------------
# Chunks — what actually gets indexed
# --------------------------------------------------------------------------


class ChunkState(StrEnum):
    """Where a chunk sits in the write path.

    ``PENDING`` chunks are written but must never be returned by a search.
    Flipping them to ``ACTIVE`` and then deleting the previous version is what
    lets a document update avoid both a leak window and a visibility gap.
    """

    PENDING = "pending"
    ACTIVE = "active"


@dataclass(frozen=True)
class Chunk:
    """A searchable unit of a document.

    The access fields are deliberately flat copies of the document's rule
    rather than a nested ``DocumentACL``, because they map directly onto index
    fields that a query can filter on. Use the ``acl`` property to get them
    back in a form ``authorize()`` accepts.

    Attributes:
        ordinal: Position among its document's chunks, starting at 0.
        text: The chunk's own content.
        context: A short generated description of where this sits in the
            document, prepended for search only — see ``searchable_text``.
            ``None`` until contextual enrichment runs.
        block_ids: Which blocks this was built from, for provenance.
        min_clearance / allowed_groups: Copied from the document's ACL.
        state: See ``ChunkState``.
    """

    chunk_id: str
    document_id: str
    document_version: int
    ordinal: int
    text: str
    min_clearance: int | None
    allowed_groups: frozenset[str]
    state: ChunkState = ChunkState.PENDING
    context: str | None = None
    heading_path: tuple[str, ...] = ()
    page_start: int | None = None
    page_end: int | None = None
    block_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def acl(self) -> DocumentACL:
        """The chunk's access rule, rebuilt for ``authorize()``.

        Lets any code holding a chunk re-check permission directly. That check
        should never fail in production — the search filter was supposed to
        have excluded it — which is exactly why it is worth having as an
        assertion on paths that handle retrieved content.
        """
        return DocumentACL(
            min_clearance=self.min_clearance,
            allowed_groups=self.allowed_groups,
        )

    @property
    def searchable_text(self) -> str:
        """What gets indexed and embedded: section path, context, then text.

        Everything before the text is prepended for retrieval only. An answer
        quotes ``text``, so none of it can be quoted back as though the source
        said it.

        The section path is included because it is the cheapest possible form
        of the context that enrichment pays a model to write. A chunk reading
        "Refunds over 500 require manager approval" is findable by the words
        "approval limits" only if the heading it sits under is searchable too.
        """
        parts = []
        if self.heading_path:
            parts.append(" > ".join(self.heading_path))
        if self.context:
            parts.append(self.context)
        parts.append(self.text)
        return "\n\n".join(parts)

    @property
    def section(self) -> str:
        return " > ".join(self.heading_path)

    def citation(self, title: str | None = None) -> str:
        """A human-readable locator, e.g. ``Refund Policy § Limits (p. 4)``.

        When the document's top heading is also its title — the usual shape,
        since an H1 and the title are normally the same words — that element
        is dropped from the section path. Otherwise every citation reads
        "Refund Policy § Refund Policy > Limits", which is noise in the one
        string a reader is meant to act on.
        """
        parts: list[str] = [title] if title else []
        path = self.heading_path
        if title and path and path[0] == title:
            path = path[1:]
        if path:
            # The section mark separates a title from a path within it. With
            # no title there is nothing to separate, and a locator opening
            # with a stray "§" reads like something went missing.
            joined = " > ".join(path)
            parts.append(f"§ {joined}" if title else joined)
        if self.page_start is not None:
            if self.page_end is not None and self.page_end != self.page_start:
                parts.append(f"(pp. {self.page_start}-{self.page_end})")
            else:
                parts.append(f"(p. {self.page_start})")
        return " ".join(parts) if parts else self.chunk_id


@dataclass(frozen=True)
class ChunkDraft:
    """A chunk's content, before it knows which document it belongs to.

    A chunker works out *where the boundaries go* — that is a question about
    text and structure, answerable without knowing the document's id, version,
    or access rule. Those are stamped on afterwards by ``chunks_for``.

    Separating the two keeps the chunker from having to invent placeholder ids
    it does not own, and keeps the ACL copy in exactly one place.
    """

    text: str
    heading_path: tuple[str, ...] = ()
    page_start: int | None = None
    page_end: int | None = None
    block_ids: tuple[str, ...] = field(default_factory=tuple)
    context: str | None = None


def chunks_for(document: Document, chunks: list[ChunkDraft]) -> list[Chunk]:
    """Stamp a document's identity and access rule onto its chunks.

    Centralized so that copying the ACL onto chunks happens in exactly one
    place. A chunker that forgets to copy it would produce chunks with no
    groups, which ``authorize`` denies to everyone — safe, but silently
    invisible, and hard to trace back from "why can nobody find this".
    """
    return [
        Chunk(
            chunk_id=f"{document.document_id}_v{document.version}_c{index}",
            document_id=document.document_id,
            document_version=document.version,
            ordinal=index,
            text=chunk.text,
            min_clearance=document.acl.min_clearance,
            allowed_groups=document.acl.allowed_groups,
            state=ChunkState.PENDING,
            context=chunk.context,
            heading_path=chunk.heading_path,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            block_ids=chunk.block_ids,
        )
        for index, chunk in enumerate(chunks)
    ]
