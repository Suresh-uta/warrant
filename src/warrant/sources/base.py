"""Where documents come from.

A connector is the boundary between Warrant and somebody's document store. It
has three operations, and the third is the one that gets forgotten:

``fetch``        get one document's bytes and metadata
``list``         enumerate the corpus
``resolve_acl``  the authoritative access rule, read fresh

``list`` exists because **deletions can only be detected for sources you can
enumerate.** Nothing in an index can tell you a document was removed at its
origin; the only way to know is to ask the origin what still exists and diff.
A connector that cannot enumerate cannot be reconciled, and a corpus that
cannot be reconciled will serve documents that were deleted months ago.

That is a hard requirement rather than a nice-to-have: refuse to onboard a
source that cannot implement it, instead of shipping one where deletion
silently does not work.

``resolve_acl`` is separate from ``fetch`` so that an access rule can be
re-read cheaply. A document's permissions change far more often than its
text, and re-reading a rule should not mean re-downloading a 200MB PDF.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime

from ..authz import DocumentACL


class SourceError(Exception):
    """Raised when a source cannot be read."""


@dataclass(frozen=True)
class SourceRef:
    """A document's existence and identity, without its content.

    What ``list`` yields. Deliberately cheap: reconciliation walks every
    document in the corpus, and it must not have to download them to find out
    which ones are still there.

    Attributes:
        version_token: Whatever the source uses to mean "this changed" — an
            ETag, an mtime, a revision number. Compared, never parsed. If it
            differs from what was last ingested, the document is re-fetched.
    """

    uri: str
    version_token: str
    modified_at: datetime | None = None


@dataclass(frozen=True)
class SourceDocument:
    """One document, fetched.

    Attributes:
        data: The raw bytes, unmodified. Parsing happens later; a connector
            that pre-processes content makes the parser's job unpredictable.
        media_type: What it is, if the source knows. Used to pick a parser.
        acl: The access rule. Required — there is no path that produces a
            document without one, because the alternative is a document whose
            permissions are decided by whatever happens to be downstream.
    """

    uri: str
    data: bytes
    acl: DocumentACL
    version_token: str
    media_type: str | None = None
    title: str | None = None
    effective_date: date | None = None
    expiry_date: date | None = None
    last_verified: date | None = None


class SourceConnector(ABC):
    """Reads documents from one kind of store."""

    #: Short identifier, e.g. ``"file"``. Part of the stable document id, so
    #: changing it re-identifies every document this connector ever produced.
    source_type: str = ""

    @abstractmethod
    def fetch(self, uri: str) -> SourceDocument:
        """Get one document.

        Raises:
            SourceError: If it cannot be read or no longer exists.
        """

    @abstractmethod
    def list(self, since: datetime | None = None) -> Iterator[SourceRef]:
        """Every document this connector can see, cheaply.

        Args:
            since: Only documents modified after this, where the source can
                filter. A connector that cannot filter may return everything —
                correctness first; ``version_token`` makes the extra entries
                cheap to skip.

        Reconciliation diffs this against the index: anything indexed but not
        listed has been deleted at the source and must be removed.
        """

    @abstractmethod
    def resolve_acl(self, uri: str) -> DocumentACL:
        """Read the current access rule, without fetching the content.

        Called on its own when permissions may have changed, and during
        ingest to confirm the rule is still what it was. Reading it fresh
        rather than trusting a cached copy is what keeps a narrowed rule from
        being applied late.
        """
