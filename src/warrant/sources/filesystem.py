"""A connector over a local directory.

The simplest real source, and the one that makes the project runnable without
any cloud account: point it at a folder and it is a corpus.

Access rules live in **front matter** at the top of each document:

    ---
    title: Refund Policy
    allowed_groups: [finance, legal]
    min_clearance: 3
    expiry_date: 2026-12-31
    ---

    # Refund Policy
    ...

Keeping the rule inside the document rather than in a separate manifest means
it travels with the content: copy the file somewhere else and its permissions
go with it, rather than silently defaulting to whatever the new location says.

A file with no ``allowed_groups`` is **denied to everyone**. Not an error, not
public — invisible. An uploader who forgets the field gets a document nobody
can find, which is recoverable; the alternative is one everybody can read,
which is not. ``warrant ingest`` names those documents, because recoverable
only helps if someone can tell it happened.

Binary documents — DOCX, PDF — cannot carry front matter, so their rule goes
in a **sidecar** of the same name plus ``.meta``::

    handbook.pdf
    handbook.pdf.meta        <- allowed_groups: [engineering]

Same syntax, minus the dashes. A sidecar is further from the content than
front matter is, which is a real cost; the alternative is that no binary
document can ever be given an access rule.
"""

import re
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

from ..authz import DocumentACL
from ..parsing import PARSERS, parser_for
from .base import SourceConnector, SourceDocument, SourceError, SourceRef

#: A front-matter block: three dashes, content, three dashes, at the very top.
FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)

#: ``key: value`` within it.
FIELD = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$")

#: Suffix of the sidecar that carries a binary document's access rule.
SIDECAR_SUFFIX = ".meta"


def _known_extensions() -> dict[str, str | None]:
    """Extensions to offer, taken from the registered parsers.

    Derived rather than listed, because a hand-maintained copy drifts: the
    DOCX and PDF parsers were registered while this connector still listed
    only Markdown, so neither could ever be reached from a folder. Deriving
    it means adding a parser is enough.
    """
    known: dict[str, str | None] = {}
    for parser in PARSERS:
        media_type = sorted(parser.media_types)[0] if parser.media_types else None
        for extension in parser.extensions:
            known[extension.lower()] = media_type
    return known


#: Anything outside this is ignored rather than guessed at — an unparseable
#: file indexed as noise is worse than one absent.
KNOWN_EXTENSIONS = _known_extensions()


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split leading front matter from the body.

    A hand-rolled parser for a deliberately tiny subset — scalars and flat
    ``[a, b]`` lists — rather than a YAML dependency. Full YAML is a large
    surface for a feature that needs five keys, and ``yaml.safe_load`` on
    untrusted document content is a surface worth not having at all.
    """
    match = FRONT_MATTER.match(text)
    if not match:
        return {}, text

    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        field = FIELD.match(line)
        if field:
            fields[field.group(1).lower()] = field.group(2).strip()

    return fields, text[match.end() :]


def _as_list(raw: str) -> list[str]:
    """Read ``[a, b]`` or a bare ``a`` into a list."""
    inner = raw.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]


def _as_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise SourceError(f"min_clearance must be a whole number, got {raw!r}") from exc


def _as_date(raw: str | None) -> date | None:
    if raw is None or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise SourceError(f"dates must be YYYY-MM-DD, got {raw!r}") from exc


def acl_from(fields: dict[str, str]) -> DocumentACL:
    """Build the access rule from front matter, denying by default."""
    return DocumentACL.build(
        allowed_groups=_as_list(fields.get("allowed_groups", "")),
        min_clearance=_as_int(fields.get("min_clearance")),
    )


class FileSystemSource(SourceConnector):
    """Serves documents from a directory tree.

    Args:
        root: The directory to read. Everything outside it is unreachable —
            a uri is resolved and then checked to still be inside root, so a
            crafted ``../../etc/passwd`` cannot escape.
    """

    source_type = "file"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise SourceError(f"{self.root} is not a directory")
        #: Files skipped by the most recent ``list``, so a caller can say so.
        #: A document silently absent from the corpus is the failure this
        #: project exists to prevent, arriving by a different route.
        self.ignored: list[Path] = []

    # -- the interface -----------------------------------------------------

    def list(self, since: datetime | None = None) -> Iterator[SourceRef]:
        self.ignored = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in KNOWN_EXTENSIONS:
                # Sidecars and dotfiles are housekeeping, not missing
                # documents, so they are not worth reporting.
                if path.suffix != SIDECAR_SUFFIX and not path.name.startswith("."):
                    self.ignored.append(path)
                continue
            stat = path.stat()
            modified = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
            if since is not None and modified <= since:
                continue
            yield SourceRef(
                uri=self._uri(path),
                # Size as well as mtime: an edit that preserves the timestamp
                # is rare but a same-second rewrite is not.
                version_token=f"{stat.st_mtime_ns}-{stat.st_size}",
                modified_at=modified,
            )

    def _sidecar(self, path: Path) -> dict[str, str]:
        """Read ``<file>.meta`` beside a binary document, if it is there.

        Absent is not an error: it yields no fields, and no fields means
        denied to everyone — the same rule as a document whose front matter
        was forgotten.
        """
        sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
        if not sidecar.exists():
            return {}
        fields, _ = parse_front_matter(
            f"---\n{sidecar.read_text(encoding='utf-8').strip()}\n---\n"
        )
        return fields

    def fetch(self, uri: str) -> SourceDocument:
        path = self._path(uri)
        raw = path.read_bytes()
        stat = path.stat()

        # Decoding a DOCX or PDF as UTF-8 with errors="replace" does not fail
        # — it quietly returns mangled text, and the parser then receives
        # something that is no longer the file. Read bytes and only decode
        # what is actually text.
        if parser_for(extension=path.suffix.lower()).binary:
            fields, data = self._sidecar(path), raw
        else:
            fields, body = parse_front_matter(raw.decode("utf-8", "replace"))
            data = body.encode("utf-8")

        return SourceDocument(
            uri=uri,
            data=data,
            acl=acl_from(fields),
            version_token=f"{stat.st_mtime_ns}-{stat.st_size}",
            media_type=KNOWN_EXTENSIONS.get(path.suffix.lower()),
            title=fields.get("title") or path.stem.replace("-", " ").replace("_", " "),
            effective_date=_as_date(fields.get("effective_date")),
            expiry_date=_as_date(fields.get("expiry_date")),
            last_verified=_as_date(fields.get("last_verified")),
        )

    def resolve_acl(self, uri: str) -> DocumentACL:
        """Read just the rule.

        Still reads the file, since front matter lives inside it — but stops
        at the end of the block rather than parsing or chunking the rest.
        """
        text = self._path(uri).read_text(encoding="utf-8", errors="replace")
        fields, _ = parse_front_matter(text)
        return acl_from(fields)

    # -- internals ---------------------------------------------------------

    def _uri(self, path: Path) -> str:
        return f"file://{path.relative_to(self.root)}"

    def _path(self, uri: str) -> Path:
        relative = uri.removeprefix("file://")
        candidate = (self.root / relative).resolve()

        # Containment check, not a string check: resolve() has already
        # collapsed any ".." and followed symlinks, so this catches both.
        if not candidate.is_relative_to(self.root):
            raise SourceError(f"{uri} resolves outside the source root")
        if not candidate.is_file():
            raise SourceError(f"{uri} does not exist")
        return candidate
