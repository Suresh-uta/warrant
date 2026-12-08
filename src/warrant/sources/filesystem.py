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
which is not.
"""

import re
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

from ..authz import DocumentACL
from .base import SourceConnector, SourceDocument, SourceError, SourceRef

#: A front-matter block: three dashes, content, three dashes, at the very top.
FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)

#: ``key: value`` within it.
FIELD = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$")

#: Extensions this connector will offer. Anything else is ignored rather than
#: guessed at — an unparseable file indexed as noise is worse than one absent.
KNOWN_EXTENSIONS = {".md": "text/markdown", ".markdown": "text/markdown"}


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

    # -- the interface -----------------------------------------------------

    def list(self, since: datetime | None = None) -> Iterator[SourceRef]:
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in KNOWN_EXTENSIONS:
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

    def fetch(self, uri: str) -> SourceDocument:
        path = self._path(uri)
        text = path.read_text(encoding="utf-8", errors="replace")
        fields, body = parse_front_matter(text)
        stat = path.stat()

        return SourceDocument(
            uri=uri,
            data=body.encode("utf-8"),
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
