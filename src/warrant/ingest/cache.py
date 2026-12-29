"""Per-stage artifact caching, so one model swap is not a corpus rebuild.

``docs/architecture.md`` describes each ingest stage caching its output under
a key covering **only** the config that affects that stage. Until now the
pipeline had one ``config_hash`` over all of it, so changing the embedding
model re-parsed and re-chunked every document — the precise thing the design
exists to avoid. This module is the key derivation and the storage; the
pipeline wiring follows.

Keys chain
----------
A stage's key covers its own configuration and every earlier stage's, and
nothing from a later one::

    parse   = H(content_hash, parser)
    chunk   = H(parse,        chunker)
    context = H(chunk,        context model)
    embed   = H(context,      embedding model)

That shape is what produces the property worth having: swapping the embedding
model changes ``embed`` and leaves ``parse``, ``chunk`` and ``context``
untouched, so a re-embed reuses the expensive work. Changing the parser
changes all four, because everything downstream was derived from its output.

The cache never holds an access rule
------------------------------------
This is the constraint the design is built around, not a detail.

A cache that stored chunks would store the access fields stamped onto them,
and a cache hit after an ACL change would serve the old rule — a leak with no
error anywhere, produced by the machinery meant to save time. So the cached
artifacts are deliberately cut *before* the rule is applied: blocks and chunk
**drafts**, neither of which carries one. ``chunks_for`` stamps the ACL from
the document record on every run, cache hit or not.

Vectors are embeddings of text and carry no rule either. There is therefore no
cached artifact in which an access rule can go stale, which is a stronger
guarantee than remembering to invalidate one.

A missing key input is a silent wrong answer
--------------------------------------------
The failure mode of any cache is a key that omits something the output
depends on: the artifact comes back, nothing errors, and it is wrong. Nothing
downstream can detect it, because a stale parse looks exactly like a fresh
one. ``StageConfig`` is therefore a closed set of fields rather than a free
mapping — adding a setting that changes a stage's output and forgetting to
put it in the key is a mistake this shape makes visible in review.
"""

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from ..documents import Block, BlockType, ChunkDraft
from ..embedding import Vector

#: Stage names, in dependency order. Each one's key is derived from the
#: previous one's, so the order is the derivation and not just a label.
STAGES = ("parse", "chunk", "context", "embed")


def _digest(*parts: str) -> str:
    # Length-prefixed, so no combination of inputs can be re-split into a
    # different one. "ab" + "c" and "a" + "bc" must not share a key.
    joined = "".join(f"{len(part)}:{part}" for part in parts)
    return sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StageConfig:
    """Everything that affects what a stage produces, one field per stage.

    A closed set on purpose — see the module docstring on why a free-form
    mapping would make the dangerous mistake invisible.

    Attributes:
        parser: Identifies the parser and its version.
        chunker: Chunk sizing and the chunker's version.
        context: The enrichment model, or a marker for "no enrichment".
            Enrichment changes the text that gets embedded, so it belongs in
            the chain even when it is switched off.
        embedder: The embedding model's fingerprint.
    """

    parser: str
    chunker: str
    context: str
    embedder: str

    @property
    def fingerprint(self) -> str:
        """One hash over every setting, for the stored document record.

        The pipeline compares this against the record to decide whether a
        document needs reprocessing at all. It is derived from the same
        fields as the stage keys so the two cannot disagree: a config change
        that triggers a reprocess is, by construction, one that moves at
        least one stage key.
        """
        return _digest(self.parser, self.chunker, self.context, self.embedder)


def stage_keys(content_hash: str, config: StageConfig) -> dict[str, str]:
    """The cache key for each stage, chained in dependency order.

    Args:
        content_hash: Hash of the document's bytes. The root of the chain, so
            an edited document shares no key with its previous self.
    """
    parse = _digest(content_hash, config.parser)
    chunk = _digest(parse, config.chunker)
    context = _digest(chunk, config.context)
    embed = _digest(context, config.embedder)
    return {"parse": parse, "chunk": chunk, "context": context, "embed": embed}


# --------------------------------------------------------------------------
# What may be cached, and how it becomes bytes
# --------------------------------------------------------------------------

#: Field names that carry an access rule.
#:
#: No cached artifact may have one. Enforced against the dataclasses at import
#: time rather than reviewed, because the mistake it prevents is a leak with
#: no error anywhere: give ``ChunkDraft`` an ACL field and every cached draft
#: silently starts carrying a rule that a later hit can serve stale.
ACCESS_FIELDS = frozenset({"acl", "min_clearance", "allowed_groups"})


class ArtifactError(Exception):
    """Stored bytes are not the artifact they were asked for.

    Always recoverable by the caller: an unreadable artifact is a cache miss,
    never an ingest failure. Raised rather than returned so that a decoder
    cannot quietly hand back a half-populated object.
    """


def _cacheable_fields(shape: type) -> tuple[str, ...]:
    """The field names of a shape that is allowed to be cached.

    Raises:
        TypeError: If the shape carries an access rule.
    """
    names = tuple(field.name for field in fields(shape))
    carried = ACCESS_FIELDS.intersection(names)
    if carried:
        raise TypeError(
            f"{shape.__name__} carries {sorted(carried)} and so cannot be "
            "cached: a hit after an access rule changed would serve the old "
            "rule. Cache the artifact cut before the rule is applied."
        )
    return names


_BLOCK_FIELDS = _cacheable_fields(Block)
_DRAFT_FIELDS = _cacheable_fields(ChunkDraft)


def _page(value: Any) -> int | None:
    return None if value is None else int(value)


def _envelope(kind: str, names: tuple[str, ...], rows: list[dict[str, Any]]) -> bytes:
    return json.dumps(
        {"kind": kind, "fields": list(names), "rows": rows},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _rows(kind: str, names: tuple[str, ...], raw: bytes) -> list[dict[str, Any]]:
    """Unwrap an envelope, or raise if it is not this kind and shape.

    The ``fields`` list is the compatibility check, and it is why no format
    version has to be remembered: the dataclass *is* the version. Add a field
    to ``ChunkDraft`` and every artifact written before it stops matching, so
    the entries become misses the moment the shape they describe changes.
    """
    try:
        envelope = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"stored {kind} are not valid JSON") from error

    if not isinstance(envelope, dict):
        raise ArtifactError(f"stored {kind} are not an envelope")
    if envelope.get("kind") != kind:
        found = envelope.get("kind")
        raise ArtifactError(f"stored artifact is {found!r}, not {kind!r}")
    if envelope.get("fields") != list(names):
        raise ArtifactError(f"stored {kind} were written from a different shape")

    rows = envelope.get("rows")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ArtifactError(f"stored {kind} have no readable rows")
    return cast(list[dict[str, Any]], rows)


def encode_blocks(blocks: Sequence[Block]) -> bytes:
    """Serialise the parse stage's output."""
    return _envelope(
        "blocks",
        _BLOCK_FIELDS,
        [
            {
                "block_id": block.block_id,
                "type": str(block.type),
                "text": block.text,
                "order": block.order,
                "heading_path": list(block.heading_path),
                "page": block.page,
            }
            for block in blocks
        ],
    )


def decode_blocks(raw: bytes) -> list[Block]:
    """Rebuild the parse stage's output.

    Tuples are restored as tuples. JSON has no tuple, so a decoder that let
    ``heading_path`` come back as a list would return blocks that are not
    equal to the ones that were written, and that are unhashable besides —
    a cache hit that behaves differently from a miss is worse than no cache.

    Raises:
        ArtifactError: If the bytes are not decodable blocks.
    """
    rows = _rows("blocks", _BLOCK_FIELDS, raw)
    try:
        return [
            Block(
                block_id=str(row["block_id"]),
                type=BlockType(row["type"]),
                text=str(row["text"]),
                order=int(row["order"]),
                heading_path=tuple(str(part) for part in row["heading_path"]),
                page=_page(row["page"]),
            )
            for row in rows
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError(f"stored blocks are malformed: {error}") from error


def encode_drafts(drafts: Sequence[ChunkDraft]) -> bytes:
    """Serialise the chunk or context stage's output."""
    return _envelope(
        "drafts",
        _DRAFT_FIELDS,
        [
            {
                "text": draft.text,
                "heading_path": list(draft.heading_path),
                "page_start": draft.page_start,
                "page_end": draft.page_end,
                "block_ids": list(draft.block_ids),
                "context": draft.context,
            }
            for draft in drafts
        ],
    )


def decode_drafts(raw: bytes) -> list[ChunkDraft]:
    """Rebuild chunk drafts.

    Raises:
        ArtifactError: If the bytes are not decodable drafts.
    """
    rows = _rows("drafts", _DRAFT_FIELDS, raw)
    try:
        return [
            ChunkDraft(
                text=str(row["text"]),
                heading_path=tuple(str(part) for part in row["heading_path"]),
                page_start=_page(row["page_start"]),
                page_end=_page(row["page_end"]),
                block_ids=tuple(str(part) for part in row["block_ids"]),
                context=None if row["context"] is None else str(row["context"]),
            )
            for row in rows
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError(f"stored drafts are malformed: {error}") from error


def encode_vectors(vectors: Sequence[Vector]) -> bytes:
    """Serialise the embed stage's output."""
    return _envelope(
        "vectors", ("values",), [{"values": list(vector)} for vector in vectors]
    )


def decode_vectors(raw: bytes) -> list[Vector]:
    """Rebuild embeddings.

    Raises:
        ArtifactError: If the bytes are not decodable vectors.
    """
    rows = _rows("vectors", ("values",), raw)
    try:
        return [[float(value) for value in row["values"]] for row in rows]
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError(f"stored vectors are malformed: {error}") from error


class StageCache(ABC):
    """Stores a stage's output bytes under its key.

    Deliberately byte-oriented. Each stage serialises its own artifact, so
    one backend serves all four and a new stage needs no new interface.

    A cache is advisory: ``get`` returning ``None`` must only ever cost time.
    An implementation that raises on a miss, or that cannot be reached, has
    turned a cost optimisation into an availability dependency.
    """

    @abstractmethod
    def get(self, key: str) -> bytes | None:
        """The stored bytes, or None if this key has nothing."""

    @abstractmethod
    def put(self, key: str, value: bytes) -> None:
        """Store bytes under a key. Overwriting is a no-op in effect.

        Keys are content-addressed — a key is derived from everything its
        value depends on — so two writes to one key carry the same value and
        the second is redundant rather than an update.
        """


class MemoryStageCache(StageCache):
    """An in-process dict. For tests and single-run pipelines.

    Useless across processes, which is most of the point of a stage cache, so
    it is not the default for anything that matters.
    """

    def __init__(self) -> None:
        self._entries: dict[str, bytes] = {}

    def get(self, key: str) -> bytes | None:
        return self._entries.get(key)

    def put(self, key: str, value: bytes) -> None:
        self._entries[key] = value

    def __len__(self) -> int:
        return len(self._entries)


class FileSystemStageCache(StageCache):
    """Artifacts as files under a directory.

    Writes are atomic: the bytes go to a temporary file in the same
    directory and are then renamed over the target. Without that, a process
    killed mid-write leaves a truncated file that a later read accepts as a
    complete artifact — and a half-parsed document is exactly the kind of
    corruption nothing downstream can recognise.

    Keys are sharded by their first two characters, so one directory does not
    accumulate a file per document per stage.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / key

    def get(self, key: str) -> bytes | None:
        try:
            return self._path(key).read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError:
            # Unreadable for any other reason is still a miss. A cache that
            # raises has made itself a dependency rather than a saving.
            return None

    def put(self, key: str, value: bytes) -> None:
        target = self._path(key)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_bytes(value)
            os.replace(temporary, target)
        except OSError:
            # Failing to cache is not failing to ingest.
            return
