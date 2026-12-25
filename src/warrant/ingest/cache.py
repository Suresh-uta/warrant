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

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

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
