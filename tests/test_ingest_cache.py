"""Tests for per-stage cache keys and storage.

The key tests are the architecture table written as assertions: swapping the
embedding model must leave the parse key alone, and changing the parser must
change everything. If those drift, the cache stops saving the work it exists
to save — or worse, starts serving an artifact that no longer matches the
configuration that would produce it.
"""

import os
from dataclasses import fields

from warrant.authz import DocumentACL
from warrant.documents import Block, Chunk, ChunkDraft, Document, chunks_for
from warrant.ingest import (
    STAGES,
    FileSystemStageCache,
    MemoryStageCache,
    StageConfig,
    stage_keys,
)

CONFIG = StageConfig(
    parser="MarkdownParser/1",
    chunker="512/1024",
    context="none",
    embedder="hashing-512",
)
CONTENT = "a" * 64


def keys(content: str = CONTENT, **overrides) -> dict[str, str]:
    from dataclasses import replace

    return stage_keys(content, replace(CONFIG, **overrides))


def changed(before: dict[str, str], after: dict[str, str]) -> set[str]:
    return {stage for stage in STAGES if before[stage] != after[stage]}


# --- the chain ------------------------------------------------------------


def test_every_stage_gets_a_key():
    assert set(keys()) == set(STAGES)


def test_the_same_inputs_give_the_same_keys():
    assert keys() == keys()


def test_swapping_the_embedder_only_invalidates_the_embed_stage():
    """The headline property. Re-embedding must reuse the parse, the chunks
    and the enrichment — the expensive three."""
    assert changed(keys(), keys(embedder="titan-v2")) == {"embed"}


def test_swapping_the_context_model_leaves_parse_and_chunks_alone():
    assert changed(keys(), keys(context="some-model")) == {"context", "embed"}


def test_changing_chunk_sizing_keeps_the_parse():
    """Chunking is the cheap stage; parsing a large PDF is not."""
    assert changed(keys(), keys(chunker="256/512")) == {"chunk", "context", "embed"}


def test_changing_the_parser_invalidates_everything():
    """Everything downstream was derived from its output."""
    assert changed(keys(), keys(parser="MarkdownParser/2")) == set(STAGES)


def test_editing_the_document_invalidates_everything():
    assert changed(keys(), keys(content="b" * 64)) == set(STAGES)


def test_no_two_stages_share_a_key():
    """A collision would serve one stage's artifact to another."""
    assert len(set(keys().values())) == len(STAGES)


def test_keys_cannot_be_confused_by_where_one_field_ends():
    """Length-prefixed, so no two different configs can collide by
    concatenating to the same string."""
    first = stage_keys(CONTENT, StageConfig("ab", "c", "d", "e"))
    second = stage_keys(CONTENT, StageConfig("a", "bc", "d", "e"))
    assert first["parse"] != second["parse"]


def test_enrichment_being_off_is_still_part_of_the_chain():
    """Turning it on changes the text that gets embedded, so a cached
    vector from before must not be reused."""
    assert changed(keys(context="none"), keys(context="a-model")) == {
        "context",
        "embed",
    }


# --- in-memory storage ----------------------------------------------------


def test_a_miss_returns_none_rather_than_raising():
    """A cache is advisory: a miss may only ever cost time."""
    assert MemoryStageCache().get("nope") is None


def test_what_goes_in_comes_back():
    cache = MemoryStageCache()
    cache.put("k", b"artifact")
    assert cache.get("k") == b"artifact"


def test_entries_are_counted():
    cache = MemoryStageCache()
    cache.put("a", b"1")
    cache.put("b", b"2")
    assert len(cache) == 2


# --- filesystem storage ---------------------------------------------------


def test_an_artifact_survives_a_new_cache_object(tmp_path):
    """The point of a stage cache: the next process reuses the work."""
    FileSystemStageCache(tmp_path).put("abcdef", b"blocks")
    assert FileSystemStageCache(tmp_path).get("abcdef") == b"blocks"


def test_a_missing_root_is_a_miss_not_an_error(tmp_path):
    assert FileSystemStageCache(tmp_path / "absent").get("abcdef") is None


def test_keys_are_sharded_so_one_directory_does_not_hold_everything(tmp_path):
    FileSystemStageCache(tmp_path).put("abcdef", b"x")
    assert (tmp_path / "ab" / "abcdef").read_bytes() == b"x"


def test_no_temporary_file_is_left_behind(tmp_path):
    """A rename, not a write in place — so a kill mid-write cannot leave a
    truncated artifact that reads as a complete one."""
    FileSystemStageCache(tmp_path).put("abcdef", b"x")
    assert [p.name for p in (tmp_path / "ab").iterdir()] == ["abcdef"]


def test_an_unwritable_root_does_not_fail_the_ingest(tmp_path):
    """Failing to cache is not failing to ingest."""
    root = tmp_path / "locked"
    root.mkdir()
    os.chmod(root, 0o500)
    try:
        cache = FileSystemStageCache(root)
        cache.put("abcdef", b"x")
        assert cache.get("abcdef") is None
    finally:
        os.chmod(root, 0o700)


def test_a_key_whose_shard_is_a_file_is_a_miss(tmp_path):
    """NotADirectoryError rather than FileNotFoundError, and still a miss."""
    (tmp_path / "ab").write_bytes(b"not a directory")
    assert FileSystemStageCache(tmp_path).get("abcdef") is None


# --- no cached artifact can carry an access rule --------------------------
#
# The constraint the whole design rests on. A cache holding chunks would
# hold the access fields stamped onto them, and a hit after an ACL change
# would serve the old rule — a leak produced by the machinery meant to save
# time, with nothing erroring anywhere.
#
# So the cacheable artifacts are cut before the rule is applied. These tests
# fail if anyone later adds an access field to one of them, which is the
# moment to re-examine the cache rather than discover the consequence.

ACCESS_FIELDS = {"acl", "min_clearance", "allowed_groups"}


def test_a_block_carries_no_access_field():
    assert ACCESS_FIELDS.isdisjoint(f.name for f in fields(Block))


def test_a_chunk_draft_carries_no_access_field():
    assert ACCESS_FIELDS.isdisjoint(f.name for f in fields(ChunkDraft))


def test_a_chunk_does_carry_one_which_is_why_it_is_not_cached():
    """Names the contrast the design turns on."""
    assert not ACCESS_FIELDS.isdisjoint(f.name for f in fields(Chunk))


def test_the_rule_is_stamped_from_the_document_on_every_run():
    """So a cache hit on drafts still gets today's rule, not yesterday's."""
    draft = ChunkDraft(text="Refunds over 500 require manager approval.")
    document = Document(
        document_id="doc_a",
        version=1,
        source_type="file",
        source_uri="file://refunds.md",
        acl=DocumentACL.build(["legal"], min_clearance=7),
        content_hash="h",
    )
    chunk = chunks_for(document, [draft])[0]
    assert chunk.allowed_groups == frozenset({"legal"})
    assert chunk.min_clearance == 7
