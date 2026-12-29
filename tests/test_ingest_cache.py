"""Tests for per-stage cache keys and storage.

The key tests are the architecture table written as assertions: swapping the
embedding model must leave the parse key alone, and changing the parser must
change everything. If those drift, the cache stops saving the work it exists
to save — or worse, starts serving an artifact that no longer matches the
configuration that would produce it.
"""

import json
import os
from dataclasses import fields

import pytest

from warrant.authz import DocumentACL
from warrant.chunking import StructuralChunker
from warrant.documents import (
    Block,
    BlockType,
    Chunk,
    ChunkDraft,
    Document,
    chunks_for,
)
from warrant.embedding import HashingEmbedder
from warrant.index import InMemoryChunkStore
from warrant.ingest import (
    STAGES,
    FileSystemStageCache,
    IngestPipeline,
    MemoryStageCache,
    Outcome,
    StageCache,
    StageConfig,
    stage_keys,
)
from warrant.ingest.cache import (
    ACCESS_FIELDS,
    ArtifactError,
    _cacheable_fields,
    decode_blocks,
    decode_drafts,
    decode_vectors,
    encode_blocks,
    encode_drafts,
    encode_vectors,
)
from warrant.parsing import MarkdownParser
from warrant.sources import FileSystemSource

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


# --------------------------------------------------------------------------
# The codec: what goes in, and what has to come back out
# --------------------------------------------------------------------------


def test_the_access_field_guard_actually_fires():
    """The structural tests above say Chunk carries a rule. This proves the
    guard refuses to build a codec for anything that does."""
    with pytest.raises(TypeError) as error:
        _cacheable_fields(Chunk)
    assert "cannot be cached" in str(error.value)
    assert "min_clearance" in str(error.value)


def test_blocks_survive_a_round_trip_exactly():
    blocks = [
        Block("b0", BlockType.HEADING, "Refunds", 0),
        Block("b1", BlockType.PARAGRAPH, "Over 500.", 1, ("Refunds",), page=3),
    ]
    assert decode_blocks(encode_blocks(blocks)) == blocks


def test_a_heading_path_comes_back_a_tuple_not_a_list():
    """JSON has no tuple. A decoder that let this through would return blocks
    unequal to the ones written and unhashable besides."""
    block = Block("b0", BlockType.PARAGRAPH, "x", 0, ("Refunds", "Limits"))
    assert decode_blocks(encode_blocks([block]))[0].heading_path == (
        "Refunds",
        "Limits",
    )


def test_a_block_type_comes_back_an_enum():
    block = Block("b0", BlockType.TABLE, "x", 0)
    assert decode_blocks(encode_blocks([block]))[0].type is BlockType.TABLE


def test_drafts_survive_a_round_trip_exactly():
    drafts = [
        ChunkDraft("Over 500.", ("Refunds",), 1, 2, ("b0", "b1"), "In the policy."),
        ChunkDraft("Nothing else."),
    ]
    assert decode_drafts(encode_drafts(drafts)) == drafts


def test_vectors_survive_a_round_trip():
    vectors = [[0.5, -0.25, 0.0], [1.0, 0.125, -1.0]]
    assert decode_vectors(encode_vectors(vectors)) == vectors


def test_an_empty_stage_output_round_trips():
    """An empty list is a real answer, and has to be distinguishable from a
    miss once it is stored."""
    assert decode_blocks(encode_blocks([])) == []
    assert decode_drafts(encode_drafts([])) == []


def test_one_artifact_cannot_be_decoded_as_another():
    """The stages share a backend, so the kind has to be in the bytes."""
    raw = encode_blocks([Block("b0", BlockType.PARAGRAPH, "x", 0)])
    with pytest.raises(ArtifactError) as error:
        decode_drafts(raw)
    assert "'blocks'" in str(error.value)


def test_an_artifact_written_from_a_different_shape_is_unreadable():
    """The dataclass is the format version: add a field and every artifact
    written before it stops matching, with no version number to remember."""
    raw = encode_drafts([ChunkDraft("x")])
    envelope = json.loads(raw)
    envelope["fields"] = [*envelope["fields"], "sentiment"]
    with pytest.raises(ArtifactError) as error:
        decode_drafts(json.dumps(envelope).encode())
    assert "different shape" in str(error.value)


def test_garbage_is_unreadable_rather_than_a_crash():
    for raw in (b"", b"not json", b"[]", b'{"kind":"drafts"}'):
        with pytest.raises(ArtifactError):
            decode_drafts(raw)


def test_a_row_missing_a_field_is_unreadable():
    raw = encode_blocks([Block("b0", BlockType.PARAGRAPH, "x", 0)])
    envelope = json.loads(raw)
    del envelope["rows"][0]["order"]
    with pytest.raises(ArtifactError) as error:
        decode_blocks(json.dumps(envelope).encode())
    assert "malformed" in str(error.value)


def test_a_bad_block_type_is_unreadable_rather_than_accepted():
    raw = encode_blocks([Block("b0", BlockType.PARAGRAPH, "x", 0)])
    envelope = json.loads(raw)
    envelope["rows"][0]["type"] = "interpretive-dance"
    with pytest.raises(ArtifactError):
        decode_blocks(json.dumps(envelope).encode())


# --------------------------------------------------------------------------
# The cache in the pipeline
# --------------------------------------------------------------------------

REFUNDS = """---
title: Refund Policy
allowed_groups: [legal]
---

# Refund Policy

## Approval limits

Refunds over 500 require manager approval.
"""


@pytest.fixture
def runs(monkeypatch):
    """Counts the two stages worth counting: the slow one and the paid one."""
    tally = {"parse": 0, "embed": 0}
    parse = MarkdownParser.parse

    def counted_parse(self, data, *, source_uri=None):
        tally["parse"] += 1
        return parse(self, data, source_uri=source_uri)

    embed = HashingEmbedder.embed_documents

    def counted_embed(self, texts):
        tally["embed"] += 1
        return embed(self, texts)

    monkeypatch.setattr(MarkdownParser, "parse", counted_parse)
    monkeypatch.setattr(HashingEmbedder, "embed_documents", counted_embed)
    return tally


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "refunds.md").write_text(REFUNDS)
    return tmp_path


def build(root, cache, *, dimensions=512, target_tokens=None):
    chunker = StructuralChunker(target_tokens=target_tokens) if target_tokens else None
    return IngestPipeline(
        FileSystemSource(root),
        InMemoryChunkStore(),
        HashingEmbedder(dimensions=dimensions),
        chunker=chunker,
        cache=cache,
    )


def test_swapping_the_embedding_model_re_embeds_without_re_parsing(corpus, runs):
    """The property the whole design exists for, and the only one that cannot
    be read off the keys alone."""
    cache = MemoryStageCache()
    assert build(corpus, cache, dimensions=512).ingest("file://refunds.md").ok
    assert runs == {"parse": 1, "embed": 1}

    assert build(corpus, cache, dimensions=256).ingest("file://refunds.md").ok

    assert runs["embed"] == 2  # the new model had to run
    assert runs["parse"] == 1  # and the parser did not


def test_changing_the_chunker_re_chunks_without_re_parsing(corpus, runs):
    cache = MemoryStageCache()
    build(corpus, cache).ingest("file://refunds.md")
    build(corpus, cache, target_tokens=64).ingest("file://refunds.md")

    assert runs["parse"] == 1
    assert runs["embed"] == 2  # different chunks are different text to embed


def test_the_same_content_at_a_second_uri_costs_nothing(corpus, runs):
    """Keys are content-addressed, not document-addressed, so a duplicate
    document anywhere in the corpus is parsed and embedded once."""
    (corpus / "copy.md").write_text(REFUNDS)
    pipeline = build(corpus, MemoryStageCache())

    assert pipeline.ingest("file://refunds.md").ok
    assert pipeline.ingest("file://copy.md").ok

    assert runs == {"parse": 1, "embed": 1}


def test_without_a_cache_every_stage_runs_again(corpus, runs):
    """The default. Correct, and the baseline the saving is measured against."""
    build(corpus, None, dimensions=512).ingest("file://refunds.md")
    build(corpus, None, dimensions=256).ingest("file://refunds.md")

    assert runs == {"parse": 2, "embed": 2}


def test_an_edit_re_parses(corpus, runs):
    cache = MemoryStageCache()
    pipeline = build(corpus, cache)
    pipeline.ingest("file://refunds.md")
    (corpus / "refunds.md").write_text(REFUNDS.replace("500", "750"))

    assert pipeline.ingest("file://refunds.md").outcome is Outcome.INDEXED
    assert runs["parse"] == 2


# --- a cache may only ever cost time --------------------------------------


class BrokenCache(StageCache):
    """Every operation fails, the way an unwritable volume or a dead network
    filesystem would."""

    def get(self, key):
        raise OSError("unreachable")

    def put(self, key, value):
        raise OSError("read-only")


def test_an_unreachable_cache_is_not_an_ingest_failure(corpus):
    result = build(corpus, BrokenCache()).ingest("file://refunds.md")
    assert result.outcome is Outcome.INDEXED
    assert result.chunks > 0


def test_an_unwritable_directory_is_not_an_ingest_failure(corpus):
    """The built-in backend honours the contract on its own, without the
    pipeline's guard."""
    cache = FileSystemStageCache("/proc/nonexistent/warrant")
    assert cache.get("deadbeef") is None
    assert build(corpus, cache).ingest("file://refunds.md").outcome is Outcome.INDEXED


def test_a_poisoned_artifact_is_a_miss_rather_than_a_failure(corpus, runs):
    """Someone truncates a file, or an older build wrote a shape this one
    cannot read. Ingest has to carry on and recompute."""
    cache = MemoryStageCache()
    pipeline = build(corpus, cache)
    pipeline.ingest("file://refunds.md")

    for key in list(cache._entries):
        cache._entries[key] = b"{ truncated"

    second = build(corpus, cache, dimensions=256).ingest("file://refunds.md")
    assert second.outcome is Outcome.INDEXED
    assert runs["parse"] == 2  # unreadable all the way down, so it re-parsed


def test_no_cached_artifact_contains_the_access_rule(corpus):
    """The headline constraint, end to end rather than structurally: after a
    real ingest of a document restricted to one group, that group's name
    appears in nothing the cache holds."""
    cache = MemoryStageCache()
    assert build(corpus, cache).ingest("file://refunds.md").ok
    assert len(cache) > 0

    stored = b"".join(cache._entries.values())
    for rule in (b"legal", b"allowed_groups", b"min_clearance", b"clearance"):
        assert rule not in stored
