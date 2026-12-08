"""Tests for the embedding interface and the hashing stand-in."""

import pytest

from warrant.embedding import EmbeddingError, HashingEmbedder, cosine


def embedder(**kw) -> HashingEmbedder:
    return HashingEmbedder(**kw)


# --- the invariants every provider must hold ------------------------------


def test_vectors_have_the_declared_dimensions():
    e = embedder(dimensions=64)
    assert len(e.embed_query("anything")) == 64
    assert all(len(v) == 64 for v in e.embed_documents(["a", "b"]))


def test_vectors_are_unit_length():
    """Cosine is only a dot product if everything is normalized."""
    vector = embedder().embed_query("refunds over 500 require approval")
    assert cosine(vector, vector) == pytest.approx(1.0)


def test_embedding_is_deterministic():
    """Same text must give the same vector, or re-ingest churns the index."""
    assert embedder().embed_query("refund policy") == embedder().embed_query(
        "refund policy"
    )


def test_documents_are_returned_in_order():
    vectors = embedder().embed_documents(["first text", "second text"])
    assert vectors[0] == embedder().embed_query("first text")
    assert vectors[1] == embedder().embed_query("second text")


def test_fingerprint_includes_dimensions():
    """Same model at two sizes produces incompatible indexes."""
    assert embedder(dimensions=64).fingerprint != embedder(dimensions=128).fingerprint


def test_oversized_input_raises_rather_than_truncating():
    """A truncated embedding would match half a table while storing all of it."""
    with pytest.raises(EmbeddingError, match="over the"):
        embedder(max_input_tokens=5).embed_query("one two three four five six seven")


# --- lexical similarity, which is what makes it useful in tests -----------


def test_shared_words_score_higher_than_unrelated_text():
    e = embedder()
    query = e.embed_query("who approves a refund over 500")
    about_refunds = e.embed_query("refunds over 500 require manager approval")
    about_laptops = e.embed_query("request a replacement laptop from IT")

    assert cosine(query, about_refunds) > cosine(query, about_laptops)


def test_identical_text_scores_one_and_disjoint_text_scores_near_zero():
    e = embedder(dimensions=1024)  # fewer collisions at higher dimensions
    a = e.embed_query("alpha bravo charlie")
    assert cosine(a, e.embed_query("alpha bravo charlie")) == pytest.approx(1.0)
    assert abs(cosine(a, e.embed_query("delta echo foxtrot"))) < 0.2


def test_identifiers_survive_tokenization():
    """Exact-match lookups are a stated requirement; don't drop digits."""
    e = embedder()
    query = e.embed_query("what does ERR-4012 mean")
    match = e.embed_query("ERR-4012 indicates a declined card")
    other = e.embed_query("shipping takes three days")
    assert cosine(query, match) > cosine(query, other)


def test_casing_and_punctuation_do_not_matter():
    e = embedder()
    assert e.embed_query("Refund Policy!") == e.embed_query("refund, policy")


# --- edge cases -----------------------------------------------------------


def test_empty_text_embeds_to_a_zero_vector_rather_than_failing():
    """Similarity 0 to everything is the right answer for empty content."""
    vector = embedder().embed_query("")
    assert cosine(vector, embedder().embed_query("anything")) == 0.0


def test_cosine_rejects_mismatched_dimensions():
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])


def test_tiny_dimension_counts_are_rejected():
    with pytest.raises(ValueError):
        HashingEmbedder(dimensions=4)
