"""Tests for BM25 scoring and rank fusion."""

import pytest

from warrant.index import bm25_scores, fuse, rank, tokenize
from warrant.index.ranking import RRF_K

# --- tokenizing ------------------------------------------------------------


def test_identifiers_split_into_discriminating_terms():
    """ERR-4012 becomes two rare terms, which is why BM25 finds it."""
    assert tokenize("What does ERR-4012 mean?") == [
        "what",
        "does",
        "err",
        "4012",
        "mean",
    ]


# --- BM25 ------------------------------------------------------------------


def test_only_documents_containing_a_query_term_are_scored():
    scores = bm25_scores("refund", {"a": "refund policy", "b": "laptop policy"})
    assert set(scores) == {"a"}


def test_a_rare_term_outweighs_a_common_one():
    """IDF: a word in every document tells you nothing about which to pick."""
    documents = {
        "common_only": "policy policy policy",
        "has_rare": "policy mentions err4012 once",
        "filler1": "policy about laptops",
        "filler2": "policy about travel",
    }
    scores = bm25_scores("policy err4012", documents)
    assert scores["has_rare"] > scores["common_only"]


def test_a_long_document_is_penalised_for_the_same_term_count():
    """Otherwise padding a document would make it rank better."""
    filler = " ".join(f"word{i}" for i in range(200))
    scores = bm25_scores(
        "refund", {"short": "refund approved", "long": f"refund approved {filler}"}
    )
    assert scores["short"] > scores["long"]


def test_repeated_terms_saturate():
    """k1 caps how much a term repeated many times can be worth."""
    scores = bm25_scores(
        "refund",
        {"once": "refund here", "many": "refund refund refund refund refund here"},
    )
    assert scores["many"] > scores["once"]
    assert scores["many"] < scores["once"] * 3  # far from linear


def test_an_empty_query_or_corpus_scores_nothing():
    assert bm25_scores("", {"a": "text"}) == {}
    assert bm25_scores("refund", {}) == {}
    assert bm25_scores("refund", {"a": ""}) == {}


def test_a_term_absent_from_the_corpus_is_ignored():
    scores = bm25_scores("refund zzzznonexistent", {"a": "refund policy"})
    assert set(scores) == {"a"}


# --- ranking ---------------------------------------------------------------


def test_rank_orders_best_first_and_breaks_ties_by_id():
    assert rank({"b": 1.0, "a": 1.0, "c": 2.0}) == ["c", "a", "b"]


# --- rank fusion -----------------------------------------------------------


def test_agreement_across_legs_beats_a_single_strong_signal():
    """1st and 8th beats 5th and 6th — the headline property of RRF."""
    keyword = ["strong_then_weak"] + [f"x{i}" for i in range(4)] + ["steady"]
    vector = [f"y{i}" for i in range(4)] + ["steady", "z", "strong_then_weak"]

    scores = fuse(keyword, vector)
    assert scores["strong_then_weak"] > scores["steady"]


def test_a_document_in_only_one_leg_still_scores():
    """This is what lets the keyword leg surface an exact identifier alone."""
    scores = fuse(["only_keyword", "shared"], ["shared"])
    assert scores["only_keyword"] > 0
    assert scores["shared"] > scores["only_keyword"]  # two legs beat one


def test_the_score_is_the_documented_formula():
    assert fuse(["a"], ["a"])["a"] == pytest.approx(2 / (RRF_K + 1))
    assert fuse(["a", "b"])["b"] == pytest.approx(1 / (RRF_K + 2))


def test_fusing_nothing_gives_nothing():
    assert fuse([], []) == {}


def test_adjacent_ranks_are_close_together():
    """k=60 damps the top so a confidently wrong leg cannot dominate."""
    scores = fuse(["first", "second"])
    assert scores["first"] / scores["second"] < 1.05
