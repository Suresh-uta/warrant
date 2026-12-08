"""Keyword scoring and rank fusion.

Pure functions over plain data, deliberately knowing nothing about chunks,
stores, or access rules. Ranking is the one part of retrieval that is purely
arithmetic, and keeping it separable means it can be reasoned about and
tested without constructing a store.

Two pieces:

``bm25_scores``   the keyword leg — exact terms, which is what semantic
                  similarity is worst at
``fuse``          combines leg rankings by position rather than by score
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from math import log

#: Words and numbers. Splitting on non-alphanumerics means an identifier like
#: ``ERR-4012`` becomes ``err`` and ``4012`` — both rare terms, both highly
#: discriminating, which is exactly why the keyword leg finds it when the
#: vector leg cannot.
WORD = re.compile(r"[a-z0-9]+")

#: Standard BM25 constants. ``k1`` controls how quickly repeated terms stop
#: adding value; ``b`` how strongly long documents are penalised. These are
#: the conventional defaults and there is no reason to tune them before there
#: is an eval suite to tune against.
K1 = 1.2
B = 0.75

#: RRF's damping constant. 60 is the value from the original paper and the
#: de facto standard. It flattens the difference between adjacent top ranks,
#: so a leg that is confidently wrong cannot dominate a leg that is roughly
#: right.
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return WORD.findall(text.lower())


def bm25_scores(
    query: str,
    documents: Mapping[str, str],
    *,
    k1: float = K1,
    b: float = B,
) -> dict[str, float]:
    """Score documents against a query. Returns only documents that matched.

    Documents with no query term in them are omitted rather than scored zero,
    because the caller turns this into a ranking and a zero-scored document
    is not a keyword result at all — it is the absence of one.

    Note the statistics (document frequency, average length) are computed over
    whatever ``documents`` is passed, which in this system is the set the
    caller is permitted to see. A production engine computes them over the
    whole corpus, so scores there do not vary by caller. The difference does
    not change the *ordering* within one caller's results, which is all that
    is used.
    """
    terms = tokenize(query)
    if not terms or not documents:
        return {}

    tokenized = {doc_id: tokenize(text) for doc_id, text in documents.items()}
    lengths = {doc_id: len(words) for doc_id, words in tokenized.items()}
    total = len(tokenized)
    average_length = sum(lengths.values()) / total if total else 0.0
    if average_length == 0.0:
        return {}

    frequencies = {doc_id: Counter(words) for doc_id, words in tokenized.items()}
    document_frequency = Counter(
        term for term in set(terms) for counts in frequencies.values() if term in counts
    )

    scores: dict[str, float] = {}
    for term in terms:
        df = document_frequency.get(term, 0)
        if df == 0:
            continue
        # The "+1" variant, which stays positive. Classic BM25 idf goes
        # negative for a term present in more than half the documents, which
        # makes a common word actively push a document *down* the ranking.
        idf = log(1 + (total - df + 0.5) / (df + 0.5))

        for doc_id, counts in frequencies.items():
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            normalization = 1 - b + b * (lengths[doc_id] / average_length)
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * (
                tf * (k1 + 1) / (tf + k1 * normalization)
            )

    return scores


def rank(scores: Mapping[str, float]) -> list[str]:
    """Order ids best-first, breaking ties by id so the order is stable.

    Stability matters more than it looks: an eval suite whose numbers move
    between runs cannot be used to decide whether a change was an improvement,
    which is the entire premise of this project.
    """
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def fuse(*rankings: Sequence[str], k: int = RRF_K) -> dict[str, float]:
    """Combine rankings with Reciprocal Rank Fusion.

        score(d) = sum over legs of  1 / (k + rank of d in that leg)

    Ranks are combined rather than scores because the legs are not on
    comparable scales. BM25 is unbounded and depends on corpus statistics;
    cosine lives in [-1, 1]. Adding them is meaningless, and normalising them
    is fragile — the normalisation shifts as the corpus grows, so a ranking
    tuned today drifts on its own.

    Positions are comparable by construction. A document ranked 1st and 8th
    beats one ranked 5th and 6th, which is the behaviour wanted: agreement
    between legs is good, but a strong signal from one leg should still
    surface a result the other missed entirely.

    A document appearing in only one ranking simply gets one term. That is
    what lets the keyword leg surface an exact identifier the vector leg had
    no opinion about.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + position)
    return scores
