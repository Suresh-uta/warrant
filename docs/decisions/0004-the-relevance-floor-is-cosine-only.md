# ADR 0004 — The relevance floor reads cosine similarity only

**Status:** accepted · **Date:** 2026-12-30

## Context

Retrieval had no notion of "nothing here answers this". Something always ranks
first, so a corpus of refund policies asked about France returns the refund
policy, with a confident citation and no signal anywhere that the result is
unrelated. Closing that needs a threshold, and a threshold needs a score that
means something.

The fused score cannot supply it. Reciprocal rank fusion combines *positions*,
so a chunk ranked first by both legs scores identically whether it was a
perfect match or the least bad of three bad options. `SearchHit` keeps each
leg's own score precisely because the fused one carries no claim about
quality.

That leaves two candidate signals, and they are not equivalent.

## Decision

The floor tests cosine similarity, and nothing else.

```
A hit is dropped when the vector leg scored it below the floor.
A hit with no vector score is kept.
```

There is no default threshold. `RelevanceFloor` must be constructed and passed
in; every existing caller keeps today's behaviour.

## Alternatives rejected

**A floor on BM25 magnitude.** `bm25_scores` computes document frequency and
average length over the set it is given, which in this system is *the set the
caller is permitted to see*. A caller's BM25 score for a chunk therefore
depends on which other documents that caller can read, so the same chunk and
query would clear the floor for one person and fail it for another. It would
present as "search got worse for the new joiner" rather than as anything
recognisably about access — the failure mode `CLAUDE.md` rejects post-filtering
for, reintroduced through the back door. Cosine has no such dependency: it is a
property of the query vector and the chunk vector alone.

**A floor that defers to BM25 *presence*.** Tried first, and the reasoning
looked sound: *whether* BM25 matched is caller-independent even if *how
highly* is not, since a chunk either contains a query term or it does not. It
was wrong about what counts as a term. `bm25_scores` uses the `+1` idf variant
on purpose, so a word in most documents does not push them down the ranking —
and therefore still scores. Measured on a two-document corpus:

```
"what is the capital of France"  →  expenses 1.54, oncall 0.19
"weekend page"                   →  oncall   1.41
```

The unrelated question outscores the relevant one on "is", "the" and "of".
Keyword presence is not a weak signal, it is an inverted one, and a floor
deferring to it would admit every natural-language question ever asked.
Removing stopwords makes it a language-specific list to maintain; ranking by
informativeness means idf, which is caller-dependent again.

**Shipping a default threshold.** A threshold is a property of an embedding
model and a corpus. This repository has neither to calibrate against:
`HashingEmbedder` has no semantics, so its cosines measure hash collisions,
and any constant chosen against them would be noise wearing a decimal point.
A floor set too high makes documents unfindable and presents as a permissions
problem — the most expensive way to be wrong here.

**Thresholding after reranking.** The reranker's blended output no longer
exposes the evidence the legs produced, and flooring second would discard
admissible hits the reranker had placed below its limit while putting nothing
in their place. The floor runs first.

## Consequences

- A chunk the vector leg has no opinion about — an error code, a part number,
  a surname — can be dropped where its only support was BM25. The mitigation is
  structural: a store whose vector leg returns only its own top *k* (OpenSearch
  kNN) reports nothing about chunks outside it, so those hits arrive with
  `vector_score` unset and survive any floor. The in-memory reference store
  scores every candidate, so nothing is exempt there and the floor is strict.
  **A threshold is not portable between the two.**
- Abstention needs no new mechanism. `AnswerService` already returns
  `NO_PASSAGES` for an empty passage list, so a floor that empties the results
  abstains by construction.
- The answer path does not say *why* it abstained. "Nothing relevant" and
  "nothing you can see" share one message, because telling a caller which
  applies is a question about a corpus they were not granted. `warrant search`
  reports the distinction, for the operator who needs it.
- `IterativeRetriever` floors each round before asking the model what is
  missing, so a follow-up query is never built on the vocabulary of passages
  that were not relevant.
- The threshold has to come from somewhere. `warrant eval --min-score` runs
  the suite with a candidate floor so its recall cost and precision gain are
  measured on a real corpus rather than guessed.
