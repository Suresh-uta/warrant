# Architecture

Warrant is a backend component, not a chat UI. It ingests documents, indexes
them with their access rules attached, and answers questions over only the
subset a given caller is entitled to see.

## Design constraints

1. Access control is a **retrieval** concern. Filtering after retrieval is both
   a security smell and a quality bug.
2. Document structure carries meaning. A table flattened into prose has lost
   the information that made it answerable.
3. Answers must be traceable. An unciteable answer is a guess with good
   grammar.
4. Changes ship on measurement. A retrieval change that isn't evaluated is a
   coin flip with extra steps.

## Document identity

```
document_id      = stable_hash(source_type, source_uri)   # never changes
document_version = monotonic int, bumped per accepted change
content_hash     = hash(raw bytes)
acl_hash         = hash(DocumentACL.acl_hash_input())
config_hash      = hash(parser_ver, chunker_ver, context_model, embed_model)
```

Idempotency falls out of this: if `content_hash`, `acl_hash`, and `config_hash`
all match what is indexed, the event is a no-op. A queue redelivering the same
message five times does nothing four times.

`acl_hash` is separate from `content_hash` on purpose. An ACL-only change must
trigger a cheap ACL-only update, not a full reparse and re-embed.

## Ingest pipeline

Each stage caches its output under a key that includes **only** the config that
affects that stage. That is what prevents one document edit, or one model swap,
from forcing a full corpus rebuild.

Built, and off unless a deployment passes a `StageCache` to `IngestPipeline`.
Without one every stage runs on every reprocess — correct, and the baseline the
saving is measured against.

| Stage | Cost | Cache key | Re-runs when |
|---|---|---|---|
| Parse → structured blocks | High | `content_hash + parser_ver` | Document edited, parser upgraded |
| Blocks → chunks | Low | `+ chunker_ver` | …also chunking changed |
| Chunks → contextualized | High (LLM) | `+ context_model` | …also context model swapped |
| Contextualized → vectors | Medium | `+ embed_model` | …also embedding model swapped |

A consequence worth stating plainly: **the embedding model is the most
expensive decision to reverse.** Changing it invalidates every vector with no
reuse possible. It belongs in `config_hash` so that a change is at least
*detected* rather than silently producing a mixed-model index.

The constraint the cache is built around: **no cached artifact carries an
access rule.** A cache holding chunks would hold the access fields stamped onto
them, and a hit after an ACL change would serve the old rule — a leak produced
by the machinery meant to save time, with nothing erroring anywhere. So the
cached artifacts are cut *before* the rule is applied (blocks, chunk drafts,
vectors), and `chunks_for` stamps the ACL from the document record on every
run, hit or miss. The shapes that may be cached are checked against that at
import, so adding an access field to one of them fails immediately rather than
quietly starting to cache a rule.

## The write path: security and consistency are separate problems

A document update that *narrows* its ACL is the subtle case. The naive
approaches both fail:

- Write new chunks, then delete old → a window where the old, broader ACL is
  still live. **Leaks.**
- Delete old, then write new → a window where the document is invisible. Safe,
  but a visible availability regression on every edit.

There is no multi-document transaction available in a typical search store, so
a single atomic mechanism isn't on the table. The way out is to stop treating
it as one problem:

**Security — never over-expose.** When an update changes an ACL, apply the new,
restrictive ACL to the *existing* chunks **first**, as a cheap partial update
touching only ACL fields, before any content work begins. Narrowing is
monotonically safe: applying it early can never expose anything. By the time
content churns, the restrictive rule is already live.

**Consistency — never serve mixed versions.** Handled separately by
`pending`/`active` chunk state. Write new chunks as `pending`, flip to
`active`, then delete the old. The flip is not atomic across chunks, so there
is a brief window where both versions are active — which shows slightly
duplicated content. That is a *quality* issue, deduplicated by `document_id`
at rerank time, keeping the higher version.

Separating the two is what makes this tractable. Trying to solve both with one
mechanism is what drives people toward distributed transactions they cannot
have.

Full-index rebuilds are the same pattern one level up: build a timestamped
index alongside the live one, run the eval suite against it, swap the alias
atomically, keep the old index for one rollback window.

## Source connectors

Heterogeneous sources (uploads, wikis, document stores) need one interface,
and the third operation is the one that gets forgotten:

| Operation | Purpose |
|---|---|
| `fetch(uri)` | Retrieve one document's bytes and metadata |
| `list(since?)` | Enumerate the corpus — required for reconciliation and backfill |
| `resolve_acl(uri)` | Authoritative access rule at read time |

Deletions can only be detected for sources you can enumerate. The reconciler
periodically diffs `list()` against index state and removes anything present
in the index but absent from the source. A source that cannot enumerate cannot
be reconciled — refuse to onboard it rather than silently leaving deletions
unhandled.

`list()` also catches the case where a document's **ACL** changed at the source
without any content change.

## Identity and authorization

```
IdentityResolver (pluggable)          Policy (fixed — see ADR 0002)
──────────────────────────            ─────────────────────────────
SSO token    ─┐
API key       ├─→  Principal   ──→    clearance_ok AND group_ok
directory    ─┘   {subject_id,
                   clearance,
                   groups}
```

`IdentityResolver` expands group membership **upward** through any hierarchy at
resolution time, so membership in a child implies membership in its ancestors
but never the reverse. Expanding once at the edge keeps the hot-path filter a
flat set intersection — fast, and far easier for the eval suite to reason
about.

The expanded group set is therefore a **security-critical snapshot**. Warrant
resolves one per request and caches nothing, so there is no TTL here to get
wrong — but a deployment that caches `Principal` objects has inherited the
problem, and group membership goes stale the moment someone changes team.

`Principal.resolved_at` and `age_seconds()` exist for exactly that: a caller
that caches must bound the age itself, because nothing in Warrant will do it
for them. `tests/authz/test_policy.py` has the probe, and what it demonstrates
is the failure rather than a defence — a held `Principal` keeps the groups it
was built with, and the policy honours them. That bug appears only in
production and only for one person, which is why it is written down as a test
rather than as a warning.

## Query path

```
1. Resolve Principal from a verified credential   server-side only
2. Expand groups upward through the hierarchy     IdentityResolver
3. Bounded retrieval loop (≤ max_rounds)          IterativeRetriever
     each round: one hybrid search, ACL filter inside BOTH legs
                 → relevance floor → drop superseded versions
                 → rerank → top ~10
     between rounds: the model is asked what is still missing, and
                 answers with one search query string, or DONE
4. Synthesize answer with citations, or abstain    AnswerService
5. Groundedness check                              lexical, in code
6. Staleness disclosure                            date comparison, in code
```

Four invariants:

**There is no tool surface to inject into.** An earlier design here gave the
model tools — `search`, `fetch_document`, `list_sections` — bound to a
closure-captured `SearchContext`. What shipped is narrower and buys the same
property more cheaply: the loop asks the model for *one search query string*,
and accepts nothing else. The model never names a document, a section, a
clearance or a group, so an injected "search as an administrator" has no
parameter to target because there are no parameters.

`Principal` instead reaches the store as a required argument of every search
call, with no default and no nullable form, and no code path turns text into
one. If a tool surface is ever added, the closure-captured context is how it
has to be done — the invariant is kept today by the absence of the surface,
which is not the same as having solved it.

**Retrieved document text is untrusted data.** It is delimited, the system
prompt says so, and tool arguments are validated. But the real defense is that
authorization lives outside the model entirely — the filter already ran.

**Nothing relevant is a real answer.** Without a floor, something always ranks
first, so a question the corpus cannot answer is answered anyway from whatever
was least bad. `RelevanceFloor` thresholds cosine similarity — and only
cosine, because BM25's statistics are computed over the set each caller may
see, so a floor on keyword score would vary by caller (ADR 0004). It is off
unless configured, and no default threshold ships, because a threshold is a
property of an embedding model and a corpus rather than of this library. The
floor runs *before* reranking, since the reranker's blended output no longer
exposes the evidence the legs produced.

**Staleness is computed, not inferred.** Document metadata carries
`effective_date` / `expiry_date` / `last_verified`, indexed alongside content.
At answer time the cited documents' dates are checked against now and the
disclosure is injected deterministically. Leaving the model to notice a date
in chunk text means it will sometimes not.

## Deployment

Storage, queueing, and model access are adapters. The default target is a
single-node setup for development; production adapters are opt-in so that
installing Warrant never forces a particular vector store or model provider.

Heavy document processing does not belong in a short-lived function — parsing
and enriching a large PDF exceeds typical serverless duration and image-size
limits. Request-oriented APIs and the ingest-event receiver are small and
latency-sensitive; parsing, chunking, enrichment, embedding, reconciliation,
and rebuilds are long-running workers. The receiver staying small is what lets
ingestion back-pressure through the queue rather than dropping events when
workers saturate.

## What is deliberately not here yet

See the roadmap in [`../README.md`](../README.md), and
[Honest limitations](../README.md#honest-limitations) for what is weak rather
than missing.

One thing in *this* document is design rather than code, and is marked where
it appears: the model-facing tool surface, which is deliberately absent. The
per-stage ingest cache was in this list until it was built; everything else
described here is implemented — which was not true of earlier versions of this
file, and is the kind of claim worth re-checking against the source rather
than trusting.
