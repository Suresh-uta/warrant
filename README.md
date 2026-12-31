# Warrant

**Retrieval that respects who's asking.** Permission-aware RAG with grounded citations.

> Status: early, and usable end to end. Ingest a folder, ask a question, get a
> cited answer that only draws on documents the caller may read. Runs with no
> cloud account; Bedrock and OpenSearch adapters are there when you want them.
> Measurable now, but **not yet measured at any scale** — see
> [Honest limitations](#honest-limitations).

Most RAG systems assume every document is equally readable by every user. That
holds for a public docs site and breaks the moment the same pipeline points at
a store where some things are restricted — which is where most internal RAG
pilots quietly die.

**New here?** [`docs/problems.md`](docs/problems.md) explains the five reasons
those projects stall. [The diagrams](https://suresh-uta.github.io/warrant/) show
how this one is built.

## What makes it different

- **Filters inside every search leg, before scoring.** Keyword and vector both.
  Restricted content is never a candidate, never reaches a reranker, never
  reaches a model.
- **A fixed authorization policy, not a pluggable one.** Identity resolution is
  yours; the access rule is shared, so eval results can mean something.
- **Red-team probes on every run.** Wrong group, insufficient clearance,
  hierarchy traversal — asserted as tests, with the denial *reason* checked.
- **Citations as a contract.** Document, section, page.
- **Staleness disclosed, not inferred.** Expired sources are flagged from
  metadata in code, never left to the model to notice.

## Quickstart

```sh
git clone https://github.com/Suresh-uta/warrant && cd warrant
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Then see the whole idea in four commands:

```sh
warrant init     # writes ./corpus with two documents, and a subjects file
warrant ingest

warrant ask "who approves something over 500" --as tok-agent
# Approval limits
#
# Refunds over 500 require manager approval.
#
# Sources:
#   - Refund Policy § Approval limits

warrant ask "who approves something over 500" --as tok-exec
# Approval limits
#
# Salary changes over 500 require VP approval.
#
# Sources:
#   - Compensation Review § Approval limits
```

Same question, two callers, two answers — and neither can see the other's
document. `--as` takes a *token*, resolved against a subjects file; there is
deliberately no flag for setting your own groups.

No credentials and no network: the embedder and the model are deterministic
stand-ins, so this runs anywhere. That also means answers are extractive
rather than written — `warrant status` says so. Swap in Bedrock for real ones.

As a library, it is the same objects underneath:

```python
from warrant.answer import AnswerService
from warrant.embedding import HashingEmbedder
from warrant.identity import StaticIdentityResolver, Subject
from warrant.index import InMemoryChunkStore
from warrant.ingest import IngestPipeline
from warrant.llm import ExtractiveModel
from warrant.sources import FileSystemSource

embedder, store = HashingEmbedder(), InMemoryChunkStore()
IngestPipeline(FileSystemSource("./corpus"), store, embedder).ingest_all()

resolver = StaticIdentityResolver(
    {
        "tok-agent": Subject("agent@example.test", frozenset({"support"}), clearance=5),
    }
)
answers = AnswerService(store, embedder, ExtractiveModel())

answer = answers.answer(
    "who approves a refund over 500",
    principal=resolver.resolve("tok-agent"),
)
print(answer.text, answer.citations[0].locator, sep="\n")
```

## Over HTTP

```sh
pip install "warrant[api]"
warrant serve                 # http://127.0.0.1:8000/docs
```

```sh
curl -s localhost:8000/v1/answer \
  -H 'authorization: Bearer tok-agent' \
  -H 'content-type: application/json' \
  -d '{"question":"who approves a refund over 500"}'
```

Every route resolves the caller from the `Authorization` header through an
`IdentityResolver` — the only place a `Principal` enters the HTTP layer. No
route can be written without one, because it would have no principal to pass
to the store, and the store refuses a search that has none.

`serve` binds to localhost. It serves plaintext tokens from a file and a
stand-in model, and a default of `0.0.0.0` would leave that one flag from
being reachable on a network.

## Documents and their access rules

Markdown, DOCX and PDF. Binary formats need the parsing extra:

```sh
pip install "warrant[parsing]"
```

A text document carries its rule in front matter:

```markdown
---
title: Refund Policy
allowed_groups: [support]
min_clearance: 3
---
```

A PDF or DOCX cannot, so its rule goes in a sidecar of the same name plus
`.meta`:

```
corpus/handbook.pdf
corpus/handbook.pdf.meta     <-  allowed_groups: [engineering]
```

A document with no rule is **denied to everyone** — invisible, not public.
`warrant ingest` names those documents, and names files it had no parser for,
because the argument for denying by default is that it is recoverable, and
recoverable needs someone to notice.

## The access model

Two primitives, both opaque to the engine:

```yaml
access:
  min_clearance: 3                 # optional ordinal tier
  allowed_groups: [finance, legal] # caller needs at least one
```

They are an **AND**. Clear the tier *and* belong to a listed group — high
clearance is not a master key.

```python
from warrant.authz import DocumentACL, Principal, authorize

caller = Principal.build("user@example.test", groups={"engineering"}, clearance=9)
authorize(caller, DocumentACL.build({"finance"}, min_clearance=3))
# Decision(allowed=False, reason='no_group_overlap')
```

Your organisation maps its own directory onto these through an
`IdentityResolver`, which expands group membership **upward**: someone in
`finance-treasury` is part of `finance`, but not the reverse.

Public is explicit: `allowed_groups: ["*"]`. An ACL naming no groups is treated
as malformed metadata and denied — a forgotten field yields an invisible
document, never an exposed one.

## Measuring it

```sh
warrant eval              # single-shot hybrid search
warrant eval --rerank     # retrieve 50 candidates, rerank down to 10
```

```
suite      quickstart
cases      3 over 2 caller(s)
retrieval  single-shot hybrid search, k=10

gate
  leakage           none
  forbidden hits    none
  authorization     2 assertion(s) over content the caller is denied

quality   2 of 3 case(s) scorable
  mrr               1.00
  ndcg@10           1.00
  precision@10      1.00
  recall@10         1.00

by caller
  agent     mrr 1.00  ndcg@10 1.00  precision@10 1.00  recall@10 1.00
  exec      mrr 1.00  ndcg@10 1.00  precision@10 1.00  recall@10 1.00

not scored   1 case(s)
  unrelated-agent   no gold to score

failed   1 case(s)
  unrelated-agent   expected abstention, got 1 passage(s)

1 case(s) failed, but the gate passed, so this exits 0.
Use --fail-on any to treat any failure as a build failure.
```

An ordinary retrieval eval maps a question to its relevant passages. That
cannot express this system, where the relevant set depends on **who asked** —
a retriever returning the union of two callers' correct answers would score
perfectly while being the exact bug this project exists to prevent. So a case
is one question asked as one caller, and gold is intersected with what that
caller may read before anything is scored.

Three things that follow, and are easy to get wrong:

- **Leakage is a gate, not a metric.** It is not averaged or traded against
  recall; a run above zero has no reportable quality at all. It is judged by
  `authorize` against each returned passage's own rule, never by the filter
  that returned it — if the filter is wrong, a check reusing it agrees.
- **The per-caller breakdown is the point.** A single averaged recall stays
  respectable while the most restricted tier collapses underneath it.
- **Undefined is not zero.** A caller whose gold is entirely withheld is not
  scored at all. Counting that as a miss would make correct denial look like
  bad retrieval, which is the artifact the whole design avoids.

The last case fails on a default run, on purpose. No floor is set, so something
always ranks first and the agent gets the refund policy back when asked about
France. Re-running with `--min-score 0.1` makes that case pass and leaves every
quality number at 1.00 — which is the harness being used for its purpose, and
also a demonstration of its limit. Recall was already 1.00 on two documents, so
"no recall cost" here means "no cost a corpus this small could show". The
honest reading is that the mechanism works, not that 0.1 is the right number.

Every report records the strategy that produced it, because two runs can
differ entirely by one having reranked and no metric saying so.

CI runs this on every push, from a wheel installed alone in a clean
environment and driven from outside the repo — which is how the three
integration bugs this project has shipped were each found. The leakage gate
is what fails the build; quality is printed for a reader, because there is no
stored baseline to compare it against yet.

Suites are JSON, and name callers by **label** rather than by credential, so
they can be committed and run against another deployment. `warrant.subjects.json`
binds the labels; `--caller label=token` overrides. `--json` emits the report
for CI or for comparing one run against the next.

## What's built

| | |
|---|---|
| **authz** | the fixed policy, the retrieval filter, red-team probes |
| **identity** | resolver interface, group-hierarchy expansion |
| **sources** | `fetch` / `list` / `resolve_acl`; local filesystem |
| **parsing** | Markdown, DOCX, PDF — structure preserved, tables kept whole |
| **chunking** | section-aware, atomic blocks never split, sized in tokens |
| **enrichment** | per-chunk context, with the prompt-caching economics handled |
| **embedding** | interface + deterministic fake, Titan and Cohere on Bedrock |
| **index** | in-memory reference store, OpenSearch adapter |
| **retrieval** | hybrid BM25 + vector, fused by rank; bounded multi-hop loop; reranking, with version de-duplication; relevance floor and abstention |
| **answer** | citations, computed staleness warnings, groundedness check |
| **ingest** | idempotent pipeline, safe permission updates, reconciliation, per-stage artifact cache |
| **api** | FastAPI surface |
| **evals** | per-caller dataset, ranking metrics, leakage gate, runner |
| **cli** | `init / ingest / ask / search / status / reconcile / serve / eval` |

## Adapters

Everything external sits behind an interface with a working fake, so tests
never need credentials.

| Interface | Local default | Production |
|---|---|---|
| `EmbeddingProvider` | `HashingEmbedder` | `TitanEmbedder`, `CohereEmbedder` |
| `LanguageModel` | `ScriptedModel`, `ExtractiveModel` | `BedrockLanguageModel` |
| `ChunkStore` | `InMemoryChunkStore` | `OpenSearchChunkStore` |
| `SourceConnector` | `FileSystemSource` | — |
| `IdentityResolver` | `StaticIdentityResolver` | — |

## Honest limitations

- **The eval harness has no corpus worth the name.** It runs, and the
  quickstart suite is three cases over two documents, which proves the
  machinery rather than the retrieval. Two questions stay open until it is
  pointed at something real: whether Titan or Cohere embeddings retrieve
  better, and where a relevance threshold belongs.
- **An eval run on the local defaults measures the plumbing, not the
  ranking.** `HashingEmbedder` has no semantics — its similarity is
  hash-collision noise — so the vector leg contributes a deterministic
  shuffle and any change that favours the keyword leg will look like an
  improvement. Numbers from a default run say the system works end to end,
  and nothing about retrieval quality.
- **No baseline to regress against.** `warrant eval --json` writes the shape a
  baseline would take; nothing stores or compares one yet, which is why
  `--fail-on` defaults to leakage rather than to any quality drop.
- **No calibrated relevance floor.** The mechanism exists and is off by
  default (`--min-score`, ADR 0004). No threshold ships with it, because
  `HashingEmbedder` has no semantics — its cosines measure hash collisions, so
  a number calibrated here would be noise. A floor is also not portable
  between stores: the in-memory store scores every candidate, while a kNN
  query scores only its own top *k* and leaves the rest exempt.
- **PDF tables are detected by whitespace.** Good enough for aligned columns,
  blind to single-space separation. Table-heavy PDFs need a layout-aware
  extractor; `parsing/pdf.py` says so at the top.
- **`StaticIdentityResolver` is not for production.** In-memory shared secrets,
  no expiry, no revocation.
- **`InMemoryChunkStore` is a linear scan.** Correct, and not a corpus store.

## Roadmap

- [ ] An eval corpus big enough to answer the two questions above, and to
      calibrate a relevance floor worth shipping as a default
- [ ] Stored baselines, so a quality regression can fail a build
- [ ] Postgres/pgvector store
- [ ] Zero-downtime reindex: build alongside, evaluate, swap the alias
- [ ] A reranker worth the name — the local one blends the per-leg scores
      fusion discards; a cross-encoder needs a model behind it

## Documentation

- [`docs/problems.md`](docs/problems.md) — why this exists
- [`docs/architecture.md`](docs/architecture.md) — the design in prose
- [`docs/decisions/`](docs/decisions/) — decisions, and the alternatives rejected
- [Diagrams](https://suresh-uta.github.io/warrant/) — system, access rule,
  pre-filter vs post-filter, write-path ordering, AWS deployment

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first — two hard mandates (no
organization-specific vocabulary; authorization stays non-pluggable), both
enforced in CI.

## License

MIT. See [`LICENSE`](LICENSE).
