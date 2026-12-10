# Warrant

**Retrieval that respects who's asking.** Permission-aware RAG with grounded citations.

> Status: early, and usable end to end. Ingest a folder, ask a question, get a
> cited answer that only draws on documents the caller may read. Runs with no
> cloud account; Bedrock and OpenSearch adapters are there when you want them.
> **Not yet evaluated** — see [Honest limitations](#honest-limitations).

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
| **retrieval** | hybrid BM25 + vector, fused by rank; bounded multi-hop loop |
| **answer** | citations, computed staleness warnings, groundedness check |
| **ingest** | idempotent pipeline, safe permission updates, reconciliation |
| **api** | FastAPI surface |
| **cli** | `warrant init / ingest / ask / search / status / reconcile / serve` |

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

- **No eval harness yet.** Which means no measured recall, and two open
  questions that should not be settled by argument: whether Titan or Cohere
  embeddings retrieve better, and where a relevance threshold belongs.
- **No relevance floor.** A caller searching for something unrelated still gets
  their own documents back, because something always ranks first.
- **PDF tables are detected by whitespace.** Good enough for aligned columns,
  blind to single-space separation. Table-heavy PDFs need a layout-aware
  extractor; `parsing/pdf.py` says so at the top.
- **`StaticIdentityResolver` is not for production.** In-memory shared secrets,
  no expiry, no revocation.
- **`InMemoryChunkStore` is a linear scan.** Correct, and not a corpus store.

## Roadmap

- [ ] Eval harness — recall per permission tier, and the two questions above
- [ ] Postgres/pgvector store
- [ ] Zero-downtime reindex: build alongside, evaluate, swap the alias
- [ ] Reranking between retrieval and answering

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
