"""The ``warrant`` command.

Argument parsing wired to code that already works. Its real job is to make
the central idea visible in under a minute: ingest a folder, ask the same
question as two different people, get two different answers.

Identity works exactly as it does over HTTP. ``--as`` takes a *token*, which
is resolved through an ``IdentityResolver`` against a subjects file. It does
not take a group list, because a command-line flag that sets your own groups
would teach the opposite of the thing this project is about, and the CLI is
what people read first.

Backends are the local ones: a JSON index snapshot and deterministic
stand-ins for the embedder and the model. That means no credentials and no
network, and it also means the answers are extractive rather than written.
``status`` says so, so nobody mistakes the demo for the product.
"""

import argparse
import json
import sys
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path

from .answer import AnswerService
from .authz import Principal
from .documents import Chunk
from .embedding import HashingEmbedder
from .identity import IdentityError, StaticIdentityResolver, Subject
from .index import InMemoryChunkStore
from .ingest import IngestPipeline, Outcome
from .llm import ExtractiveModel
from .sources import FileSystemSource, SourceError

#: Not "docs": this project has its own docs/ folder, and the README
#: tells people to clone the repo and then run `warrant init`.
DEFAULT_DOCS = "corpus"
DEFAULT_INDEX = ".warrant/index.json"
DEFAULT_SUBJECTS = "warrant.subjects.json"

EXAMPLE_DOCUMENT = """\
---
title: Refund Policy
allowed_groups: [support]
---

# Refund Policy

## Approval limits

Refunds over 500 require manager approval.
"""

EXAMPLE_RESTRICTED = """\
---
title: Compensation Review
allowed_groups: [executive]
---

# Compensation Review

## Approval limits

Salary changes over 500 require VP approval.
"""

EXAMPLE_SUBJECTS = {
    "tok-agent": {
        "subject_id": "agent@example.test",
        "groups": ["support"],
        "clearance": 5,
    },
    "tok-exec": {
        "subject_id": "vp@example.test",
        "groups": ["executive"],
        "clearance": 9,
    },
}


def load_resolver(path: str) -> StaticIdentityResolver:
    """Read the subjects file into a resolver.

    Missing or malformed is a hard error rather than an empty resolver. An
    empty one would resolve nothing, every command would report no access,
    and the cause would look like a permissions problem instead of a missing
    file.
    """
    source = Path(path)
    if not source.exists():
        raise SystemExit(
            f"no subjects file at {path}. Run `warrant init` to create one."
        )
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not valid JSON: {error}") from error

    return StaticIdentityResolver(
        {
            token: Subject(
                subject_id=entry["subject_id"],
                groups=frozenset(entry.get("groups", ())),
                clearance=entry.get("clearance"),
            )
            for token, entry in raw.items()
        }
    )


def resolve(args: Namespace) -> Principal:
    try:
        return load_resolver(args.subjects).resolve(args.token)
    except IdentityError:
        raise SystemExit(f"unknown token: {args.token}") from None


def build_pipeline(
    args: Namespace,
) -> tuple[IngestPipeline, InMemoryChunkStore, FileSystemSource]:
    store = InMemoryChunkStore.load(args.index)
    try:
        source = FileSystemSource(args.docs)
    except SourceError as error:
        raise SystemExit(str(error)) from error
    return IngestPipeline(source, store, HashingEmbedder()), store, source


def report_invisible(store: InMemoryChunkStore) -> None:
    """Name documents nobody can read.

    Denying a document with no access rule is deliberate, and the argument
    for it is that an invisible document is recoverable while a public one is
    not. Recoverable requires someone noticing, so the ingest says which.
    """
    hidden = [d for d in store.scan_documents() if not d.acl.allowed_groups]
    if not hidden:
        return
    print(f"\n! {len(hidden)} document(s) nobody can read — no allowed_groups:")
    for document in sorted(hidden, key=lambda d: d.source_uri):
        print(f"    {document.source_uri}")
    print("  Add allowed_groups to the front matter, or to a .meta sidecar")
    print('  for binary files. Use ["*"] for genuinely public documents.')


# -- commands ---------------------------------------------------------------


def cmd_init(args: Namespace) -> int:
    """Create a runnable example: two documents and two subjects."""
    docs = Path(args.docs)
    docs.mkdir(parents=True, exist_ok=True)
    written = []

    for name, body in (
        ("refunds.md", EXAMPLE_DOCUMENT),
        ("compensation.md", EXAMPLE_RESTRICTED),
    ):
        target = docs / name
        if not target.exists():
            target.write_text(body, encoding="utf-8")
            written.append(str(target))

    subjects = Path(args.subjects)
    if not subjects.exists():
        subjects.write_text(json.dumps(EXAMPLE_SUBJECTS, indent=2) + "\n", "utf-8")
        written.append(str(subjects))

    if not written:
        print("already set up; nothing written")
    for path in written:
        print(f"created {path}")

    print("\nNext:")
    print("  warrant ingest")
    print('  warrant ask "who approves something over 500" --as tok-agent')
    print('  warrant ask "who approves something over 500" --as tok-exec')
    return 0


def cmd_ingest(args: Namespace) -> int:
    pipeline, store, source = build_pipeline(args)
    results = pipeline.ingest_all()
    if not results:
        print(f"no documents found in {args.docs}")
        if source.ignored:
            print(
                f"({len(source.ignored)} file(s) skipped, no parser for them: "
                f"{', '.join(p.name for p in source.ignored)})"
            )
        return 0

    for result in results:
        detail = f" — {result.detail}" if result.detail else ""
        chunks = f" ({result.chunks} chunks)" if result.chunks else ""
        print(f"{result.outcome.value:16s} {result.uri}{chunks}{detail}")

    store.save(args.index)
    failed = sum(1 for r in results if r.outcome is Outcome.FAILED)
    print(f"\n{len(results) - failed} ok, {failed} failed -> {args.index}")

    if source.ignored:
        print(f"\n! {len(source.ignored)} file(s) skipped, no parser for them:")
        for path in source.ignored:
            print(f"    {path.name}")
    report_invisible(store)
    return 1 if failed else 0


def cmd_reconcile(args: Namespace) -> int:
    """Remove documents that are gone from the source."""
    pipeline, store, _ = build_pipeline(args)
    report = pipeline.reconcile()
    store.save(args.index)

    if report.is_clean:
        print(f"{report.checked} documents checked, nothing to remove")
    else:
        for uri in report.deleted:
            print(f"{'deleted':16s} {uri}")
        print(f"\n{len(report.deleted)} removed -> {args.index}")
    return 0


def cmd_status(args: Namespace) -> int:
    store = InMemoryChunkStore.load(args.index)
    documents = list(store.scan_documents())

    print(f"index     {args.index}")
    print(f"documents {len(documents)}")
    print(f"chunks    {len(store)}")
    if documents:
        print()
        for document in sorted(documents, key=lambda d: d.source_uri):
            groups = ", ".join(sorted(document.acl.allowed_groups)) or "(none — hidden)"
            bar = (
                ""
                if document.acl.min_clearance is None
                else f" clearance>={document.acl.min_clearance}"
            )
            expired = " [EXPIRED]" if document.is_expired() else ""
            print(f"  {document.source_uri}{expired}")
            print(f"    groups: {groups}{bar}")

    print("\nUsing the local stand-ins: hashing embeddings and extractive")
    print("answers. Good for seeing the permission model work, not for")
    print("judging answer quality.")
    return 0


def cmd_search(args: Namespace) -> int:
    store = InMemoryChunkStore.load(args.index)
    embedder = HashingEmbedder()
    principal = resolve(args)
    hits = store.search(
        principal=principal,
        query=args.query,
        query_vector=embedder.embed_query(args.query),
        limit=args.limit,
    )
    if not hits:
        print("no results you have access to")
        return 0

    titles = {d.document_id: d.title for d in store.scan_documents()}
    for hit in hits:
        print(
            f"{hit.score:.4f}  {hit.chunk.citation(titles.get(hit.chunk.document_id))}"
        )
        print(f"          {_snippet(hit.chunk)}")
    return 0


def _snippet(chunk: Chunk, width: int = 72) -> str:
    """The first line of actual prose.

    A chunk opens with its own heading, which is already in the locator on
    the line above. Showing it as the preview makes every result look
    identical.
    """
    heading = chunk.heading_path[-1] if chunk.heading_path else None
    for line in chunk.text.splitlines():
        line = line.strip()
        if line and line != heading:
            return line[:width]
    return chunk.text.strip()[:width]


def cmd_ask(args: Namespace) -> int:
    store = InMemoryChunkStore.load(args.index)
    answers = AnswerService(store, HashingEmbedder(), ExtractiveModel())
    answer = answers.answer(args.question, principal=resolve(args))

    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for citation in answer.citations[: args.limit]:
            flag = " [EXPIRED]" if citation.expired else ""
            print(f"  - {citation.locator}{flag}")
    for warning in answer.warnings:
        print(f"\n! {warning}")
    return 0


def cmd_serve(args: Namespace) -> int:
    """Serve the HTTP API over the index on disk.

    Binds to localhost by design. What this serves is a demo: bearer tokens
    are plaintext in a file beside the index, and the model is a stand-in.
    Defaulting to 0.0.0.0 would make that one flag away from being reachable
    on a network, and convenience defaults are how such things end up
    deployed. Pass --host explicitly to widen it.

    The index is read once, at startup. Ingesting while this runs will not
    appear until it restarts — predictable, and the alternative is a file
    watcher whose staleness window is harder to explain than a restart.
    """
    try:
        import uvicorn

        from .api import create_app
    except ImportError as error:
        raise SystemExit(
            f"serving needs the api extra: pip install 'warrant[api]' ({error})"
        ) from error

    store = InMemoryChunkStore.load(args.index)
    if not len(store):
        print(f"! {args.index} is empty — run `warrant ingest` first")

    embedder = HashingEmbedder()
    app = create_app(
        resolver=load_resolver(args.subjects),
        answer_service=AnswerService(store, embedder, ExtractiveModel()),
        store=store,
        embedder=embedder,
    )

    print(f"index     {args.index} ({len(store)} chunks)")
    print(f"subjects  {args.subjects}")
    print(f"docs      http://{args.host}:{args.port}/docs")
    print("\nStand-ins, not a deployment: tokens are plaintext and answers")
    print("are extractive. Bound to localhost.\n")
    # uvicorn.run blocks, and stdout is block-buffered when it is not a
    # terminal — so redirected to a file or a pipe, none of the above would
    # appear until the server exits. Losing a banner is trivial; losing the
    # line that says this is not a deployment is not.
    sys.stdout.flush()

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


# -- wiring -----------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warrant",
        description="Permission-aware retrieval over a folder of documents.",
    )
    parser.add_argument("--docs", default=DEFAULT_DOCS, help="document folder")
    parser.add_argument("--index", default=DEFAULT_INDEX, help="index snapshot")
    parser.add_argument("--subjects", default=DEFAULT_SUBJECTS, help="subjects file")

    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", help="create example documents and subjects")
    commands.add_parser("ingest", help="index everything in the document folder")
    commands.add_parser("reconcile", help="remove documents gone from the source")
    commands.add_parser("status", help="show what is indexed")

    serve = commands.add_parser("serve", help="serve the HTTP API")
    # Localhost, not 0.0.0.0: see cmd_serve.
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--log-level", default="info", dest="log_level")

    ask = commands.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--as", dest="token", required=True, help="caller's token")
    ask.add_argument("--limit", type=int, default=5)

    search = commands.add_parser("search", help="search without answering")
    search.add_argument("query")
    search.add_argument("--as", dest="token", required=True, help="caller's token")
    search.add_argument("--limit", type=int, default=5)

    return parser


COMMANDS: dict[str, Callable[[Namespace], int]] = {
    "init": cmd_init,
    "ingest": cmd_ingest,
    "reconcile": cmd_reconcile,
    "status": cmd_status,
    "serve": cmd_serve,
    "ask": cmd_ask,
    "search": cmd_search,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
