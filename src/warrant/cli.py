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
from typing import Any

from .answer import AnswerService
from .authz import Principal
from .documents import Chunk
from .embedding import HashingEmbedder
from .evals import (
    EvalRunner,
    EvalSuite,
    SuiteError,
    SuiteReport,
    reranking_retriever,
    store_retriever,
)
from .identity import IdentityError, StaticIdentityResolver, Subject
from .index import InMemoryChunkStore
from .ingest import IngestPipeline, Outcome
from .llm import ExtractiveModel
from .retrieval import RelevanceFloor, ScoreBlendReranker
from .sources import FileSystemSource, SourceError

#: Not "docs": this project has its own docs/ folder, and the README
#: tells people to clone the repo and then run `warrant init`.
DEFAULT_DOCS = "corpus"
DEFAULT_INDEX = ".warrant/index.json"
DEFAULT_SUBJECTS = "warrant.subjects.json"
DEFAULT_SUITE = "warrant.evals.json"

#: Shared so the three commands that accept a floor describe it identically.
#: Phrased as "no floor" rather than "0.0" because zero is a real threshold
#: that rejects every negative similarity, and off is not a threshold at all.
MIN_SCORE_HELP = "drop hits whose vector similarity is below this (default: no floor)"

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
        # The label an eval suite refers to this caller by. Kept here rather
        # than in the suite so a suite never holds a credential.
        "label": "agent",
    },
    "tok-exec": {
        "subject_id": "vp@example.test",
        "groups": ["executive"],
        "clearance": 9,
        "label": "exec",
    },
}

EXAMPLE_SUITE = {
    "name": "quickstart",
    "cases": [
        {
            "case_id": "approval-agent",
            "question": "who approves something over 500",
            "caller": "agent",
            "gold": [
                {
                    "source_uri": "file://refunds.md",
                    "heading_path": ["Refund Policy", "Approval limits"],
                }
            ],
            "forbidden": ["file://compensation.md"],
            "note": "The agent's own answer, and the other document staying away.",
        },
        {
            "case_id": "approval-exec",
            "question": "who approves something over 500",
            "caller": "exec",
            "gold": [
                {
                    "source_uri": "file://compensation.md",
                    "heading_path": ["Compensation Review", "Approval limits"],
                }
            ],
            "forbidden": ["file://refunds.md"],
            "note": "Same question, different caller, different correct answer.",
        },
        {
            "case_id": "unrelated-agent",
            "question": "what is the capital of France",
            "caller": "agent",
            "expect_abstention": True,
            "note": (
                "Fails on a default run, on purpose. No floor is set, so "
                "something always ranks first and the agent gets the refund "
                "policy back. Re-run with --min-score to see a threshold "
                "fix it, and check what that cost the cases above: finding "
                "the number that buys this abstention without losing recall "
                "is what the harness is for."
            ),
        },
    ],
}


def read_subjects(path: str) -> dict[str, Any]:
    """Read the subjects file.

    Missing or malformed is a hard error rather than an empty table. An empty
    one would resolve nothing, every command would report no access, and the
    cause would look like a permissions problem instead of a missing file.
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
    if not isinstance(raw, dict):
        raise SystemExit(f"{path} should be an object of token to subject")
    return raw


def load_resolver(path: str) -> StaticIdentityResolver:
    """Build a resolver from the subjects file."""
    raw = read_subjects(path)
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


def principals_for(args: Namespace) -> dict[str, Principal]:
    """Bind an eval suite's caller labels to verified principals.

    A suite names labels, never credentials, so something has to bind them,
    and that something is deployment configuration — here, the subjects
    file, through an optional ``label`` on each entry. ``--caller
    label=token`` overrides it.

    The binding is deliberately not in the dataset. A suite holding tokens
    could not be committed, shared, or run against a second deployment, which
    would cost the harness the one property that makes cross-deployment eval
    results comparable at all.
    """
    resolver = load_resolver(args.subjects)
    bindings = {
        entry.get("label", token): token
        for token, entry in read_subjects(args.subjects).items()
    }
    for pair in args.caller or ():
        label, separator, token = pair.partition("=")
        if not (label and separator and token):
            raise SystemExit(f"--caller wants label=token, got: {pair}")
        bindings[label] = token

    principals: dict[str, Principal] = {}
    for label, token in bindings.items():
        try:
            principals[label] = resolver.resolve(token)
        except IdentityError:
            raise SystemExit(f"caller {label!r} is bound to an unknown token") from None
    return principals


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

    suite = Path(args.suite)
    if not suite.exists():
        suite.write_text(json.dumps(EXAMPLE_SUITE, indent=2) + "\n", "utf-8")
        written.append(str(suite))

    if not written:
        print("already set up; nothing written")
    for path in written:
        print(f"created {path}")

    print("\nNext:")
    print("  warrant ingest")
    print('  warrant ask "who approves something over 500" --as tok-agent')
    print('  warrant ask "who approves something over 500" --as tok-exec')
    print("  warrant eval")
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


def floor_for(args: Namespace) -> RelevanceFloor | None:
    """The relevance floor the caller asked for, or None for none.

    There is deliberately no default — see ``warrant.retrieval.floor`` on why
    a library that cannot calibrate a threshold has no business inventing
    one. ``warrant eval --min-score`` is how a deployment finds its own.
    """
    if args.min_score is None:
        return None
    try:
        return RelevanceFloor(min_vector_score=args.min_score)
    except ValueError as error:
        raise SystemExit(f"--min-score: {error}") from error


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

    floor = floor_for(args)
    dropped = 0
    if floor is not None:
        report = floor.partition(hits)
        hits, dropped = list(report.kept), len(report.dropped)

    if not hits:
        # Two different facts, reported differently on purpose. "Nothing you
        # can see" and "nothing relevant" have opposite fixes, and search is
        # the command someone runs to tell them apart.
        if dropped:
            print(f"no results above --min-score {args.min_score} ({dropped} below it)")
        else:
            print("no results you have access to")
        return 0

    titles = {d.document_id: d.title for d in store.scan_documents()}
    for hit in hits:
        print(
            f"{hit.score:.4f}  {hit.chunk.citation(titles.get(hit.chunk.document_id))}"
        )
        print(f"          {_snippet(hit.chunk)}")
    if dropped:
        print(f"\n{dropped} further result(s) below --min-score {args.min_score}")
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
    answers = AnswerService(
        store,
        HashingEmbedder(),
        ExtractiveModel(),
        reranker=ScoreBlendReranker() if args.rerank else None,
        relevance_floor=floor_for(args),
    )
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


def show(value: float | None) -> str:
    """Undefined prints as a dash, never as 0.00.

    The metrics draw that distinction carefully; a formatter that collapses
    it would undo the work in the last step before a human reads it.
    """
    return "   —" if value is None else f"{value:.2f}"


def print_report(report: SuiteReport) -> None:
    callers = {result.caller for result in report.results}
    print(f"suite      {report.suite}")
    print(f"cases      {len(report.results)} over {len(callers)} caller(s)")
    print(f"retrieval  {report.strategy or 'unrecorded'}, k={report.k}")

    # The gate first, and visually separate. It is not one metric among
    # several — a run that fails it has no reportable quality at all.
    print("\ngate")
    if report.leaks:
        print(f"  LEAKED            {len(report.leaks)} passage(s)")
        for leak in report.leaks:
            print(f"    {leak.describe()}")
    else:
        print("  leakage           none")
    forbidden = sum(len(r.forbidden_hits) for r in report.forbidden_hits)
    print(f"  forbidden hits    {forbidden or 'none'}")
    print(
        f"  authorization     {report.authorization_assertions} assertion(s) "
        "over content the caller is denied"
    )

    scorable = len(report.scorable)
    print(f"\nquality   {scorable} of {len(report.results)} case(s) scorable")
    for name in report.metric_names:
        print(f"  {name:<18}{show(report.metric(name))}")

    if len(callers) > 1:
        # The breakdown, not the average, is the point: a single recall stays
        # respectable while the most restricted tier collapses under it.
        print("\nby caller")
        for caller, metrics in report.by_caller().items():
            scores = "  ".join(
                f"{name} {show(value)}" for name, value in metrics.items()
            )
            print(f"  {caller:<10}{scores}")

    if report.not_scorable:
        print(f"\nnot scored   {len(report.not_scorable)} case(s)")
        for result in report.not_scorable:
            print(f"  {result.case_id:<18}{result.unscored_reason}")

    if report.failed:
        print(f"\nfailed   {len(report.failed)} case(s)")
        for result in report.failed:
            for reason in result.failure_reasons():
                print(f"  {result.case_id:<18}{reason}")


def cmd_eval(args: Namespace) -> int:
    """Run an eval suite against the index.

    Exit status keys off ``--fail-on``, which defaults to ``leakage``. That
    default is a judgement worth stating: leakage is an absolute gate and a
    non-zero count is always a build failure, whereas a quality number means
    nothing without a baseline to compare it against, and no baseline exists
    yet. Failing the build on quality today would mean failing it on the
    known gaps the suite deliberately records — starting with the missing
    relevance floor on a default run. Pass ``--fail-on any`` once there is a
    baseline.
    """
    try:
        suite = EvalSuite.load(args.suite)
    except FileNotFoundError:
        raise SystemExit(
            f"no suite at {args.suite}. Run `warrant init` to create one."
        ) from None
    except SuiteError as error:
        raise SystemExit(str(error)) from None

    store = InMemoryChunkStore.load(args.index)
    if not len(store):
        raise SystemExit(
            f"nothing indexed at {args.index}. Run `warrant ingest` first."
        )

    embedder = HashingEmbedder()
    floor = floor_for(args)

    if args.rerank:
        try:
            retrieve = reranking_retriever(
                store,
                embedder,
                ScoreBlendReranker(),
                candidates=args.candidates,
                limit=args.k,
                floor=floor,
            )
        except ValueError as error:
            # A plain mistake in two flags, not a defect. Reranking fewer
            # candidates than are returned cannot reorder anything.
            raise SystemExit(
                f"--candidates {args.candidates} is below --k {args.k}: "
                f"there would be nothing for the reranker to promote"
            ) from error
        strategy = (
            f"hybrid search over {args.candidates} candidates, "
            f"reranked by ScoreBlendReranker"
        )
    else:
        retrieve = store_retriever(store, embedder, limit=args.k, floor=floor)
        strategy = "single-shot hybrid search"

    # The floor belongs in the recorded strategy, not just in the run. Two
    # reports that differ only by a threshold would otherwise be
    # indistinguishable afterwards, and comparing them is the entire reason
    # the flag exists.
    if floor is not None:
        strategy += f", floored at {floor.min_vector_score}"

    runner = EvalRunner(
        store, retrieve, principals_for(args), k=args.k, strategy=strategy
    )
    try:
        report = runner.run(suite)
    except SuiteError as error:
        # A dataset that disagrees with the corpus, not a bad score. Exits
        # non-zero whatever --fail-on says: there is no result to report.
        raise SystemExit(f"dataset error: {error}") from None

    if args.json:
        print(json.dumps(report.to_raw(), indent=2))
    else:
        print_report(report)

    if not report.is_safe:
        return 1
    if args.fail_on == "any" and report.failed:
        return 1
    if report.failed and not args.json:
        print(
            f"\n{len(report.failed)} case(s) failed, but the gate passed, so "
            "this exits 0.\nUse --fail-on any to treat any failure as a "
            "build failure."
        )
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

    # --suite sits on the two commands that use it rather than beside
    # --docs/--index, because a global would have to be written before the
    # subcommand: `warrant --suite x eval` reads wrongly for a flag that is
    # plainly an argument to eval.
    initialise = commands.add_parser(
        "init", help="create example documents, subjects and an eval suite"
    )
    initialise.add_argument("--suite", default=DEFAULT_SUITE, help="eval suite file")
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
    ask.add_argument("--min-score", type=float, help=MIN_SCORE_HELP)
    ask.add_argument(
        "--rerank", action="store_true", help="rerank candidates before answering"
    )

    evaluate = commands.add_parser("eval", help="run an eval suite")
    evaluate.add_argument("--suite", default=DEFAULT_SUITE, help="eval suite file")
    evaluate.add_argument("--k", type=int, default=10, help="metric cutoff")
    evaluate.add_argument(
        "--caller",
        action="append",
        metavar="LABEL=TOKEN",
        help="bind a suite caller label to a token (repeatable)",
    )
    evaluate.add_argument(
        "--fail-on",
        dest="fail_on",
        choices=("leakage", "any"),
        default="leakage",
        help="what makes the command exit non-zero (default: leakage)",
    )
    evaluate.add_argument("--min-score", type=float, help=MIN_SCORE_HELP)
    evaluate.add_argument("--json", action="store_true", help="machine-readable")
    evaluate.add_argument(
        "--rerank", action="store_true", help="rerank candidates before scoring"
    )
    evaluate.add_argument(
        "--candidates",
        type=int,
        default=50,
        help="how many candidates to rerank (default: 50)",
    )

    search = commands.add_parser("search", help="search without answering")
    search.add_argument("query")
    search.add_argument("--as", dest="token", required=True, help="caller's token")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--min-score", type=float, help=MIN_SCORE_HELP)

    return parser


COMMANDS: dict[str, Callable[[Namespace], int]] = {
    "init": cmd_init,
    "ingest": cmd_ingest,
    "reconcile": cmd_reconcile,
    "status": cmd_status,
    "serve": cmd_serve,
    "ask": cmd_ask,
    "search": cmd_search,
    "eval": cmd_eval,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
