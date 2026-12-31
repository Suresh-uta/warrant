"""Tests for the warrant command.

Driven through main() with argv, so the argument wiring is exercised too —
a CLI whose parser is wrong fails in exactly the place unit tests of the
underlying functions would not look.
"""

import json

import pytest

from warrant.cli import DEFAULT_DOCS, main


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(*argv) -> int:
    return main(list(argv))


# --- init ------------------------------------------------------------------


def test_init_creates_a_runnable_example(project, capsys):
    assert run("init") == 0

    assert (project / DEFAULT_DOCS / "refunds.md").exists()
    assert (project / DEFAULT_DOCS / "compensation.md").exists()
    subjects = json.loads((project / "warrant.subjects.json").read_text())
    assert set(subjects) == {"tok-agent", "tok-exec"}
    assert "warrant ingest" in capsys.readouterr().out


def test_init_does_not_overwrite_existing_work(project, capsys):
    run("init")
    (project / DEFAULT_DOCS / "refunds.md").write_text(
        "---\nallowed_groups: [x]\n---\n# Mine\n"
    )

    run("init")

    assert "# Mine" in (project / DEFAULT_DOCS / "refunds.md").read_text()
    assert "already set up" in capsys.readouterr().out


# --- ingest and persistence ------------------------------------------------


def test_ingest_indexes_and_saves(project, capsys):
    run("init")
    assert run("ingest") == 0

    out = capsys.readouterr().out
    assert "indexed" in out
    assert "2 ok, 0 failed" in out
    assert (project / ".warrant" / "index.json").exists()


def test_the_index_survives_between_commands(project, capsys):
    """ingest and ask are separate processes; without this the CLI is a lie."""
    run("init")
    run("ingest")
    capsys.readouterr()

    run("status")
    assert "documents 2" in capsys.readouterr().out.replace("  ", " ")


def test_re_ingesting_reports_no_change(project, capsys):
    run("init")
    run("ingest")
    capsys.readouterr()

    run("ingest")
    assert "unchanged" in capsys.readouterr().out


# --- the whole point -------------------------------------------------------


def test_the_same_question_gives_different_answers_per_caller(project, capsys):
    run("init")
    run("ingest")
    capsys.readouterr()

    run("ask", "who approves something over 500", "--as", "tok-agent")
    support = capsys.readouterr().out

    run("ask", "who approves something over 500", "--as", "tok-exec")
    executive = capsys.readouterr().out

    assert "manager approval" in support
    assert "Refund Policy" in support
    assert "Compensation" not in support

    assert "VP approval" in executive
    assert "Compensation Review" in executive
    assert "Refund Policy" not in executive


def test_search_only_returns_what_the_caller_may_see(project, capsys):
    run("init")
    run("ingest")
    capsys.readouterr()

    run("search", "approval", "--as", "tok-agent")
    assert "Compensation" not in capsys.readouterr().out


# --- identity --------------------------------------------------------------


def test_an_unknown_token_is_refused(project):
    run("init")
    run("ingest")
    with pytest.raises(SystemExit, match="unknown token"):
        run("ask", "anything", "--as", "tok-nope")


def test_a_missing_subjects_file_says_how_to_fix_it(project):
    """An empty resolver would look like a permissions problem instead."""
    with pytest.raises(SystemExit, match="warrant init"):
        run("ask", "anything", "--as", "tok-agent")


def test_a_malformed_subjects_file_is_reported(project):
    run("init")
    (project / "warrant.subjects.json").write_text("{not json")
    with pytest.raises(SystemExit, match="not valid JSON"):
        run("ask", "anything", "--as", "tok-agent")


def test_there_is_no_flag_for_setting_your_own_groups(project):
    """A --groups flag would teach the opposite of the whole design."""
    with pytest.raises(SystemExit):
        run("ask", "q", "--as", "tok-agent", "--groups", "executive")


# --- housekeeping ----------------------------------------------------------


def test_reconcile_removes_a_deleted_document(project, capsys):
    run("init")
    run("ingest")
    (project / DEFAULT_DOCS / "compensation.md").unlink()
    capsys.readouterr()

    run("reconcile")
    out = capsys.readouterr().out
    assert "deleted" in out and "compensation.md" in out

    run("status")
    assert "compensation" not in capsys.readouterr().out


def test_status_shows_the_access_rule_and_names_the_stand_ins(project, capsys):
    run("init")
    run("ingest")
    capsys.readouterr()

    run("status")
    out = capsys.readouterr().out
    assert "groups: support" in out
    assert "not for judging answer quality" in out.replace("\n", " ")


def test_a_missing_document_folder_fails_clearly(project):
    with pytest.raises(SystemExit, match="not a directory"):
        run("ingest")


# --- nothing disappears quietly -------------------------------------------


def test_ingest_names_files_it_could_not_parse(project, capsys):
    """A document that is simply absent from the corpus, with a clean exit
    code, is the failure this project exists to prevent arriving by another
    route."""
    run("init")
    (project / DEFAULT_DOCS / "budget.xlsx").write_bytes(b"PK\x03\x04")
    capsys.readouterr()

    run("ingest")
    out = capsys.readouterr().out
    assert "skipped" in out
    assert "budget.xlsx" in out


def test_ingest_names_documents_nobody_can_read(project, capsys):
    run("init")
    (project / DEFAULT_DOCS / "orphan.md").write_text("# No access rule\n\ntext\n")
    capsys.readouterr()

    run("ingest")
    out = capsys.readouterr().out
    assert "nobody can read" in out
    assert "orphan.md" in out
    assert "allowed_groups" in out


def test_a_well_formed_corpus_gets_no_warnings(project, capsys):
    run("init")
    capsys.readouterr()
    run("ingest")
    out = capsys.readouterr().out
    assert "nobody can read" not in out
    assert "skipped" not in out


def test_search_shows_the_document_title_and_real_prose(project, capsys):
    run("init")
    run("ingest")
    capsys.readouterr()

    run("search", "approval", "--as", "tok-agent")
    out = capsys.readouterr().out
    assert "Refund Policy §" in out  # title present, no stray mark
    assert not out.lstrip().startswith("§")
    assert "require manager approval" in out  # prose, not just the heading


# --- serve -----------------------------------------------------------------


def test_serve_binds_to_localhost_unless_told_otherwise(project, monkeypatch, capsys):
    """What this serves is a demo with plaintext tokens. A default of
    0.0.0.0 would put it one flag from being reachable on a network."""
    run("init")
    run("ingest")
    captured = {}

    def fake_run(app, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("uvicorn.run", fake_run)
    capsys.readouterr()

    assert run("serve") == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8000


def test_serve_honours_an_explicit_host_and_port(project, monkeypatch):
    run("init")
    run("ingest")
    captured = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: captured.update(kw))

    run("serve", "--host", "0.0.0.0", "--port", "9001")
    assert (captured["host"], captured["port"]) == ("0.0.0.0", 9001)


def test_serve_says_it_is_not_a_deployment(project, monkeypatch, capsys):
    run("init")
    run("ingest")
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: None)
    capsys.readouterr()

    run("serve")
    out = capsys.readouterr().out
    assert "not a deployment" in out
    assert "localhost" in out


def test_serve_warns_when_the_index_is_empty(project, monkeypatch, capsys):
    """Serving an empty index answers every question with "nothing found",
    which reads as a retrieval bug rather than a missing ingest."""
    run("init")
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: None)
    capsys.readouterr()

    run("serve")
    assert "warrant ingest" in capsys.readouterr().out


def test_serve_builds_an_app_that_enforces_permissions(project, monkeypatch):
    """The wiring is the part that can be wrong: a serve command that built
    the app without the resolver would answer every request."""
    from fastapi.testclient import TestClient

    run("init")
    run("ingest")
    built = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: built.update(app=app))
    run("serve")

    http = TestClient(built["app"])
    assert http.post("/v1/answer", json={"question": "x"}).status_code == 401

    agent = http.post(
        "/v1/answer",
        json={"question": "who approves a refund over 500"},
        headers={"authorization": "Bearer tok-agent"},
    ).json()
    assert [c["locator"] for c in agent["citations"]] == [
        "Refund Policy § Approval limits"
    ]

    executive = http.post(
        "/v1/answer",
        json={"question": "who approves a refund over 500"},
        headers={"authorization": "Bearer tok-exec"},
    ).json()
    assert all("Refund Policy" not in c["locator"] for c in executive["citations"]), (
        "the executive is not in support and must not see the refund policy"
    )


# --- eval ------------------------------------------------------------------


def ready(project, capsys=None) -> None:
    """A project with a corpus, a suite, and an index built from them.

    Drains captured output when given capsys, so an assertion about eval's
    own output cannot pass on something init or ingest printed.
    """
    run("init")
    run("ingest")
    if capsys is not None:
        capsys.readouterr()


def test_init_writes_a_starter_suite(project):
    run("init")
    suite = json.loads((project / "warrant.evals.json").read_text())
    assert suite["name"] == "quickstart"
    assert [case["caller"] for case in suite["cases"]] == ["agent", "exec", "agent"]


def test_the_starter_suite_holds_no_credentials(project):
    """A suite with tokens in it could not be committed or shared, which
    costs the harness the property that makes results comparable."""
    run("init")
    text = (project / "warrant.evals.json").read_text()
    subjects = json.loads((project / "warrant.subjects.json").read_text())
    assert all(token not in text for token in subjects)


def test_eval_runs_the_starter_suite(project, capsys):
    ready(project, capsys)
    assert run("eval") == 0

    out = capsys.readouterr().out
    assert "leakage           none" in out
    assert "recall@10         1.00" in out


def test_eval_breaks_quality_out_per_caller(project, capsys):
    """The number that matters. An average hides a collapsed tier."""
    ready(project, capsys)
    run("eval")
    out = capsys.readouterr().out
    assert "by caller" in out
    assert "agent" in out and "exec" in out


def test_eval_reports_a_known_gap_without_failing_the_build(project, capsys):
    """No floor on a default run, so the abstention case fails. The gate
    passed, so the command still exits 0 — see cmd_eval on why that is the
    default."""
    ready(project, capsys)
    assert run("eval") == 0
    out = capsys.readouterr().out
    assert "expected abstention" in out
    assert "the gate passed, so this exits 0" in out


def test_fail_on_any_makes_a_quality_failure_a_build_failure(project):
    ready(project)
    assert run("eval", "--fail-on", "any") == 1


def test_eval_does_not_call_a_case_without_gold_withheld(project, capsys):
    """An abstention case has no gold, so "gold correctly withheld" would be
    a claim about zero passages."""
    ready(project, capsys)
    run("eval")
    out = capsys.readouterr().out
    assert "no gold to score" in out
    assert "withheld" not in out


def test_eval_emits_json_for_a_machine(project, capsys):
    ready(project, capsys)
    assert run("eval", "--json") == 0

    report = json.loads(capsys.readouterr().out)
    assert report["safe"] is True
    assert report["counts"]["cases"] == 3
    assert report["metrics"]["recall@10"] == 1.0
    assert {case["case_id"] for case in report["cases"]} == {
        "approval-agent",
        "approval-exec",
        "unrelated-agent",
    }


def test_eval_json_omits_the_exit_note(project, capsys):
    """The note is for a reader; it would break a JSON parser."""
    ready(project, capsys)
    run("eval", "--json")
    assert "the gate passed" not in capsys.readouterr().out


def test_eval_without_an_index_says_to_ingest(project):
    run("init")
    with pytest.raises(SystemExit, match="warrant ingest"):
        run("eval")


def test_eval_without_a_suite_says_to_init(project):
    ready(project)
    with pytest.raises(SystemExit, match="Run `warrant init`"):
        run("eval", "--suite", "nope.json")


def test_a_renamed_section_is_a_dataset_error_not_a_zero_score(project, capsys):
    ready(project, capsys)
    suite = json.loads((project / "warrant.evals.json").read_text())
    suite["cases"][0]["gold"][0]["heading_path"] = ["Refund Policy", "Renamed"]
    (project / "custom.json").write_text(json.dumps(suite))

    with pytest.raises(SystemExit, match="matches no active chunk"):
        run("eval", "--suite", "custom.json")


def test_a_caller_label_can_be_bound_explicitly(project, capsys):
    ready(project, capsys)
    assert run("eval", "--caller", "agent=tok-agent") == 0


def test_a_malformed_caller_binding_is_rejected(project):
    ready(project)
    with pytest.raises(SystemExit, match="label=token"):
        run("eval", "--caller", "agent")


def test_a_caller_bound_to_an_unknown_token_is_rejected(project):
    ready(project)
    with pytest.raises(SystemExit, match="unknown token"):
        run("eval", "--caller", "agent=tok-nope")


def test_the_cutoff_reaches_the_metric_names(project, capsys):
    ready(project, capsys)
    run("eval", "--k", "3", "--json")
    report = json.loads(capsys.readouterr().out)
    assert report["k"] == 3
    assert "recall@3" in report["metrics"]


# --- reranking through the CLI ---------------------------------------------


def test_eval_records_the_reranked_strategy(project, capsys):
    ready(project, capsys)
    assert run("eval", "--rerank") == 0
    assert "reranked by ScoreBlendReranker" in capsys.readouterr().out


def test_eval_records_the_baseline_strategy(project, capsys):
    ready(project, capsys)
    run("eval")
    assert "single-shot hybrid search" in capsys.readouterr().out


def test_the_strategy_reaches_the_json_report(project, capsys):
    """A baseline file without it cannot be compared against anything."""
    ready(project, capsys)
    run("eval", "--rerank", "--json")
    report = json.loads(capsys.readouterr().out)
    assert "ScoreBlendReranker" in report["strategy"]


def test_fewer_candidates_than_k_is_explained_not_traced(project):
    ready(project)
    with pytest.raises(SystemExit, match="nothing for the reranker to promote"):
        run("eval", "--rerank", "--candidates", "5", "--k", "10")


def test_reranking_does_not_change_who_sees_what(project, capsys):
    ready(project, capsys)
    run("ask", "who approves something over 500", "--as", "tok-agent", "--rerank")
    out = capsys.readouterr().out
    assert "Refund Policy" in out
    assert "Compensation" not in out


def test_ask_accepts_rerank(project, capsys):
    ready(project, capsys)
    args = ("ask", "who approves something over 500", "--as", "tok-exec")
    assert run(*args, "--rerank") == 0
    assert "Compensation Review" in capsys.readouterr().out


# --- the relevance floor ---------------------------------------------------


def test_eval_min_score_fixes_the_abstention_case(project, capsys):
    """The starter suite's last case fails by design and the flag is the fix.
    Worth asserting end to end: it is the one place the library's claim about
    abstention is checked against the suite that records the gap."""
    ready(project, capsys)
    run("eval", "--min-score", "0.1")
    out = capsys.readouterr().out
    assert "expected abstention" not in out


def test_eval_records_the_floor_in_the_strategy(project, capsys):
    """Two reports differing only by a threshold must not be
    indistinguishable afterwards — comparing them is why the flag exists."""
    ready(project, capsys)
    run("eval", "--min-score", "0.25", "--json")
    report = json.loads(capsys.readouterr().out)
    assert "floored at 0.25" in report["strategy"]


def test_a_percentage_where_a_similarity_was_wanted_is_refused(project, capsys):
    """--min-score 70 would silently drop every result and read as a corpus
    that had gone missing."""
    ready(project, capsys)
    with pytest.raises(SystemExit) as exit:
        run("eval", "--min-score", "70")
    assert "cosine" in str(exit.value)


def test_search_distinguishes_nothing_relevant_from_nothing_visible(project, capsys):
    """The two have opposite fixes, and search is the command someone runs to
    tell them apart."""
    ready(project, capsys)

    run("search", "what is the capital of France", "--as", "tok-agent")
    assert "no results" not in capsys.readouterr().out  # the gap, unfloored

    run(
        "search",
        "what is the capital of France",
        "--as",
        "tok-agent",
        "--min-score",
        "0.1",
    )
    out = capsys.readouterr().out
    assert "below it" in out
    assert "no results you have access to" not in out


def test_ask_abstains_under_a_floor(project, capsys):
    ready(project, capsys)
    argv = ("ask", "what is the capital of France", "--as", "tok-agent")
    run(*argv, "--min-score", "0.1")
    assert "could not find anything" in capsys.readouterr().out
