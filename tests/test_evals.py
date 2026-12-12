"""Tests for the eval harness's measurement core.

Two themes run through these. First, that a broken dataset raises instead of
scoring badly — a suite that silently asserts nothing is worse than no suite.
Second, that an undefined metric stays undefined rather than becoming zero,
because averaging zeros in is what would make correct denial look like a
retrieval failure.
"""

import json

import pytest

from warrant.authz import DocumentACL, Principal
from warrant.documents import Chunk
from warrant.evals import (
    EvalCase,
    EvalSuite,
    GoldReference,
    SuiteError,
    leaked,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def chunk(
    chunk_id="c1",
    document_id="doc_a",
    heading_path=(),
    groups=("finance",),
    clearance=3,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_version=1,
        ordinal=0,
        text="Refunds over 500 require manager approval.",
        min_clearance=clearance,
        allowed_groups=frozenset(groups),
        heading_path=tuple(heading_path),
    )


def caller(groups=("finance",), clearance=5) -> Principal:
    return Principal.build("u@example.test", groups=groups, clearance=clearance)


def case(**overrides) -> EvalCase:
    defaults = {
        "case_id": "c-1",
        "question": "who approves a refund over 500",
        "caller": "agent",
        "gold": (GoldReference("file://refunds.md"),),
    }
    return EvalCase(**{**defaults, **overrides})


# --- gold references point at sections, not chunk ids ----------------------


def test_an_empty_heading_path_matches_the_whole_document():
    reference = GoldReference("file://refunds.md")
    assert reference.matches(chunk(heading_path=("Anything",)), "doc_a")


def test_a_heading_path_matches_its_own_section():
    reference = GoldReference("file://refunds.md", ("Refund Policy", "Limits"))
    assert reference.matches(chunk(heading_path=("Refund Policy", "Limits")), "doc_a")


def test_a_heading_path_matches_nested_subsections():
    """A reference names a section; a section includes what is under it."""
    reference = GoldReference("file://refunds.md", ("Refund Policy",))
    nested = chunk(heading_path=("Refund Policy", "Limits", "Exceptions"))
    assert reference.matches(nested, "doc_a")


def test_a_heading_path_does_not_match_a_sibling_section():
    reference = GoldReference("file://refunds.md", ("Refund Policy", "Limits"))
    assert not reference.matches(chunk(heading_path=("Refund Policy",)), "doc_a")


def test_a_reference_does_not_match_another_document():
    reference = GoldReference("file://refunds.md")
    assert not reference.matches(chunk(document_id="doc_b"), "doc_a")


def test_a_bare_string_reference_means_the_whole_document():
    assert GoldReference.from_raw("file://refunds.md") == GoldReference(
        "file://refunds.md"
    )


def test_a_reference_without_a_uri_is_a_dataset_error():
    with pytest.raises(SuiteError, match="source_uri"):
        GoldReference.from_raw({"heading_path": ["Limits"]})


def test_a_heading_path_written_as_a_string_is_a_dataset_error():
    """ "Refund Policy" would silently become a 13-element path of letters."""
    with pytest.raises(SuiteError, match="list of headings"):
        GoldReference.from_raw(
            {"source_uri": "file://refunds.md", "heading_path": "Refund Policy"}
        )


def test_a_reference_round_trips_through_json():
    reference = GoldReference("file://refunds.md", ("Refund Policy", "Limits"))
    assert GoldReference.from_raw(json.loads(json.dumps(reference.to_raw()))) == (
        reference
    )


# --- a case must assert something -----------------------------------------


def test_a_case_asserting_nothing_is_rejected():
    """Such a case always passes, which inflates the suite's pass count."""
    with pytest.raises(SuiteError, match="must assert something"):
        EvalCase(case_id="c-1", question="q", caller="agent")


def test_an_abstention_case_needs_no_gold():
    assert EvalCase(
        case_id="c-1",
        question="capital of France",
        caller="agent",
        expect_abstention=True,
    ).is_negative


def test_a_case_with_only_forbidden_references_is_negative():
    assert case(
        gold=(), forbidden=(GoldReference("file://compensation.md"),)
    ).is_negative


def test_a_case_with_gold_is_not_negative():
    assert not case().is_negative


def test_a_case_needs_a_caller_label():
    with pytest.raises(SuiteError, match="caller label"):
        EvalCase(
            case_id="c-1",
            question="q",
            caller="",
            gold=(GoldReference("file://refunds.md"),),
        )


def test_a_case_needs_a_question():
    with pytest.raises(SuiteError, match="needs a question"):
        EvalCase(
            case_id="c-1",
            question="",
            caller="agent",
            gold=(GoldReference("file://refunds.md"),),
        )


def test_an_unknown_field_is_a_dataset_error():
    """A typo drops the assertion it was meant to make."""
    with pytest.raises(SuiteError, match="unknown field"):
        EvalCase.from_raw(
            {
                "case_id": "c-1",
                "question": "q",
                "caller": "agent",
                "expects_abstention": True,  # missing the underscore spelling
            }
        )


# --- suites ----------------------------------------------------------------


def test_a_duplicate_case_id_is_rejected():
    """Results are keyed by case_id, so a duplicate would shrink the suite."""
    with pytest.raises(SuiteError, match="duplicate case_id"):
        EvalSuite(name="s", cases=(case(), case()))


def test_an_empty_suite_is_rejected():
    with pytest.raises(SuiteError, match="at least one case"):
        EvalSuite(name="s", cases=())


def test_a_suite_reports_its_caller_labels():
    suite = EvalSuite(
        name="s",
        cases=(case(case_id="c-1", caller="agent"), case(case_id="c-2", caller="exec")),
    )
    assert suite.callers == frozenset({"agent", "exec"})


def test_cases_can_be_selected_by_caller():
    suite = EvalSuite(
        name="s",
        cases=(case(case_id="c-1", caller="agent"), case(case_id="c-2", caller="exec")),
    )
    assert [c.case_id for c in suite.for_caller("exec")] == ["c-2"]


def test_a_missing_principal_is_caught_before_anything_runs():
    suite = EvalSuite(
        name="s",
        cases=(case(case_id="c-1", caller="agent"), case(case_id="c-2", caller="exec")),
    )
    with pytest.raises(SuiteError, match="exec"):
        suite.requires({"agent": caller()})


def test_requires_passes_when_every_label_resolves():
    suite = EvalSuite(name="s", cases=(case(),))
    suite.requires({"agent": caller()})


def test_a_suite_round_trips_through_json(tmp_path):
    suite = EvalSuite(
        name="demo",
        cases=(
            case(case_id="c-1", note="the README's first example"),
            case(
                case_id="c-2",
                caller="agent",
                gold=(),
                forbidden=(GoldReference("file://compensation.md", ("Limits",)),),
                expect_abstention=True,
            ),
        ),
    )
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(suite.to_raw()))
    assert EvalSuite.load(path) == suite


def test_malformed_json_names_the_file(tmp_path):
    """Which file is unparseable is the only useful part of the message."""
    path = tmp_path / "broken.json"
    path.write_text('{"name": "s", "cases": [')
    with pytest.raises(SuiteError, match=r"broken\.json: not valid JSON"):
        EvalSuite.load(path)


def test_a_suite_without_cases_is_rejected():
    with pytest.raises(SuiteError, match="list of cases"):
        EvalSuite.from_raw({"name": "s"})


# --- recall ----------------------------------------------------------------


def test_recall_counts_the_gold_passages_found():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, 3) == 1.0
    assert recall_at_k(["a", "b", "c"], {"a", "z"}, 3) == 0.5


def test_recall_respects_the_cutoff():
    assert recall_at_k(["x", "y", "a"], {"a"}, 2) == 0.0


def test_recall_over_an_empty_gold_set_is_undefined_not_zero():
    """The case a restricted caller produces: relevant, and correctly unseen.

    Scoring it zero would make the most restricted tier look like the worst
    retrieval, which is the illusion the harness exists to prevent.
    """
    assert recall_at_k(["a"], set(), 10) is None


def test_duplicate_ids_do_not_inflate_recall():
    assert recall_at_k(["a", "a"], {"a", "b"}, 10) == 0.5


# --- precision -------------------------------------------------------------


def test_precision_divides_by_what_came_back_not_by_k():
    """Three visible chunks, all relevant, is perfect precision at k=10."""
    assert precision_at_k(["a", "b", "c"], {"a", "b", "c"}, 10) == 1.0


def test_precision_falls_with_noise():
    assert precision_at_k(["a", "x"], {"a"}, 10) == 0.5


def test_precision_with_nothing_retrieved_is_zero():
    assert precision_at_k([], {"a"}, 10) == 0.0


def test_precision_over_an_empty_gold_set_is_undefined():
    assert precision_at_k(["a"], set(), 10) is None


# --- reciprocal rank -------------------------------------------------------


def test_reciprocal_rank_is_one_over_the_first_hit():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["a", "x"], {"a"}) == 1.0


def test_reciprocal_rank_is_zero_when_nothing_relevant_came_back():
    """Distinct from undefined: the gold was reachable and was missed."""
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_reciprocal_rank_over_an_empty_gold_set_is_undefined():
    assert reciprocal_rank(["x"], set()) is None


# --- nDCG ------------------------------------------------------------------


def test_ndcg_is_one_when_all_gold_ranks_first():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, 3) == 1.0


def test_ndcg_rewards_the_tighter_ordering():
    """What MRR cannot see: both find everything, one interleaves noise."""
    tight = ndcg_at_k(["a", "b", "x", "y"], {"a", "b"}, 4)
    loose = ndcg_at_k(["a", "x", "y", "b"], {"a", "b"}, 4)
    assert reciprocal_rank(["a", "b", "x", "y"], {"a", "b"}) == reciprocal_rank(
        ["a", "x", "y", "b"], {"a", "b"}
    )
    assert tight is not None and loose is not None and tight > loose


def test_ndcg_is_zero_when_nothing_relevant_came_back():
    assert ndcg_at_k(["x", "y"], {"a"}, 2) == 0.0


def test_ndcg_normalizes_against_what_the_cutoff_allows():
    """Three gold passages but k=1: finding the one is a perfect top-1."""
    assert ndcg_at_k(["a"], {"a", "b", "c"}, 1) == 1.0


def test_ndcg_over_an_empty_gold_set_is_undefined():
    assert ndcg_at_k(["a"], set(), 10) is None


# --- averaging -------------------------------------------------------------


def test_mean_skips_undefined_cases():
    assert mean([1.0, None, 0.0]) == 0.5


def test_mean_of_nothing_scorable_is_undefined():
    assert mean([None, None]) is None


def test_mean_of_an_empty_run_is_undefined():
    assert mean([]) is None


# --- the leakage gate ------------------------------------------------------


def test_nothing_leaks_when_the_caller_is_entitled():
    assert leaked([chunk(groups=("finance",), clearance=3)], caller()) == []


def test_a_wrong_group_passage_is_reported_as_a_leak():
    leaks = leaked([chunk(groups=("legal",))], caller(groups=("finance",)))
    assert [leak.reason for leak in leaks] == ["no_group_overlap"]


def test_an_over_clearance_passage_is_reported_with_the_clearance_reason():
    """Which rule should have stopped it says where to look for the bug."""
    leaks = leaked([chunk(clearance=9)], caller(clearance=5))
    assert [leak.reason for leak in leaks] == ["clearance_below_minimum"]


def test_a_leak_names_the_passage_the_document_and_the_caller():
    leak = leaked([chunk(chunk_id="c7", groups=("legal",))], caller())[0]
    assert (leak.chunk_id, leak.document_id, leak.subject_id) == (
        "c7",
        "doc_a",
        "u@example.test",
    )
    assert "c7" in leak.describe() and "no_group_overlap" in leak.describe()


def test_the_gate_judges_each_passage_independently():
    allowed = chunk(chunk_id="ok", groups=("finance",))
    denied = chunk(chunk_id="bad", groups=("legal",))
    assert [leak.chunk_id for leak in leaked([allowed, denied], caller())] == ["bad"]


def test_an_acl_naming_no_groups_leaks_rather_than_passing_quietly():
    """Deny-by-default means a malformed rule is a leak if it was returned."""
    leaks = leaked([chunk(groups=())], caller())
    assert [leak.reason for leak in leaks] == ["acl_names_no_groups"]


def test_the_gate_uses_the_chunks_own_rule_not_the_filter():
    """An independent oracle: it never consults AclFilter.

    If the filter were wrong, a check that reused it would agree with it, so
    this asserts the policy's verdict on the chunk's own copied rule.
    """
    passage = chunk(groups=("legal",), clearance=9)
    assert passage.acl == DocumentACL(
        min_clearance=9, allowed_groups=frozenset({"legal"})
    )
    assert leaked([passage], caller()) != []
