"""Tests for identity resolution and group expansion."""

import pytest

from warrant.authz import SERVICE
from warrant.identity import (
    GroupHierarchy,
    IdentityError,
    StaticIdentityResolver,
    Subject,
)

FINANCE_TREE = GroupHierarchy(
    {
        "finance-treasury": "finance",
        "finance-payroll": "finance",
        "engineering-platform": "engineering",
    }
)


# --- group expansion -------------------------------------------------------


def test_membership_flows_up_to_ancestors():
    assert FINANCE_TREE.expand(["finance-treasury"]) == frozenset(
        {"finance-treasury", "finance"}
    )


def test_membership_does_not_flow_down_to_children():
    """A person in finance is not thereby in finance-treasury."""
    assert FINANCE_TREE.expand(["finance"]) == frozenset({"finance"})


def test_siblings_stay_separate():
    expanded = FINANCE_TREE.expand(["finance-treasury"])
    assert "finance-payroll" not in expanded


def test_several_groups_expand_independently():
    assert FINANCE_TREE.expand(
        ["finance-payroll", "engineering-platform"]
    ) == frozenset(
        {"finance-payroll", "finance", "engineering-platform", "engineering"}
    )


def test_a_group_outside_the_tree_is_kept_as_is():
    assert FINANCE_TREE.expand(["contractors"]) == frozenset({"contractors"})


def test_a_cycle_terminates_instead_of_hanging():
    """A misconfigured hierarchy must not take the request down with it."""
    cyclic = GroupHierarchy({"a": "b", "b": "c", "c": "a"})
    assert cyclic.expand(["a"]) == frozenset({"a", "b", "c"})


def test_expansion_of_nothing_is_nothing():
    assert FINANCE_TREE.expand([]) == frozenset()


# --- resolution ------------------------------------------------------------


def resolver() -> StaticIdentityResolver:
    return StaticIdentityResolver(
        {
            "token-analyst": Subject(
                "analyst@example.test", frozenset({"finance-treasury"}), clearance=5
            ),
            "token-indexer": Subject(
                "svc-indexer", frozenset({"platform"}), clearance=None, kind=SERVICE
            ),
        },
        hierarchy=FINANCE_TREE,
    )


def test_resolve_expands_groups_so_the_caller_never_has_to():
    principal = resolver().resolve("token-analyst")
    assert principal.groups == frozenset({"finance-treasury", "finance"})
    assert principal.clearance == 5
    assert principal.subject_id == "analyst@example.test"


def test_a_service_principal_keeps_its_kind_and_absent_clearance():
    principal = resolver().resolve("token-indexer")
    assert principal.kind == SERVICE
    assert principal.clearance is None


def test_resolve_stamps_the_time_so_staleness_is_visible():
    assert resolver().resolve("token-analyst").age_seconds() < 5


def test_an_unknown_credential_raises_rather_than_degrading():
    """A caller who silently becomes 'nobody' looks like a caller with no hits."""
    with pytest.raises(IdentityError):
        resolver().resolve("token-nope")


def test_an_empty_credential_raises():
    with pytest.raises(IdentityError):
        resolver().resolve("")


def test_the_failure_message_does_not_say_which_part_failed():
    """Distinguishing 'unknown token' from 'no such subject' aids enumeration."""
    with pytest.raises(IdentityError) as caught:
        resolver().resolve("token-nope")
    assert "could not be verified" in str(caught.value)
    assert "nope" not in str(caught.value)
