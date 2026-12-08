"""Tests for token counting."""

import pytest

from warrant.tokens import ApproximateCounter, TiktokenCounter, default_counter


def test_approximate_counter_is_deterministic():
    counter = ApproximateCounter(chars_per_token=4.0)
    assert counter.count("") == 0
    assert counter.count("abcd") == 1
    assert counter.count("a" * 40) == 10


def test_approximate_counter_never_returns_zero_for_real_text():
    """A non-empty string must cost something, or packing loops forever."""
    assert ApproximateCounter().count("a") == 1


def test_approximate_counter_rejects_a_nonsense_ratio():
    with pytest.raises(ValueError):
        ApproximateCounter(chars_per_token=0)


def test_tiktoken_counter_counts_real_tokens():
    counter = TiktokenCounter()
    assert counter.count("") == 0
    assert counter.count("Refunds over 500 require manager approval.") == 9


def test_tiktoken_handles_text_containing_special_token_markup():
    """Document text is untrusted; a special-token string must not raise."""
    assert TiktokenCounter().count("<|endoftext|> appears in this document") > 0


def test_character_ratio_varies_enough_to_justify_tokens():
    """The reason sizes are measured in tokens rather than characters."""
    counter = TiktokenCounter()
    prose = "Refunds are processed within five working days of approval."
    table = "| Amount | Who approves | Escalation path | Notes |"
    ratios = [len(s) / counter.count(s) for s in (prose, table)]
    assert max(ratios) - min(ratios) > 0.3


def test_default_counter_satisfies_the_protocol():
    assert default_counter().count("some text") > 0
