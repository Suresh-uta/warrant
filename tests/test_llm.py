"""Tests for the language-model stand-ins."""

import pytest

from warrant.llm import Completion, ExtractiveModel, LLMError, ScriptedModel


def test_scripted_returns_responses_in_order():
    model = ScriptedModel("first", "second")
    assert model.complete(system="s", user="u").text == "first"
    assert model.complete(system="s", user="u").text == "second"


def test_scripted_records_what_it_was_asked():
    model = ScriptedModel("ok")
    model.complete(system="be terse", user="the question")
    assert model.calls == [("be terse", "the question")]


def test_scripted_raises_when_the_script_runs_out():
    """An unexpected extra call is a finding; repeating would hide it."""
    model = ScriptedModel("only one")
    model.complete(system="s", user="u")
    with pytest.raises(LLMError, match="ran out"):
        model.complete(system="s", user="u")


def test_extractive_quotes_the_first_passage():
    model = ExtractiveModel()
    prompt = (
        "<passage id='c1'>Refunds over 500 require manager approval. "
        "Other text follows.</passage>\n"
        "<passage id='c2'>Unrelated.</passage>"
    )
    assert model.complete(system="s", user=prompt).text == (
        "Refunds over 500 require manager approval."
    )


def test_extractive_can_return_more_than_one_sentence():
    model = ExtractiveModel(sentences=2)
    prompt = "<passage id='c1'>One. Two. Three.</passage>"
    assert model.complete(system="s", user=prompt).text == "One. Two."


def test_extractive_says_so_when_given_nothing():
    model = ExtractiveModel()
    assert "could not find" in model.complete(system="s", user="no passages").text


def test_truncation_is_visible_on_the_completion():
    assert Completion(text="cut off", stop_reason="max_tokens").truncated is True
    assert Completion(text="done", stop_reason="end_turn").truncated is False
