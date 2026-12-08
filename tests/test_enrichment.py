"""Tests for contextual enrichment."""

from warrant.documents import ChunkDraft
from warrant.enrichment import ContextualEnricher
from warrant.llm import LanguageModel, LLMError, ScriptedModel
from warrant.tokens import ApproximateCounter

COUNTER = ApproximateCounter()


def drafts(*texts) -> list[ChunkDraft]:
    return [ChunkDraft(text=text) for text in texts]


def big(tokens: int = 2000) -> str:
    return "word " * tokens


# --- which strategy runs ---------------------------------------------------


def test_a_large_document_gets_one_call_per_chunk():
    """Document in the system prompt, so a caching provider pays for it once."""
    model = ScriptedModel("context one", "context two")
    enriched = ContextualEnricher(model, COUNTER).enrich(big(), drafts("a", "b"))

    assert len(model.calls) == 2
    systems = {system for system, _ in model.calls}
    assert len(systems) == 1  # identical prefix, so it is cacheable
    assert [d.context for d in enriched] == ["context one", "context two"]


def test_the_chunk_goes_in_the_user_prompt_not_the_system_one():
    model = ScriptedModel("ctx")
    ContextualEnricher(model, COUNTER).enrich(big(), drafts("the chunk text"))
    system, user = model.calls[0]
    assert user == "the chunk text"
    assert "the chunk text" not in system.replace(big(), "")


def test_a_small_document_is_enriched_in_a_single_call():
    """Below the cache minimum, per-chunk calls would resend it at full price."""
    model = ScriptedModel("1: first context\n2: second context")
    enriched = ContextualEnricher(model, COUNTER).enrich("tiny doc", drafts("a", "b"))

    assert len(model.calls) == 1
    assert [d.context for d in enriched] == ["first context", "second context"]


def test_the_threshold_is_configurable_because_it_varies_by_model():
    model = ScriptedModel("1: only context")
    ContextualEnricher(model, COUNTER, min_cacheable_tokens=10).enrich(
        "a" * 20, drafts("a")
    )
    assert len(model.calls) == 1  # 5 tokens, under the threshold of 10


# --- parsing a batch reply -------------------------------------------------


def test_an_unmatched_number_leaves_that_chunk_without_context():
    """Never attach by position: a context on the wrong chunk is confidently wrong."""
    model = ScriptedModel("1: first\n3: third")
    enriched = ContextualEnricher(model, COUNTER).enrich("tiny", drafts("a", "b", "c"))
    assert [d.context for d in enriched] == ["first", None, "third"]


def test_unparseable_output_leaves_everything_unenriched():
    model = ScriptedModel("I'm sorry, I can't help with that.")
    enriched = ContextualEnricher(model, COUNTER).enrich("tiny", drafts("a", "b"))
    assert [d.context for d in enriched] == [None, None]


# --- failure is soft -------------------------------------------------------


def test_a_model_error_does_not_fail_ingestion():
    """A chunk without context is still correct, just harder to find."""

    class Broken(LanguageModel):
        model_id = "broken"

        def complete(self, *, system, user, max_tokens=1024):
            raise LLMError("provider unavailable")

    enriched = ContextualEnricher(Broken(), COUNTER).enrich(big(), drafts("a", "b"))
    assert [d.context for d in enriched] == [None, None]
    assert [d.text for d in enriched] == ["a", "b"]  # untouched


def test_an_overlong_context_is_dropped():
    """A paragraph would swamp the chunk and make every chunk look alike."""
    model = ScriptedModel("x" * 500)
    enriched = ContextualEnricher(model, COUNTER).enrich(big(), drafts("a"))
    assert enriched[0].context is None


def test_surrounding_quotes_and_whitespace_are_stripped():
    model = ScriptedModel('  "A section about refunds."  ')
    enriched = ContextualEnricher(model, COUNTER).enrich(big(), drafts("a"))
    assert enriched[0].context == "A section about refunds."


def test_nothing_to_enrich_makes_no_calls():
    model = ScriptedModel()
    assert ContextualEnricher(model, COUNTER).enrich("doc", []) == []
    assert model.calls == []


# --- the point of it all ---------------------------------------------------


def test_context_changes_what_is_searched_but_not_what_is_quoted():
    model = ScriptedModel("From the refund policy's approval limits section.")
    enriched = ContextualEnricher(model, COUNTER).enrich(
        big(), drafts("Analysts must decide within four hours.")
    )
    draft = enriched[0]

    assert draft.text == "Analysts must decide within four hours."
    assert draft.context.startswith("From the refund policy")
