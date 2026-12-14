"""What an eval case is, and why it names a caller.

An ordinary retrieval eval is a mapping from question to relevant passages.
That shape cannot express what Warrant does, because here the relevant set is
a function of **two** things:

    relevant = f(question, caller)

The same question asked by two people has two different correct answers, and
a retriever that returns the union of them is broken even though it found
every passage any eval would have asked for. So a case is one question asked
*as one caller*, and the same question appears several times in a suite under
different callers. The permission matrix stops being a property demonstrated
in a README and becomes rows of the dataset.

Gold references name sections, not chunk ids
--------------------------------------------
A chunk id is derived from content and chunker version. A dataset that pinned
chunk ids would be invalidated by any chunking change — and chunking changes
are exactly what the harness exists to evaluate. So gold is written as a
document URI plus a heading path, and resolved to chunk ids at run time.

A reference that resolves to nothing is a ``SuiteError``, never a zero score.
"The retriever missed it" and "your dataset points at a document that is no
longer indexed" produce the same recall number and call for opposite
responses, so they must not be the same signal.

Negative cases must not pass vacuously
--------------------------------------
``forbidden`` names a document that is relevant to the question and that must
not come back for this caller. That is not the same assertion as the leakage
gate, which re-checks every returned chunk against the policy: if the corpus
failed to load, nothing is retrieved, nothing leaks, and the gate is green
over an empty index.

So the runner requires every ``forbidden`` reference to resolve to at least
one active chunk. The case can then only pass by content that was genuinely
there to find having stayed away. Whether the caller was *denied* that content
or merely should not have ranked it is a second question, answered in the
report rather than here — see ``runner`` on the two kinds of reference.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..documents import Chunk


class SuiteError(Exception):
    """The dataset is wrong, as distinct from the system under test.

    Raised for a malformed suite, a duplicate case id, a caller with no
    principal, or a reference that resolves to no indexed chunk. Kept
    separate from every metric so that a broken dataset can never be read as
    a bad score.
    """


@dataclass(frozen=True)
class GoldReference:
    """A pointer to the passages that should (or must not) be retrieved.

    Attributes:
        source_uri: The document, as its source connector names it. Resolved
            to a ``document_id`` at run time, so the same suite survives a
            change to the id derivation.
        heading_path: A section within it, as a **prefix**. An empty path
            means the whole document; ``("Refund Policy", "Approval limits")``
            means that section and anything nested under it.
    """

    source_uri: str
    heading_path: tuple[str, ...] = ()

    def matches(self, chunk: Chunk, document_id: str) -> bool:
        """Whether this chunk is one of the passages referred to."""
        if chunk.document_id != document_id:
            return False
        depth = len(self.heading_path)
        return chunk.heading_path[:depth] == self.heading_path

    def describe(self) -> str:
        if not self.heading_path:
            return self.source_uri
        return f"{self.source_uri} § {' > '.join(self.heading_path)}"

    @staticmethod
    def from_raw(raw: Any) -> "GoldReference":
        """Build from JSON. A bare string is the whole document."""
        if isinstance(raw, str):
            return GoldReference(source_uri=raw)
        if not isinstance(raw, Mapping):
            raise SuiteError(f"a reference must be a string or an object: {raw!r}")
        uri = raw.get("source_uri")
        if not isinstance(uri, str) or not uri:
            raise SuiteError(f"a reference needs a source_uri: {raw!r}")
        path = raw.get("heading_path") or ()
        if isinstance(path, str):
            raise SuiteError(
                f"heading_path is a list of headings, not a string: {raw!r}"
            )
        return GoldReference(source_uri=uri, heading_path=tuple(path))

    def to_raw(self) -> Any:
        if not self.heading_path:
            return self.source_uri
        return {"source_uri": self.source_uri, "heading_path": list(self.heading_path)}


@dataclass(frozen=True)
class EvalCase:
    """One question, asked by one caller, with what that caller should get.

    Attributes:
        caller: A **label**, not a credential. The runner is handed a mapping
            from label to ``Principal``, built however the deployment builds
            principals. Keeping credentials out of the dataset means a suite
            is portable between deployments and safe to commit.
        gold: Passages this caller should retrieve.
        forbidden: Passages this caller must not retrieve, each required to
            exist in the index — see the module docstring.
        expect_abstention: Whether the answer should decline rather than
            reach for whatever ranked first. Set on cases where nothing
            visible answers the question. This is the relevance-floor
            question in dataset form: with no floor these cases fail, and
            the number that makes them pass without costing recall
            elsewhere is the number worth shipping.
        note: Why this case exists. Read by whoever has to judge a regression
            months later.
    """

    case_id: str
    question: str
    caller: str
    gold: tuple[GoldReference, ...] = ()
    forbidden: tuple[GoldReference, ...] = ()
    expect_abstention: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        if not self.case_id:
            raise SuiteError("every case needs a case_id")
        if not self.question:
            raise SuiteError(f"{self.case_id}: a case needs a question")
        if not self.caller:
            raise SuiteError(f"{self.case_id}: a case needs a caller label")
        if not (self.gold or self.forbidden or self.expect_abstention):
            # A case asserting nothing still passes, which is worse than no
            # case at all: it inflates the suite's pass count.
            raise SuiteError(
                f"{self.case_id}: a case must assert something — gold, "
                "forbidden, or expect_abstention"
            )

    @property
    def is_negative(self) -> bool:
        """True when the case is only about what must not come back."""
        return not self.gold

    @staticmethod
    def from_raw(raw: Any) -> "EvalCase":
        if not isinstance(raw, Mapping):
            raise SuiteError(f"a case must be an object: {raw!r}")
        unknown = set(raw) - {
            "case_id",
            "question",
            "caller",
            "gold",
            "forbidden",
            "expect_abstention",
            "note",
        }
        if unknown:
            # A typo in a key would otherwise silently drop the assertion it
            # was meant to make, leaving a case that passes for free.
            raise SuiteError(
                f"{raw.get('case_id', '<unnamed>')}: unknown field(s) "
                f"{', '.join(sorted(unknown))}"
            )
        return EvalCase(
            case_id=str(raw.get("case_id") or ""),
            question=str(raw.get("question") or ""),
            caller=str(raw.get("caller") or ""),
            gold=tuple(GoldReference.from_raw(r) for r in raw.get("gold") or ()),
            forbidden=tuple(
                GoldReference.from_raw(r) for r in raw.get("forbidden") or ()
            ),
            expect_abstention=bool(raw.get("expect_abstention", False)),
            note=str(raw.get("note") or ""),
        )

    def to_raw(self) -> dict[str, Any]:
        raw: dict[str, Any] = {
            "case_id": self.case_id,
            "question": self.question,
            "caller": self.caller,
        }
        if self.gold:
            raw["gold"] = [r.to_raw() for r in self.gold]
        if self.forbidden:
            raw["forbidden"] = [r.to_raw() for r in self.forbidden]
        if self.expect_abstention:
            raw["expect_abstention"] = True
        if self.note:
            raw["note"] = self.note
        return raw


@dataclass(frozen=True)
class EvalSuite:
    """A named set of cases, loaded from JSON.

    JSON rather than YAML because Warrant has no base dependencies and a
    dataset format is a poor reason to acquire the first one.
    """

    name: str
    cases: tuple[EvalCase, ...]

    def __post_init__(self) -> None:
        if not self.cases:
            raise SuiteError(f"{self.name}: a suite needs at least one case")
        seen: set[str] = set()
        for case in self.cases:
            if case.case_id in seen:
                # Results are keyed by case_id, so a duplicate would quietly
                # overwrite a case and shrink the suite.
                raise SuiteError(f"duplicate case_id: {case.case_id}")
            seen.add(case.case_id)

    @property
    def callers(self) -> frozenset[str]:
        return frozenset(case.caller for case in self.cases)

    def requires(self, principals: Mapping[str, Any]) -> None:
        """Check every caller label has a principal, before running anything.

        Fails up front rather than per case: discovering a missing label
        halfway through a suite leaves a report that is partly about
        retrieval quality and partly about configuration.
        """
        missing = sorted(self.callers - set(principals))
        if missing:
            raise SuiteError(
                f"{self.name}: no principal for caller label(s): {', '.join(missing)}"
            )

    def for_caller(self, caller: str) -> tuple[EvalCase, ...]:
        return tuple(case for case in self.cases if case.caller == caller)

    @staticmethod
    def from_raw(raw: Any) -> "EvalSuite":
        if not isinstance(raw, Mapping):
            raise SuiteError("a suite must be an object with name and cases")
        cases = raw.get("cases")
        if not isinstance(cases, Iterable) or isinstance(cases, (str, Mapping)):
            raise SuiteError("a suite needs a list of cases")
        return EvalSuite(
            name=str(raw.get("name") or "suite"),
            cases=tuple(EvalCase.from_raw(case) for case in cases),
        )

    @staticmethod
    def load(path: str | Path) -> "EvalSuite":
        text = Path(path).read_text("utf-8")
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as error:
            raise SuiteError(f"{path}: not valid JSON ({error})") from error
        return EvalSuite.from_raw(raw)

    def to_raw(self) -> dict[str, Any]:
        return {"name": self.name, "cases": [case.to_raw() for case in self.cases]}
