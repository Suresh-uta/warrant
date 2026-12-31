"""A relevance floor: the difference between "nothing" and "the least bad".

Without one, retrieval always answers. Ask a corpus of refund policies about
France and it returns the refund policy, best-first, because something always
ranks first. The caller gets a confident citation of a document that has
nothing to do with the question, and no part of the system has registered a
problem.

Why the fused score cannot supply the floor
-------------------------------------------
Reciprocal rank fusion combines *positions*, so a chunk ranked first by both
legs scores exactly the same whether it was a perfect match or merely the
least bad of three bad options. The fused score is a statement about order and
contains no statement about quality. Thresholding it would threshold nothing.

So a floor has to be built from the leg scores, which ``SearchHit`` keeps for
precisely this reason.

Why the floor is on the vector leg only
---------------------------------------
This is the part that is decided by the code rather than by taste.

``bm25_scores`` computes its corpus statistics — document frequency, average
length — over the set it is given, which in this system is **the set the
caller is permitted to see** (see its docstring). A caller's own BM25 score for
a chunk therefore depends on which *other* documents that caller can read. A
floor on that magnitude would admit a chunk for one caller and reject it for
another, with the difference caused entirely by the rest of the corpus, and
it would surface as "search got worse for the new joiner" rather than as
anything recognisably about access. That is the exact failure mode
``CLAUDE.md`` warns about for post-filtering, reintroduced through the back
door.

Cosine similarity has no such dependency: it is a property of the query vector
and the chunk vector alone. Identical for every caller, by construction.

The keyword leg supplies nothing, and that was measured
-----------------------------------------------------
The first version of this rule kept any hit the keyword leg had matched at
all, on the reasoning that *whether* BM25 matched is caller-independent even
though *how highly* it scored is not — a chunk either contains a query term or
it does not. The reasoning is sound and the conclusion was still wrong,
because of what counts as a term.

``bm25_scores`` uses the ``+1`` idf variant deliberately, so a word present in
most documents does not actively push them down the ranking. The cost is that
such a word still scores. Measured against a two-document corpus:

    "what is the capital of France"  →  expenses 1.54, oncall 0.19
    "weekend page"                   →  oncall   1.41

The unrelated question outscores the relevant one, on the strength of "is",
"the" and "of". Keyword presence is not a weak signal here, it is an inverted
one, and a floor deferring to it would admit every natural-language question
ever asked. Dropping stopwords would make it a language-specific list to
maintain; ranking by informativeness means idf, which is computed over the
permitted set and so is caller-dependent again.

There is no caller-independent keyword signal to be had. Hence the rule:

    A hit is dropped when the vector leg scored it below the floor.

A hit with **no** vector score is kept. Absence of a measurement is not a
measurement of distance.

What the rule costs, stated plainly: a chunk the vector leg genuinely has no
opinion about — an error code, a part number, a surname — can be dropped where
its only support was BM25. The mitigation is structural rather than tuned. A
store whose vector leg returns only its own top *k* (OpenSearch kNN does)
reports nothing at all about the chunks outside it, so in the store where the
keyword leg is the one finding identifiers, those hits arrive with
``vector_score`` unset and survive any floor. In the in-memory reference store
every candidate is scored, so nothing is exempt and the floor is simply
strict. The difference between the two is real, and worth knowing before a
threshold is carried from one to the other.

The number is not supplied
--------------------------
There is no default floor. Every caller of this library gets today's
behaviour unless it passes one. A threshold is a property of an embedding
model and a corpus, and this repository has neither to calibrate against:
``HashingEmbedder`` has no semantics at all, so its cosines measure hash
collisions and any number chosen against them would be noise wearing a
decimal point. Shipping a plausible-looking constant is the failure this
project has refused elsewhere (see ``ScoreBlendReranker``), and it is worse
here, because a floor that is too high makes documents unfindable and reads
like a permissions problem.

What belongs in the library is the mechanism and the instrument to calibrate
it. This module is the mechanism.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ..index import SearchHit

#: Cosine similarity is bounded. A floor outside this range is not a strict
#: or lenient setting, it is a mistake — most often a percentage where a
#: similarity was wanted, which silently drops every result.
COSINE_RANGE = (-1.0, 1.0)


@dataclass(frozen=True)
class FloorReport:
    """What a floor did to one result set.

    Both halves are kept because thin results are the symptom a floor shares
    with an access bug, and telling them apart after the fact is impossible if
    the dropped hits were never recorded. An operator asking "why can this
    person not find the policy" needs to know whether it was withheld or
    judged irrelevant; those have opposite fixes.
    """

    kept: tuple[SearchHit, ...]
    dropped: tuple[SearchHit, ...]

    @property
    def is_empty(self) -> bool:
        """True when the floor removed everything there was.

        The useful signal: the caller had candidates, and none of them were
        relevant enough to cite. An answer path should abstain rather than
        explain France using the refund policy.
        """
        return not self.kept and bool(self.dropped)


@dataclass(frozen=True)
class RelevanceFloor:
    """Drops hits whose vector similarity is below a threshold.

    Args:
        min_vector_score: Smallest cosine similarity that counts as evidence.
            Calibrate it against a real embedding model and a real corpus;
            see the module docstring on why this library does not guess one.

    Raises:
        ValueError: If the threshold is not a possible cosine similarity.
    """

    min_vector_score: float

    def __post_init__(self) -> None:
        low, high = COSINE_RANGE
        if not low <= self.min_vector_score <= high:
            raise ValueError(
                f"min_vector_score {self.min_vector_score} is not a cosine "
                f"similarity; it must be between {low} and {high}. A floor "
                "of 70 rather than 0.7 drops every result."
            )

    def admits(self, hit: SearchHit) -> bool:
        """Whether this hit has evidence behind it.

        A hit with no vector score is admitted: nothing was measured, so there
        is nothing to be below the floor, and reading that silence as "far
        away" would drop a hit on a measurement nobody took.

        The keyword score is deliberately not consulted. The module docstring
        has the measurement that settled it.
        """
        if hit.vector_score is None:
            return True
        return hit.vector_score >= self.min_vector_score

    def partition(self, hits: Iterable[SearchHit]) -> FloorReport:
        """Split hits into those with evidence and those without."""
        kept: list[SearchHit] = []
        dropped: list[SearchHit] = []
        for hit in hits:
            (kept if self.admits(hit) else dropped).append(hit)
        return FloorReport(kept=tuple(kept), dropped=tuple(dropped))

    def apply(self, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """The hits that survive, in the order they arrived.

        Order is preserved rather than rescored: a floor decides what is
        admissible, not what is best. Reordering is the reranker's job and
        doing both here would make two independent decisions hard to tell
        apart when the results look wrong.
        """
        return list(self.partition(hits).kept)
