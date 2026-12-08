"""Answering: retrieved passages in, cited answer out.

Permissions were enforced during retrieval; nothing here re-decides access.
What this layer decides is what the reader is told — sources, expiry, and
how much of the answer is traceable. See ``service.py``.
"""

from .grounding import groundedness, ungrounded_terms
from .models import Answer, Citation
from .service import (
    NO_PASSAGES,
    SYSTEM_PROMPT,
    AnswerService,
    escape_attribute,
    neutralize,
)

__all__ = [
    "NO_PASSAGES",
    "SYSTEM_PROMPT",
    "Answer",
    "AnswerService",
    "Citation",
    "escape_attribute",
    "groundedness",
    "neutralize",
    "ungrounded_terms",
]
