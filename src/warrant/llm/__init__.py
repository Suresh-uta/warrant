"""Language models: one interface, swappable providers.

See ``base.py``. ``fake.py`` holds the two stand-ins used in tests; a Bedrock
adapter slots in beside them without anything else changing.
"""

from .base import Completion, LanguageModel, LLMError
from .bedrock import BedrockLanguageModel
from .fake import ExtractiveModel, ScriptedModel

__all__ = [
    "BedrockLanguageModel",
    "Completion",
    "ExtractiveModel",
    "LLMError",
    "LanguageModel",
    "ScriptedModel",
]
