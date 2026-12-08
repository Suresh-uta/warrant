"""Enrichment: giving each chunk the context chunking took away.

See ``contextual.py`` — in particular, why the document goes in the system
prompt, and why small documents take a different path.
"""

from .contextual import ContextualEnricher

__all__ = ["ContextualEnricher"]
