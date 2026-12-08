"""Chunking: blocks in, chunk drafts out.

See ``structural.py`` for the rules. ``chunks_for()`` in ``warrant.documents``
turns the drafts into indexable chunks by stamping on document identity and
the access rule.
"""

from .structural import StructuralChunker, section_key

__all__ = ["StructuralChunker", "section_key"]
