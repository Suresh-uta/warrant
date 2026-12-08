"""Sources: where documents come from.

See ``base.py`` for the three-operation contract and why ``list`` is
mandatory. ``FileSystemSource`` reads a local directory and is what makes the
project runnable with no cloud account.
"""

from .base import SourceConnector, SourceDocument, SourceError, SourceRef
from .filesystem import FileSystemSource, acl_from, parse_front_matter

__all__ = [
    "FileSystemSource",
    "SourceConnector",
    "SourceDocument",
    "SourceError",
    "SourceRef",
    "acl_from",
    "parse_front_matter",
]
