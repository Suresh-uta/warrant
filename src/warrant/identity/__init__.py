"""Identity: the only place a Principal is built.

See ``base.py`` for why that exclusivity matters and for ``GroupHierarchy``,
which expands a caller's groups upward so the retrieval filter can stay a
flat set intersection.
"""

from .base import GroupHierarchy, IdentityError, IdentityResolver
from .static import StaticIdentityResolver, Subject

__all__ = [
    "GroupHierarchy",
    "IdentityError",
    "IdentityResolver",
    "StaticIdentityResolver",
    "Subject",
]
