"""The HTTP surface.

Requires the ``api`` extra: ``pip install 'warrant[api]'``. Imported lazily
so the rest of the package stays usable without FastAPI installed.
"""

from .app import create_app

__all__ = ["create_app"]
