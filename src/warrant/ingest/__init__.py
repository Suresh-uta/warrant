"""Ingest: source document in, searchable chunks out.

See ``pipeline.py`` — in particular why doing nothing is the common case,
and why the access rule is applied before any content work.
"""

from .pipeline import IngestPipeline, IngestResult, Outcome, ReconcileReport

__all__ = ["IngestPipeline", "IngestResult", "Outcome", "ReconcileReport"]
