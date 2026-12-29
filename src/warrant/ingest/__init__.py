"""Ingest: source document in, searchable chunks out.

See ``pipeline.py`` — in particular why doing nothing is the common case,
and why the access rule is applied before any content work.

``cache.py`` holds the per-stage artifact cache: the keys that let one model
swap reuse the parse, and the reason no cached artifact can carry an access
rule.
"""

from .cache import (
    ACCESS_FIELDS,
    STAGES,
    ArtifactError,
    FileSystemStageCache,
    MemoryStageCache,
    StageCache,
    StageConfig,
    stage_keys,
)
from .pipeline import IngestPipeline, IngestResult, Outcome, ReconcileReport

__all__ = [
    "ACCESS_FIELDS",
    "STAGES",
    "ArtifactError",
    "FileSystemStageCache",
    "IngestPipeline",
    "IngestResult",
    "MemoryStageCache",
    "Outcome",
    "ReconcileReport",
    "StageCache",
    "StageConfig",
    "stage_keys",
]
