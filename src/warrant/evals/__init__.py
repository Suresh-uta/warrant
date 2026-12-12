"""The eval harness: measuring retrieval quality per permission tier.

Warrant's design constraint #4 says changes ship on measurement. This package
is what makes that claim checkable rather than aspirational, and it is part of
the shipped library on purpose: ADR 0002 argues the authorization policy is
fixed so that eval results mean something across deployments, which is only
useful if a deployment can run the same suite over its own corpus and its own
adapters.

Two halves, deliberately not mixed:

``cases``    the dataset — questions, the caller asking each one, and the
             passages that caller should and must not receive.
``metrics``  ranking metrics as pure functions, plus the leakage gate, which
             re-judges every returned passage with the fixed policy rather
             than with the filter that returned it.
"""

from .cases import EvalCase, EvalSuite, GoldReference, SuiteError
from .metrics import (
    Leak,
    leaked,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "EvalCase",
    "EvalSuite",
    "GoldReference",
    "Leak",
    "SuiteError",
    "leaked",
    "mean",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
