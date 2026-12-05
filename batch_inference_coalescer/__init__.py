"""Batch Inference Coalescer: SLA-bounded prefix-sharing micro-batch scheduler."""
from .core import (
    BatchCoalescer,
    CoalescerError,
    CoalescingReport,
    InferenceRequest,
    MicroBatch,
)

__version__ = "0.1.0"
__all__ = [
    "BatchCoalescer",
    "CoalescerError",
    "CoalescingReport",
    "InferenceRequest",
    "MicroBatch",
]
