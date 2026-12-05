"""Core prefix-aware, SLA-bounded micro-batch coalescer for LLM inference."""
from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Optional, Sequence, Tuple


class CoalescerError(ValueError):
    """Raised when coalescer configuration or request payload is invalid."""


@dataclass
class InferenceRequest:
    """Incoming inference request eligible for prefix-sharing micro-batching."""

    request_id: str
    model_route: str
    prefix_key: str
    prefix_tokens: int
    suffix_tokens: int
    arrived_ms: float

    @property
    def total_tokens(self) -> int:
        return self.prefix_tokens + self.suffix_tokens

    @classmethod
    def from_text_prefix(
        cls,
        request_id: str,
        model_route: str,
        system_prompt: str,
        prefix_tokens: int,
        suffix_tokens: int,
        arrived_ms: float,
    ) -> "InferenceRequest":
        digest = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]
        return cls(
            request_id=request_id,
            model_route=model_route,
            prefix_key=digest,
            prefix_tokens=prefix_tokens,
            suffix_tokens=suffix_tokens,
            arrived_ms=arrived_ms,
        )


@dataclass
class MicroBatch:
    """Dispatched micro-batch sharing a model route and system prefix."""

    batch_id: int
    model_route: str
    prefix_key: str
    dispatched_ms: float
    trigger_reason: str
    requests: List[InferenceRequest]
    effective_tokens: int
    prefix_tokens_saved: int
    wait_times_ms: List[float]


@dataclass
class CoalescingReport:
    """End-to-end micro-batching performance and SLA summary."""

    batches: List[MicroBatch]
    total_requests: int
    avg_batch_size: float
    p50_wait_ms: float
    p95_wait_ms: float
    max_wait_observed_ms: float
    sla_compliance_rate: float
    naive_prefill_tokens: int
    effective_prefill_tokens: int
    prefix_tokens_saved: int


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class BatchCoalescer:
    """Coalesces requests by (model_route, prefix_key) subject to size, token, and SLA limits."""

    def __init__(
        self,
        max_batch_size: int = 8,
        max_batch_tokens: int = 4096,
        max_wait_ms: float = 20.0,
    ) -> None:
        if max_batch_size <= 0:
            raise CoalescerError("max_batch_size must be positive")
        if max_batch_tokens <= 0:
            raise CoalescerError("max_batch_tokens must be positive")
        if max_wait_ms < 0.0:
            raise CoalescerError("max_wait_ms must be non-negative")
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self.max_wait_ms = max_wait_ms
        self._buckets: Dict[Tuple[str, str], List[InferenceRequest]] = {}
        self._batch_counter = 0

    def _effective_tokens_for(self, reqs: Sequence[InferenceRequest]) -> int:
        if not reqs:
            return 0
        shared_prefix = max(r.prefix_tokens for r in reqs)
        return shared_prefix + sum(r.suffix_tokens for r in reqs)

    def _emit_batch(
        self,
        key: Tuple[str, str],
        reqs: List[InferenceRequest],
        dispatched_ms: float,
        reason: str,
    ) -> MicroBatch:
        self._batch_counter += 1
        shared_prefix = reqs[0].prefix_tokens if reqs else 0
        naive_prefix = sum(r.prefix_tokens for r in reqs)
        saved = max(0, naive_prefix - shared_prefix)
        effective = shared_prefix + sum(r.suffix_tokens for r in reqs)
        waits = [max(0.0, dispatched_ms - r.arrived_ms) for r in reqs]
        return MicroBatch(
            batch_id=self._batch_counter,
            model_route=key[0],
            prefix_key=key[1],
            dispatched_ms=dispatched_ms,
            trigger_reason=reason,
            requests=reqs,
            effective_tokens=effective,
            prefix_tokens_saved=saved,
            wait_times_ms=waits,
        )

    def submit(self, req: InferenceRequest) -> List[MicroBatch]:
        """Submit a single request and flush any batches triggered at req.arrived_ms."""
        if req.prefix_tokens < 0 or req.suffix_tokens < 0:
            raise CoalescerError("Token counts must be non-negative")
        emitted = self.flush_due(req.arrived_ms)
        key = (req.model_route, req.prefix_key)
        bucket = self._buckets.setdefault(key, [])

        # If adding req would exceed max_batch_tokens and bucket is non-empty, flush bucket first
        if bucket and self._effective_tokens_for(bucket + [req]) > self.max_batch_tokens:
            emitted.append(self._emit_batch(key, bucket, req.arrived_ms, "token_budget_full"))
            self._buckets[key] = []
            bucket = self._buckets[key]

        bucket.append(req)
        if len(bucket) >= self.max_batch_size:
            emitted.append(self._emit_batch(key, bucket, req.arrived_ms, "batch_size_full"))
            del self._buckets[key]
        elif self._effective_tokens_for(bucket) >= self.max_batch_tokens:
            emitted.append(self._emit_batch(key, bucket, req.arrived_ms, "token_budget_full"))
            del self._buckets[key]
        elif self.max_wait_ms == 0.0:
            emitted.append(self._emit_batch(key, bucket, req.arrived_ms, "zero_wait_sla"))
            del self._buckets[key]
        return emitted

    def flush_due(self, now_ms: float) -> List[MicroBatch]:
        """Dispatch all buckets whose oldest queued request reached max_wait_ms."""
        emitted: List[MicroBatch] = []
        due_keys: List[Tuple[Tuple[str, str], float]] = []
        for key, bucket in self._buckets.items():
            if not bucket:
                continue
            oldest = min(r.arrived_ms for r in bucket)
            deadline = oldest + self.max_wait_ms
            if now_ms >= deadline - 1e-9:
                due_keys.append((key, deadline))
        due_keys.sort(key=lambda kd: (kd[1], kd[0]))
        for key, deadline in due_keys:
            bucket = self._buckets.pop(key)
            emitted.append(self._emit_batch(key, bucket, deadline, "sla_deadline"))
        return emitted

    def flush_all(self, now_ms: Optional[float] = None) -> List[MicroBatch]:
        """Force-flush all remaining queued buckets."""
        emitted: List[MicroBatch] = []
        for key in sorted(self._buckets.keys()):
            bucket = self._buckets.pop(key)
            if not bucket:
                continue
            ts = now_ms if now_ms is not None else max(r.arrived_ms for r in bucket)
            emitted.append(self._emit_batch(key, bucket, ts, "drain"))
        return emitted

    def simulate(self, requests: Sequence[InferenceRequest]) -> CoalescingReport:
        """Simulate a stream of requests ordered by arrival time and compute telemetry."""
        self._buckets.clear()
        self._batch_counter = 0
        ordered = sorted(requests, key=lambda r: (r.arrived_ms, r.request_id))
        batches: List[MicroBatch] = []
        for req in ordered:
            batches.extend(self.submit(req))
        if ordered:
            batches.extend(self.flush_due(ordered[-1].arrived_ms + self.max_wait_ms))
        batches.extend(self.flush_all())

        all_waits = sorted(w for b in batches for w in b.wait_times_ms)
        total_reqs = len(ordered)
        compliant = sum(1 for w in all_waits if w <= self.max_wait_ms + 1e-6)
        naive_prefill = sum(r.total_tokens for r in ordered)
        eff_prefill = sum(b.effective_tokens for b in batches)
        saved = sum(b.prefix_tokens_saved for b in batches)

        return CoalescingReport(
            batches=batches,
            total_requests=total_reqs,
            avg_batch_size=(total_reqs / len(batches)) if batches else 0.0,
            p50_wait_ms=_percentile(all_waits, 0.50),
            p95_wait_ms=_percentile(all_waits, 0.95),
            max_wait_observed_ms=max(all_waits) if all_waits else 0.0,
            sla_compliance_rate=(compliant / total_reqs) if total_reqs else 1.0,
            naive_prefill_tokens=naive_prefill,
            effective_prefill_tokens=eff_prefill,
            prefix_tokens_saved=saved,
        )
