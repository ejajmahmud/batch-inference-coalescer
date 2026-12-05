"""CLI for Batch Inference Coalescer."""
import argparse
import json
from typing import List, Optional
from .core import BatchCoalescer, CoalescerError, InferenceRequest


def _default_requests() -> List[InferenceRequest]:
    return [
        InferenceRequest("r1", "llm-70b", "agent-sys-v2", 512, 64, 0.0),
        InferenceRequest("r2", "llm-70b", "agent-sys-v2", 512, 96, 3.5),
        InferenceRequest("r3", "llm-70b", "agent-sys-v2", 512, 48, 8.0),
        InferenceRequest("r4", "llm-8b", "coder-sys-v1", 256, 120, 10.0),
        InferenceRequest("r5", "llm-70b", "agent-sys-v2", 512, 80, 14.0),
        InferenceRequest("r6", "llm-8b", "coder-sys-v1", 256, 70, 22.0),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Coalesce concurrent LLM requests into prefix-sharing micro-batches"
    )
    parser.add_argument("--requests-file", help="Path to JSON file of inference requests")
    parser.add_argument("--max-wait-ms", type=float, default=15.0, help="Max queue wait SLA in ms")
    parser.add_argument("--max-batch-size", type=int, default=4, help="Maximum requests per micro-batch")
    args = parser.parse_args(argv)

    if args.requests_file:
        with open(args.requests_file, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        requests = [
            InferenceRequest(
                request_id=item["request_id"],
                model_route=item["model_route"],
                prefix_key=item["prefix_key"],
                prefix_tokens=int(item["prefix_tokens"]),
                suffix_tokens=int(item["suffix_tokens"]),
                arrived_ms=float(item["arrived_ms"]),
            )
            for item in raw
        ]
    else:
        requests = _default_requests()

    try:
        coalescer = BatchCoalescer(
            max_batch_size=args.max_batch_size,
            max_wait_ms=args.max_wait_ms,
        )
        report = coalescer.simulate(requests)
    except (CoalescerError, KeyError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "total_requests": report.total_requests,
                "batch_count": len(report.batches),
                "avg_batch_size": round(report.avg_batch_size, 3),
                "p95_wait_ms": round(report.p95_wait_ms, 3),
                "sla_compliance_rate": round(report.sla_compliance_rate, 4),
                "prefix_tokens_saved": report.prefix_tokens_saved,
                "batches": [
                    {
                        "batch_id": b.batch_id,
                        "route": b.model_route,
                        "prefix_key": b.prefix_key,
                        "trigger": b.trigger_reason,
                        "size": len(b.requests),
                        "saved_tokens": b.prefix_tokens_saved,
                    }
                    for b in report.batches
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
