import contextlib
import io
import json
import os
import tempfile
import unittest
from batch_inference_coalescer import (
    BatchCoalescer,
    CoalescerError,
    InferenceRequest,
)
from batch_inference_coalescer.cli import main


class TestBatchInferenceCoalescer(unittest.TestCase):
    def test_coalesces_shared_prefix_and_respects_sla(self):
        coalescer = BatchCoalescer(max_batch_size=4, max_batch_tokens=4096, max_wait_ms=10.0)
        reqs = [
            InferenceRequest("r1", "m1", "sysA", 300, 50, 0.0),
            InferenceRequest("r2", "m1", "sysA", 300, 60, 4.0),
            InferenceRequest("r3", "m1", "sysA", 300, 70, 25.0),
        ]
        rep = coalescer.simulate(reqs)
        self.assertEqual(len(rep.batches), 2)
        self.assertEqual(rep.batches[0].trigger_reason, "sla_deadline")
        self.assertEqual(rep.batches[0].dispatched_ms, 10.0)
        self.assertEqual(rep.sla_compliance_rate, 1.0)
        self.assertEqual(rep.prefix_tokens_saved, 300)

    def test_flushes_immediately_on_batch_size_and_token_limit(self):
        coalescer = BatchCoalescer(max_batch_size=2, max_batch_tokens=500, max_wait_ms=100.0)
        b1 = coalescer.submit(InferenceRequest("1", "m", "p", 200, 100, 0.0))
        self.assertEqual(b1, [])
        b2 = coalescer.submit(InferenceRequest("2", "m", "p", 200, 100, 1.0))
        self.assertEqual(len(b2), 1)
        self.assertEqual(b2[0].trigger_reason, "batch_size_full")

        # Next pair splits due to token budget overflow
        coalescer.submit(InferenceRequest("3", "m", "p", 200, 200, 2.0))
        b3 = coalescer.submit(InferenceRequest("4", "m", "p", 200, 200, 3.0))
        self.assertEqual(len(b3), 1)
        self.assertEqual(b3[0].trigger_reason, "token_budget_full")

    def test_from_text_prefix_hashes_deterministically(self):
        r1 = InferenceRequest.from_text_prefix("a", "m", "You are helpful.", 100, 20, 0.0)
        r2 = InferenceRequest.from_text_prefix("b", "m", "You are helpful.", 100, 30, 1.0)
        r3 = InferenceRequest.from_text_prefix("c", "m", "Different prompt.", 100, 30, 1.0)
        self.assertEqual(r1.prefix_key, r2.prefix_key)
        self.assertNotEqual(r1.prefix_key, r3.prefix_key)

    def test_empty_requests_and_invalid_config(self):
        rep = BatchCoalescer().simulate([])
        self.assertEqual(rep.total_requests, 0)
        self.assertEqual(rep.sla_compliance_rate, 1.0)
        with self.assertRaises(CoalescerError):
            BatchCoalescer(max_batch_size=0)
        with self.assertRaises(CoalescerError):
            BatchCoalescer(max_wait_ms=-1.0)

    def test_cli_default_and_requests_file(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["sla_compliance_rate"], 1.0)
        self.assertGreater(out["prefix_tokens_saved"], 0)

        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(
                    [
                        {
                            "request_id": "x1",
                            "model_route": "r",
                            "prefix_key": "k",
                            "prefix_tokens": 100,
                            "suffix_tokens": 20,
                            "arrived_ms": 0.0,
                        },
                        {
                            "request_id": "x2",
                            "model_route": "r",
                            "prefix_key": "k",
                            "prefix_tokens": 100,
                            "suffix_tokens": 30,
                            "arrived_ms": 2.0,
                        },
                    ],
                    fh,
                )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--requests-file", path, "--max-wait-ms", "10"])
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertEqual(out2["prefix_tokens_saved"], 100)
        finally:
            os.unlink(path)

    def test_zero_wait_sla_and_cli_help(self):
        coalescer = BatchCoalescer(max_batch_size=4, max_wait_ms=0.0)
        b1 = coalescer.submit(InferenceRequest("a", "m", "p", 50, 10, 1.0))
        self.assertEqual(len(b1), 1)
        self.assertEqual(b1[0].trigger_reason, "zero_wait_sla")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                main(["--help"])
        self.assertEqual(cm.exception.code, 0)
