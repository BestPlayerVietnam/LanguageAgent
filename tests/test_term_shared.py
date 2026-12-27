"""Transport/control tests, never inference measurements."""
from io import BytesIO
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.term_shared import audit, hub, bench, run


class Engine:
    """Finish in reverse order, with an intermediate non-final event."""
    def __init__(self):
        self.llm_engine = self
        self.output_processor = SimpleNamespace(request_states={})
        self.n = 0
        self.running = {}

    def enqueue_chat(self, messages):
        ids = []
        for value in messages:
            self.n += 1
            self.running[str(self.n)] = value
            salted = f"{self.n}-opaque"
            self.output_processor.request_states[salted] = SimpleNamespace(external_req_id=str(self.n))
            ids.append(salted)
        return ids

    def step(self):
        key, value = self.running.popitem()
        item = SimpleNamespace(text=value, finish_reason="stop", token_ids=[1])
        return [SimpleNamespace(finished=False), SimpleNamespace(request_id=key, finished=True,
                outputs=[item], prompt_token_ids=[2])]

    def chat(self, messages):
        return [SimpleNamespace(outputs=[SimpleNamespace(text=q["regex"], finish_reason="stop",
                                                        token_ids=[1])], prompt_token_ids=[2])
                for q in messages]


def mock_args(stream, queries):
    return {"messages": queries}


def socket_fixture(path, info):
    with patch.object(hub, "arguments", mock_args):
        hub.serve(path, Engine(), info, idle=15)


class SharedTest(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "The production server runs on Linux")
    def test_local_socket_checks_identity_and_blocks_bench_controls(self):
        from multiprocessing import get_context
        info = dict(engine=dict(max_num_seqs=2), policy="intact", bench=False)
        with TemporaryDirectory() as d:
            path = Path(d)/"server.sock"
            proc = get_context("spawn").Process(target=socket_fixture, args=(path, info))
            proc.start()
            try:
                for _ in range(150):
                    if path.exists() or not proc.is_alive():
                        break
                    time.sleep(.05)
                self.assertEqual(hub.rpc(path), info)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                q = [dict(messages=["fixture"], regex="AAA")]
                with self.assertRaises(RuntimeError):
                    hub.generate(path, {}, "v3", q)
                with self.assertRaises(RuntimeError):
                    hub.generate(path, info, "v3", q, "legacy")
                self.assertEqual(hub.generate(path, info, "v3", q)[0]["output"], "AAA")
                self.assertEqual(hub.rpc(path, "stats")["finished"], 1)
            finally:
                if proc.is_alive():
                    os.kill(proc.pid, signal.SIGTERM)
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join(5)
            self.assertEqual(proc.exitcode, 0)
            self.assertFalse(path.exists())

    def test_v1_groups_keep_original_block_boundaries(self):
        self.assertEqual(run.v1_groups([3, 0, 1, 2, 76, 77, 78], 79),
                         {0: [0, 1, 2, 3], 76: [76, 77, 78]})
        with self.assertRaises(ValueError):
            run.v1_groups([2, 3, 4, 5], 79)

    def test_multi_document_deduplication_occurs_after_slicing(self):
        q = {"messages": [{"role": "user", "content": "fixture"}], "regex": "X"}
        tasks = {i: ("a", q) for i in range(36)}
        tasks.update({36: ("a", q), 37: ("b", q)})
        def fixed(path, info, stream, queries, mode):
            return [dict(output="X", finish="stop", tokens=1, prompt_tokens=4) for _ in queries]
        with TemporaryDirectory() as d, patch.object(run, "generate", side_effect=fixed) as send:
            led = run.Ledger(Path(d), "fake", {}, "v1")
            replies = led.team_batch(tasks)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(replies[0], replies[36])
            self.assertNotEqual(replies[36][0], replies[37][0])
            self.assertEqual(run.Ledger(Path(d), None, {}, "v1").team_batch(tasks), replies)

    def test_incomplete_stream_rejected(self):
        with self.assertRaises(ValueError):
            audit.check_trace({"v1": [[1]], "v2": [[2]]}, {"v1": []})
        with self.assertRaises(ValueError):
            audit.check_trace({"v1": [[1]]}, {"v1": []})

    @patch.object(hub, "arguments", mock_args)
    def test_overlap_with_reordered_replies(self):
        s = hub.Scheduler(Engine(), 2)
        jobs = [hub.Job("shared", stream, [stream+str(i) for i in range(7)])
                for stream in hub.VERSIONS]
        s.waiting.extend(jobs)
        while s.pending or s.waiting:
            s.tick()
        self.assertGreater(s.mixed_steps, 0)
        self.assertLessEqual(s.peak, 4)
        self.assertEqual(s.finished, 35)
        for j in jobs:
            self.assertTrue(j.ready.is_set())
            self.assertEqual([x["output"] for x in j.data], j.queries)

    def test_exclusive_refuses_interleaving(self):
        s = hub.Scheduler(Engine(), 2)
        s.waiting.append(hub.Job("shared", "v2", ["a"]))
        j = hub.Job("reset")
        s.exclusive(j)
        self.assertTrue(j.ready.is_set())
        self.assertIn("idle", j.error)

    def test_truncated_frame(self):
        self.assertEqual(hub.decode(BytesIO(hub.encode({"x": "тест"}))), {"x": "тест"})
        with self.assertRaises(ValueError):
            hub.decode(BytesIO(b"{}"))

    def test_input_mismatch_invalidates_speed_comparison(self):
        with self.assertRaises(ValueError):
            bench.contrast({"v2": [dict(input_hash=1, output_hash=1, output="t", finish="stop")]},
                           {"v2": [dict(input_hash=2, output_hash=1, output="t", finish="stop")]})

    def test_ledger_roundtrip_and_resume(self):
        v = dict(id="fixture", tokens=["x"]*20)
        def fixed(path, info, stream, queries, mode):
            return [dict(output="000", finish="stop", tokens=3, prompt_tokens=4) for _ in queries]
        with TemporaryDirectory() as d:
            loc = Path(d)
            with patch.object(run, "generate", side_effect=fixed) as send:
                old = run.Ledger(loc, "fake", {}, "v6")
                row = run.bank.collect(v, old.batch)
                self.assertEqual(send.call_count, 2)
                self.assertEqual([r["batch"] for r in old.records.values()], [0]*36+[1]*4)
                replay = run.Ledger(loc, None, {}, "v6")
                self.assertEqual(row, run.bank.collect(v, replay.batch))
                self.assertEqual(send.call_count, 2)
                with self.assertRaises(ValueError):
                    replay.batch("fixture", {"incorrect-key": {}})
                rec = next(iter(replay.records.values()))
                rec["regex"] = "changed"
                with self.assertRaises(ValueError):
                    run.bank.collect(v, replay.batch)

    def test_wrong_version_rejected_before_sampling(self):
        with self.assertRaises(ValueError):
            run.execute(None, "", "unknown", 0, {}, None, None, None, None)


if __name__ == "__main__":
    unittest.main()
