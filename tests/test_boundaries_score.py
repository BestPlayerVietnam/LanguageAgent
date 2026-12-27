"""Hand-computed audit fixtures only. No model or corpus is accessed."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from experiments import boundaries as b
from experiments import boundaries_score as score
from experiments.ascend_boundaries import write, Runner


class Fixture(Runner):
    def batch(self, requests):
        result = {}
        for tag, (uid, q) in requests.items():
            ref = b.digest([uid, q])
            if ref not in self.answers:
                key = q["regex"].split('"')[1]
                values = {"tags": "1 B 2 O", "query": "1:1", "spans": "1:1-1"}
                rec = dict(q, id=uid, output=json.dumps({key: values[key]}, separators=(",", ":")),
                           finish="stop", prompt_tokens=4, tokens=3)
                write(self.path / "raw" / (ref + ".json"), rec)
                self.answers[ref] = rec
            result[tag] = ref, self.answers[ref]
        return result


class ScoreTest(unittest.TestCase):
    def test_denominators_for_failures_and_valid_pairs(self):
        rows = [dict(pred={k: [[0, 1]] for k in b.ARMS}, failed={}, sets={}) for _ in range(2)]
        rows[0]["pred"]["random"] = [[0, 2]]
        del rows[1]["pred"]["chosen"]
        rows[1]["failed"]["chosen"] = "format"
        gold = [{"terms": [[0, 1]]}] * 2
        w = np.array([[1, 1], [2, 0], [0, 2]])
        result = score.metrics(rows, gold, w)
        chosen = result["scores"]["chosen"]
        self.assertEqual((chosen["tp"], chosen["fp"], chosen["fn"], chosen["failed"]), (1, 0, 1, 1))
        pair = result["pairs"]["chosen-random"]
        self.assertAlmostEqual(pair["delta"], 200 / 3 - 50)
        self.assertEqual((pair["valid"], pair["gains"], pair["losses"]), (1, 1, 0))
        self.assertEqual(pair["valid_delta"], 100)
        np.testing.assert_allclose(pair["ci95"], [-100 + 0.05 * (100 + 200 / 3 - 50), 100 - 0.05 * (150 - 200 / 3)])
        json.dumps(result, allow_nan=False)

    def test_replay_deduplication_and_tamper_detection(self):
        view = {"id": "test", "tokens": ["a", "b"]}
        cache = {"test": {"spans": [[0, 2]]}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixture"
            files = ("experiments/ascend_boundaries.py", "experiments/boundaries.py",
                     "experiments/term_tools.py", "docs/ascend-boundaries.md")
            write(path / "protocol.json", dict(
                code={f: sha256(Path(f).read_bytes()).hexdigest() for f in files},
                name=path.name, engine=score.ENGINE, inputs=[score.VIEW_SHA, score.CACHE_SHA],
                seed=42, temperature=0, thinking=False, manifest="synthetic", device=0, packages={}))
            run = Fixture(path, None)
            run.run_group([view], cache, 0)
            write(path / "complete.json", {"n": 1, "calls": len(run.answers)})
            data, counts = score.audit(path, [view], cache)
            self.assertEqual(counts["unique_calls"], 5)
            self.assertEqual(counts["tokens"], 15)
            self.assertEqual(data[0]["refs"]["random"], data[0]["refs"]["chosen"])
            with self.assertRaises(AssertionError):
                score.audit(path, [view], {"test": {"spans": [[0, 1]]}})
            filename = path / "rows" / "000.json"
            data[0]["pred"]["review"] = [[0, 2]]
            filename.write_text(json.dumps(data[0]), encoding="utf-8")
            with self.assertRaises(AssertionError):
                score.audit(path, [view], cache)
