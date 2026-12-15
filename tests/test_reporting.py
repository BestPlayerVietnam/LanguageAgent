import tempfile
import unittest
from pathlib import Path

from languageagent.report import summary, write_table
from languageagent.task import score


class Reporting(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "ours": [
                {
                    "score": score([(0, 1)], [(0, 1)]),
                    "invalid": 0,
                    "checks": [{"keep": True}, {"keep": False}],
                }
            ]
        }
        self.usage = [
            {
                "arm": "ours",
                "phase": phase,
                "elapsed": i,
                "prompt": 20,
                "completion": 5,
                "cost": i * 0.001,
                "finish": "stop",
            }
            for i, phase in enumerate(["val", "train", "test", "test"], start=1)
        ]

    def test_costs_and_markdown(self):
        scores = summary(self.rows, self.usage)
        self.assertAlmostEqual(scores["ours"]["costs"]["search"]["usd"], 0.003)
        self.assertAlmostEqual(scores["ours"]["costs"]["apply"]["usd"], 0.007)
        self.assertEqual(scores["ours"]["costs"]["apply"]["p95_s"], 4)
        self.assertEqual(scores["ours"]["verified"], 2)
        self.assertEqual(scores["ours"]["rejected"], 1)
        with tempfile.TemporaryDirectory() as d:
            write_table(
                Path(d),
                {
                    "task": "ner",
                    "ids": ["x"],
                    "seed": 1,
                    "model": "mock",
                    "tag": "fixture",
                    "scores": scores,
                },
            )
            t = (Path(d) / "results.md").read_text(encoding="utf8")
            self.assertIn("1.0000", t)
            self.assertIn("0.007000", t)

    def test_missing_prediction_cost_is_not_zero(self):
        with self.assertRaises(ValueError):
            summary(self.rows, self.usage[:2])
