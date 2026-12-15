import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from languageagent.engine import Engine
from languageagent.optimize import gepa_search
from languageagent.report import paired_effects, projected_usd, summary, write_table
from languageagent.task import score


class Protocol(unittest.TestCase):
    def test_one_stage_search_uses_ouroboros(self):
        events = []

        class Client:
            model = "fixture"

            def call(self, messages, arm, phase, uid, kind):
                events.append(kind)
                return ("Test instruction" if kind == "reflect" else '{"items":[]}'), {}

        def loop(messages, send, model):
            events.append("ouroboros")
            return send(messages)[0]

        doc = {"tokens": ["Текст"], "id": "tr", "terms": [[0, 1]]}
        with TemporaryDirectory() as temp:
            engine = Engine(Client(), loop, "ner", Path(temp))
            plan = gepa_search(engine, [doc], [dict(doc, id="v")], 42, 2, "ouro_gepa")
            self.assertNotIn("verifier", plan)
            self.assertNotIn("verify", events)
            self.assertGreater(events.count("extract"), 0)
            self.assertEqual(events.count("extract"), events.count("ouroboros"))
            history = json.loads(
                (Path(temp) / "search.jsonl").read_text(encoding="utf8")
            )
            self.assertEqual(history["modules"], [["instruction"], ["instruction"]])

    def test_paired_comparison_cost_and_table(self):
        t = [(0, 1)]
        ok, missed = score(t, t), score(t, [])

        def row(uid, value):
            return {"id": uid, "score": value, "before": value, "invalid": 0}

        rows = {
            "ours": [row("a", ok), row("b", ok)],
            "extract_only": [row("b", missed), row("a", ok)],
        }

        def event(arm, phase, cost):
            return {
                "arm": arm,
                "phase": phase,
                "cost": cost,
                "prompt": 2,
                "completion": 3,
                "elapsed": 1,
                "finish": "stop",
            }

        usage = [event(a, "test", 0.1) for a in rows for _ in range(2)]
        usage.extend([event("ours", "test", 0.2), event("ours", "train", 0.5)])
        scores = summary(rows, usage)
        costs = scores["ours"]["costs"]
        self.assertAlmostEqual(costs["total_usd"], 0.9)
        self.assertAlmostEqual(projected_usd(costs, 20), 4.5)
        self.assertAlmostEqual(projected_usd(costs, 0), 0.5)
        changes = paired_effects(rows, scores)
        self.assertAlmostEqual(changes[0]["delta_micro_f1"], 1 / 3)
        self.assertAlmostEqual(changes[0]["delta_apply_usd_per_document"], 0.1)
        self.assertAlmostEqual(changes[0]["delta_search_usd"], 0.5)
        with TemporaryDirectory() as tmp:
            write_table(
                Path(tmp),
                {
                    "task": "ner",
                    "ids": ["a", "b"],
                    "seed": 42,
                    "model": "mock",
                    "tag": "x",
                    "scores": scores,
                    "comparisons": changes,
                },
            )
            self.assertIn(
                "+0.3333", (Path(tmp) / "results.md").read_text(encoding="utf8")
            )
        scores["ours"]["f1"] = None
        self.assertIsNone(paired_effects(rows, scores)[0]["delta_micro_f1"])

    def test_no_pairing_of_unmatched_or_duplicate_ids(self):
        for ids in (["a", "a"], ["b", "c"], []):
            with self.assertRaisesRegex(ValueError, "unique"):
                paired_effects(
                    {
                        "ours": [{"id": "a"}, {"id": "b"}],
                        "ouro_gepa": [{"id": i} for i in ids],
                    },
                    {"ours": {}, "ouro_gepa": {}},
                )

    def test_guard_catches_an_impossible_recall_increase(self):
        t = [(0, 1)]
        rows = {"ours": [{"score": score(t, t), "before": score(t, []), "invalid": 0}]}
        usage = [
            {
                "arm": "ours",
                "phase": "test",
                "cost": 0,
                "prompt": 2,
                "completion": 2,
                "elapsed": 0,
                "finish": "stop",
            }
        ]
        with self.assertRaisesRegex(ValueError, "remove candidates"):
            summary(rows, usage)
