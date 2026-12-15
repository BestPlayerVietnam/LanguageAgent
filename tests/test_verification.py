import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from languageagent.engine import Engine
from languageagent.optimize import base, gepa_search
from languageagent.report import summary
from languageagent.verification import decision, question

DOC = {
    "tokens": ["Сеть", "и", "сеть"],
    "id": "doc",
    "terms": [[0, 1], [2, 3]],
    "relations": [[0, 2, "COMPARE"]],
}


class Answers:
    model = "fixture"

    def __init__(self):
        self.seen = []

    def call(self, msg, arm, phase, uid, kind):
        self.seen.append((kind, msg, uid))
        if kind == "verify":
            item = json.loads(msg[1]["content"])
            return json.dumps({"answer": "YES" if item.get("start") == 2 else "NO"}), {}
        if kind == "reflect":
            return "Новая инструкция", {}
        return '{"items":[[0,1],[2,3]]}', {}


class Verification(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.api = Answers()
        self.runner = Engine(
            self.api, lambda m, s, _: s(m)[0], "ner", Path(folder.name)
        )

    def test_one_question_per_occurrence(self):
        plan = base("ner", True)
        row = self.runner.evaluate("ours", "test", plan, [DOC])[0]
        self.assertEqual(
            [k for k, _, _ in self.api.seen], ["extract", "verify", "verify"]
        )
        self.assertEqual(row["output"], [(2, 3)])
        self.assertEqual(row["before"]["tp"], 2)
        self.assertEqual(row["score"]["tp"], 1)
        self.assertTrue(all(len(m) == 2 for _, m, _ in self.api.seen))
        self.assertNotIn("expected", str(self.api.seen))

    def test_verify_effect_uses_count_differences_for_duplicates(self):
        from languageagent.task import score

        terms = [(0, 1), (2, 3)]
        row = {
            "before": score(terms, [(0, 1), (0, 1), (2, 3)], 1),
            "score": score(terms, [(0, 1)], 1),
            "invalid": 1,
            "checks": [{"keep": False}, {"keep": True}, {"keep": False}],
        }
        usage = [
            {
                "arm": "ours",
                "phase": "test",
                "prompt": 8,
                "completion": 2,
                "cost": 0,
                "finish": "stop",
                "elapsed": 1,
            }
        ]
        stats = summary({"ours": [row]}, usage)["ours"]
        self.assertEqual(
            (stats["lost_tp"], stats["removed_fp"], stats["rejected"]), (1, 1, 2)
        )

    def test_unchanged_verifier_in_matched_control(self):
        plan = gepa_search(
            self.runner, [DOC], [dict(DOC, id="val")], 42, 2, "extract_only"
        )
        log = json.loads(
            (self.runner.folder / "search.jsonl").read_text(encoding="utf8")
        )
        self.assertEqual(log["modules"], [["instruction"], ["instruction"]])
        self.assertEqual(plan["verifier"], base("ner", True)["verifier"])

    def test_no_verification_in_control(self):
        self.runner.evaluate("ouroboros", "test", base("ner"), [DOC])
        self.assertEqual(len(self.api.seen), 1)

    def test_bad_verdict_does_not_become_a_label(self):
        for value in ["{}", '{"answer":true}', '{"answer":"Maybe"}', "yes"]:
            with self.assertRaises(ValueError):
                decision(value)

    def test_relation_query_does_not_disclose_labels(self):
        q = question("re", DOC, (2, 0, "TOOL"), "проверить")
        obj = json.loads(q[-1]["content"])
        self.assertEqual(obj["head"], [2, 3])
        self.assertEqual(obj["tail"], [0, 1])
        self.assertEqual(obj["relation"], "TOOL")
        self.assertNotIn("relations", obj)

    def test_published_gepa_selects_both_modules(self):
        val = dict(DOC, id="val")
        plan = gepa_search(self.runner, [DOC], [val], 42, 2, "ours")
        log = json.loads(
            (self.runner.folder / "search.jsonl").read_text(encoding="utf8")
        )
        self.assertEqual(log["modules"], [["instruction"], ["verifier"]])
        self.assertIn("verifier", plan)
        self.assertTrue(
            all("val" not in str(m) for k, m, _ in self.api.seen if k == "reflect")
        )

    def test_val_cannot_overlap_train(self):
        with self.assertRaises(ValueError):
            gepa_search(self.runner, [DOC], [DOC], 42, 2, "ours")
