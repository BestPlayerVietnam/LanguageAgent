import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from languageagent.corpus import parse_bio, save, split
from languageagent.optimize import base
from languageagent.router import MODEL, TAG, Router
from languageagent.task import diagnose, gold, micro, parse, prompt, public, score

DOC = {
    "id": "dev",
    "tokens": ["Сети", "связи", ",", "сети", "связи"],
    "terms": [[0, 2], [3, 5]],
    "relations": [[3, 0, "USAGE"]],
}
ROUTE = {
    "model": MODEL,
    "tag": TAG,
    "provider": "DeepInfra",
    "params": ["seed", "reasoning", "response_format"],
}


class Rules(unittest.TestCase):
    def test_repeated_spans(self):
        tags = ["B-TERM", "I-TERM", "O", "B-TERM", "I-TERM"]
        rows = [
            {"id": str(i), "token": w, "tag": tags[i]}
            for i, w in enumerate(DOC["tokens"])
        ]
        self.assertEqual(parse_bio(rows)[1], DOC["terms"])
        rows[1]["tag"] = ""
        with self.assertRaises(ValueError):
            parse_bio(rows)

    def test_orphan_bio(self):
        with self.assertRaises(ValueError):
            parse_bio([{"token": "термин", "id": "0", "tag": "I-TERM"}])

    def test_no_gold(self):
        view = public(DOC, "ner")
        self.assertEqual(set(view), {"id", "tokens"})
        self.assertNotIn("relations", public(DOC, "re"))
        self.assertNotIn("USAGE", str(prompt(view, "ner", base("ner"))))

    def test_invalid_indices(self):
        view = public(DOC, "ner")
        vals, err = parse(
            '{"items":[[0,2],[true,3],[-1,3],[0,7],[0,0]]}', view, "ner", "span"
        )
        self.assertEqual((vals, err), ([(0, 2)], 4))
        self.assertEqual(parse("bad", view, "ner", "span"), ([], 1))
        self.assertEqual(
            parse('{"items":[[3,2]]}', view, "ner", "length"), ([(3, 5)], 0)
        )

    def test_duplicate(self):
        result = score(gold(DOC, "ner"), [(0, 2), (0, 2)])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))

    def test_micro(self):
        rows = [
            {"score": score([(1, 2)], [(1, 2)])},
            {"score": score([(1, 2), (2, 3)], [])},
        ]
        self.assertEqual(micro(rows)["f1"], 0.5)
        self.assertIsNone(score([], [])["f1"])

    def test_directed(self):
        pred, err = parse(
            '{"items":[[0,3,"USAGE"],[4,0,"TOOL"]]}', public(DOC, "re"), "re", "span"
        )
        self.assertEqual(err, 1)
        self.assertEqual(score(gold(DOC, "re"), pred)["tp"], 0)
        self.assertEqual(
            diagnose(gold(DOC, "re"), pred, err),
            {"missing": [(3, 0, "USAGE")], "extra": [(0, 3, "USAGE")], "invalid": 1},
        )

    def test_symmetric(self):
        pred, _ = parse('{"items":[[3,0,"SYNONYMS"]]}', public(DOC, "re"), "re", "span")
        self.assertEqual(pred, [(0, 3, "SYNONYMS")])

    def test_overlap_and_miss(self):
        self.assertEqual(
            diagnose(gold(DOC, "ner"), [(0, 1)], 0),
            {"missing": [(0, 2), (3, 5)], "extra": [(0, 1)], "invalid": 0},
        )

    def test_ambiguous_overlap_has_no_arbitrary_pairing(self):
        terms = [(0, 2), (3, 5)]
        predictions = [(0, 5), (3, 5), (3, 5)]
        result = diagnose(terms, predictions, 0)
        self.assertEqual(result, diagnose(terms[::-1], predictions[::-1], 0))
        self.assertEqual(result["extra"], [(0, 5), (3, 5)])
        self.assertEqual(result["missing"], [(0, 2)])

    def test_no_split_leak(self):
        with tempfile.TemporaryDirectory() as d:
            save(
                Path(d) / "manifest.json",
                {"splits": {s: {"ids": ["a"]} for s in ("train", "val", "test")}},
            )
            with self.assertRaises(ValueError):
                split(Path(d), "train", "ner")


@patch.dict("os.environ", {"OPENROUTER_API_KEY": "dummy-for-unit-test"})
class Transport(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.folder = Path(self.d.name)

    @patch("languageagent.router.wire")
    def test_locked_route(self, wire):
        wire.return_value = {
            "model": MODEL,
            "provider": "DeepInfra",
            "usage": {"cost": 0.001, "prompt_tokens": 100, "completion_tokens": 10},
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"items":[]}'}}
            ],
        }
        r = Router(ROUTE, self.folder, 42, 1, 0.1)
        r.call([], "llm", "test", "1")
        self.assertEqual(r.calls, 1)
        payload = wire.call_args.args[1]
        self.assertEqual(payload["provider"]["only"], [TAG])
        self.assertFalse(payload["provider"]["allow_fallbacks"])
        self.assertNotIn(
            "dummy-for-unit-test", (self.folder / "usage.jsonl").read_text()
        )
        with self.assertRaises(RuntimeError):
            r.call([], "llm", "test", "2")
        self.assertEqual(wire.call_count, 1)

    @patch("languageagent.router.wire")
    def test_reject_budget_before_call(self, wire):
        with self.assertRaises(RuntimeError):
            Router(ROUTE, self.folder, 42, 3, 0.0000001).call([], "llm", "test", "1")
        wire.assert_not_called()

    @patch("languageagent.router.wire", return_value={"http_error": 403})
    def test_no_retry_on_policy_or_billing(self, wire):
        with self.assertRaisesRegex(RuntimeError, "403"):
            Router(ROUTE, self.folder, 42, 3, 0.1).call([], "llm", "test", "1")
        self.assertEqual(wire.call_count, 1)


if __name__ == "__main__":
    unittest.main()
