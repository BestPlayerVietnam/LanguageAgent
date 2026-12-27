"""Synthetic strings only. No corpus, credentials or external services required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.role_diagnostics import copy_status, observations
from experiments.roles.actors import SKILL_ROOT, Team, skills
from experiments.roles.audit import verify_decisions
from experiments.roles.program import (
    NAMES,
    PACKS,
    SHAPES,
    Program,
    arms,
    bindings,
    unpack_answer,
)
from experiments.roles.run import CONF, ROOT, partitions
from experiments.roles.search import assess, numeric, optimize
from experiments.roles.transport import Ledger, check_response
from languageagent.corpus import read, save
from languageagent.engine import load_loop
from languageagent.task import public


def synthetic(i):
    return {"id": f"sample-{i}", "tokens": [f"QA_CANARY_{i}", "b"], "terms": [[0, 1]]}


def context():
    return {
        "settings": read(CONF),
        "routes": {"x": {"tag": "fixture", "model": "fixture/x"}},
        "splits": {phase: [d["id"] for d in docs] for phase, docs in groups().items()},
    }


def groups():
    corpus = [synthetic(i) for i in range(22)]
    with (
        patch("experiments.roles.run.manifest"),
        patch("experiments.roles.run.split", return_value=corpus) as reader,
    ):
        g = partitions(read(CONF))
        reader.assert_called_once_with(ROOT / "data", "train", "ner")
        return g


class Formats(unittest.TestCase):
    def test_copy_positions_and_repetitions(self):
        view = {"tokens": ["x", "x", "y", "."]}
        self.assertEqual(
            unpack_answer("@@x## @@ x y ## .", "mark", view), ([(0, 1), (1, 3)], 0)
        )
        for bad in [
            "@@x## x y",
            "@@x x @@y#### .",
            "x x @@@@y .",
            "X x y .",
            "x x y . @@##",
            "@@x x y .",
            "x x y .##",
            "x x y.",
        ]:
            self.assertEqual(unpack_answer(bad, "mark", view), ([], 1))
        with self.assertRaises(ValueError):
            unpack_answer("", "mark", {"tokens": ["@@"]})

    def test_no_deduplication_or_repair(self):
        pool = [(1, 2), (0, 2)]
        self.assertEqual(
            unpack_answer('{"ids":"[0,0,1,2,-1]"}', "select", {}, pool),
            ([pool[0], pool[0], pool[1]], 2),
        )
        for bad in [
            '{"ids":"[1, 0]"}',
            '{"ids":"[true]"}',
            '{"ids":[0]}',
            '{"ids":"[01]"}',
            '{"ids":"[]","ids":"[0]"}',
            "[]",
        ]:
            self.assertEqual(unpack_answer(bad, "select", {}, pool), ([], 1))
        self.assertEqual(unpack_answer('{"ids":"[]"}', "select", {}, pool), ([], 0))

    def test_roundtrip_all_graphs_and_packs(self):
        for shape in SHAPES:
            for pack in PACKS:
                p = Program(shape, pack)
                self.assertEqual(Program.from_graph(p.graph()), p)
        with self.assertRaises(ValueError):
            Program("shell")
        with self.assertRaises(ValueError):
            Program("raw_index", "domain")
        p = Program("mark").__dict__
        self.assertEqual(len(arms({"gepa": "x", "fixed": p, "ours": p})), 12)

    def test_reject_overlap_and_noninvertible_markers(self):
        for token in ("QA_CANARY_1", "##", "two tokens"):
            corpus = [synthetic(i) for i in range(22)]
            corpus[21]["tokens"][0] = token
            with (
                patch("experiments.roles.run.manifest"),
                patch("experiments.roles.run.split", return_value=corpus),
                self.assertRaises(ValueError),
            ):
                partitions(read(CONF))

    def test_numeric_contract(self):
        d = synthetic(0)
        row = assess(d, {"id": d["id"], "output": [[0, 1], [0, 1]], "invalid": 1})
        self.assertEqual(
            numeric("ner", d, row), {"tp": 1, "fp": 2, "fn": 0, "invalid": 1, "f1": 0.5}
        )


class Diagnostics(unittest.TestCase):
    def test_invalid_copy_categories_are_descriptive(self):
        tokens = ["a", "."]
        self.assertEqual(
            copy_status("@@a##.", tokens, 1, []),
            "same_characters_different_tokenization",
        )
        self.assertEqual(
            copy_status("@@a .", tokens, 1, []), "same_tokens_invalid_markup"
        )
        self.assertEqual(copy_status("b .", tokens, 1, []), "different_characters")
        self.assertEqual(copy_status("a .", tokens, 0, []), "valid_empty")

    def test_catalog_recall_and_disjoint_failure_causes(self):
        doc = {
            "tokens": ["a", "b", "c", "d"],
            "terms": [[0, 1], [1, 2], [2, 3], [3, 4]],
        }
        steps = [
            {"kind": "mark", "output": [[0, 1]], "invalid": 0, "raw": "@@a## b c d"},
            {"kind": "select", "output": [], "invalid": 0},
            {"kind": "select", "candidates": [[0, 1], [1, 2], [2, 3]]},
        ]
        row = {
            "klan": {"phrases": [[1, 2], [2, 3]]},
            "invalid": 0,
            "decisions": steps,
            "output": [[0, 1], [1, 2]],
        }
        counts = observations(doc, row)
        self.assertEqual(counts["tp_catalog_only"], 1)
        self.assertEqual(counts["catalog_covered"], 2)
        self.assertEqual(counts["absent_from_pool"], 1)
        self.assertEqual(counts["missed_by_verifier"], 1)
        self.assertEqual(counts["tp_outside_catalog"], 1)
        self.assertEqual(
            counts["tp"] + counts["absent_from_pool"] + counts["missed_by_verifier"],
            counts["gold"],
        )


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_loop(ROOT / "modules/ouroboros")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.p = context()
        self.api = Ledger(self.root, self.p, "x", "fixture")
        with patch(
            "experiments.roles.actors.observer",
            return_value=lambda source, view: {"phrases": [[0, 1], [1, 2]]},
        ):
            self.team = Team(self.api, None)
        self.p["skills"] = {n: s["hash"] for n, s in self.team.skills.items()}
        self.view = public(groups()["application"][0], "ner")

    def test_native_skills_are_static_instructions(self):
        self.assertEqual(set(skills()), set(NAMES))
        self.assertEqual(len(NAMES), 6)
        self.assertEqual(
            set(SKILL_ROOT.rglob("*.*")), {SKILL_ROOT / n / "SKILL.md" for n in NAMES}
        )
        for n, item in self.team.skills.items():
            self.assertNotRegex(
                item["body"].casefold(),
                r"@@|##|```|например|пример:|qa_canary|\.json|\d",
            )
            self.assertIn(n, self.p["skills"])
        self.assertEqual(bindings("semantic", "off"), ())

    def test_no_labels_and_no_early_application(self):
        p = Program("specialists", "domain")
        with self.assertRaises(ValueError):
            self.team.execute(p, dict(self.view, terms=[]), "application", "a")
        with self.assertRaises(ValueError):
            self.api.ask([], "mark", "application", "a", self.view["id"], "first")
        with self.assertRaises(ValueError):
            self.api.ask([], "mark", "fit", "a", self.view["id"], "first")
        save(self.root / "frozen.json", {})
        with self.assertRaises(ValueError):
            self.api.ask([], "reflect", "edit", "a", "edit", "1")

    def test_decisions_are_isolated_and_auditable(self):
        save(self.root / "frozen.json", {})
        for shape in ("single", "replicas", "specialists", "cascade"):
            p = Program(shape, "domain")
            row = self.team.execute(p, self.view, "application", shape)
            row["arm"] = shape
            a, b, c = row["decisions"]
            self.assertEqual(
                len({s["task"] for s in (a, b, c)}), 1 if shape == "single" else 3
            )
            self.assertEqual(b["prior"] is None, shape in ("replicas", "specialists"))
            self.assertEqual(c["candidates"], [(0, 1), (1, 2)])
            events = {k: read(self.api.folder / (k + ".json")) for k in self.api.used}
            for step in row["decisions"]:
                body = events[step["event"]]["body"]["messages"][0]["content"]
                for name, skill in self.team.skills.items():
                    self.assertEqual(skill["body"] in body, name in step["skills"])
            verify_decisions(row, self.view, events, self.p, self.api.model)
            c["candidates"].pop()
            with self.assertRaises(ValueError):
                verify_decisions(row, self.view, events, self.p, self.api.model)

    def test_proposal_messages_have_no_training_content(self):
        g = groups()
        with patch("builtins.print"):
            optimize(
                self.team,
                self.root / "search",
                [g["fit"], g["inner"], g["validation"]],
                self.p["settings"],
            )
        records = [read(f) for f in self.api.folder.glob("*.json")]
        edits = [r for r in records if r["event"]["phase"] == "edit"]
        self.assertEqual(len(edits), 5)
        for e in edits:
            content = json.dumps(e["body"]["messages"])
            self.assertNotIn("QA_CANARY", content)
            self.assertNotIn("sample-", content)
            self.assertNotIn('"terms"', content)
        self.assertFalse(any(r["event"]["phase"] == "application" for r in records))

    def test_receipts_and_recovery(self):
        args = (
            [{"role": "system", "content": "QA"}, {"role": "user", "content": "x"}],
            "mark",
            "fit",
            "a",
            "sample-8",
            "first",
        )
        value, key = self.api.ask(*args)
        fresh = Ledger(self.root, self.p, "x", "fixture")
        self.assertEqual(fresh.ask(*args), (value, key))
        with self.assertRaises(ValueError):
            fresh.ask(*args)
        saved = read(self.api.folder / (key + ".json"))
        saved["response"]["raw"] = "tampered"
        with self.assertRaises(ValueError):
            check_response(saved, "fixture")
        divergent = Ledger(self.root, self.p, "x", "fixture")
        with self.assertRaises(ValueError):
            divergent.ask([], *args[1:])
