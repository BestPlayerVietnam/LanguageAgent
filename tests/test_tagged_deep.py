"""Deep-search invariants using synthetic inputs only."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.roles.program import Program
from experiments.tagged.deep import SearchJournal, optimize
from experiments.tagged.study import SETTINGS, groups
from experiments.tagged.team import GRAPHS, Team, conditions
from languageagent.corpus import read
from languageagent.engine import load_loop
from languageagent.task import public
from languageagent.term_experiment import ROOT


class AlignedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = staticmethod(load_loop(ROOT / "modules/ouroboros"))

    def setUp(self):
        self.cfg = read(SETTINGS)
        n = self.cfg["skip"] + sum(
            self.cfg[x] for x in ("fit", "inner", "validation", "application")
        )
        train = [
            {
                "id": f"synthetic-{i}",
                "tokens": [f"QA_ONLY_{i}", "b", "a"],
                "terms": [[0, 1]],
            }
            for i in range(n)
        ]
        with (
            patch("experiments.tagged.study.manifest"),
            patch("experiments.tagged.study.split", return_value=train) as reader,
        ):
            self.parts = groups(self.cfg)
            reader.assert_called_once_with(ROOT / "data", "train", "ner")
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        p = {
            "mode": "fixture",
            "routes": {"x": {"model": "fixture/x", "tag": "fixture"}},
            "settings": self.cfg,
        }
        self.journal = SearchJournal(self.root, p, "x", self.loop)
        self.team = Team(self.journal, {d["id"]: [[0, 2], [0, 1]] for d in train})

    def test_all_shapes_preserve_budget_and_mask(self):
        d = self.parts["application"][0]
        v = public(d, "ner")
        for shape in GRAPHS:
            program = Program(shape, "domain")
            for mask in [False, True]:
                row = self.team.run(program, v, "application", shape + str(mask), mask)
                a, b, c = row["decisions"]
                self.assertEqual(len({s["task"] for s in (a, b, c)}), 3)
                self.assertEqual(
                    b["earlier"], [a["event"]] if shape == "cascade" else []
                )
                self.assertEqual(c["earlier"], [a["event"], b["event"]])
                for step in (a, b, c):
                    rec = read(self.root / "events/x" / (step["event"] + ".json"))
                    user = rec["body"]["messages"][1]["content"]
                    if step is a:
                        self.assertNotIn("KLAN", user)
                    else:
                        self.assertIn("0-0 0-0" if mask else "1-2 1-1", user)
                    self.assertEqual(json.loads(rec["response"]["raw"]), "1 O 2 O 3 O")
        with self.assertRaises(ValueError):
            self.team.run(Program("mark"), v, "application", "mark")
        with self.assertRaises(ValueError):
            self.team.run(Program("replicas"), d, "application", "labels")

    def test_deep_edits_have_numeric_feedback_only(self):
        cfg = {**self.cfg, "gepa_edits": 2, "aflow_edits": 3}
        with patch("builtins.print"):
            learned = optimize(
                self.team,
                self.root / "search",
                [self.parts[g][:1] for g in ("fit", "inner", "validation")],
                cfg,
            )
        self.assertEqual(len(conditions(learned)), 7)
        records = [read(f) for f in (self.root / "events/x").glob("*.json")]
        edits = [r for r in records if r["event"]["phase"] == "edit"]
        self.assertEqual(len(edits), 8)
        self.assertNotIn("QA_ONLY_", json.dumps(edits))
        self.assertNotIn("synthetic-", json.dumps(edits))
        self.assertFalse(any(r["event"]["phase"] == "application" for r in records))

    def test_parallel_documents_match_sequential_inputs(self):
        def requests(folder, workers):
            p = {
                "mode": "fixture",
                "routes": {"x": {"model": "fixture/x", "tag": "fixture"}},
                "settings": self.cfg,
                "document_workers": workers,
            }
            api = SearchJournal(folder, p, "x", self.loop)
            team = Team(api, self.team.hints)
            docs = self.parts["fit"][:3]
            programs = api.ordered(
                lambda d: team.run(
                    Program("specialists", "domain"), public(d, "ner"), "fit", "control"
                ),
                docs,
            )
            self.assertEqual([r["id"] for r in programs], [d["id"] for d in docs])
            return {
                key: read(folder / "events/x" / (key + ".json"))["body"]
                for key in api.used
            }

        sequential = requests(self.root / "sequential", 1)
        self.assertEqual(len(sequential), 9)
        self.assertEqual(requests(self.root / "parallel", 3), sequential)

    def test_fixed_graph_must_remain_fixed(self):
        learned = {
            "gepa": "u",
            "ours": Program("specialists").__dict__,
            "fixed": Program("cascade").__dict__,
        }
        with self.assertRaises(ValueError):
            conditions(learned)
        learned["fixed"] = Program("replicas").__dict__
        learned["ours"] = Program("mark").__dict__
        with self.assertRaises(ValueError):
            conditions(learned)
