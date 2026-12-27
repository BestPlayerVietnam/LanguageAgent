"""No provider traffic. Run both search branches with mock completion envelopes."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from languageagent import router
from languageagent.aflow import AFlowConfig, default_aflow_path, load_aflow
from languageagent.budget import (
    GRAPH_ARMS,
    BudgetExceeded,
    load_plan,
    pilot_feasibility,
)
from languageagent.corpus import digest, read, save
from languageagent.graph_pilot import decode, pilot
from languageagent.rehearsal import pipeline
from languageagent.tool_study import program
from languageagent.workflow import load_workflow

REPO = Path(
    os.environ.get(
        "LANGUAGEAGENT_OUROBOROS",
        Path(__file__).resolve().parents[1] / "modules" / "ouroboros",
    )
)
EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "budget.example.json"


class Proposals(unittest.TestCase):
    def test_schema_rejects_ambiguous_or_executable_answers(self):
        graph = pipeline("ner", True).to_dict()
        reply = {"modification": "проверка", "workflow": graph}
        self.assertEqual(decode(json.dumps(reply)).workflow, pipeline("ner", True))
        repeated = json.dumps(reply)[:-1] + ', "modification":"второе поле"}'
        for bad in (
            repeated,
            "return " + json.dumps(reply),
            json.dumps({**reply, "code": "pass"}),
            json.dumps({**reply, "modification": " "}),
        ):
            with self.assertRaises(ValueError):
                decode(bad)
        graph["nodes"][-1]["operator"] = "la_inspect_klan"
        with self.assertRaises(ValueError):
            decode(json.dumps(reply))

    def test_aflow_cannot_borrow_gepa_call_forecast(self):
        with self.assertRaisesRegex(ValueError, "GEPA"):
            pilot_feasibility(GRAPH_ARMS, 1, 1, 1, 1)


@unittest.skipUnless(REPO.is_dir(), "Requires the pinned Ouroboros checkout")
class PairedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_workflow(REPO)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.folder = self.data / "pilot"
        self.folder.mkdir()
        records = [
            {
                "id": str(i),
                "tokens": [word, "и", "метод"],
                "terms": [[0, 1], [2, 3]],
                "relations": [[0, 2, "USAGE"]],
                "re_ok": True,
            }
            for i, word in enumerate(["обучение", "валидация", "применение"])
        ]
        save(self.data / "train.json", records)
        save(
            self.data / "manifest.json",
            {
                "splits": {
                    "train": {
                        "ids": ["0", "1", "2"],
                        "sha256": digest((self.data / "train.json").read_bytes()),
                    },
                    "val": {"ids": ["v"]},
                    "test": {"ids": ["t"]},
                }
            },
        )
        self.prompts = []
        self.bad = False

    def wire(self, path, payload):
        self.assertEqual(path, "chat/completions")
        system, user = (m["content"] for m in payload["messages"])
        if "diagnoses" in system:
            self.assertNotIn("валидация", user)
            self.assertNotIn("применение", user)
            text = json.dumps(
                {
                    "diagnoses": [
                        {
                            "case": 0,
                            "hypothesis": "test",
                            "conditions": "fixture",
                            "evidence": [[0, 0]],
                        }
                    ]
                }
            )
        elif "modification" in system:
            self.prompts.append(user)
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            verify = "Меняй только" not in system
            graph = pipeline(self.task, verify).to_dict()
            if not verify:
                graph["nodes"][0]["prompt"] += " [fixture]"
            text = (
                "{}"
                if self.bad
                else json.dumps({"modification": "пример", "workflow": graph})
            )
        elif '"answer"' in system:
            text = '{"answer":"YES"}'
        else:
            text = (
                '{"items":[[0,1]]}'
                if self.task == "ner"
                else '{"items":[[0,2,"USAGE"]]}'
            )
        return {
            "model": "mock",
            "provider": "Mock",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.000001},
            "choices": [{"finish_reason": "stop", "message": {"content": text}}],
        }

    def simulate(self, task, cap=21, diagnostic=False, upstream=None):
        self.task = task
        doc = read(EXAMPLE)
        doc["search"]["calls"] = cap
        save(self.data / "budget.json", doc)
        plan = load_plan(self.data / "budget.json", GRAPH_ARMS, 150, 0.25)
        route = {
            "model": "mock",
            "provider": "Mock",
            "params": ["response_format"],
            "tag": "mock",
        }
        with (
            patch.object(router, "require_key"),
            patch.object(router, "wire", side_effect=self.wire),
        ):
            api = router.Router(route, self.folder, 42, 150, 0.25, budget=plan)
            api.fixture = True
            return pilot(
                api,
                self.runtime,
                self.data,
                task,
                AFlowConfig(max_rounds=1, max_proposals=1, validation_repeats=1),
                train=1,
                val=1,
                application=1,
                trace_diagnosis=diagnostic,
                upstream=upstream,
            )

    def check_pair(self, task):
        result = self.simulate(task)
        self.assertEqual(result["status"], "fixture_only")
        self.assertNotIn("train_application", result)
        self.assertEqual(result["ids"], ["2"])
        self.assertEqual(len(self.prompts), 2)
        for prompt in self.prompts:
            self.assertIn("обучение", prompt)
            self.assertNotIn("валидация", prompt)
            self.assertNotIn("применение", prompt)
            self.assertNotIn("usage", prompt)
        for arm, calls in zip(GRAPH_ARMS, (5, 7), strict=True):
            self.assertNotIn("budget", result)
            billed = read(self.folder / "transport.json")["arms"][arm]
            self.assertEqual(billed["search"]["charged"]["calls"], calls)
            self.assertEqual(billed["application"]["charged"]["calls"], 1)
            history = read(self.folder / f"{arm}-history.json")
            self.assertEqual(len(history["rounds"]), 2)
            self.assertEqual(history["attempts"][0]["status"], "evaluated")
        events = [
            json.loads(s)
            for s in (self.folder / "usage.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [e["phase"] for e in events],
            [e["phase"] for e in events[:12]] + ["test"] * 2,
        )
        self.assertTrue(all(e["phase"] != "test" for e in events[:12]))
        self.assertEqual(sum(e["kind"] == "graph" for e in events), 2)

    def test_ner(self):
        self.check_pair("ner")

    def test_re(self):
        self.check_pair("re")

    def test_budget_cannot_skip_a_verification_or_open_application(self):
        with self.assertRaises(BudgetExceeded):
            self.simulate("ner", cap=6)
        failure = read(self.folder / "incomplete.json")
        self.assertEqual(failure["stage"], "search")
        self.assertEqual(failure["violation"]["arm"], "aflow_structural")
        self.assertEqual(failure["violation"]["dimension"], "calls")
        self.assertFalse((self.folder / "frozen.json").exists())
        self.assertFalse((self.folder / "predictions.jsonl").exists())

    def test_invalid_proposal_stops_before_application(self):
        self.bad = True
        with self.assertRaises(ValueError):
            self.simulate("re")
        self.assertTrue((self.folder / "incomplete.json").exists())
        self.assertFalse((self.folder / "summary.json").exists())
        self.assertFalse((self.folder / "frozen.json").exists())

    @unittest.skipUnless(
        (default_aflow_path() / "scripts").is_dir(), "Initialize AFlow"
    )
    def test_upstream_search_diagnosis_and_frozen_tool_handoff(self):
        result = self.simulate("ner", diagnostic=True, upstream=load_aflow())
        self.assertEqual(result["status"], "fixture_only")
        protocol = read(self.folder / "protocol.json")
        self.assertEqual(protocol["aflow"]["backend"], "foundationagents-aflow")
        self.assertEqual(len(self.prompts), 2)
        self.assertTrue((self.folder / "diagnoses.jsonl").stat().st_size)
        for arm in GRAPH_ARMS:
            frozen = program(
                read(self.data / "manifest.json"),
                "ner",
                [{"id": "independent"}],
                True,
                {},
                self.folder,
                arm,
            )
            self.assertIn("instruction", frozen)
            with self.assertRaises(ValueError):
                program(
                    read(self.data / "manifest.json"),
                    "ner",
                    [{"id": "2"}],
                    True,
                    {},
                    self.folder,
                    arm,
                )

    def test_diagnosed_search_is_train_only_and_billed(self):
        result = self.simulate("ner", diagnostic=True)
        self.assertNotIn("budget", result)
        self.assertEqual(len(self.prompts), 2)
        for text in self.prompts:
            self.assertEqual(json.loads(text)["diagnoses"][0]["evidence"], [[0, 0]])
        self.assertTrue((self.folder / "diagnoses.jsonl").is_file())
        for arm, calls in zip(GRAPH_ARMS, (6, 8), strict=True):
            self.assertEqual(
                read(self.folder / "transport.json")["arms"][arm]["search"]["charged"][
                    "calls"
                ],
                calls,
            )
