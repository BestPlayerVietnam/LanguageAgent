import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from languageagent.budget import TOOL_ARMS, load_plan
from languageagent.corpus import digest, read, save
from languageagent.evidence import SOURCES, Examples, bm25, parse_route
from languageagent.optimize import base
from languageagent.rehearsal import pipeline
from languageagent.revision import consensus, diagnose, review
from languageagent.task import score
from languageagent.tool_study import (
    DIRECT,
    HIDDEN,
    ROUTED,
    VISIBLE,
    configurations,
    contrast,
    evaluate,
    main,
    portfolio,
    program,
    receipts,
    summary,
)
from languageagent.workflow import WorkflowGraph, load_workflow

OURO = Path(
    os.environ.get(
        "LANGUAGEAGENT_OUROBOROS",
        Path(__file__).resolve().parents[1] / "modules" / "ouroboros",
    )
)
DOC = {
    "id": "d",
    "tokens": ["Санкт-Петербург", "и", "Москва"],
    "terms": [[0, 1], [2, 3]],
}
SOURCE = "russian_entities"


def scored(items, invalid=0):
    target = [tuple(x) for x in DOC["terms"]]
    return {
        "id": "d",
        "reference": target,
        "score": score(target, items, invalid),
        "invalid": invalid,
        "output": items,
    }


class TestControls(unittest.TestCase):
    def test_schema(self):
        graphs = configurations(base("ner", True), SOURCE, list(SOURCES))
        for graph in graphs.values():
            self.assertEqual(
                WorkflowGraph.from_dict(json.loads(json.dumps(graph.as_dict()))), graph
            )
        for bad in (("run_shell",), (SOURCE, SOURCE), ["examples"]):
            with self.assertRaises(ValueError):
                WorkflowGraph(sources=bad)
        with self.assertRaises(ValueError):
            WorkflowGraph(routed=True)
        edited = graphs[ROUTED].as_dict()
        edited["nodes"][1]["if_route"] = "none"
        with self.assertRaises(ValueError):
            WorkflowGraph.from_dict(edited)

    def test_decision(self):
        for raw in [
            '{"route":"none","route":"none"}',
            '{"route":"shell"}',
            '{"route":"none","x":2}',
            "null",
            "[]",
            '{"route":{}}',
            '[["route","none"]]',
        ]:
            self.assertEqual(parse_route(raw, SOURCES), ("none", False))
        self.assertEqual(parse_route('{"route":"none"}', SOURCES), ("none", True))

    def test_disjoint_examples(self):
        docs = [
            DOC,
            {**DOC, "id": "copy"},
            {**DOC, "tokens": ["x"], "id": "near", "source_doc_id": "d"},
            {**DOC, "id": "other", "tokens": ["a", "b", "c"]},
        ]
        with patch("languageagent.evidence.split", return_value=docs) as split:
            index = Examples("data", "ner", 1)
            split.assert_called_once_with(Path("data"), "train", "ner")
            self.assertEqual(index(DOC)[0]["input"]["id"], "other")
            self.assertNotIn("terms", index(DOC)[0]["input"])
            with self.assertRaises(ValueError):
                Examples("data", "ner", 1, exclude=[docs[-1]])(DOC)
            with self.assertRaises(ValueError):
                Examples("data", "ner", 2)(DOC)

    def test_ranking(self):
        docs = [{"id": "a", "tokens": ["A", "a"]}, {"id": "z", "tokens": ["Z", "Z"]}]
        self.assertEqual(bm25(["z"], docs)[0][0]["id"], "z")
        self.assertEqual(bm25(["a", "a"], docs)[0][1], 2 * bm25(["a"], docs)[0][1])
        self.assertEqual(bm25(["none"], docs[::-1])[0][0]["id"], "a")

    def test_counts(self):
        a = scored([(0, 1), (0, 1), (1, 2)], 1)
        b = scored([(2, 3), (0, 1)])
        change = contrast([a], [b])
        self.assertEqual(
            (change["added_tp"], change["removed_fp"], change["changed_docs"]),
            (1, 3, 1),
        )
        self.assertGreater(change["delta_micro_f1"], 0)
        self.assertEqual(contrast([b], [a])["added_fp"], 3)
        self.assertIsNone(
            contrast([dict(a, score=score([], []))], [b])["delta_micro_f1"]
        )
        with self.assertRaises(ValueError):
            contrast([a], [dict(b, id="z")])

    def test_pareto(self):
        a, b = scored([]), scored([(0, 1)])
        rows = {"a": [a], "b": [b], "c": [b], "d": [b]}
        costs = {"a": "0.01", "b": "0.02", "c": "0.02", "d": "0.03"}
        result = portfolio(rows, costs, "0.02")
        self.assertEqual(result["frontier"], ["a", "b", "c"])
        self.assertEqual(result["selected"], ["b", "c"])
        self.assertEqual(portfolio(rows, costs, "0.01")["selected"], ["a"])
        self.assertEqual(portfolio(rows, costs, 0)["selected"], [])
        with self.assertRaises(ValueError):
            portfolio({**rows, "b": []}, costs, 0)

    def test_budget(self):
        plan = load_plan(Path("configs/tool-pilot.json"), TOOL_ARMS, 150, "0.25")
        self.assertEqual(plan.application.calls, 0)
        self.assertTrue(
            all(plan.allocations()[k, "search"].calls == 37 for k in TOOL_ARMS)
        )

    def test_frozen(self):
        manifest = {"splits": {"train": {"sha256": "test"}}}
        protocol = {
            "train": ["train"],
            "validation": ["dev"],
            "task": "ner",
            "fixture": True,
        }
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            save(path / "summary.json", {"status": "fixture_only"})
            for arm, extra, frozen in [
                (
                    "ours",
                    {
                        "protocol": "gepa-component-verification-v3",
                        "pilot": True,
                        "manifest": manifest,
                        "provider": {},
                    },
                    base("ner", True),
                ),
                (
                    "aflow_structural",
                    {
                        "protocol": "aflow-train-pilot-v1",
                        "source_sha256": "test",
                        "route": {},
                    },
                    pipeline("ner", True).to_dict(),
                ),
            ]:
                save(path / "protocol.json", {**protocol, **extra})
                save(path / "frozen.json", {arm: frozen})
                self.assertEqual(
                    program(manifest, "ner", [DOC], True, {}, path, arm),
                    base("ner", True),
                )
                for task, doc, fixture in [
                    ("ner", dict(DOC, id="dev"), True),
                    ("re", DOC, True),
                    ("ner", DOC, False),
                ]:
                    with self.assertRaises(ValueError):
                        program(manifest, task, [doc], fixture, {}, path, arm)
        with self.assertRaises(ValueError):
            program({"dataset": "factrueval"}, "re", [DOC], True, {})


@unittest.skipUnless(OURO.is_dir(), "Pinned checkout unavailable")
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_workflow(OURO)

    def test_ablation(self):
        class Recorded:
            fixture = False

            def call(self, messages, arm, phase, uid, kind):
                if kind == "route":
                    return '{"route":"russian_entities"}', {}
                if kind == "verify":
                    return '{"answer":"YES"}', {}
                return (
                    '{"items":[[0,1]]}'
                    if "observation_token" in messages[-1]["content"]
                    else '{"items":[]}'
                ), {}

        def box(source, view):
            self.assertEqual(set(view), {"id", "tokens"})
            self.assertEqual(source, SOURCE)
            return {SOURCE: ["observation_token"]}

        plan = base("ner", True)
        graphs = configurations(plan, SOURCE, [SOURCE, "examples"])
        with tempfile.TemporaryDirectory() as tmp:
            rows = evaluate(
                Recorded(),
                self.runtime,
                [DOC],
                "ner",
                plan,
                graphs,
                box,
                "val",
                Path(tmp),
            )
        stats = summary(rows, True, "val")
        self.assertNotIn("micro", stats)
        self.assertNotIn("effects", stats)
        self.assertEqual(rows[HIDDEN][0]["output"], rows[DIRECT][0]["output"])
        self.assertEqual(rows[ROUTED][0]["output"], rows[VISIBLE][0]["output"])
        self.assertEqual(stats["observations"][HIDDEN]["delivered"], {})
        budget = {
            "arms": {
                k: {"search": {"reported": {"usd": 0}, "unconfirmed": {"calls": 0}}}
                for k in TOOL_ARMS
            }
        }
        development = summary(rows, False, "val", budget, 0)
        self.assertEqual(development["selection"]["selected"], [VISIBLE, ROUTED])
        self.assertEqual(development["effects"]["visible_minus_hidden"]["added_tp"], 1)
        self.assertEqual(development["routed_subgroups"][SOURCE]["added_tp"], 1)
        self.assertNotIn("selection", summary(rows, False, "train", budget, 0))
        budget["arms"][DIRECT]["search"]["unconfirmed"]["calls"] = 1
        self.assertNotIn("selection", summary(rows, False, "val", budget, 0))
        rows[ROUTED][0]["delivered"][SOURCE] = "bad"
        with self.assertRaises(ValueError):
            receipts(rows[ROUTED][0])

    def test_invalid_route(self):
        def no_call(*args):
            raise AssertionError("Unexpected source")

        graph = WorkflowGraph(sources=(SOURCE,), routed=True)
        row = self.runtime.predict(
            graph,
            "ner",
            base("ner"),
            {"id": "d", "tokens": ["one"]},
            lambda m, k: ('{"items":[]}', {}),
            observe=no_call,
        )
        self.assertFalse(row["routing"]["valid"])
        self.assertEqual(
            [r["tool"] for r in row["native_tool_calls"]], ["la_route", "la_extract"]
        )

    def test_development_cli_fake_wire(self):
        """Run the production accounting path with no network, credentials or corpus."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            splits = {}
            for name in ("train", "val", "test"):
                rows = [{**DOC, "id": name, "tokens": [name, "x", "y"]}]
                file = folder / (name + ".json")
                save(file, rows)
                splits[name] = {"ids": [name], "sha256": digest(file.read_bytes())}
            (folder / "test.json").unlink()
            save(folder / "manifest.json", {"splits": splits})
            route = {"model": "test", "tag": "fixed", "params": [], "provider": "mock"}
            messages = []

            def wire(path, body):
                messages.append(body["messages"])
                result = (
                    '{"route":"examples"}'
                    if "route" in messages[-1][0]["content"]
                    else '{"items":[]}'
                )
                return {
                    "model": "test",
                    "provider": "mock",
                    "usage": {
                        "cost": 0.00001,
                        "prompt_tokens": 23,
                        "completion_tokens": 4,
                    },
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": result}}
                    ],
                }

            args = [
                "tool_study",
                "--ouroboros",
                str(OURO),
                "--data",
                str(folder),
                "--phase",
                "val",
                "--source",
                "examples",
                "--k",
                "1",
                "--out",
                str(folder / "work"),
                "--paid",
                "--budget-plan",
                "configs/tool-pilot.json",
            ]
            with (
                patch("sys.argv", args),
                patch("languageagent.router.require_key"),
                patch("languageagent.router.check", return_value=route),
                patch("languageagent.router.wire", side_effect=wire),
            ):
                main()
            self.assertEqual(len(messages), 5)
            self.assertEqual(messages[0], messages[1])
            self.assertEqual(messages[1][0], messages[2][0])
            self.assertNotIn("gold", messages[1][1]["content"])
            self.assertIn("gold", messages[2][1]["content"])
            self.assertEqual(messages[2], messages[4])
            result = read(folder / "work/summary.json")
            self.assertEqual(result["budget"]["total"]["charged"]["calls"], 5)
            self.assertEqual(result["selection"]["selected"], [DIRECT, VISIBLE])
            self.assertEqual(result["routes"], {"examples": 1})
            self.assertEqual(
                set(read(folder / "work/selected.json")), {DIRECT, VISIBLE}
            )

    def test_recovery(self):
        view = {"id": "d", "tokens": DOC["tokens"]}
        graph = WorkflowGraph(sources=(SOURCE,), method="critic")
        self.assertEqual(WorkflowGraph.from_dict(graph.as_dict()), graph)
        calls = []

        def say(messages, kind):
            calls.append(kind)
            if kind == "extract":
                self.assertNotIn("external-result", str(messages))
                return '{"items":[[0,1]]}', {}
            if kind == "critique":
                self.assertIn("external-result", str(messages))
                return '{"correct":false,"feedback":"проверь второй объект"}', {}
            self.assertIn("проверь второй объект", str(messages))
            return '{"items":[[0,1],[2,3]]}', {}

        row = self.runtime.predict(
            graph,
            "ner",
            base("ner"),
            view,
            say,
            observe=lambda s, v: {s: ["external-result"]},
        )
        self.assertEqual(row["draft"]["items"], [[0, 1]])
        self.assertEqual(row["output"], DOC["terms"])
        self.assertEqual(calls, ["extract", "critique", "correct"])
        self.assertEqual(
            [c["tool"] for c in row["native_tool_calls"]],
            ["la_draft", "la_russian_entities", "la_critique", "la_correct"],
        )

        def accept(m, k):
            return (
                '{"items":[[0,1]]}'
                if k == "extract"
                else '{"correct":true,"feedback":"ok"}'
            ), {}

        row = self.runtime.predict(
            WorkflowGraph(method="critic"), "ner", base("ner"), view, accept
        )
        self.assertEqual(row["draft"]["items"], row["output"])
        self.assertEqual(len(row["usage"]), 2)
        for raw in (
            '{"correct":1,"feedback":"ok"}',
            '{"correct":false,"feedback":"x","correct":true}',
        ):
            with self.assertRaises(ValueError):
                review(raw)

    def test_vote(self):
        graph = WorkflowGraph(method="consensus")
        self.assertEqual(WorkflowGraph.from_dict(graph.as_dict()), graph)
        outputs = iter(
            [[[0, 1], [0, 1], [0, 1], [2, 3]], [[0, 1]], [[2, 3]], [[2, 3]], []]
        )
        row = self.runtime.predict(
            graph,
            "ner",
            base("ner"),
            {"id": "d", "tokens": DOC["tokens"]},
            lambda m, k: (json.dumps({"items": next(outputs)}), {}),
        )
        self.assertEqual(row["output"], [[2, 3]])
        self.assertEqual(len(row["usage"]), 5)
        self.assertEqual(len(row["native_tool_calls"]), 6)
        with self.assertRaises(ValueError):
            consensus(row["samples"][:-1])

    def test_diagnosis_must_be_grounded(self):
        cases = [{"case": 0, "full_score": False, "events": [{"step": 0}]}]
        for hypotheses in [
            [],
            [{"case": 0, "conditions": "x", "hypothesis": "h", "evidence": [[0, 5]]}],
        ]:
            with self.assertRaises(ValueError):
                diagnose(
                    cases,
                    {},
                    lambda query, hypotheses=hypotheses: json.dumps(
                        {"diagnoses": hypotheses}
                    ),
                )
        self.assertEqual(diagnose([], {}, None), [])
