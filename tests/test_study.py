"""Offline regression checks for the study protocol. No provider, key or test split."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from languageagent import __main__ as cli
from languageagent.aflow import AFlowConfig, Node, Workflow
from languageagent.budget import BudgetExceeded
from languageagent.corpus import digest, read, save
from languageagent.paired_bootstrap import analyze_runs
from languageagent.rehearsal import (
    compare_search,
    compile_workflow,
    pipeline,
    scripted_proposal,
)
from languageagent.task import micro, score


class Study(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.docs = [
            {
                "id": str(i),
                "tokens": ["Наука", "о", "данных"],
                "terms": [[0, 1], [2, 3]],
                "relations": [[0, 2, "USAGE"]],
                "re_ok": True,
            }
            for i in range(8)
        ]
        save(root / "train.json", self.docs)
        save(
            root / "manifest.json",
            {
                "splits": {
                    "train": {
                        "ids": [x["id"] for x in self.docs],
                        "sha256": digest((root / "train.json").read_bytes()),
                    },
                    "val": {"ids": ["val"]},
                    "test": {"ids": ["test"], "docs": 1, "re_docs": 1},
                }
            },
        )
        self.args = SimpleNamespace(
            data=root,
            out=root / "runs",
            pilot=True,
            mode="run",
            train=4,
            val=2,
            test=2,
            task="ner",
            seed=42,
            usd=0.25,
            max_calls=150,
            one_edit=True,
            control=True,
            steps=1,
            budget_plan=Path(__file__).resolve().parents[1]
            / "configs"
            / "budget.example.json",
            model="mock",
            provider="mock",
            ouroboros=root,
        )
        self.route = {"model": "mock", "provider": "Mock", "tag": "mock", "params": []}
        self.requests = 0

    def wire(self, path, payload):
        self.assertEqual(path, "chat/completions")
        self.requests += 1
        if payload["max_tokens"] == 512:
            answer = "Техническое предложение."
        elif any('"answer"' in m["content"] for m in payload["messages"]):
            answer = '{"answer":"YES"}'
        else:
            answer = '{"items":[[0,1]]}'
        return {
            "model": "mock",
            "provider": "Mock",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.000001},
            "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
        }

    def simulate(self):
        with (
            patch.object(cli.router, "require_key"),
            patch.object(cli.router, "check", return_value=self.route),
            patch.object(cli.router, "wire", side_effect=self.wire),
            patch.object(
                cli,
                "load_loop",
                return_value=lambda messages, send, _: send(messages)[0],
            ),
            redirect_stdout(io.StringIO()),
        ):
            cli.run(self.args)

    def test_dry_pilot_does_not_open_validation_or_test(self):
        self.args.mode = "preflight"
        with (
            patch.object(cli.router, "check", side_effect=AssertionError("network")),
            redirect_stdout(io.StringIO()) as out,
        ):
            cli.run(self.args)
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["application_from_train"], ["6", "7"])
        self.assertEqual(set(plan["train"]) & set(plan["validation"]), set())
        self.assertEqual(plan["forecast"]["scenarios"][2]["calls"], 79)
        self.assertFalse(self.args.out.exists())

    def test_real_router_accounting_with_fake_network(self):
        self.simulate()
        folder = next(self.args.out.iterdir())
        protocol = read(folder / "protocol.json")
        result = read(folder / "summary.json")
        self.assertEqual(result["status"], "pilot_only")
        self.assertEqual(protocol["application_source"], "train")
        self.assertEqual(result["ids"], ["6", "7"])
        self.assertEqual(len(result["scores"]), 8)
        self.assertTrue({"budget", "calls", "usd", "search_calls"}.isdisjoint(result))
        self.assertTrue({"budget_plan", "max_calls", "usd"}.isdisjoint(protocol))
        transport = read(folder / "transport.json")
        self.assertEqual(self.requests, transport["calls"])
        self.assertEqual(
            transport["budget"]["total"]["charged"]["calls"], self.requests
        )
        self.assertEqual(self.requests, 79)
        self.assertIn(
            "Калибровка на train", (folder / "results.md").read_text(encoding="utf8")
        )

    def test_budget_failure_remains_incomplete(self):
        config = read(self.args.budget_plan)
        config["search"]["tokens"] = 1
        self.args.budget_plan = self.args.data / "tiny.json"
        save(self.args.budget_plan, config)
        with self.assertRaises(BudgetExceeded):
            self.simulate()
        folder = next(self.args.out.iterdir())
        self.assertEqual(
            read(folder / "incomplete.json")["violation"]["dimension"], "tokens"
        )
        self.assertFalse((folder / "summary.json").exists())
        self.assertFalse((folder / "frozen.json").exists())
        self.assertEqual(self.requests, 0)

    def test_analysis_reads_actual_cli_schema_on_synthetic_splits(self):
        # Entirely synthetic documents and mocked network in a temporary directory.
        self.args.pilot = False
        manifest = {"splits": {}}
        for name, parts in (
            ("train", self.docs[:4]),
            ("val", self.docs[4:6]),
            ("test", self.docs[6:]),
        ):
            path = self.args.data / f"{name}.json"
            save(path, parts)
            manifest["splits"][name] = {
                "docs": len(parts),
                "re_docs": len(parts),
                "ids": [d["id"] for d in parts],
                "sha256": digest(path.read_bytes()),
            }
        save(self.args.data / "manifest.json", manifest)
        self.simulate()
        run = next(self.args.out.iterdir())
        result = analyze_runs([run], "ours", "extract_only", replicates=20)
        self.assertEqual(result["runs"][0]["delta_micro_f1"], 0)
        self.assertEqual(result["runs"][0]["percentile_interval"], [0, 0])
        self.assertNotIn("budget_plan", result["context"])

    def test_reject_illegal_graph_before_execution(self):
        with self.assertRaises(ValueError):
            compile_workflow(Workflow((Node("x", "unknown", "abc"),), (), "x"))
        for verify in [True, False]:
            graph, plan = compile_workflow(pipeline("re", verify))
            self.assertEqual(graph.verify, verify)
            self.assertEqual("verifier" in plan, verify)

    def test_selection_weights_documents_equally_and_counts_empty_agreement(self):
        class Executor:
            @staticmethod
            def predict(graph, task, plan, view, send, klan_cli):
                items = [[0, 1]] if view["id"] == "3" else []
                return {"output": items, "initial": items, "invalid": 0}

        validation = [
            self.docs[1],
            dict(self.docs[2], terms=[]),
            dict(self.docs[3], terms=[[0, 1]]),
        ]
        rows = [
            {"score": score([(0, 1), (2, 3)], [])},
            {"score": score([], [])},
            {"score": score([(0, 1)], [(0, 1)])},
        ]
        self.assertEqual(micro(rows)["f1"], 0.5)
        self.assertIsNone(micro([rows[1]])["f1"])
        for fixed in (True, False):
            result = compare_search(
                Executor(),
                "ner",
                self.docs[:1],
                validation,
                lambda ctx: scripted_proposal("ner", ctx),
                lambda *args: None,
                AFlowConfig(max_rounds=1, max_proposals=1, validation_repeats=1),
                fixed_graph=fixed,
            )
            self.assertEqual([r.score for r in result.rounds], [2 / 3, 2 / 3])

    def test_only_train_traces_go_to_proposer(self):
        class Executor:
            @staticmethod
            def predict(graph, task, plan, view, send, klan_cli):
                if set(view) != {"id", "tokens"}:
                    raise AssertionError("Labels reached execution")
                return {"output": [[0, 1]], "initial": [[0, 1]], "invalid": 0}

        seen = []

        def propose(ctx):
            seen.extend(t["public"]["id"] for t in ctx.traces)
            self.assertTrue(all(not e.traces for e in ctx.parent.evaluations))
            return scripted_proposal("ner", ctx)

        args = (
            Executor(),
            "ner",
            self.docs[:1],
            self.docs[1:2],
            propose,
            lambda *args: None,
            AFlowConfig(max_rounds=1, max_proposals=1, validation_repeats=1),
        )
        result = compare_search(*args, fixed_graph=False)
        self.assertEqual(seen, ["0"])
        self.assertEqual(len(result.rounds), 2)
        with self.assertRaises(ValueError):
            compare_search(*args[:3], self.docs[:1], *args[4:], fixed_graph=False)
