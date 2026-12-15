import copy
import json
import os
import unittest
from pathlib import Path

from languageagent.optimize import base
from languageagent.workflow import WorkflowGraph, graph_for, load_workflow

CACHE = Path(os.environ.get("LOCALAPPDATA", "")) / "LanguageAgent"
OUROBOROS = Path(os.environ.get("LANGUAGEAGENT_OUROBOROS", CACHE / "ouroboros"))
KLAN = Path(
    os.environ.get(
        "LANGUAGEAGENT_KLAN",
        Path.home()
        / "OneDrive"
        / "Рабочий стол"
        / "KLAN"
        / "out"
        / "research"
        / "klan_cli.exe",
    )
)
VIEW = {"id": "synthetic", "tokens": ["Нейронная", "сеть", "и", "алгоритм"]}


class GraphContract(unittest.TestCase):
    def test_round_trip(self):
        for verify in (False, True):
            for diagnostic in (False, True):
                graph = graph_for(verify, diagnostic)
                saved = json.loads(json.dumps(graph.as_dict()))
                self.assertEqual(WorkflowGraph.from_dict(saved), graph)

    def test_rejects_new_capabilities_and_invalid_types(self):
        graph = graph_for(True).as_dict()
        variants = [
            {**graph, "version": True},
            {**graph, "scheduler": "llm"},
            {**graph, "code": "pass"},
            {**graph, "output": "gold.terms"},
        ]
        replaced = copy.deepcopy(graph)
        replaced["nodes"][1]["tool"] = "run_shell"
        variants.append(replaced)
        for invalid in variants:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                WorkflowGraph.from_dict(invalid)


class RecordedAnswers:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []

    def __call__(self, messages, kind):
        self.calls.append((kind, copy.deepcopy(messages)))
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer, {"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.0}


@unittest.skipUnless(OUROBOROS.is_dir(), "Pinned local Ouroboros checkout unavailable")
class NativeWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_workflow(OUROBOROS)

    def test_one_native_call_per_valid_occurrence(self):
        fixture = RecordedAnswers(
            [
                '{"items":[[0,2],[0,2],[90,91],[3,4]]}',
                '{"answer":"NO"}',
                '{"answer":"YES"}',
                '{"answer":"YES"}',
            ]
        )
        graph = WorkflowGraph.from_dict(graph_for(True).as_dict())
        row = self.runtime.predict(graph, "ner", base("ner", True), VIEW, fixture)
        self.assertEqual(row["invalid"], 1)
        self.assertEqual(row["initial"], [[0, 2], [0, 2], [3, 4]])
        self.assertEqual(row["output"], [[0, 2], [3, 4]])
        self.assertEqual(
            [kind for kind, _ in fixture.calls], ["extract"] + ["verify"] * 3
        )
        for (_, transcript), candidate in zip(fixture.calls[1:], row["initial"]):
            self.assertEqual(
                [message["role"] for message in transcript], ["system", "user"]
            )
            verify_payload = json.loads(transcript[1]["content"])
            self.assertEqual(
                [verify_payload["start"], verify_payload["end"]], candidate
            )
            self.assertEqual(set(verify_payload), {"start", "end", "mention", "tokens"})
        self.assertEqual(
            [(call["tool"], call["arguments"]) for call in row["native_tool_calls"]],
            [("la_extract", {})]
            + [("la_verify_candidate", {"index": i}) for i in range(3)],
        )
        self.assertTrue(all(not call["is_error"] for call in row["native_tool_calls"]))
        self.assertEqual(
            sum(u["prompt_tokens"] + u["completion_tokens"] for u in row["usage"]), 60
        )
        self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)

    def test_control_forwards_candidates_without_verification(self):
        fixture = RecordedAnswers(['{"items":[[3,4],[0,2]]}'])
        row = self.runtime.predict(graph_for(), "ner", base("ner", True), VIEW, fixture)
        self.assertEqual(row["output"], [[3, 4], [0, 2]])
        self.assertEqual(row["checks"], [])
        self.assertEqual(
            [call["tool"] for call in row["native_tool_calls"]], ["la_extract"]
        )

    def test_no_candidates(self):
        fixture = RecordedAnswers(['{"items":[]}'])
        result = self.runtime.predict(
            graph_for(True), "ner", base("ner", True), VIEW, fixture
        )
        self.assertEqual(result["output"], [])
        self.assertEqual([kind for kind, _ in fixture.calls], ["extract"])

    def test_failure_is_not_a_negative_verdict_or_retried(self):
        for second, expected in [
            ('{"answer":"maybe"}', ValueError),
            (RuntimeError("fixture transport failure"), RuntimeError),
        ]:
            fixture = RecordedAnswers(['{"items":[[0,2]]}', second])
            with self.assertRaises(expected):
                self.runtime.predict(
                    graph_for(True), "ner", base("ner", True), VIEW, fixture
                )
            self.assertEqual([kind for kind, _ in fixture.calls], ["extract", "verify"])

    def test_accidental_gold_is_rejected_before_calls(self):
        fixture = RecordedAnswers([])
        with self.assertRaisesRegex(ValueError, "public document view"):
            self.runtime.predict(
                graph_for(),
                "ner",
                base("ner"),
                {**VIEW, "terms": [[2, 3]]},
                fixture,
            )
        self.assertEqual(fixture.calls, [])

    def test_re_sees_given_arguments_but_no_reference_relations(self):
        fixture = RecordedAnswers(['{"items":[[3,0,"TOOL"]]}', '{"answer":"YES"}'])
        row = self.runtime.predict(
            graph_for(True),
            "re",
            base("re", True),
            {**VIEW, "terms": [[0, 2], [3, 4]]},
            fixture,
        )
        self.assertEqual(row["output"], [[3, 0, "TOOL"]])
        verification = json.loads(fixture.calls[1][1][1]["content"])
        self.assertEqual(set(verification), {"tokens", "head", "tail", "relation"})
        self.assertEqual(verification["head"], [3, 4])
        self.assertEqual(verification["tail"], [0, 2])

    @unittest.skipUnless(KLAN.is_file(), "Local KLAN executable unavailable")
    def test_real_klan_is_read_only_and_absent_from_model_prompts(self):
        extract = '{"items":[[3,4]]}'
        plain = RecordedAnswers([extract, '{"answer":"YES"}'])
        diagnostic = RecordedAnswers([extract, '{"answer":"YES"}'])
        control = self.runtime.predict(
            graph_for(True), "ner", base("ner", True), VIEW, plain
        )
        row = self.runtime.predict(
            graph_for(True, inspect_klan=True),
            "ner",
            base("ner", True),
            VIEW,
            diagnostic,
            KLAN,
        )
        self.assertEqual(plain.calls, diagnostic.calls)
        self.assertEqual(control["output"], row["output"])
        self.assertEqual(len(row["usage"]), 2)
        step = row["operations"][-1]
        self.assertEqual(step["tool"], "la_inspect_klan")
        self.assertEqual(step["result"]["source"]["lemmatizer"], "dialing")
        self.assertIn([0, 2], step["result"]["spans"]["phrase"])
        self.assertEqual(row["native_tool_calls"][-1]["tool"], "la_inspect_klan")


if __name__ == "__main__":
    unittest.main()
