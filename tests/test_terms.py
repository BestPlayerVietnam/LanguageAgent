"""Protocol tests. All provider traffic is replaced before exercising billed code."""

import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from languageagent import term_experiment as experiment
from languageagent.corpus import digest, read, save, split
from languageagent.evidence import fingerprint
from languageagent.project import experiment as compile_command
from languageagent.project import settings
from languageagent.task import score
from languageagent.term_aflow import decode
from languageagent.term_audit import recount, validate_events, verify
from languageagent.term_format import decode_spans
from languageagent.term_mutators import check_roles, endpoints
from languageagent.term_report import paired
from languageagent.term_transport import Transport, local_routes, request_body
from languageagent.terms import DRAFT, RAW, ROUTED, SOURCE, VISIBLE, shared_send
from languageagent.workflow import _State

SETTINGS = experiment.ROOT / "configs/terms.json"
ROUTE = {
    "model": "synthetic",
    "tag": "test",
    "provider": "fake",
    "params": ["seed", "response_format"],
}


class LocalRuntime:
    """Only replace the upstream event loop. Use the actual workflow operations."""

    def predict(self, graph, task, plan, view, send, *, observe=None):
        if set(view) != {"tokens", "id"}:
            raise AssertionError("Labels exposed")
        state = _State(graph, task, plan, view, send, None, observe)
        calls = []
        while call := state.next_call():
            state.pending = call
            state.execute(*call)
            calls.append({"tool": call[0], "is_error": False})
        state.row["native_tool_calls"] = calls
        return state.row


def dataset(folder, lab):
    m = {"splits": {}, "sha256": "example"}
    if lab:
        m.update(dataset="inscriptor", assignment={"test": "text_797561"})
    for name, n in (("train", 8), ("val", 2), ("test", 2)):
        docs = []
        for i in range(n):
            uid = f"{'lab' if lab else 'terms'}-{name}-{i}"
            docs.append(
                {
                    "id": uid,
                    "tokens": [uid, "точный", "термин"],
                    "terms": [[1, 3]],
                    "source_doc_id": "text_797561" if lab else uid,
                }
            )
        path = folder / (name + ".json")
        save(path, docs)
        m["splits"][name] = {
            "ids": [d["id"] for d in docs],
            "sha256": digest(path.read_bytes()),
        }
    save(folder / "manifest.json", m)
    return fingerprint({k: [v["ids"], v["sha256"]] for k, v in m["splits"].items()})


def response(path, body, *, service="routerai"):
    assert service == "routerai"
    assert path == "chat/completions"
    fmt = body.get("response_format", {})
    request = body["messages"][0]["content"]
    if fmt.get("json_schema", {}).get("name") == "workflow_edit":
        options = fmt["json_schema"]["schema"]["properties"]["policy"]["enum"]
        answer = json.dumps(
            {
                "instruction": "Graph instruction",
                "policy": options[-1],
                "modification": "Edit",
            }
        )
    elif fmt.get("json_schema", {}).get("name") == "critique":
        answer = '{"correct":false,"feedback":"Уточни границы"}'
    elif "Выбери один источник" in request:
        answer = '{"route":"klan_phrases"}'
    elif not fmt:
        answer = "Извлеки все термины."
    else:
        answer = (
            '{"items":"[[1,3]]"}'
            if SOURCE in str(body["messages"])
            else '{"items":"[[0,1]]"}'
        )
    return {
        "model": body["model"],
        "provider": "fake",
        "usage": {"cost": 0.00001, "prompt_tokens": 25, "completion_tokens": 15},
        "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
    }


class TestTerms(unittest.TestCase):
    def setUp(self):
        self.cfg = read(SETTINGS)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "study"
        self.klan = self.root / "cli"
        self.klan.write_bytes(b"fixture")
        self.start_patch(
            patch.dict(
                os.environ,
                {
                    "ROUTERAI_API_KEY": "never-sent",
                    "LANGUAGEAGENT_LEMMATIZER": "pymorphy2",
                },
            )
        )
        self.wire = self.start_patch(
            patch("languageagent.router.wire", side_effect=response)
        )

    def start_patch(self, item):
        self.addCleanup(item.stop)
        return item.start()

    def prepare(self):
        self.cfg.update(steps=1, seeds=[42], inner_validation=1, aflow_steps=1)
        self.cfg["bootstrap"]["replicates"] = 100
        self.start_patch(
            patch.dict(
                experiment.PARTITIONS,
                {
                    "ruserrc": dataset(self.root, False),
                    "inscriptor": dataset(self.root / experiment.LAB, True),
                },
            )
        )
        self.start_patch(
            patch.object(
                experiment,
                "check_routes",
                return_value={
                    role: {**ROUTE, "model": model}
                    for role, model in endpoints(self.cfg).items()
                },
            )
        )
        self.start_patch(
            patch.object(experiment, "load_workflow", return_value=LocalRuntime())
        )
        self.start_patch(
            patch.object(
                experiment,
                "Toolbox",
                return_value=lambda source, doc: {"phrases": [[1, 3]]},
            )
        )

        def native(messages, send, model):
            return send(
                messages
                + [
                    {
                        "role": "user",
                        "content": "[System task message]\n[INDEPENDENT_ROOTS]\n- (none)\n",
                    },
                    {
                        "role": "user",
                        "content": "[CONTEXT_FACTS] round 1 time sampled 2026-01-01T00:00:00Z;",
                    },
                ]
            )[0]

        self.start_patch(patch.object(experiment, "load_loop", return_value=native))

    def launch(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return experiment.run(self.root, self.out, self.klan, self.cfg, **kwargs)

    def test_design_and_cli(self):
        for pilot, expected in ((True, 5), (False, 15)):
            _, design = experiment.config_plan(self.cfg, pilot)
            self.assertEqual(design["model_seed_pairs"], expected)
            self.assertEqual(design["search_cells"], expected * 2)
            self.assertEqual(len(design["comparisons"]), 6)
            action = "terms-pilot" if pilot else "terms"
            for paid in (False, True):
                _, args = compile_command(
                    settings(), action, self.klan, "unused", self.root, paid=paid
                )
                self.assertEqual("--paid" in args, paid)
                self.assertEqual("--pilot" in args, pilot)
        for incorrect in (
            {"small": ["gemma4"]},
            {"large": ["gemma4", "llama70"]},
            {"seeds": [42, 42]},
            {"primary": "llama70"},
            {"teacher": self.cfg["models"]["gemma4"]},
            {"teacher": ""},
        ):
            with self.assertRaises(ValueError):
                experiment.config_plan({**self.cfg, **incorrect}, False)

    def test_decoding_is_fixed_for_all_operations_and_backends(self):
        messages = [{"role": "system", "content": "fixed"}]
        for tag in ("test", "local"):
            for kind in (
                "extract",
                "route",
                "critique",
                "correct",
                "reflect",
                "graph_fixed",
                "graph_structural",
            ):
                wire = request_body({**ROUTE, "tag": tag}, messages, kind, 44)
                self.assertEqual(wire["frequency_penalty"], 0.1)
                self.assertEqual(wire["temperature"], 0)
                self.assertEqual(wire["seed"], 44)
        self.assertEqual(messages[0]["content"], "fixed")

    def test_equal_output_contract_for_all_term_extractors(self):
        def contract(kind):
            return request_body(ROUTE, [], kind, 42)["response_format"]["json_schema"]

        spans = contract("extract")
        self.assertEqual(spans, contract("correct"))
        self.assertTrue(spans["strict"])
        schema = spans["schema"]
        self.assertEqual(schema["required"], ["items"])
        self.assertFalse(schema["additionalProperties"])
        items = schema["properties"]["items"]
        self.assertEqual(items["type"], "string")
        pattern = items["pattern"]
        for pairs in ("[]", "[[-1,0],[2,2],[5,100000],[2,2]]", "[[1,2]]"):
            self.assertIsNotNone(re.fullmatch(pattern, pairs))
            decoded = decode_spans(json.dumps({"items": pairs}))
            self.assertEqual(json.loads(decoded)["items"], json.loads(pairs))
        for bad in ("[[1]]", "[[2,3],]", "[[2,3],[4", "data", "[[3.4,5]]"):
            self.assertIsNone(re.fullmatch(pattern, bad))
            raw = json.dumps({"items": bad})
            self.assertEqual(decode_spans(raw), raw)
        self.assertEqual(
            contract("route")["schema"]["properties"]["route"]["enum"], ["none", SOURCE]
        )
        self.assertNotIn("response_format", request_body(ROUTE, [], "reflect", 42))
        with self.assertRaises(ValueError):
            request_body(ROUTE, [], "unknown", 42)

    def test_spawn_returns_in_plan_order_and_propagates_failure(self):
        jobs = [{"seed": s} for s in [44, 42, 43, 42]]
        self.assertEqual(
            experiment.dispatch(fingerprint, jobs, 2, None),
            [fingerprint(item) for item in jobs],
        )
        with self.assertRaises(ValueError):
            experiment.dispatch(int, ["3", "invalid"], 2, None)
        self.wire.assert_not_called()

    def test_concurrency_is_explicit_and_cannot_change_recovery(self):
        self.prepare()
        for count in (False, 0, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "workers"):
                self.launch(paid=True, pilot=True, workers=count)
        self.wire.assert_not_called()
        with (
            patch.object(experiment, "dispatch", side_effect=RuntimeError("stop")),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            self.launch(paid=True, pilot=True, workers=3)
        protocol = read(self.out / "protocol.json")
        self.assertTrue(protocol["no_holdout"])
        self.assertEqual(protocol["workers"], 3)
        with self.assertRaisesRegex(ValueError, "Protected artifact"):
            self.launch(paid=True, pilot=True, resume=True, workers=2)
        self.wire.assert_not_called()

    def test_local_without_usage_or_remote_key(self):
        self.prepare()

        def loopback(path, body=None):
            if path == "models":
                return {"data": [{"id": mid} for mid in endpoints(self.cfg).values()]}
            self.assertNotIn("provider", body)
            self.assertNotIn("max_tokens", body)
            result = response(path, body)
            result.pop("usage")
            result.pop("provider")
            return result

        with patch("languageagent.term_transport.local_wire", side_effect=loopback):
            self.assertEqual(len(local_routes(self.cfg)), 6)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ROUTERAI_API_KEY", None)
                result = self.launch(local=True)
        self.assertEqual(result["status"], "held_out")
        self.wire.assert_not_called()

    def test_output_independent_of_provider_metadata(self):
        self.prepare()

        def no_metadata(path, body, *, service):
            reply = response(path, body, service=service)
            reply.pop("usage")
            return reply

        first = self.launch(paid=True)
        ref = self.out / first["directory"]
        self.out = self.root / "other"
        self.wire.side_effect = no_metadata
        second = self.launch(paid=True)
        for corpus in ("ruserrc", "inscriptor"):
            for suffix in ("md", "json", "csv"):
                filename = corpus + "." + suffix
                self.assertEqual(
                    (ref / filename).read_bytes(),
                    (self.out / second["directory"] / filename).read_bytes(),
                )

    def test_analysis(self):
        good = [{"id": "x", "reference": [(1, 3)], "score": score([(1, 3)], [(1, 3)])}]
        bad = [{"id": "x", "reference": [(1, 3)], "score": score([(1, 3)], [])}]
        r = paired([([good, bad], bad), ([good], bad)], self.cfg["bootstrap"])
        self.assertEqual(r["delta_micro_f1"], 0.75)
        self.assertEqual(r["percentile_interval"], [0.75, 0.75])
        self.assertEqual(r["documents"], 1)
        bad[0]["reference"] = [(1, 2)]
        with self.assertRaises(ValueError):
            paired([([good], bad)], self.cfg["bootstrap"])

    def test_reject_drift_and_leakage(self):
        with self.assertRaises(ValueError):
            shared_send(None, {"request_sha256": "changed"}, [], "extract")
        d = {"id": "id", "tokens": ["text"]}
        for alt in (d, {**d, "id": "different"}):
            with self.assertRaises(ValueError):
                experiment.disjoint([d], [alt])
        self.prepare()
        with patch.object(experiment, "split", wraps=split) as reads:
            with (
                patch.object(
                    experiment, "gepa_search", side_effect=RuntimeError("fit failed")
                ),
                self.assertRaises(RuntimeError),
            ):
                self.launch(paid=True)
            self.assertFalse(
                any(call.args[1] == "test" for call in reads.call_args_list)
            )
        self.assertFalse((self.out / "complete.json").exists())
        self.wire.assert_not_called()

    def test_rehearsal_reads_train_only(self):
        self.prepare()
        with patch.object(experiment, "split", wraps=split) as reads:
            result = self.launch()
        self.assertTrue(all(call.args[1] == "train" for call in reads.call_args_list))
        self.assertEqual(result["status"], "fixture_only")
        self.assertFalse(list(self.out.rglob("*.csv")))
        self.assertFalse(any("scores" in v for v in result["dispatch"].values()))
        self.wire.assert_not_called()

    def test_forbidden_tuning_and_counter_tamper(self):
        protocol = {
            "train": ["a"],
            "gepa_validation": ["b"],
            "validation": ["c"],
            "fixture": True,
        }
        forbidden = {"phase": "val", "uid": "c", "kind": "extract"}
        with self.assertRaises(ValueError):
            validate_events(protocol, "fit", [forbidden], [])
        with self.assertRaises(ValueError):
            validate_events(
                protocol, "aflow", [{**forbidden, "kind": "graph_fixed"}], []
            )
        with self.assertRaises(ValueError):
            decode(
                json.dumps(
                    {
                        "instruction": "x",
                        "policy": "tool_visible",
                        "modification": "add",
                    }
                ),
                True,
            )
        with self.assertRaises(ValueError):
            experiment.disjoint(
                [{"id": "a", "tokens": ["ONE"]}, {"id": "b", "tokens": ["one"]}]
            )
        doc = {"id": "x", "tokens": ["a", "b"], "terms": [[0, 1]]}
        row = {
            "id": "x",
            "raw": '{"items":[[0,1],[0,1],[0,7]]}',
            "invalid": 1,
            "output": [[0, 1], [0, 1]],
            "reference": [[0, 1]],
            "score": {"tp": 1, "fp": 2, "fn": 0},
        }
        self.assertEqual(recount(doc, row), (1, 2, 0))
        row["score"]["fp"] = 1
        with self.assertRaises(ValueError):
            recount(doc, row)

    def test_reject_invalid_id_before_network(self):
        t = Transport(
            self.out,
            ROUTE,
            42,
            "fit",
            protocol={"gepa_validation": ["inner"], "train": ["train"]},
        )
        with self.assertRaisesRegex(ValueError, "Wrong tuning partition"):
            t.call([], DRAFT, "val", "outer")
        self.wire.assert_not_called()
        self.assertFalse(t.pending.exists())

    def test_no_validation_or_holdout_examples_in_reflection(self):
        self.prepare()
        self.launch(paid=True)
        proposals = 0
        for call in self.wire.call_args_list:
            body = call.args[1]
            if (
                not body.get("response_format")
                or body["response_format"].get("json_schema", {}).get("name")
                == "workflow_edit"
            ):
                content = json.dumps(body["messages"])
                self.assertNotIn("terms-val-", content)
                self.assertNotIn("terms-train-7", content)
                self.assertNotIn("terms-test-", content)
                self.assertNotIn("lab-test-", content)
                proposals += 1
        self.assertEqual(proposals, 30)

    def test_teacher_only_edits_and_reports_are_paired(self):
        self.prepare()
        teacher = self.cfg["teacher"]
        self.assertEqual(teacher, "deepseek/deepseek-v4.1-flash-1214")
        result = self.launch(paid=True)
        folder = self.out / result["directory"]
        events = []
        for call in self.wire.call_args_list:
            body = call.args[1]
            if body["model"] == teacher:
                fmt = body.get("response_format")
                events.append(fmt["json_schema"]["name"] if fmt else "reflect")
        self.assertEqual(events.count("reflect"), 5)
        self.assertEqual(events.count("workflow_edit"), 10)
        self.assertEqual(len(events), 15)
        teacher_report = read(folder / "teacher/ruserrc.json")
        self.assertEqual(teacher_report["joint_family"], [])
        self.assertEqual(teacher_report["primary"], [])
        self.assertEqual(teacher_report["proposer"], teacher)
        self.assertFalse((folder / "teacher/inscriptor.json").exists())
        effects = read(folder / "mutators.json")["effects"]
        self.assertEqual(len(effects), 30)
        for effect in effects.values():
            self.assertEqual(effect["delta_micro_f1"], 0)
            self.assertNotIn("bonferroni_interval", effect)
        self.assertEqual(verify(self.out)["verified_cells"], 10)

    def test_no_teacher_on_application_or_wrong_edit_count(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "outside search"):
            Transport(self.out, ROUTE, 42, "apply", proposer=ROUTE)
        self.wire.assert_not_called()
        p = {"fixture": False, "design": {"steps": 1, "aflow_steps": 1}}
        roles = {"executor": "target", "proposer": "teacher"}
        wrong = {"kind": "extract", "phase": "test", "response": {"model": "teacher"}}
        with self.assertRaisesRegex(ValueError, "Wrong model"):
            check_roles(p, roles, "apply", [wrong])
        with self.assertRaisesRegex(ValueError, "proposal counts"):
            check_roles(p, roles, "aflow", [])

    def test_different_instruction_reaches_target_and_delta_sign(self):
        self.prepare()
        self.cfg["steps"] = 2

        def different(path, body, *, service):
            result = response(path, body, service=service)
            message = result["choices"][0]["message"]
            if body["model"] == self.cfg["teacher"]:
                content = json.dumps(body["messages"])
                for hidden in (
                    "terms-train-7",
                    "terms-val-",
                    "terms-test-",
                    "lab-test-",
                ):
                    self.assertNotIn(hidden, content)
                if "response_format" not in body:
                    message["content"] = "Teacher-only example"
            elif body["messages"][0]["content"].startswith("Teacher-only example"):
                message["content"] = '{"items":"[[1,3]]"}'
            return result

        self.wire.side_effect = different
        result = self.launch(paid=True)
        folder = self.out / result["directory"]
        effects = read(folder / "mutators.json")["effects"]
        self.assertEqual(effects["gemma4.gepa"]["delta_micro_f1"], 1)
        self.assertEqual(effects["gemma4.gepa"]["percentile_interval"], [1, 1])
        calls = (self.out / "ledger/teacher-gemma4-42/apply/messages.jsonl").read_text(
            encoding="utf8"
        )
        self.assertIn("Teacher-only example", calls)
        for line in calls.splitlines():
            event = json.loads(line)
            self.assertNotIn(event["arm"], [RAW, "ouroboros"])
            self.assertEqual(event["response"]["model"], self.cfg["models"]["gemma4"])

    def test_teacher_failure_blocks_holdout(self):
        self.prepare()

        def drift(path, body, *, service):
            result = response(path, body, service=service)
            if body["model"] == self.cfg["teacher"]:
                result["model"] = "deepseek/deepseek-v4.1-flash"
            return result

        self.wire.side_effect = drift
        with patch.object(experiment, "split", wraps=split) as reads:
            with self.assertRaisesRegex(RuntimeError, "Unexpected model identity"):
                self.launch(paid=True)
            self.assertFalse(
                any(call.args[1] == "test" for call in reads.call_args_list)
            )
        self.assertFalse((self.out / "frozen.json").exists())
        self.assertEqual(
            sum(
                call.args[1]["model"] == self.cfg["teacher"]
                for call in self.wire.call_args_list
            ),
            1,
        )

    def test_unique_holdout_across_launches(self):
        registry = self.root / "registry"
        for _ in range(2):
            experiment.register_test(registry, self.out, "x", {"plan": 1})
        for folder, plan in [(self.out, 2), (self.root / "next", 1)]:
            with self.assertRaisesRegex(ValueError, "already opened"):
                experiment.register_test(registry, folder, "x", {"plan": plan})

    def test_calibration(self):
        self.prepare()
        with patch.object(experiment, "split", wraps=split) as reads:
            result = self.launch(paid=True, pilot=True)
        self.assertEqual(result["status"], "train_calibration")
        self.assertTrue(all(call.args[1] == "train" for call in reads.call_args_list))
        frozen = read(self.out / "frozen.json")["programs"]["gemma4-42"]["validation"]
        self.assertEqual(frozen["hidden_minus_direct"]["changed_docs"], 0)
        self.assertNotIn("tool_hidden", frozen["selected"])
        self.assertEqual(verify(self.out)["rescored_predictions"], 160)
        self.assertNotIn(
            "percentile_interval",
            read(self.out / result["directory"] / "mutators.json")["effects"][
                "gemma4.ours"
            ],
        )
        path = self.out / result["directory"] / "ruserrc.csv"
        path.write_text("changed", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Changed output file"):
            verify(self.out)

    def test_full_campaign_resume_and_frozen_evaluation(self):
        self.prepare()

        def opening(folder, name, *args):
            if name == "test":
                data = read(self.out / "frozen.json")
                self.assertEqual(len(data["programs"]), 10)
                for cell in data["programs"].values():
                    self.assertEqual(cell["validation"]["selected"], [VISIBLE, ROUTED])
            return split(folder, name, *args)

        with patch.object(experiment, "split", side_effect=opening):
            with (
                patch.object(experiment, "summarize", side_effect=RuntimeError("stop")),
                self.assertRaisesRegex(RuntimeError, "stop"),
            ):
                self.launch(paid=True)
            self.assertFalse((self.out / "complete.json").exists())
            billed = self.wire.call_count
            self.wire.side_effect = AssertionError("duplicate charge")
            result = self.launch(paid=True, resume=True)
        self.assertEqual(self.wire.call_count, billed)
        self.assertEqual(result["status"], "held_out")
        folder = self.out / result["directory"]
        report = read(folder / "ruserrc.json")
        self.assertEqual(
            report["effects"]["gemma4.selected_minus_gepa"]["delta_micro_f1"], 1
        )
        self.assertIn("gemma4.vs.llama70.ours_minus_gepa", report["effects"])
        self.assertIn("gemma4.vs.llama70.ours_minus_raw", report["effects"])
        self.assertEqual(len(report["joint_family"]), 3)
        for key in report["joint_family"]:
            self.assertEqual(report["effects"][key]["family_size"], 3)
            self.assertIn("bonferroni_interval", report["effects"][key])
        run = report["runs"]["gemma4-42"]
        self.assertEqual(run["tools"][ROUTED]["delivered"], 2)
        self.assertEqual(
            report["primary"],
            [
                "gemma4.vs.llama70.ours_minus_raw",
                "gemma4.vs.qwen72.ours_minus_raw",
            ],
        )
        markdown = (folder / "ruserrc.md").read_text(encoding="utf8")
        self.assertEqual(markdown.count("| Основное |"), 2)
        self.assertEqual(markdown.count("| Дополнительное |"), 4)
        for small in self.cfg["small"]:
            for large in self.cfg["large"]:
                self.assertEqual(
                    markdown.count(
                        f"| {self.cfg['models'][small]} | {self.cfg['models'][large]} |"
                    ),
                    1,
                )
        self.assertEqual(len(report["runs"]), 5)
        self.assertEqual(
            len(
                [
                    k
                    for k in report["effects"]
                    if ".vs." in k and k.endswith(".ours_minus_raw")
                ]
            ),
            6,
        )
        self.assertNotIn("cost", json.dumps(report))
        self.assertNotIn("usd", json.dumps(report))
        self.assertNotIn("USD", (folder / "ruserrc.md").read_text(encoding="utf8"))
        self.assertEqual(
            run["effects"]["tool_visible_minus_tool_direct"]["added_tp"], 2
        )
        lab = read(folder / "inscriptor.json")
        self.assertNotIn("percentile_interval", lab["effects"]["gemma4.transfer"])
        self.assertNotIn(RAW, lab["runs"]["gemma4-42"]["scores"])
        self.assertTrue((folder / "ruserrc.csv").exists())
        entries = (
            (self.out / "ledger/gemma4-42/apply/messages.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        )
        calls = [json.loads(x) for x in entries]
        extracts = [
            x for x in calls if x["kind"] == "extract" and x["uid"] == "terms-test-0"
        ]
        self.assertEqual(
            [x["arm"] for x in extracts], [RAW, "ouroboros", DRAFT, "ours"]
        )
        self.assertEqual(report["harness_primary"], "gemma4.ours_minus_ouroboros")
        self.assertEqual(
            report["effects"][report["harness_primary"]]["delta_micro_f1"], 1
        )
        self.assertNotIn("2026-01-01", str(entries))
        self.assertNotIn("never-sent", str(entries))
        with self.assertRaises(ValueError):
            self.launch(paid=True, resume=True)

    def test_replay_refuses_changed_request_or_unclear_billing(self):
        args = self.out, ROUTE, 42, "fit"
        t = Transport(*args)
        message = [{"role": "user", "content": "test"}]
        request = message, DRAFT, "train", "id"
        t.call(*request)
        changed = deepcopy(message)
        changed[0]["content"] = "different"
        with self.assertRaisesRegex(ValueError, "diverged"):
            Transport(*args).call(changed, *request[1:])
        self.wire.side_effect = TimeoutError("stop")
        with self.assertRaises(TimeoutError):
            t.call(*request)
        with self.assertRaisesRegex(RuntimeError, "Unresolved"):
            Transport(*args)
        with self.assertRaisesRegex(RuntimeError, "Unresolved"):
            t.call(*request)
        self.assertEqual(self.wire.call_count, 2)
