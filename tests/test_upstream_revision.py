import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from languageagent.revision import consensus
from languageagent.upstream_revision import (
    SC_COMMIT,
    SC_FILE,
    SC_FUNCTION,
    CriticSession,
    _load_vote,
    _sc_path,
    upstream_vote,
)
from languageagent.workflow import WorkflowGraph, WorkflowRuntime
from modules.critic.qa_step import POSSIBLE_ANSWER, SEARCH_QUERY, critic_iter


class XieUpstream(unittest.TestCase):
    def test_unknown_source_is_rejected_before_parse_or_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / SC_FILE
            raw.parent.mkdir()
            raw.write_text(
                "raise AssertionError('source must not execute')", encoding="utf-8"
            )
            with (
                patch.dict("os.environ", {"LANGUAGEAGENT_NER_SC": folder}),
                self.assertRaisesRegex(ValueError, "fingerprint mismatch"),
            ):
                upstream_vote([{}])

    def test_missing_checkout_has_actionable_error(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", {"LANGUAGEAGENT_NER_SC": folder}),
            self.assertRaisesRegex(RuntimeError, "Initialize modules/ner-sc"),
        ):
            upstream_vote([{}])

    def test_workflow_checks_original_source_before_sampling(self):
        calls = []
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("os.environ", {"LANGUAGEAGENT_NER_SC": folder}),
            self.assertRaisesRegex(RuntimeError, "Initialize modules/ner-sc"),
        ):
            WorkflowRuntime(None, None, None, None).predict(
                WorkflowGraph(method="consensus"),
                "ner",
                {"format": "span"},
                {"id": "fixture", "tokens": ["термин"]},
                lambda *args: calls.append(args),
            )
        self.assertEqual(calls, [])

    @unittest.skipUnless(_sc_path().is_file(), "initialize the pinned Xie checkout")
    def test_original_function_votes_for_mentions_then_labels_and_resolves_ties(self):
        spans = [
            {(0, 1): "ORG", (4, 6): "PER"},
            {(0, 1): "PER", (4, 6): "PER"},
            {(0, 1): "ORG", (4, 6): "ORG"},
            {(0, 1): "PER"},
            {(2, 3): "LOC"},
        ]
        self.assertEqual(upstream_vote(spans), {(0, 1): "ORG", (4, 6): "PER"})
        self.assertEqual(upstream_vote([{"one": "TERM"}, {}]), {"one": "TERM"})
        source = _sc_path().read_bytes().replace(b"\r\n", b"\n")
        loaded = _load_vote(source)
        self.assertEqual(loaded.__name__, SC_FUNCTION)
        self.assertIn(SC_COMMIT, loaded.__code__.co_filename)

    @unittest.skipUnless(_sc_path().is_file(), "initialize the pinned Xie checkout")
    def test_project_projection_counts_each_span_at_most_once_per_response(self):
        data = [
            {"items": [[0, 1], [0, 1], [0, 1], [2, 3]]},
            {"items": [[0, 1]]},
            {"items": [[2, 3]]},
            {"items": [[2, 3]]},
            {"items": []},
        ]
        self.assertEqual(consensus(data), [[2, 3]])


class CriticUpstream(unittest.TestCase):
    def test_sha_of_microsoft_license(self):
        license_file = (
            Path(__file__).resolve().parents[1] / "modules" / "critic" / "LICENSE"
        )
        digest = hashlib.sha256(
            license_file.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        self.assertEqual(
            digest, "c2cfccb812fe482101a8f04597dfc5a9991a6b2748266c47ac91b6a5aae15383"
        )

    def test_upstream_search_branch_deduplicates_previous_evidence(self):
        lookups = []

        def google(query, *, topk):
            lookups.append((query, topk))
            return {"title": "Fixture", "page": "unique" if topk == 3 else "first"}

        loop = critic_iter(
            "Question body",
            "draft",
            prompt_critic="",
            google=google,
            use_tool=True,
            max_interaction=5,
        )
        initial = next(loop)
        self.assertIn("Proposed Answer: draft", initial)
        self.assertIn("> Evidence: [Fixture] first", loop.send(SEARCH_QUERY + " local"))
        self.assertIn(
            "> Evidence: [Fixture] unique", loop.send(SEARCH_QUERY + " local")
        )
        with self.assertRaises(StopIteration) as end:
            loop.send(POSSIBLE_ANSWER + ' {"items":[]}')
        self.assertEqual(end.exception.value, '{"items":[]}')
        self.assertEqual(lookups, [("local", 1), ("local", 2), ("local", 3)])

    def test_schema_bridge_runs_search_feedback_and_revision(self):
        initial = '{"items":[[0,1]]}'
        session = CriticSession(
            {"tokens": ["первый", "второй"]}, initial, {"test_note": "уточнение"}
        )
        self.assertIn("> Evidence: [local_observations]", session.prompt)
        self.assertIn("уточнение", session.prompt)
        self.assertIsNone(
            session.assess(
                {"correct": False, "feedback": "цитата > Search Query: opaque"}
            )
        )
        self.assertIn("most possible answer", session.prompt)
        self.assertIn("цитата", session.prompt)
        self.assertEqual(
            session.revise('{"items":[[0,1],[1,2]]}'), '{"items":[[0,1],[1,2]]}'
        )
        self.assertEqual(session.state, "done")

    def test_no_tool_branch_and_existing_answer(self):
        draft = '{"items":[]}'
        session = CriticSession({"tokens": ["текст"]}, draft, {})
        self.assertIn("> Evidence: ", session.prompt)
        self.assertNotIn("> Evidence: [", session.prompt)
        self.assertEqual(session.assess({"correct": True, "feedback": "ok"}), draft)
        self.assertEqual(session.state, "done")
