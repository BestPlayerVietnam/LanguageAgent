"""Differential tests against the reviewed FoundationAgents checkout."""

import importlib.util
import random
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from languageagent.aflow import (
    AFLOW_REVISION,
    AFlowConfig,
    Evaluation,
    Node,
    Proposal,
    Workflow,
    default_aflow_path,
    load_aflow,
    mixed_probabilities,
    search,
)


def graph(prompt):
    return Workflow((Node("answer", "extract", prompt),), (), "answer")


class UpstreamAFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = default_aflow_path()
        if (
            not (cls.repo / "LICENSE").is_file()
            or importlib.util.find_spec("numpy") is None
        ):
            raise unittest.SkipTest("Install the pinned AFlow checkout and NumPy")
        cls.backend = load_aflow(cls.repo)

    def test_revision_check_is_isolated_from_partial_git_environment(self):
        with patch.dict(
            "os.environ",
            {
                "GIT_CONFIG_COUNT": "4",
                "GIT_DIR": "missing-repo",
                "GIT_INDEX_FILE": "missing-index",
            },
        ):
            self.assertEqual(
                load_aflow(self.repo).provenance(), self.backend.provenance()
            )

    def test_upstream_parent_distribution_and_random_draws_match_oracles(self):
        np = self.backend.numpy
        with self.backend.session(19) as runtime:
            runtime.rankable = [
                {"round": 1, "score": 0.5},
                {"round": 2, "score": 0.8},
                {"round": 3, "score": 0.8},
                {"round": 4, "score": 0.1},
            ]
            self.assertEqual(
                [r["round"] for r in runtime.data.get_top_rounds(3)], [1, 2, 3]
            )
            self.assertEqual(
                [r["round"] for r in runtime.data.get_top_rounds(2)], [2, 3]
            )
            rng = np.random.RandomState(19)
            population = [2, 3, 1]
            expected = mixed_probabilities([0.8, 0.8, 0.5])
            independent_state = np.random.get_state()
            for _ in range(12):
                choice, ids, weights = runtime.parent(3)
                self.assertEqual(ids, tuple(population))
                np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-14)
                self.assertEqual(choice, population[rng.choice(3, p=expected)])
            np.testing.assert_array_equal(
                independent_state[1], np.random.get_state()[1]
            )
            self.assertEqual(independent_state[2:], np.random.get_state()[2:])

    def test_exact_upstream_methods_keep_rounds_and_reject_repeat_before_evaluation(
        self,
    ):
        initial = graph("extract")
        proposals = iter(
            [
                Proposal(graph("edited"), "same"),
                Proposal(graph("lower"), "same"),
                Proposal(graph("lower"), "next"),
            ]
        )
        contexts = []
        calls = []

        def propose(context):
            contexts.append(context)
            return next(proposals)

        def evaluate(workflow, repeat):
            calls.append((workflow.nodes[0].prompt, repeat))
            return Evaluation(
                (0.8, 0.6)[repeat] if workflow == initial else (0.2, 0.4)[repeat],
                tuple({"fixture": i} for i in range(4)),
            )

        config = AFlowConfig(
            top_k=1, validation_repeats=2, max_rounds=3, max_proposals=3
        )
        with (
            self.backend.session(config.seed) as runtime,
            patch.object(
                self.backend.__class__, "session", return_value=nullcontext(runtime)
            ),
            patch.object(
                runtime.evaluation,
                "evaluate_graph",
                wraps=runtime.evaluation.evaluate_graph,
            ) as evaluator,
            patch.object(
                runtime.data, "select_round", wraps=runtime.data.select_round
            ) as selection,
            patch.object(
                runtime.experience,
                "update_experience",
                wraps=runtime.experience.update_experience,
            ) as updates,
        ):
            result = search(
                initial,
                propose,
                evaluate,
                allowed_operators={"extract"},
                config=config,
                upstream=self.backend,
            )
            self.assertEqual(evaluator.call_count, 3)
            self.assertEqual(selection.call_count, 3)
            self.assertEqual(updates.call_count, 2)
        self.assertEqual(
            calls,
            [
                (prompt, repeat)
                for prompt in ("extract", "edited", "lower")
                for repeat in range(2)
            ],
        )
        self.assertEqual(
            [a.status for a in result.attempts], ["evaluated", "duplicate", "evaluated"]
        )
        self.assertEqual(result.best.id, 1)
        self.assertEqual([x.success for x in result.experiences], [False, False])
        self.assertEqual([x.modification for x in contexts[1].failures], ["same"])
        self.assertEqual(result.to_dict()["implementation"]["revision"], AFLOW_REVISION)
        fixture_population = [{"fixture": i} for _ in range(2) for i in range(4)]
        self.assertEqual(
            contexts[0].traces, tuple(random.Random(42).sample(fixture_population, 3))
        )
        self.assertEqual(contexts[0].parent.evaluations[0].traces, ())

    def test_failure_from_the_budgeted_evaluator_is_not_retried(self):
        attempts = []

        def fail(workflow, repeat):
            attempts.append(repeat)
            raise RuntimeError("transport budget")

        with self.assertRaisesRegex(RuntimeError, "transport budget"):
            search(
                graph("seed"),
                lambda _: self.fail("proposer must not run"),
                fail,
                allowed_operators={"extract"},
                upstream=self.backend,
            )
        self.assertEqual(attempts, [0])

    def test_hash_guard_accepts_crlf_but_refuses_changed_source_before_execution(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for relative in [
                "LICENSE",
                *(
                    f"scripts/optimizer_utils/{stem}_utils.py"
                    for stem in ("data", "experience", "evaluation")
                ),
            ]:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(
                    (self.repo / relative)
                    .read_bytes()
                    .replace(b"\r\n", b"\n")
                    .replace(b"\n", b"\r\n")
                )
            with patch(
                "languageagent.aflow.subprocess.check_output",
                return_value=f"{root}\n{AFLOW_REVISION}\n",
            ):
                self.assertEqual(
                    load_aflow(root).provenance(), self.backend.provenance()
                )
                target = root / "scripts/optimizer_utils/data_utils.py"
                target.write_bytes(target.read_bytes() + b"\r\nraise SystemExit()\r\n")
                with self.assertRaisesRegex(ValueError, "source differs"):
                    load_aflow(root)


if __name__ == "__main__":
    unittest.main()
