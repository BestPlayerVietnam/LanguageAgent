import json
import math
import unittest

from languageagent.aflow import (
    AFlowConfig,
    Evaluation,
    Node,
    Proposal,
    Workflow,
    mixed_probabilities,
    search,
)


def extract(prompt="Извлеки термины"):
    return Workflow((Node("extract", "extract", prompt),), (), "extract")


def verify(prompt="Проверь границы"):
    return Workflow(
        (
            Node("verify", "verify", prompt),
            Node("extract", "extract", "Извлеки термины"),
        ),
        (("extract", "verify"),),
        "verify",
    )


class AFlowTests(unittest.TestCase):
    def test_mixed_probabilities_against_equation_three(self):
        score_gap = math.exp(-2)
        expected = 0.3 / 2 + 0.7 * score_gap / (1 + score_gap)
        self.assertAlmostEqual(mixed_probabilities((0.6, 0.7))[0], expected)
        paper_gap = math.exp(-0.04)
        self.assertAlmostEqual(
            mixed_probabilities((0.6, 0.7), "paper")[0],
            0.2 / 2 + 0.8 * paper_gap / (1 + paper_gap),
        )
        self.assertAlmostEqual(sum(mixed_probabilities((0.0, 1.0, 1.0))), 1.0)
        self.assertEqual(mixed_probabilities((0.5, 0.5)), (0.5, 0.5))
        for bad in ([], [float("nan")], [True], [2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mixed_probabilities(bad)

    def test_author_and_paper_pool_disagree_when_seed_outside_top_k(self):
        seed = extract()
        child = verify()

        def evaluate(workflow, repeat):
            return Evaluation(0.2 if workflow == seed else 0.8)

        def propose(context):
            return Proposal(child, "проверка границ")

        for profile, expected_pool in (("code", (2,)), ("paper", (2, 1))):
            with self.subTest(profile=profile):
                result = search(
                    seed,
                    propose,
                    evaluate,
                    allowed_operators={"extract", "verify"},
                    config=AFlowConfig(
                        top_k=1,
                        max_rounds=2,
                        max_proposals=2,
                        validation_repeats=1,
                        selection=profile,
                    ),
                )
                self.assertEqual(result.attempts[1].pool, expected_pool)

    def test_evaluates_each_pass_and_keeps_non_improving_children(self):
        seed = extract()
        changed = extract("Выдели только термины")
        calls = []

        def evaluate(workflow, repeat):
            calls.append((workflow, repeat))
            scores = (0.4, 0.8) if workflow == seed else (0.3, 0.5)
            return Evaluation(scores[repeat], ({"predicted": [], "gold": []},))

        result = search(
            seed,
            lambda _: Proposal(changed, "сузить инструкцию"),
            evaluate,
            allowed_operators={"extract"},
            config=AFlowConfig(max_rounds=1, validation_repeats=2),
        )
        self.assertEqual(calls, [(seed, 0), (seed, 1), (changed, 0), (changed, 1)])
        self.assertAlmostEqual(result.rounds[0].score, 0.6)
        self.assertAlmostEqual(result.rounds[0].score_std, 0.2)
        self.assertEqual(result.best.id, 1)
        self.assertEqual(result.rounds[1].parent_id, 1)
        self.assertFalse(result.experiences[0].success)

    def test_parent_experience_records_both_outcomes_and_rejects_exact_repeat(self):
        seed = extract()
        changed = extract("Отметь границы")
        contexts = []

        def propose(context):
            contexts.append(context)
            modification = ("проверка", "проверка", "переформулировка")[
                len(contexts) - 1
            ]
            return Proposal(changed, modification)

        def evaluate(workflow, repeat):
            return Evaluation(
                0.6 if workflow == seed else 0.5,
                ({"item": 0}, {"item": 1}, {"item": 2}, {"item": 3}),
            )

        result = search(
            seed,
            propose,
            evaluate,
            allowed_operators={"extract"},
            config=AFlowConfig(
                top_k=1, max_rounds=3, max_proposals=3, validation_repeats=1
            ),
        )
        self.assertEqual(
            [event.status for event in result.attempts],
            ["evaluated", "duplicate", "evaluated"],
        )
        self.assertEqual(
            [event.modification for event in contexts[1].failures], ["проверка"]
        )
        self.assertEqual(contexts[1].successes, ())
        self.assertEqual(len(contexts[0].traces), 3)
        self.assertEqual(contexts[0].parent.evaluations[0].traces, ())
        self.assertEqual(len(result.rounds[0].evaluations[0].traces), 4)
        contexts[0].traces[0]["item"] = -1
        self.assertTrue(
            all(item["item"] >= 0 for item in result.rounds[0].evaluations[0].traces)
        )
        self.assertEqual(len(result.rounds), 3)

    def test_children_improving_on_parent_enter_success_history(self):
        seed = extract()
        changed = verify()
        contexts = []

        def propose(context):
            contexts.append(context)
            return Proposal(changed, f"шаг {len(contexts)}")

        def evaluate(workflow, repeat):
            return Evaluation(0.2 if workflow == seed else 0.6)

        result = search(
            seed,
            propose,
            evaluate,
            allowed_operators={"extract", "verify"},
            config=AFlowConfig(
                top_k=1,
                max_rounds=2,
                max_proposals=2,
                validation_repeats=1,
                selection="paper",
                seed=0,
            ),
        )
        self.assertEqual(contexts[1].parent.id, 1)
        self.assertEqual(
            [item.modification for item in contexts[1].successes], ["шаг 1"]
        )
        self.assertTrue(result.experiences[0].success)
        self.assertEqual(result.best.id, 2)

    def test_structural_branch_and_control_use_same_evaluator_and_budget(self):
        seed = extract()
        calls = []
        settings = AFlowConfig(max_rounds=1, max_proposals=1, validation_repeats=1)

        def propose(context):
            candidate = (
                extract("Проверь результаты") if context.fixed_graph else verify()
            )
            return Proposal(candidate, "уточнить границы")

        def evaluate(workflow, repeat):
            calls.append(workflow)
            return Evaluation(0.2 if workflow == seed else 0.5)

        control = search(
            seed,
            propose,
            evaluate,
            allowed_operators={"extract", "verify"},
            config=settings,
            fixed_graph=True,
        )
        structural = search(
            seed,
            propose,
            evaluate,
            allowed_operators={"extract", "verify"},
            config=settings,
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(control.best.workflow.topology(), seed.topology())
        self.assertNotEqual(structural.best.workflow.topology(), seed.topology())
        self.assertEqual(control.best.score, structural.best.score)
        saved = json.loads(json.dumps(structural.to_dict(), ensure_ascii=False))
        saved_workflow = Workflow.from_dict(saved["best_workflow"])
        self.assertEqual(saved_workflow, structural.best.workflow)
        self.assertEqual(evaluate(saved_workflow, 0).score, structural.best.score)

    def test_rejects_out_of_space_proposals_without_spending_evaluations(self):
        seed = extract()
        unknown_operator = Workflow((Node("x", "exec", "raise SystemExit"),), (), "x")
        proposals = iter(
            (
                Proposal(unknown_operator, "добавить оператор"),
                Proposal(verify(), "проверять"),
            )
        )
        evaluations = []

        def evaluate(workflow, repeat):
            evaluations.append(workflow)
            return Evaluation(0.4)

        result = search(
            seed,
            lambda _: next(proposals),
            evaluate,
            allowed_operators={"extract", "verify"},
            config=AFlowConfig(max_rounds=2, max_proposals=2, validation_repeats=1),
            fixed_graph=True,
        )
        self.assertEqual(evaluations, [seed])
        self.assertEqual(
            [item.status for item in result.attempts],
            ["operator_not_allowed", "outside_fixed_graph"],
        )

    def test_checks_graph_and_deserializes_data_only(self):
        nodes = (
            Node("extract", "extract", "input"),
            Node("verify", "verify", "return"),
        )
        for edges, output, cause in (
            ((("extract", "verify"), ("verify", "extract")), "verify", "acyclic"),
            ((), "verify", "must contribute"),
            ((("missing", "verify"),), "verify", "existing nodes"),
            ((("extract", "verify"), ("extract", "verify")), "verify", "duplicate"),
            ((), "missing", "must be a node id"),
        ):
            with (
                self.subTest(edges=edges, output=output),
                self.assertRaisesRegex(ValueError, cause),
            ):
                Workflow(nodes, edges, output)
        self.assertEqual(verify().topological_order(), ("extract", "verify"))
        with self.assertRaisesRegex(ValueError, "exactly"):
            Workflow.from_dict({**extract().to_dict(), "python": "raise SystemExit"})


if __name__ == "__main__":
    unittest.main()
