"""Checks for the descriptive subset and the guarded import-only repair."""
import unittest
from experiments.term_v6_precheck import MODELS, IDS, OUT, a, b, study
from experiments.term_v6_score_entry import eligible, route
from experiments.term_v6_coverage import classify


class PrecheckTest(unittest.TestCase):
    def test_second_proposal_not_credited_when_already_seen(self):
        table = [[(2, 1, 1), (2, 1, 1)], [(1, 1, 1), (1, 1, 1)]]
        row = dict(plan=[[0,1,1,1]],pred={study.A:[[0,2]]},
                   queries={"feedback":{"order":[[0,1],[1,2]]},
                            "fixed":{"order":[[0,1],[1,1]]}})
        result = classify(table,row,{(0,2)},set())
        self.assertEqual(result["cycle_correct"],1)
        self.assertEqual(result["selected"],1)
        self.assertEqual(result["introduced_by_second"],0)
        table[1][1] = (2, 1, 1)
        row["pred"][study.A] = [[1,2]]
        result = classify(table,row,{(1,2)},set())
        self.assertEqual(result["visible_first"],0)
        self.assertEqual(result["introduced_by_second"],1)

    def test_scoring_route_and_scope(self):
        self.assertIs(a.route, route)
        self.assertIs(route, study.route)
        self.assertEqual(MODELS, ("Qwen3.5-2B","Qwen3.5-4B","Qwen3.5-9B"))
        self.assertEqual(IDS, tuple(range(43,79)))
        self.assertNotIn(b.ROOT, OUT.parents)
        with self.assertRaises(ValueError):
            study.evaluate(dict.fromkeys(MODELS, []), [], [])

    def test_only_specific_import_failure_is_recoverable(self):
        state = dict(phase="blocked",registration="abc",completed={},
                     detail="NameError name 'route' is not defined")
        self.assertTrue(eligible(state,"abc"))
        for changes in (dict(detail="ValueError protocol mismatch"), dict(registration="x"),
                        dict(phase="waiting_pilot"),dict(phase="pilot_only"),dict(completed={"pilot":"x"})):
            self.assertFalse(eligible(state|changes,"abc"))
