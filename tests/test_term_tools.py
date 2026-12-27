"""Synthetic contract tests for document-scoped observations, without a model."""

import unittest
from unittest.mock import patch

from experiments.term_tools import ALLOWED_SKILLS, DocumentTools


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.view = {"id": "local", "tokens": ["a", "a", "a", "b", "a", "a"]}
        self.draft = [[0, 2], [2, 4]]
        self.tools = DocumentTools.from_public(self.view, self.draft)

    def test_exact_concordance_includes_missed_and_overlapping(self):
        self.view["tokens"][0] = "changed"
        self.draft[0][0] = 1
        self.assertEqual(
            self.tools.concordance([0])[0]["occurrences"],
            [
                {"span": (0, 2), "draft_ids": [0]},
                {"span": (1, 3), "draft_ids": [0, 1]},
                {"span": (4, 6), "draft_ids": []},
            ],
        )
        other = DocumentTools("next", ("a", "A", "a", "a"), [(2, 4)])
        self.assertEqual(len(other.concordance([0])[0]["occurrences"]), 1)

    def test_no_hidden_fields_or_malformed_ranges(self):
        for field in ("terms", "gold", "relations", "history"):
            with self.assertRaises(ValueError):
                DocumentTools.from_public({**self.view, field: []}, self.draft)
        for draft in ([[0, 7]], [[0, 0]], [[0, 3], [2, 4]], [[True, 2]], [[-1, 0]]):
            with self.assertRaises(ValueError):
                DocumentTools.from_public(self.view, draft)
        for indices in ([True], [-1], [2], [0, 0]):
            with self.assertRaises(ValueError):
                self.tools.concordance(indices)

    @patch("experiments.term_tools.klan_batch")
    def test_empty_request_and_all_intersections(self, call):
        self.assertFalse(self.tools.klan([], "cli")["audit"]["called"])
        call.assert_not_called()
        phrases = {(1, 3), (0, 2), (0, 4), (4, 6)}
        call.return_value = {"local": {"phrase": phrases}}, {"unaligned": 1}
        out = self.tools.klan([1, 0], "cli")
        call.assert_called_once_with("cli", [self.view])
        self.assertEqual(out["rows"][0]["phrases"], [(0, 2), (0, 4), (1, 3)])
        self.assertEqual(out["rows"][1]["phrases"], [(0, 4), (1, 3)])
        self.assertEqual(out["audit"]["unaligned"], 1)
        self.assertEqual(self.tools.draft, ((0, 2), (2, 4)))

    def test_skills_are_allowlisted(self):
        for name in ALLOWED_SKILLS:
            self.assertTrue(self.tools.skill(name))
        with self.assertRaises(ValueError):
            self.tools.skill("../")


if __name__ == "__main__":
    unittest.main()
