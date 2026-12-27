"""Synthetic checks of accounting identities, not model measurements."""
from unittest import TestCase
from experiments.argument_shift import expected_thirds, group, label, paired, summary, vote_bounds


class TestArgumentShift(TestCase):
    def test_bounds_only_use_plurality_winners(self):
        two_correct = dict(direct=0, review=1, blind=1)
        self.assertEqual(vote_bounds(dict(direct=0, review=3, blind=4), two_correct),
                         dict(ties=1, zero_min=0, zero_max=1, correct_min=0, correct_max=1))
        self.assertEqual(vote_bounds(dict(direct=0, review=3, blind=3), two_correct),
                         dict(ties=0, zero_min=0, zero_max=0, correct_min=1, correct_max=1))
        self.assertEqual(vote_bounds(dict(direct=1, review=0, blind=0), two_correct),
                         dict(ties=0, zero_min=1, zero_max=1, correct_min=1, correct_max=1))

    def test_vote_tie_and_majority(self):
        values = {'direct': 0, 'review': 1, 'blind': 1}
        self.assertEqual(expected_thirds(dict(direct=0, review=3, blind=4), values), 2)
        self.assertEqual(expected_thirds(dict(direct=0, review=3, blind=3), values), 3)

    def test_classes(self):
        self.assertEqual(label(True, 8, 0), 'false_link')
        self.assertEqual(label(False, 0, 0), 'false_new')
        self.assertEqual(label(False, 8, 0), 'wrong_link')
        self.assertEqual(label(False, 8, 1), 'correct')
        with self.assertRaises(ValueError):
            label(True, 0, 0)
        with self.assertRaises(ValueError):
            label(False, 0, 1)

    def test_initial_pair(self):
        self.assertEqual([group(*p) for p in ((0, 0), (3, 3), (3, 4), (3, 0), (0, 4))],
                         ['two_zeros', 'same_link', 'different_links', 'one_zero', 'one_zero'])

    def test_false_new_can_replace_an_error(self):
        from experiments.argument_shift import ROLES
        rows = []
        for first, old, new, before, after in [(True, 1, 0, 0, 1), (False, 1, 0, 1, 0),
                                               (False, 1, 0, 0, 0), (False, 0, 1, 0, 1)]:
            ids = dict.fromkeys(ROLES, old) | {'arguments': new}
            hits = dict.fromkeys(ROLES, before) | {'arguments': after}
            classes = {k: label(first, ids[k], hits[k]) for k in ROLES}
            rows.append((first, group(old, old), ids, hits, classes))
        out = summary(rows)
        self.assertEqual(out['to_zero'], dict(n=3, gain=1, loss=1, neutral=1))
        self.assertEqual(out['from_zero']['gain'], 1)
        self.assertEqual(out['arguments']['false_new'], 2)
        sums, samples = paired(rows, ['doc'] * 4, 42)
        self.assertEqual(sums.tolist(), [[2, 1, 0, 0, 0]])
        self.assertTrue((samples == sums).all())
        with self.assertRaises(ValueError):
            paired(rows, ['doc', 'doc', 'doc', 'other'], 42)
