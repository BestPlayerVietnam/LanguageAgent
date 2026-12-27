"""Synthetic invariants for offline analysis. No model calls."""
from unittest import TestCase
from experiments.mention_groups import group_type, index_mentions, summarize


class TestMentionGroups(TestCase):
    def test_full_document_size_and_inclusion(self):
        spans = [(0, 1, 0), (1, 2, 1), (3, 5, 2), (7, 8, 1)]
        # Including another referent does not merge the two identity groups.
        self.assertEqual(list(index_mentions(spans, [[], [], [0, 1]], [2, 3, 4])),
                         [(2, 2, 1, True), (3, 1, 1, True), (4, 2, 1, False)])

    def test_three_mutually_exclusive_types(self):
        self.assertEqual(group_type(1, True), 'only')
        self.assertEqual(group_type(2, True), 'first_of_many')
        self.assertEqual(group_type(2, False), 'later')
        with self.assertRaises(ValueError):
            group_type(1, False)
        with self.assertRaises(ValueError):
            group_type(0, True)

    def test_preserve_denominators(self):
        def record(first, before, after):
            return dict(direct=dict(new=first), vote=dict(correct=1/3),
                        numbers=dict(correct=before, answer='1'),
                        arguments=dict(correct=after, answer='0'),
                        verified=dict(correct=after, answer='0'))
        a, b, c = [('gum', 'd', i) for i in (2, 3, 4)]
        cases = {a: record(1, 0, 1), b: record(1, 0, 1), c: record(0, 1, 0)}
        data = {a: (1, 0), b: (2, 0), c: (2, 0)}
        out = summarize(cases, data)['external']
        self.assertEqual(out['all']['n'], 3)
        self.assertEqual(out['multiple']['n'], 2)
        self.assertEqual(out['multiple']['delta'], 0)
        self.assertEqual(out['multiple']['gains'], 1)
        self.assertEqual(out['multiple']['losses'], 1)
        self.assertEqual(out['multiple']['changed'], 2)
        self.assertEqual(out['all']['delta'], 1)
        self.assertEqual(out['all']['vote_thirds'], 3)
        with self.assertRaises(ValueError):
            summarize(cases, {a: (1, 0)})
