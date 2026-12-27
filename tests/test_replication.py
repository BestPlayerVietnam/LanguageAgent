import json
import unittest
from itertools import product

import numpy as np

from experiments.replication import ARMS, SEEDS, majority
from experiments.replication_audit import (
    MODELS,
    count,
    decode,
    intersection_vote,
    summary,
    vectors,
)
from experiments.tagged.sequence import decode_string


class ReplicationTests(unittest.TestCase):
    def test_majority_needs_equal_offsets_not_token_overlap(self):
        ballots = [[(0, 1), (2, 4)], [(0, 2), (2, 4)], [(0, 1), (3, 4)]]
        self.assertEqual(majority(ballots), [(0, 1), (2, 4)])
        self.assertEqual(majority([[(0, 1)], [(0, 2)], [(1, 2)]]), [])
        self.assertEqual(majority([[], [], []]), [])
        with self.assertRaises(ValueError):
            majority([[(1, 2), (1, 2)], [], []])

    def test_all_flat_votes_for_three_positions(self):
        answers = set()
        for first, tail in product("BO", product("BIO", repeat=2)):
            raw = json.dumps(
                " ".join(f"{i} {tag}" for i, tag in enumerate([first, *tail], 1))
            )
            answer = tuple(decode_string(raw, 3))
            self.assertEqual(set(answer), set(decode(raw, 3)))
            answers.add(answer)
        for ballots in product(answers, repeat=3):
            self.assertEqual(set(majority(ballots)), intersection_vote(ballots))

    def test_format_failure_and_wrong_empty_are_distinct(self):
        for bad in (
            '"1 O 2 I 2 I"',
            '"1 I 2 B 3 I"',
            '"1 O 2 O 3"',
            "{}",
            '"1 B  2 B 3 I"',
        ):
            self.assertIsNone(decode(bad, 3))
        for text, expected in [('"1 O 2 O 3 O"', (0, 1)), ('"1 O 2 O"', (1, 0))]:
            event = {"input": 1, "output": 1, "spans": decode(text, 3)}
            _, counts = count({(0, 1)}, [event], False)
            self.assertEqual(counts[:3], [0, 0, 1])
            self.assertEqual(tuple(counts[3:5]), expected)

    def test_no_difference_between_identical_programs(self):
        docs = tuple(str(i) for i in range(23))
        values = {
            (k, a, t, u): [1, 0, 1, 0, 0, 0, 0, 1, 10, 10]
            for k in MODELS
            for a in (*ARMS, "vote_direct")
            for t in (0, *SEEDS)
            for u in docs
        }
        results = summary(values, docs)
        self.assertEqual(len(results["documents"]), 3105)
        self.assertEqual(len(results["comparisons"]), 117)
        for v in results["comparisons"]:
            self.assertEqual((v["delta"], v["lo"], v["hi"]), (0, 0, 0))

    def test_documents_are_shared_between_seeds_and_f1_is_micro(self):
        data = np.array([[[1, 0, 3], [2, 0, 0]], [[2, 0, 0], [1, 0, 3]]])
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        np.testing.assert_allclose(
            vectors(data, weights), [[200 / 3, 40, 100], [200 / 3, 100, 40]]
        )


if __name__ == "__main__":
    unittest.main()
