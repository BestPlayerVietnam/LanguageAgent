"""Only hand-checked fixtures for the four pairwise contrasts."""
import unittest
import numpy as np
from experiments.compare_boundaries import compute, MODELS, EXTRA


class MatchedTest(unittest.TestCase):
    def test_paired_contrast_and_failure(self):
        docs = [dict(id=str(j), terms=[[0,1]]) for j in range(2)]
        large = [dict(id=d['id'], pred=dict(direct=[[0,1]])) for d in docs]
        small = [
            dict(id='0', pred=dict(direct=[[0,2]], chosen=[[0,1]], random=[[0,2]])),
            dict(id='1', pred=dict(direct=[[0,1]], random=[[0,1]])),
        ]
        rows = {k:small for k in (*MODELS, EXTRA[0])}
        rows[EXTRA[1]] = large
        result = compute(rows, docs, np.array([[1,1],[0,2],[2,0]]))
        self.assertEqual(result['reference_f1'], 100)
        self.assertEqual(len(result['pairs']), 4)
        for stats in result['pairs'].values():
            self.assertAlmostEqual(stats['direct_minus_large']['delta'], -50)
            self.assertAlmostEqual(stats['chosen_minus_large']['delta'], 200/3 - 100)
            self.assertAlmostEqual(stats['chosen_minus_direct']['delta'], 200/3 - 50)
            self.assertAlmostEqual(stats['chosen_minus_random']['delta'], 200/3 - 50)
