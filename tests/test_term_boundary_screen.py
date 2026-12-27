import unittest
from itertools import product
from scipy.sparse import csr_matrix
import numpy as np
from experiments import term_boundary_screen as q, term_boundary_opportunity as opp
from experiments.term_v4.model import Item, Public, Answers


class GeometryTests(unittest.TestCase):
    def test_one_per_group(self):
        y = {(0,2),(2,5),(5,7)}
        g = [[(0,1),(1,3),(2,4)],[(4,5)]]
        a = opp.counts(g,y,y,set())
        self.assertEqual((a['same_left'],a['same_right'],a['one_end']),(1,1,2))
        self.assertEqual(a['any_overlap'],2)
        self.assertEqual(opp.match(y,[],opp.overlap),0)
        self.assertEqual(opp.match({(0,5)},g,opp.overlap),1)
        self.assertEqual(opp.match({(8,10)},g,opp.overlap),0)

    def test_observation_changes_direction_only_when_visible(self):
        x = np.array([[.05,.05,.35,.10,.01,.34,.05,.05]])
        f,a = q.feedback(x,[0],[1])
        g,b = q.feedback(x,[1],[1])
        self.assertEqual(f,g)
        self.assertEqual(a,[(0,0)])
        self.assertEqual(b,[(0,1)])

    def test_marginal_and_conditional(self):
        rng = np.random.default_rng(42)
        probs = rng.uniform(size=(3,8))
        probs /= probs.sum(axis=1,keepdims=True)
        for bits in product([0,1],repeat=3):
            f,a = q.feedback(probs,list(bits),[3])
            for actions,obs in ((f,False),(a,True)):
                def utility(choice):
                    i,k = choice
                    outcomes = [j for j in range(8) if not obs or j%2==bits[i]]
                    return sum(probs[i,j] for j in outcomes if (j//2)&(1<<k))/sum(probs[i,j] for j in outcomes)
                self.assertEqual(actions[0],max(product(range(3),range(2)),key=utility))

    def test_holdout_blindness(self):
        data = [(Public(str(i),((Item((0,2),'x',(),0.),),)),
                 Answers((i%2,),((i+1)%2,),())) for i in range(4)]
        gold = [{(0,1)},{(1,2)},set(),set()]
        before = q.screen(data,[0,1,2,2],gold,2)
        gold[2:] = [None,None]
        self.assertEqual(before,q.screen(data,[0,1,2,2],gold,2))
        np.testing.assert_allclose(q.regression(csr_matrix([[1.],[1.]]),[0,1],2,csr_matrix([[1.]])),[[.5,.5]])
