"""Exact enumeration on miniature lattices. No model quality is measured here."""
from itertools import product, combinations
import unittest
import numpy as np
from experiments.term_pairs import solver
from experiments.term_v4 import model
from experiments.term_v4_controls import fit_static, static


class PairTest(unittest.TestCase):
    def setUp(self):
        self.spans = [(0,1),(0,3),(1,3)]
        self.doc = model.Public('d',(tuple(model.Item(x,str(i),(),0.) for i,x in enumerate(self.spans)),))
        gen = np.random.default_rng(42)
        tables = gen.random((3,2,2,2))
        self.h = tables/tables.sum(axis=(2,3),keepdims=True)
        self.theta = [.2,-.4,.7]
        self.matrix = solver.Matrix(self.spans,self.theta,self.h)
        self.fit = model.Fit('full',{('source',str(i)):x for i,x in enumerate(self.theta)},
                             {str(i):x for i,x in enumerate(self.h)},())

    def test_exact_value(self):
        n = len(self.spans)
        states = [p for p in product((0,1), repeat=n)
                  if all(not (p[i] and p[j]) or self.spans[i][1]<=self.spans[j][0]
                         for i,j in combinations(range(n),2))]
        w = np.exp(np.asarray(states)@self.theta)
        w /= w.sum()
        h = self.h
        for i,j,s,b in product(range(n),range(n),(0,1),(0,1)):
            likelihood = np.asarray([h[i,p[i],s,b] if i==j else
                    h[i,p[i],s,:].sum()*h[j,p[j],:,b].sum() for p in states])
            prob = w@likelihood
            self.assertAlmostEqual(prob,self.matrix.prob[i,j,s,b])
            mu = (w*likelihood)@np.asarray(states)/prob
            np.testing.assert_allclose(mu,self.matrix.mu[i,j,s,b],rtol=1e-12)
        plan = solver.plan(self.doc,self.fit)
        for mode,(payload,signature) in plan.items():
            (tree,),ratio,val = payload
            # Exhaust every ordered pair of continuations, plus every legal output.
            rules = [(k,i,(j,l)) for k in ('S','B') for i,j,l in product(range(n),repeat=3)]
            op = plan['open'][0][0][0]
            if mode=='open':
                rules = [r for r in rules if r[0]=='S' and r[2][0]==r[2][1]]
            if mode=='sb':
                rules = [r for r in rules if r[:2]==('S',op.address)]
            if mode=='bs':
                rules = [r for r in rules if r[:2]==('B',op.second[0])]
            def value(k,i,second):
                total = 0.
                for u,v in product((0,1),repeat=2):
                    idx = (i,second[u],u,v) if k=='S' else (second[u],i,v,u)
                    gain = np.asarray(states)@(2*self.matrix.mu[idx]-ratio)
                    total += self.matrix.prob[idx]*max(gain)
                return total-ratio*self.matrix.mass
            best = max(value(*r) for r in rules)
            self.assertAlmostEqual(best,value(tree.first,tree.address,tree.second))
            if mode in ('open','free'):
                self.assertAlmostEqual(best,0.)
            else:
                self.assertGreaterEqual(best,-1e-10)
                self.assertEqual(ratio,plan['open'][0][1])

    def test_only_two_reads(self):
        for k,locked in solver.plan(self.doc,self.fit).items():
            for a,b in product((0,1),repeat=2):
                answers = iter([a,b])
                calls = []
                def ask(kind,addr):
                    calls.append((kind,addr))
                    return next(answers)
                pred,r = solver.execute(self.doc,k,locked,ask)
                tree = locked[0][0][0]
                self.assertEqual([x[1] for x in calls],[tree.address,tree.second[a]])
                self.assertEqual(set(x[0] for x in calls),{'S','B'})
                for d in pred:
                    ids = getattr(tree,d)[2*a+b]
                    self.assertEqual(pred[d],[list(self.spans[i]) for i in ids])
                with self.assertRaises(ValueError):
                    solver.execute(self.doc,k,(locked[0],'bad'),ask)

    def test_static(self):
        gold = {(0,1),(1,3)}
        fitted = fit_static([(self.doc,gold)])
        with self.assertRaises(ValueError):
            fitted.problems(self.doc)
        other = model.Public('e',self.doc.groups)
        empty = model.Public('x',())
        preds = static([self.doc,other,empty],[set(),gold,set()],['a','b','b'])
        switched = static([self.doc,other,empty],[gold,gold,set()],['a','b','b'])
        self.assertEqual(preds[0],switched[0])
        self.assertEqual(preds[2],{'map':[],'f1':[]})

    def test_prior_signal_independence(self):
        golden = {(0,1)}
        d = model.Public('test',self.doc.groups)
        train = [(self.doc,golden)]
        static_fit = fit_static(train)
        self.assertEqual(static_fit.joint,{})
        for a,b in product((0,1),repeat=2):
            alternative = model.fit([(self.doc,model.Answers((a,)*3,(b,)*3,()),golden)])
            self.assertEqual(alternative.weights,static_fit.weights)
            self.assertEqual(alternative.problems(d)[0].mu,static_fit.problems(d)[0].mu)
