"""Artificial examples only. Independent enumeration of both answers and address choices."""
import itertools
from math import exp,log
import unittest
import numpy as np
from experiments.term_v4 import policy as p,model,study,run


def subsets(graph):
    seq=graph.spans
    for flags in itertools.product((0,1),repeat=len(seq)):
        js=tuple(i for i,v in enumerate(flags) if v)
        if all(seq[i][1]<=seq[j][0] for i,j in zip(js,js[1:])):
            yield js


def exact(graph,theta):
    subsets_w={s:exp(sum(theta[i] for i in s)) for s in subsets(graph)}
    z=sum(subsets_w.values())
    return log(z),[sum(w for s,w in subsets_w.items() if i in s)/z for i in range(len(theta))]


def frontier(problem):
    choices=list(subsets(problem.graph))
    for op in problem.options:
        for selections in itertools.product(choices,repeat=2):
            size=tp=0.
            for action,branch in zip(selections,op.outcomes,strict=True):
                mu=exact(problem.graph,branch.logits)[1]
                size+=branch.chance*len(action)
                tp+=branch.chance*sum(mu[i] for i in action)
            yield tp,size


class MathTest(unittest.TestCase):
    def test_graph(self):
        universe=list(itertools.combinations(range(4),2))
        for bits in itertools.product((0,1),repeat=len(universe)):
            g=p.Graph([x for x,b in zip(universe,bits) if b])
            v=tuple((a+1)*.7-z*.3 for a,z in g.spans)
            z,mu=g.partition(v)
            e,m=exact(g,v)
            self.assertAlmostEqual(z,e)
            np.testing.assert_allclose(mu,m)
            self.assertAlmostEqual(sum(v[i] for i in g.best(v)),max(sum(v[i] for i in s) for s in subsets(g)))

    def test_fractional_policy(self):
        a=p.Graph([(0,2),(1,3),(2,4)])
        b=p.Graph([(4,5),(4,6)])
        for theta in ((.1,-.2,.3),(0.,0.,0.),(-3.,-4.,-5.),(2.,2.,-1.)):
            first=p.Problem(a,theta,[(.2,.85),(.6,.9),(.45,.32)])
            second=p.Problem(b,(.1,-1.7),[(.05,.68),(.78,.02)])
            plans,ratio=p.solve([first,second])
            mass=sum(first.mu)+sum(second.mu)
            oracle=max(2*(t+u)/(mass+n+k) for (t,n),(u,k) in
                       itertools.product(frontier(first),frontier(second)))
            self.assertAlmostEqual(ratio,oracle)
            tp=denom=0.
            for prob,plan in zip((first,second),plans,strict=True):
                for i,outcome in enumerate(prob.options[plan.address].outcomes):
                    self.assertIn(plan.f1[i],list(subsets(prob.graph)))
                    self.assertEqual(plan.map[i],prob.graph.best(outcome.logits))
                    denom+=outcome.chance*len(plan.f1[i])
                    tp+=outcome.chance*sum(outcome.marginals[j] for j in plan.f1[i])
            self.assertAlmostEqual(2*tp/(mass+denom),oracle)

    def test_no_information(self):
        g=p.Graph([(0,1),(0,2)])
        x=p.Problem(g,(.2,-1.),[(.5,.5),(.92,.92)])
        plan,ratio=p.solve([x])
        self.assertAlmostEqual(ratio,p.solve([x],(None,))[1])
        self.assertEqual(plan[0].f1[0],plan[0].f1[1])
        with self.assertRaises(ValueError):
            p.solve([x],(-1,))


class Isolation(unittest.TestCase):
    def setUp(self):
        group=(model.Item((0,1),'A',('x',),0.),model.Item((0,2),'K',('x','z'),1.))
        self.doc=model.Public('1_0',(group,))
        self.ans=model.Answers((0,1),(1,0),(((11,3),(12,4)),((8,3),(16,4))))
        train=[(model.Public(str(i),self.doc.groups),self.ans,{(0,1)} if i%2 else {(0,2)}) for i in range(6)]
        self.fit=model.fit(train)

    def test_no_leakage(self):
        with self.assertRaises(ValueError):
            self.fit.problems(model.Public('0',self.doc.groups))
        a,t=study.predict(self.doc,self.fit,self.ans)
        other=model.Answers(self.ans.semantic,(0,1),self.ans.costs)
        b,u=study.predict(self.doc,self.fit,other)
        for route in study.ROUTES:
            self.assertEqual(t[route]['plan'],u[route]['plan'])
            self.assertEqual(t[route]['targets'],u[route]['targets'])
        s=model.Answers((1,0),self.ans.boundary,self.ans.costs)
        _,v=study.predict(self.doc,self.fit,s)
        self.assertEqual(t['fixed']['targets'],v['fixed']['targets'])
        self.assertEqual(t['prior'],v['prior'])
        j=t['adaptive']['targets'][0]
        swap=tuple(x if i==j else 1-x for i,x in enumerate(self.ans.boundary))
        alt,_=study.predict(self.doc,self.fit,model.Answers(self.ans.semantic,swap,self.ans.costs))
        self.assertEqual(alt['adaptive/f1'],a['adaptive/f1'])
        self.assertEqual(alt['adaptive/map'],a['adaptive/map'])
        self.assertEqual(t['fixed']['queries'],t['adaptive']['queries'])
        self.assertEqual(t['fixed']['queries'],3)

    def test_committed(self):
        locked=study.commit(self.doc.uid,(p.Plan(1,((0,),(1,)),((),(0,))),),.5)
        seen=[]
        def ask(i):
            seen.append(i)
            return 1
        final,used=study.select(self.doc,locked,ask)
        self.assertEqual(final,{'f1':[[0,2]],'map':[[0,1]]})
        self.assertEqual(seen,[1])
        with self.assertRaises(ValueError):
            study.select(self.doc,study.Commitment(locked.plans,.5,'changed'),ask)
        self.assertEqual(seen,[1])

    def test_judge_only_sees_assigned_bits(self):
        x=study.routed(self.doc,'SB')
        f=model.fit([(model.Public('2_0',x.groups),self.ans,{(0,1)})],'judge')
        original=study.judge(x,f,self.ans)
        changed=model.Answers((0,0),(0,0),self.ans.costs)
        self.assertEqual(original,study.judge(x,f,changed))
        with self.assertRaises(ValueError):
            study.routed(self.doc,'B')

    def test_training_separation(self):
        d=model.Public('1_1',self.doc.groups)
        docs=[dict(id=x.uid,tokens=['x','z'],terms=[(0,1)]) for x in (self.doc,d)]
        self.assertRaises(ValueError,run.blocks,docs)
        with self.assertRaises(ValueError):
            model.fit([(d,self.ans,{(0,1),(0,2)})])

    def test_terms_and_blocks(self):
        result=model.c_values('A b c a B'.split(),[(0,1),(0,2),(0,3),(3,5)])
        self.assertEqual(result[0,2],1.)
        self.assertEqual(result[0,2],result[3,5])
        self.assertEqual(result[0,1],0.)
        folds=run.blocks([dict(id=i,tokens=[x]) for i,x in
                          [('1_a','A'),('2_a','a'),('1_b','z'),('3_x','Q')]])
        self.assertEqual(folds,['1','1','1','3'])
