"""No model responses are generated. These assertions are about information flow."""
from dataclasses import replace
import unittest
import numpy as np
from experiments.term_v4 import model, study, policy
from experiments.term_v5 import controller as c, history as h, learn


def fixture(uid='d', first='AK'):
    tokens = ['A','B','A','B','a','B']
    groups = tuple((model.Item((i,i+1),first if i==0 else 'AK',(),0.),
                    model.Item((i,i+2),'BK',(),0.)) for i in (0,2,4))
    doc = model.Public(uid,groups)
    table = h.book(dict(id=uid,tokens=tokens), doc)
    matrix = np.array([[[.45,.05],[.45,.05]],[[.05,.45],[.05,.45]]])
    fit = model.Fit('full',{('source','AK'):.3,('source','BK'):-.4},
                    {'AK':matrix,'BK':matrix},())
    answers = model.Answers((0,1)*3,(0,1)*3,(((4,1),(10,1)),)*6)
    return table,doc,fit,answers


class V5(unittest.TestCase):
    def test_book_and_prefix(self):
        table,doc,fit,answers = fixture()
        mem = h.History(table)
        with self.assertRaises(ValueError):
            mem.read(1)
        self.assertFalse(mem.read(0).any())
        mem.append(0,(0,))
        x = mem.read(1).reshape(2,3,8)
        np.testing.assert_equal(x[0,:,1],[1,0,1])
        np.testing.assert_equal(x[1,:,1],[0,1,0])
        np.testing.assert_equal(x[1,1,5:],[0,0,1])
        mem.append(1,(1,))
        np.testing.assert_equal(mem.read(2).reshape(2,3,8)[0,2,:2],[.5,.5])
        self.assertFalse(h.History(table).read(0,True).any())
        with self.assertRaises(ValueError):
            mem.append(2,(0,1))
        with self.assertRaises(ValueError):
            mem.append(1,())

    def test_future_and_unissued_answers(self):
        table,d,fit,a = fixture()
        b = c.base(d,fit,a.semantic)
        beta = np.linspace(-.9,.8,h.DIM)
        for mode in c.MODES:
            used = []
            def ask(i):
                self.assertEqual(i//2,len(used))
                used.append(i)
                return a.boundary[i]
            p,t = c.play(table,b,beta,mode,ask)
            self.assertEqual(len(used),3)
            other = tuple(x if i in used else 1-x for i,x in enumerate(a.boundary))
            self.assertEqual((p,t),c.play(table,b,beta,mode,other.__getitem__))
            _,changed = c.play(table,b,beta,mode,lambda i:a.boundary[i] if i<4 else 1-a.boundary[i])
            self.assertEqual(t['transcript'][:2],changed['transcript'][:2])
            self.assertEqual(t['transcript'][2][2],changed['transcript'][2][2])
            if mode!='closed':
                self.assertEqual(used,[2*i+p.address for i,p in enumerate(b.prior)])

    def test_closed_can_change_target(self):
        table,d,fit,a = fixture()
        b = c.base(d,fit,a.semantic)
        targets = {c.decide(b,0,np.asarray(x),True).address
                   for x in ([0.,-50.],[-50.,0.])}
        self.assertEqual(targets,{0,1})
        for i,p in enumerate(b.problems):
            for delta in ([.4,.7],[-.7,.1]):
                action = c.decide(b,i,np.asarray(delta),True)
                g = policy.Problem(p.graph,np.asarray(p.logits)+delta,b.channels[i])
                utility = [policy._evaluate(g.graph,q,b.ratio)[0] for q in g.options]
                self.assertAlmostEqual(utility[action.address],max(utility))

    def test_no_memory_is_exact_parent(self):
        table,d,fit,a = fixture()
        p,t = c.predict(table,c.base(d,fit,a.semantic),np.zeros(h.DIM),a)
        ref,trace = study.predict(d,fit,a)
        for mode in c.MODES:
            for k in ('f1','map'):
                self.assertEqual(p[mode+'/'+k],ref['adaptive/'+k])
            self.assertEqual([x[0] for x in t[mode]['transcript']],trace['adaptive']['targets'])
            self.assertEqual(t[mode]['queries'],9)
        b = c.base(d,fit,a.semantic)
        with self.assertRaises(ValueError):
            c.play(table,b,np.zeros(h.DIM),'closed',lambda i:7)
        with self.assertRaises(ValueError):
            c.play(table,b,np.zeros(h.DIM),'closed',lambda i:1,np.ones(1))

    def test_nested_blocks_and_label_isolation(self):
        folds = ['a','b','a','c','d','c']
        for blocked in set(folds):
            covered = []
            for train,test in learn.inside(folds,blocked):
                self.assertFalse({folds[i] for i in train}&{folds[i] for i in test})
                self.assertNotIn(blocked,[folds[i] for i in train+test])
                covered += test
            self.assertEqual(sorted(covered),[i for i,f in enumerate(folds) if f!=blocked])
        cases = [fixture(str(i)) for i in range(len(folds))]
        tables = [t for t,_,_,_ in cases]
        inputs = [(d,a) for _,d,_,a in cases]
        gold = [{(0,1),(2,4)} for _ in folds]
        one = learn.train(inputs,tables,gold,folds,'a')
        for i in (0,2):
            gold[i] = {(4,5)}
            d,a = inputs[i]
            inputs[i] = d,replace(a,boundary=(1,)*6)
        two = learn.train(inputs,tables,gold,folds,'a')
        self.assertEqual(one[0].weights,two[0].weights)
        np.testing.assert_equal(one[1],two[1])
        self.assertEqual(one[2],two[2])
